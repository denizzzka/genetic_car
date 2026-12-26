module frame.frame;

import std.math;
import std.typecons : Nullable;
import dlib.math.vector;
import physics_world.wheel : defaultWheelRadius;

/// Версия раскладки каркаса: меняется вместе с полями Frame/Beam/Anchor/Joint.
enum uint frameVersion = 3;

/*
 * Система координат каркаса задаётся его собственным ортонормированным
 * базисом: right/forward/up и их отрицания (константы ниже). Им пользуются
 * стартовый геном (initial_data) и грамматика (buggygrammar).
 */

immutable vec3 right    = vec3( 1.0f,  0.0f,  0.0f);
immutable vec3 forward  = vec3( 0.0f, -1.0f,  0.0f);
immutable vec3 up       = vec3( 0.0f,  0.0f,  1.0f);
immutable vec3 backward = vec3( 0.0f,  1.0f,  0.0f);
immutable vec3 left     = vec3(-1.0f,  0.0f,  0.0f);
immutable vec3 down     = vec3( 0.0f,  0.0f, -1.0f);

/// Начало координат каркаса (нулевой вектор).
immutable vec3 origin = vec3(0.0f, 0.0f, 0.0f);

/// Проекции на оси каркаса — обратная операция к базису выше. Нужны, потому
/// что `y` — это назад, а не курс: положительное значение `alongCourse`
/// означает ход вперёд, и читать `p.y` вместо него нельзя.
float heightOf(const vec3 p) { return p.z; }
float alongCourse(const vec3 p) { return -p.y; }
float acrossCourse(const vec3 p) { return p.x; }

/// Рыскание по направлению курса: положительное значение — вправо.
float courseYaw(const vec3 heading)
{
    return atan2(acrossCourse(heading), alongCourse(heading));
}

/// Тип якоря (колеса).
/// Колёса сделаны отдельными Anchor, а не общими "шарнирами", потому что
/// более общие шарниры не позволяют применять оптимизации в физическом
/// движке: специализированные контактные модели, расчёт трения качения,
/// крутящего момента и т.д. недоступны для универсальных шарниров.
enum AnchorKind { wheel, motorWheel }

/// Узел каркаса багги.
struct Node
{
    vec3 pos;
}

/// Тип соединения: шар (3 вращательные свободы) или осевой шарнир (1).
enum JointType { hinge, ball }

/// Шарнир между рамой и дочерним телом (тележкой).
/// У `ball` ось, углы, пружина и демпфер не используются.
/// У `hinge` ось задаёт плоскость вращения, углы - пределы в радианах;
/// встроенная торсионная пружина и демпфер - лишь слабая центрирующая помощь.
struct Joint
{
    JointType type = JointType.hinge;
    size_t pivot;
    vec3 axis;
    float minAngle;
    float maxAngle;
    float stiffness = 0.0f;
    float damping = 0.0f;
    size_t[] childNodes;
}

/// Максимум шарниров в каркасе: технический потолок GPU-батча.
enum size_t maxJoints = 12;

/// Нулевой диапазон углов осевого шарнира - сварка: отдельное тело не нужно.
bool isRigidJoint(const Joint j) @property
{
    return j.type == JointType.hinge && j.maxAngle - j.minAngle <= 1e-6f;
}

/// Размах угла >= 2*PI означает полный оборот без упоров.
bool isFullRotation(const Joint j) @property
{
    return j.type == JointType.hinge
        && j.maxAngle - j.minAngle >= 2.0f * PI - 1e-4f;
}

/// Только шарниры с ненулевым ходом; жёсткие соединения остаются на раме.
Joint[] mobileJoints(Joint[] joints)
{
    import std.algorithm.iteration : filter;
    import std.array : array;
    return joints.filter!(j => !isRigidJoint(j)).array;
}

/// То же для константного каркаса.
const(Joint)[] mobileJoints(const(Joint)[] joints)
{
    import std.algorithm.iteration : filter;
    import std.array : array;
    return joints.filter!(j => !isRigidJoint(j)).array;
}

/// Якорь (колесо), прикреплённый к узлу по индексу.
struct Anchor
{
    size_t node;
    AnchorKind kind;

    /// Радиус колеса, м, свой у каждого якоря. По умолчанию —
    /// `defaultWheelRadius` из физического модуля колёс.
    float radius = defaultWheelRadius;
}

/// Тип обычной балки каркаса.
enum BeamKind { normal }

/// Эфемерная балка: связывает два узла (`Frame.nodes`), не несёт массы,
/// рендера и физического тела — только топология. Наследники добавляют
/// собственные свойства (радиус, `kind`).
class EphemeralBeam
{
    size_t a, b;

    this(size_t a, size_t b)
    {
        this.a = a;
        this.b = b;
    }
}

/// Обычная балка: эфемерная плюс радиус трубы и тип. Даёт каркасу массу,
/// рендер и физическое тело.
class Beam : EphemeralBeam
{
    float radius = 0.04f;
    BeamKind kind = BeamKind.normal;

    this(size_t a, size_t b, float radius = 0.04f, BeamKind kind = BeamKind.normal)
    {
        super(a, b);
        this.radius = radius;
        this.kind = kind;
    }
}

/// Каст к обычной балке: масса, рендер и физическое тело есть только у `Beam`.
Beam asBeam(const EphemeralBeam b)
{
    auto beam = cast(Beam) b;
    assert(beam !is null, "только обычная балка несёт радиус/массу/рендер");
    return beam;
}

/// Каркас багги целиком: узлы, балки, якоря (колёса).
struct Frame
{
    Node[] nodes;
    EphemeralBeam[] beams;
    Anchor[] anchors;
    Joint[] joints;

    /// Наследуемая сила мотор-колёс при базовом газе, Н·м (ген `motorPower`).
    /// Знак задаёт направление привода: отрицательный момент едет в обратную
    /// сторону.
    float motorPower = 0.0f;

    /// Суммарная длина всех обычных балок каркаса (приближение массы).
    /// Эфемерные балки массы не несут и в массу не входят.
    @property float totalBeamLength() const
    {
        float len = 0.0f;
        foreach (b; beams)
        {
            if (cast(Beam) b is null)
                continue;
            len += distance(nodes[b.a].pos, nodes[b.b].pos);
        }
        return len;
    }

    /// Направление «своей» балки узла — от самого узла к другому её концу.
    /// Каркас связный, поэтому балка у узла есть всегда.
    vec3 beamDirectionAt(size_t node) const
    {
        foreach (b; beams)
        {
            if (b.a == node)
                return nodes[b.b].pos - nodes[node].pos;
            if (b.b == node)
                return nodes[b.a].pos - nodes[node].pos;
        }
        assert(false, "у узла нет балки: каркас должен быть связным");
    }
}

/**
 * Исходный каркас, к которому приращивает геном: узлы, пары twin и два
 * якорных узла. `null` означает «узла нет», а нулевой индекс — узел 0: без
 * этой разницы забытое присваивание выросло бы молча не оттуда.
 */
struct FrameContext
{
    Frame frame;
    size_t[] twinOf;
    Nullable!size_t growthNode;
    Nullable!size_t inertNode;
}

/// Стартовая сила мотор-колёс основателя при базовом газе, Н·м: около
/// калиброванного оптимума, чтобы простейшая машина сразу ехала; дальше
/// эволюция подстроит её.
enum float initialMotorPower = 100.0f;

/**
 * Узлы, достижимые из `start` по балкам, пока обход не упрётся в `cut`:
 * так отделяется хвост, висящий на поворотной ноде, от остальной рамы.
 */
bool[] reachableWithout(const Frame frame, size_t start, size_t cut)
{
    bool[] visited = new bool[frame.nodes.length];
    if (start >= visited.length || start == cut)
        return visited;
    visited[start] = true;
    size_t[] stack = [start];

    while (stack.length > 0)
    {
        const n = stack[$ - 1];
        stack.length -= 1;
        foreach (b; frame.beams)
        {
            size_t next;
            if (b.a == n)
                next = b.b;
            else if (b.b == n)
                next = b.a;
            else
                continue;
            if (next == cut || next >= visited.length || visited[next])
                continue;
            visited[next] = true;
            stack ~= next;
        }
    }
    return visited;
}

/**
 * Связность каркаса: все узлы достижимы из узла 0 по балкам.
 */
bool isConnected(const Frame frame)
{
    if (frame.nodes.length == 0)
        return true;

    foreach (v; frame.reachableWithout(0, size_t.max))
        if (!v)
            return false;
    return true;
}

/// Проверка каркаса для загрузки: `null` — годен, иначе причина.
string frameError(const Frame f)
{
    if (f.nodes.length == 0)
        return "каркас без узлов";
    foreach (n; f.nodes)
        if (!isFinite(n.pos.x) || !isFinite(n.pos.y) || !isFinite(n.pos.z))
            return "узел каркаса не конечен";
    foreach (i, b; f.beams)
    {
        if (b is null)
            return "пустая балка";
        if (b.a >= f.nodes.length || b.b >= f.nodes.length || b.a == b.b)
            return "балка ссылается на негодный узел";
        const beam = cast(Beam) b;
        if (beam !is null && (!isFinite(beam.radius) || beam.radius <= 0.0f))
            return "радиус балки негоден";
        if (beam !is null && beam.kind != BeamKind.normal)
            return "неизвестный тип балки";
    }
    foreach (a; f.anchors)
    {
        if (a.node >= f.nodes.length)
            return "якорь ссылается на негодный узел";
        if (a.kind != AnchorKind.wheel && a.kind != AnchorKind.motorWheel)
            return "неизвестный тип якоря";
        if (!isFinite(a.radius) || a.radius <= 0.0f)
            return "радиус колеса негоден";
    }
    foreach (j; f.joints)
    {
        if (j.pivot >= f.nodes.length)
            return "шарнир ссылается на негодный узел";
        if (j.type != JointType.ball && j.type != JointType.hinge)
            return "неизвестный тип шарнира";
        if (j.type == JointType.hinge)
        {
            if (j.minAngle >= j.maxAngle || !isFinite(j.minAngle)
                || !isFinite(j.maxAngle))
                return "негодные пределы угла шарнира";
            if (!isFinite(j.axis.x) || !isFinite(j.axis.y) || !isFinite(j.axis.z)
                || j.axis.length < 1e-6f)
                return "негодная ось шарнира";
            if (!isFinite(j.stiffness) || !isFinite(j.damping)
                || j.stiffness < 0.0f || j.damping < 0.0f)
                return "негодная пружина или демпфер шарнира";
        }
        foreach (n; j.childNodes)
            if (n >= f.nodes.length)
                return "дочернее тело шарнира ссылается на негодный узел";
    }
    if (!isFinite(f.motorPower))
        return "момент мотора не конечен";
    if (f.anchors.length < 2)
        return "в каркасе меньше двух колёс";
    if (!isConnected(f))
        return "каркас не связный";
    return null;
}

unittest
{
    assert(Frame.init.motorPower == 0.0f, "каркас без мотора едет с нулевым моментом");

    // Связный каркас: два колеса — переднее и ведущее заднее.
    Frame f;
    f.nodes = [
        Node(vec3(0.6f, 0.7f, 0.3f)),
        Node(vec3(0.6f, -0.7f, 0.3f)),
    ];
    f.beams = [new Beam(0, 1, 0.05f)];
    f.anchors = [
        Anchor(0, AnchorKind.wheel),
        Anchor(1, AnchorKind.motorWheel),
    ];

    assert(f.nodes.length == 2);
    assert(f.beams.length == 1);
    assert(f.anchors.length == 2);
    assert(isConnected(f));
    assert(f.totalBeamLength > 0.0f);

    // Разорванный каркас не связан.
    Frame g;
    g.nodes = [
        Node(origin),
        Node(right),
    ];
    assert(!isConnected(g));

    // Единственный узел связан тривиально.
    Frame h;
    h.nodes = [Node(vec3(0.0f, 0.0f, 0.5f))];
    assert(isConnected(h));

    // Эфемерная балка связывает узлы в топологии, но массы не несёт.
    Frame j;
    j.nodes = [Node(origin), Node(vec3(0.0f, 1.0f, 0.0f))];
    j.beams = [new EphemeralBeam(0, 1)];
    assert(isConnected(j));
    assert(j.totalBeamLength == 0.0f);
    assert(j.beamDirectionAt(0) == vec3(0.0f, 1.0f, 0.0f));

    // Порядок типов совпадает с полем type в пакете MJWarp.
    assert(JointType.hinge == 0 && JointType.ball == 1);
    Joint weld = Joint(JointType.hinge, 0, right, 0.0f, 0.0f, 0.0f, 0.0f, [1]);
    Joint hinge = Joint(JointType.hinge, 0, right, -0.35f, 0.35f, 0.0f, 0.0f, [1]);
    Joint ball = Joint(JointType.ball, 0, right, 0.0f, 0.0f, 0.0f, 0.0f, [1]);
    assert(isRigidJoint(weld));
    assert(!isRigidJoint(hinge));
    assert(!isRigidJoint(ball));
    assert(mobileJoints([weld, hinge, ball]) == [hinge, ball]);
}