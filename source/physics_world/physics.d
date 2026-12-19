module physics_world.physics;

import std.algorithm : max, min;
import std.math : abs, PI, sqrt;

import dlib.math.vector;
import dlib.math.quaternion;

import frame.frame : Frame, Node, EphemeralBeam, Beam, Anchor, AnchorKind,
    origin, frameBackward = backward, heightOf,
    frameForward = forward, frameUp = up;
import physics_world.wheel : wheelAxle;

/// Радиус колеса по умолчанию, м. Совпадает с внешним радиусом визуального
/// тора и коллизионного цилиндра. Генетический радиус каждого колеса
/// масштабируется относительно этого базового: внутренний радиус и ширина
/// покрышки растут/сжимаются пропорционально.
enum float wheelRadius = 0.3f;

/// Жёсткость регулятора крутки, Н·м на рад/с превышения лимита. Чем
/// больше — тем плотнее предел, но и тем резче торможение сверх него.
/// 50 устойчиво при dt = 1/60 и осевом моменте инерции колеса ~0.72 кг·м²
/// (предел дискретной P-петли gain < 2I/dt ≈ 86).
enum float wheelSpinGain = 50.0f;

/// Максимальное угловое ускорение колеса, рад/с²: любой момент (привод и
/// антипробуксовка) ограничивается I·α_max. Ограничение приземляет
/// двигателю разгон малого колеса, чью инерцию (порядка 10⁻³–10⁻¹ кг·м² при
/// генетическом радиусе ниже базового) сцепление покрышки с грунтом не
/// сдержать: без предела момент мотора за один шаг закручивает колесо на
/// тысячи рад/с и разносит каркас. Для штатного колеса потолок I·α_max
/// ≈ 2200 Н·м — момент мотора его не касается, поведение не меняется.
enum float maxWheelAngularAccel = 3000.0f;

/// Доля границы устойчивости дискретной P-петли регулятора крутки
/// (gain < 2I/dt): во столько раз ниже предела держится его агрессивность.
/// Масштабируя gain по осевой инерции колеса, регулятор остаётся стабильным
/// и для малых колёс — иначе фиксированный `wheelSpinGain` в сотни раз выше
/// границы 2I/dt качает колесо вдвое сильнее на каждом шаге (расходимость
/// даёт те же разлёты каркаса).
enum float wheelSpinGainMargin = 0.75f;

/// Колесо глубже этой отметки относительно земли — провал сквозь неё.
enum float physicsWheelBelow = -0.1f;

/// Допустимое проскальзывание колеса относительно грунта, в долях скорости
/// грунта под ним. Буксование ниже этого допуска ничем не стесняется —
/// предел мягкий. 0.15 — заметный букс на разгоне, но не разнос воздуха.
enum float wheelSlipRatio = 0.15f;

/// Стартовое окно скорости обода, м/с: пока машина стоит (скорость грунта
/// под ней ~0), обод всё равно может раскручиваться до этой скорости,
/// иначе тронуться с места было бы нечем — при нулевом проскальзывании
/// колесо не толкает. Позволяет тронуться с холма и со свежей точки.
enum float wheelLaunchSurfaceSpeed = 15.0f / 3.6f;

/// Наклон рамы (крен или тангаж) больше этой величины относительно стартовой
/// вертикали — переворот. Считается по вектору «вверх» рамы, а не по высоте
/// ступицы: подъём колеса на крене или отрыве переворотом не является.
enum float maxTiltDegrees = 90.0f;

/// Застой по курсу: машина, которая столько секунд симуляции не набирает
/// нового продвижения вперёд по курсу (-Y каркаса), сходит с дистанции.
enum double stallSeconds = 10.0;

/// Чистый набег вперёд по курсу, обнуляющий таймер застоя: дрожание и
/// качание на месте (< порога) продвижением не считаются.
enum float stallProgressEps = 0.3f;

/// Высота броска на старт: низ самого низкого колеса ставится на эту высоту
/// над землёй, дальше физика сама роняет багги на поверхность.
enum float dropHeight = 0.15f;

/// Модуль ускорения свободного падения, м/с². Направление «вниз» знает
/// движок: у каркаса вверх — Z, у Newton — Y, и ось у каждого движка своя.
enum float gravityAccel = 9.80665f;

/// Раскладка каркаса «на старт»: центрирует горизонтально (средняя X/Y узлов —
/// в ноль) и сажает низом самого низкого колеса на `dropHeight` над землёй —
/// багги роняют на поверхность при старте. Единый способ поставить машину —
/// им пользуются и грамматика (`develop`), и физика (`BuggyPhysics`), и витрина.
/// Низ каждого колеса считается по его собственному генетическому радиусу.
vec3 placeOffset(const Frame f)
{
    vec3 c = origin;
    foreach (n; f.nodes)
        c += n.pos;
    if (f.nodes.length > 0)
        c /= f.nodes.length;

    float minBottom = float.max;
    foreach (a; f.anchors)
        minBottom = min(minBottom, heightOf(f.nodes[a.node].pos) - a.radius);
    const float dz = (minBottom < float.max) ? dropHeight - minBottom : 0.0f;

    return vec3(-c.x, -c.y, dz);
}

/// Копия каркаса, разложенная `placeOffset`: узлы сдвинуты так, что каркас
/// отцентрован и низом колеса стоит на земле. Массивы копируются — узел
/// никогда не делит память с исходным каркасом.
Frame placedFrame(const Frame f)
{
    const vec3 off = placeOffset(f);
    Frame r;
    r.nodes = f.nodes.dup;
    r.beams = cast(EphemeralBeam[]) f.beams;
    r.anchors = f.anchors.dup;
    r.motorPower = f.motorPower;
    foreach (ref n; r.nodes)
        n.pos += off;
    return r;
}

/// Внутренний радиус «отверстия» колеса (покрышка — полый цилиндр) при
/// базовом радиусе `wheelRadius`. Нужен только для массы и тензора инерции;
/// коллизия — по внешней поверхности сплошного цилиндра, как и у исходной
/// опорной функции. Для генетического радиуса масштабируется пропорционально.
enum float wheelInnerRadius = 0.22f;

/// Ширина колеса (длина оси цилиндра) при базовом радиусе `wheelRadius`.
/// Масштабируется пропорционально радиусу генетического колеса.
enum float wheelWidth = 0.2f;

/// Задевает ли отрезок полосу покрышки: радиальный профиль `(радиус, осевая
/// координата)` пересекается с полосой [inner, outer] по радиусу и
/// [-halfWidth, halfWidth] по оси. Обе величины линейны вдоль отрезка,
/// поэтому пересечение полосы — пересечение двух интервалов параметра.
private bool segmentHitsTyreBand(const vec3 pa, const vec3 pb,
    const float inner, const float outer, const float halfWidth)
{
    if (pa.y <= inner && pb.y <= inner)
        return false;
    float lo = 0.0f, hi = 1.0f;
    if (!clipBand(pa.x, pb.x, -halfWidth, halfWidth, lo, hi))
        return false;
    if (!clipBand(pa.y, pb.y, inner, outer, lo, hi))
        return false;
    const float radAt = pa.y + (pb.y - pa.y) * lo;
    return radAt > inner;
}

private bool clipBand(const float a, const float b, const float loV,
    const float hiV, ref float lo, ref float hi)
{
    const float d = b - a;
    if (abs(d) < 1e-7f)
        return a >= loV && a <= hiV;
    float t0 = (loV - a) / d, t1 = (hiV - a) / d;
    if (t0 > t1)
    {
        const float t = t0;
        t0 = t1;
        t1 = t;
    }
    lo = max(lo, t0);
    hi = min(hi, t1);
    return lo <= hi;
}

/// Перевести точку в систему колеса: поперёк оси — `x`, радиальное расстояние
/// от оси — `y`.
private vec3 projectTyre(const vec3 p, const vec3 axle)
{
    const float axial = dot(p, axle);
    const vec3 radial = p - axle * axial;
    return vec3(axial, sqrt(dot(radial, radial)), 0.0f);
}

/// Режет ли какая-нибудь балка покрышку колеса на узле `hubNode`. `margin` —
/// запас на толщину балки: на него расширяется полоса покрышки.
bool beamHitsTyre(const Frame f, size_t hubNode, float tyreRadius, float margin)
{
    const vec3 hub = f.nodes[hubNode].pos;
    const float scale = tyreRadius / wheelRadius;
    const float inner = wheelInnerRadius * scale - margin;
    const float outer = tyreRadius + margin;
    const float halfWidth = 0.5f * wheelWidth * scale + margin;
    const vec3 axle = wheelAxle(frameForward, frameUp, hub);

    foreach (b; f.beams)
    {
        const beam = cast(Beam) b;
        if (beam is null)
            continue;
        const vec3 pa = projectTyre(f.nodes[beam.a].pos - hub, axle);
        const vec3 pb = projectTyre(f.nodes[beam.b].pos - hub, axle);
        if (segmentHitsTyreBand(pa, pb, inner, outer, halfWidth))
            return true;
    }
    return false;
}

/// Плотность материала колеса, кг/м^3.
enum float wheelDensity = 400.0f;

/// Плотность материала балок каркаса, кг/м^3.
enum float beamDensity = 150.0f;

/// Допустимое заглубление балки под землю, м: контактная точка балки с
/// землёй ниже `-beamGroundEps` — это провал рамы и обрыв заезда. Мелкие
/// касания во время крена качения (доли сантиметра) прощаются, иначе
/// здоровая машина обнуляется на каждом бугорке.
enum float beamGroundEps = 0.05f;

/// Частота пересчёта управления (газ, антипробуксовка, руль) - 15 Гц.
/// Физика идёт на 120 Гц, момент между тактами управления держится.
enum double controlPeriod = 1.0 / 15.0;

/// Порог силы мотор-колёс, Н·м: ниже него привод заведомо не везёт машину,
/// и физический заезд запускать незачем.
enum float minMotorPower = 1.0f;

/// Базовый газ, к которому откалиброван `motorPower`: полный газ даёт
/// момент больше на 1/baseThrottle.
enum float baseThrottle = 0.7f;

/// Сцепление пары «покрышка × грунт» (сухая почва/глина): статическое —
/// срыв (зацепление), кинетическое — удержание при скольжении.
enum float soilFrictionStatic = 0.7f;
enum float soilFrictionKinetic = 0.55f;

/// Упругость пары «покрышка × грунт»: мягкая покрышка гасит удар о почву,
/// отскок мал (ближе к мокрой глине, ~0.05).
enum float soilElasticity = 0.05f;

/// Сцепление пары «колесо × колесо»: контакт колёс — провал заезда, пару
/// решать не нужно, коэффициент — прежний 0.9, чтобы поведение не менялось.
enum float wheelWheelFriction = 0.9f;
enum float wheelWheelElasticity = 0.0f;

/// Общее демпфирование рамы (мастер) и перпендикулярных оси спина осей
/// колёс: прежнее наследственное значение.
enum float bodyDamping = 0.5f;

/// Демпфирование рулевой вилки: гасит боковые толчки покрышек, иначе мотор
/// в 60 Нм не удерживает заданный угол и машину ведёт в сторону.
enum float steerDamping = 10.0f;

/// Линейное демпфирование колёс: лёгкий выкат по грунту (паразитные потери
/// в покрышке) — снижено с 0.5, тормозит сцепление, а не «воздух».
enum float tireLinearDamping = 0.1f;

/// Сопротивление качению (Crr ~ 0.1 по грунту): угловое демпфирование оси
/// спина колеса — обод выкатывается короче, чем на асфальте.
enum float tireRollDamping = 0.2f;

/// Узел каркаса, с которого растёт рулевой рычаг: передняя центральная нода
/// скелета (передний центр хребта). Рулевой сборкой считается и листовая
/// балка с колесом на конце, и вилка «стойка + поперечина» с колёсами на её
/// концах; пока такой сборки нет — каркас остаётся монолитом.
enum size_t steerNodeIndex = 1;

/// Транспортное состояние тела: позиция и ориентация в координатах машины.
/// Совпадает с трансформацией Dagon-сущности под carRoot:
/// `entity.position = state.position; entity.rotation = state.orientation;`
struct BodyState
{
    Vector3f position;
    Quaternionf orientation;
}

/// Причина обрыва заезда из-за каркаса: балка или колесо задели внешний объект.
enum BeamFailure
{
    none,
    /// Балка каркаса касается земли (низко обвисшая рама).
    ground,
    /// Балка каркаса касается колеса (не через ступицу своего же якоря).
    wheel,
    /// Два колеса каркаса соприкасаются (в т.ч. когда их якоря в одной точке):
    /// тела теряют контакт с землёй, момент мотора глушится, машина стоит.
    wheelWheel,
}

/// Причина обрыва заезда. Рядом с BeamFailure — тот же сорт вердикта,
/// но по всей машине, а не только по каркасу. Значения — тексты для логов.
enum RunOutcome : string
{
    none = "",
    /// Застой по курсу: без набега вперёд слишком долго.
    stalled = "нет продвижения вперёд",
    /// Не осталось колёс на каркасе.
    noWheels = "не осталось колёс",
    /// Машина перевернулась (крен/тангаж за допустимый угол).
    rolledOver = "машина перевернулась",
    /// Каркас разлетелся — позиции частей ушли в NaN/бесконечность.
    frameBroke = "каркас разлетелся",
    /// Колесо ушло под землю.
    wheelUnderground = "колесо провалилось под землю",
    /// Балка каркаса касается земли.
    beamGround = "балка каркаса касается земли",
    /// Балка каркаса касается колеса.
    beamWheel = "балка каркаса касается колеса",
    /// Колёса каркаса соприкасаются.
    wheelWheel = "колёса каркаса соприкасаются",
    /// Объект с одним колесом — привода нет.
    singleWheel = "объект с одним колесом",
    /// Привод не тянет: мотор на пороге или без мотор-колеса.
    noDrive = "нет привода",
    /// Балка каркаса проходит сквозь кабину.
    cabinPierce = "балка каркаса проходит сквозь кабину",
    /// Колесо заходит в кабину.
    cabinWheel = "колесо заходит в кабину",
    /// Кабина коснулась земли в заезде.
    cabinGround = "кабина касается земли",
    /// Машина ушла слишком далеко вбок от маршрута.
    offCourse = "машина ушла с траектории",
}

/// Разрушение каркаса: балки/колёса оборвались, ударились или ушли в землю.
/// Такие заезды засчёту не подлежат — машина развалилась, а не остановилась.
bool structuralFailure(RunOutcome o)
{
    final switch (o)
    {
        case RunOutcome.stalled:
        case RunOutcome.rolledOver:
        case RunOutcome.offCourse:
        case RunOutcome.singleWheel:
        case RunOutcome.noDrive:
        case RunOutcome.cabinPierce:
        case RunOutcome.cabinWheel:
        case RunOutcome.cabinGround:
        case RunOutcome.none:
            return false;
        case RunOutcome.noWheels:
        case RunOutcome.frameBroke:
        case RunOutcome.wheelUnderground:
        case RunOutcome.beamGround:
        case RunOutcome.beamWheel:
        case RunOutcome.wheelWheel:
            return true;
    }
}

unittest
{
    // Раскладка на старт учитывает генетический радиус каждого колеса: низ
    // определяется самым нижним ободом (центр минус радиус), а не позицией
    // центра — большое колесо поднимает раму выше.
    Frame f;
    f.nodes = [Node(origin), Node(frameBackward)];
    f.beams = [new Beam(0, 1, 0.05f)];
    // Большое колесо (радиус 0.75 м) у узла 0, маленькое (0.05 м) у узла 1.
    f.anchors = [
        Anchor(0, AnchorKind.wheel, 0.75f),
        Anchor(1, AnchorKind.wheel, 0.05f),
    ];

    const off = placeOffset(f);
    // Нижний обод большого колеса: 0 - 0.75 = -0.75; подъём — на dropHeight.
    assert(abs(heightOf(off) - (dropHeight + 0.75f)) < 1e-5f,
        "раскладка садит низ большого колеса на dropHeight");
    assert(abs((heightOf(f.nodes[0].pos) + heightOf(off)) - 0.75f - dropHeight) < 1e-5f,
        "нижняя точка большого колеса оказывается над землёй ровно на dropHeight");
    assert(abs((heightOf(f.nodes[1].pos) + heightOf(off)) - 0.05f - dropHeight) > 0.5f,
        "маленькое колесо парит над землёй — оно не задаёт плоскость старта");

    // Сравнение с прежним поведением: колёса одного базового радиуса.
    Frame g;
    g.nodes = [Node(origin), Node(vec3(0.0f, 1.0f, -0.2f))];
    g.beams = [new Beam(0, 1, 0.05f)];
    g.anchors = [
        Anchor(0, AnchorKind.wheel),
        Anchor(1, AnchorKind.motorWheel, 0.3f),
    ];
    const offOld = placeOffset(g);
    float minZ = float.max;
    foreach (a; g.anchors)
        minZ = min(minZ, heightOf(g.nodes[a.node].pos));
    assert(abs(heightOf(offOld) - (wheelRadius + dropHeight - minZ)) < 1e-5f,
        "радиус по умолчанию сохраняет прежнюю раскладку");
}
