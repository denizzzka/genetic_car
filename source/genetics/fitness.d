module genetics.fitness;

import std.algorithm : min, max, clamp, sort;
import std.math;

import dlib.math.vector;

import frame.frame;
import frame.cockpit : beamHitsCabin, wheelHitsCabin;
import physics_world;

/*
 * Статическая фитнес-функция — суррогат физики.
 *
 * Пока симуляция не встроена в цикл отбора, оцениваем каркас геометрически:
 * не "поедет ли", а "похож ли на машину и не развалится ли сразу". Форма —
 * гейт V и набор множителей φᵢ ∈ (0,1]:
 *
 *     fitness = V · Π φᵢ
 *
 * Умножение, а не сумма: ни один "бонус" не компенсирует недоделку.
 * Когда физика заработает, V·φ заменится на пройденное расстояние, а слоты
 * останутся как сглаживающий член.
 */

/// Порог "узел на плоскости симметрии" (|x| < epsFlat) и порог силы.
enum float epsFlat = 1e-4f;

/// Малейший гарантированный зазор между колёсными цилиндрами в точке старта:
/// два почти совпадающих цилиндра (колесо-двойник на одном узле) валят GJK
/// в Newton 3.14, поэтому разнесение нижних ободов меньше этого порога
/// отбраковывается геометрически.
enum float wheelWheelMinGap = 1e-3f;

/// Кабина — неприкосновенна: никто (земля, балки, колёса) не должен касаться
/// её корпуса. Запретная зона — строгая внутренность параллелепипеда `dims`
/// вокруг узла 0 (низ кабины совмещён с узлом 0). Пол кабины — граница зоны:
/// балка в самой плоскости пола зону не задевает, эволюция сама расставит
/// балки ниже.

/// Разумный потолок сложности каркаса: столько балок вырастает максимум.
enum size_t maxBeamCount = 64;

/// Габаритный ящик каркаса — единый односторонний потолок размера:
/// 3 по курсу (размах) × 2.5 поперёк × 2.5 над землёй, центр встаёт на
/// середину колёсного footprint. Каркас меньше ящика ничем не наказывается;
/// узлы и колёса за его гранью штрафуются долей (phiBox).
enum float boxCourseHalf = 1.5f;
enum float boxWidthHalf = 1.25f;
enum float boxHeight = 2.5f;

/// Нижний порог морфологического множителя phiBox: суррогат
/// лишь сглаживает отбор, а не зануляет каркас. Основатель, вылезший за
/// ящик, получает порог вместо ~e^-25 и остаётся видимым отбору и физике.
enum float morphologyFloor = 0.01f;

/// Слой симметрии в фитнесе. Даёт и штраф за асимметрию (узлы, колёса, масса
/// балок), и поощрение симметрии; `motorBalance` (ведущие колёса по сторонам)
/// — часть того же слоя.
enum bool symmetryFitnessEnabled = true;

/// Оценочная фитнес-функция каркаса (без физики).
///
/// Возвращает 0 для физически невыполнимых каркасов и значение в (0,1]
/// для правдоподобных. Слои оценки (жёсткость, габаритный ящик, симметрия
/// с балансом колёс по сторонам):
///   - жёсткость — петли в графе балок (цикломатическое число);
///   - габаритный ящик — один параллелепипед 3×2.5×2.5 вокруг центра
///     колёс: узлы за его гранью штрафуются долей;
///   - симметрия через плоскость X=0 и баланс ведущих колёс (слой
///     `symmetryFitnessEnabled`).
/// Есть ли чем рулить: реальное поддерево балок от узла руля. Обход
/// прекращается на других узлах кабины — связь с ними означает сращивание
/// носа с рамой, и такой каркас уже не рулится.
private bool hasSteering(const Frame f)
{
    import physics_world.physics : steerNodeIndex;

    if (steerNodeIndex >= f.nodes.length)
        return false;

    bool hasStem;
    foreach (b; f.beams)
    {
        const beam = cast(Beam) b;
        if (beam is null)
            continue;
        if (beam.a != steerNodeIndex && beam.b != steerNodeIndex)
            continue;
        const size_t other = beam.a == steerNodeIndex ? beam.b : beam.a;
        if (other < f.nodes.length
            && dot(f.nodes[other].pos - f.nodes[steerNodeIndex].pos,
                forward) > 0.0f)
            hasStem = true;
    }
    if (!hasStem)
        return false;

    bool[] cabin = new bool[f.nodes.length];
    foreach (b; f.beams)
        if (cast(Beam) b is null)
        {
            if (b.a < cabin.length) cabin[b.a] = true;
            if (b.b < cabin.length) cabin[b.b] = true;
        }

    bool[] seen = new bool[f.nodes.length];
    size_t[] stack = [steerNodeIndex];
    seen[steerNodeIndex] = true;
    while (stack.length)
    {
        const size_t n = stack[$ - 1];
        stack.length--;
        foreach (b; f.beams)
        {
            const beam = cast(Beam) b;
            if (beam is null)
                continue;
            if (beam.a != n && beam.b != n)
                continue;
            const size_t other = beam.a == n ? beam.b : beam.a;
            if (other >= seen.length || seen[other])
                continue;
            if (cabin[other] && other != steerNodeIndex)
                return false;
            seen[other] = true;
            stack ~= other;
        }
    }

    foreach (b; f.beams)
    {
        const beam = cast(Beam) b;
        if (beam !is null && beam.a < seen.length && beam.b < seen.length
            && seen[beam.a] && seen[beam.b])
            return true;
    }
    return false;
}

float buggyFitness(const Frame f)
{
    // ---- Гейт: физическая выполнимость ----
    if (f.nodes.length == 0 || f.beams.length == 0)
        return 0.0f;
    if (f.beams.length > maxBeamCount)
        return 0.0f;
    foreach (n; f.nodes)
        if (!isFinite(n.pos.x) || !isFinite(n.pos.y) || !isFinite(n.pos.z))
            return 0.0f;
    if (!isConnected(f))
        return 0.0f;
    if (f.anchors.length < 2)
        return 0.0f;

    // Два якоря на одном узле (или близко друг к другу) дают почти совпадающие
    // коллайдеры: на вырожденном Minkowski-hull двух идентичных цилиндров
    // Newton 3.14 рвёт свою книгу граней (dgContactSolver) и падает с SIGSEGV
    // ещё до contact-колбэка, поэтому каркас, чьи нижние ободы уже в точке
    // старта задевают друг друга (зазор по своим радиусам меньше порога),
    // отбраковываем геометрически (ср. version(none) тест в car.d —
    // «wheelWheel-отбраковка в fitness'е»).
    if (wheelAnchorSpacing(f) < wheelWheelMinGap)
        return 0.0f;

    // Число ведущих колёс и их разброс по сторонам; нижняя точка колёс.
    float xmin = float.max, xmax = -float.max;
    float ymin = float.max, ymax = -float.max;
    float groundZ = float.max;
    size_t nMotor = 0;
    foreach (a; f.anchors)
    {
        const vec3 p = f.nodes[a.node].pos;
        xmin = min(xmin, p.x); xmax = max(xmax, p.x);
        ymin = min(ymin, p.y); ymax = max(ymax, p.y);
        // Низ колеса — его центр минус генетический радиус.
        groundZ = min(groundZ, p.z - a.radius);
        if (a.kind == AnchorKind.motorWheel)
            nMotor += 1;
    }
    if (nMotor == 0)
        return 0.0f;
    if (!hasSteering(f))
        return 0.0f;

    // Опора — одно нижнее колесо: земля ложится по его нижней точке
    // (groundZ), все остальные колёса — где угодно: любой высоты, любого
    // места по бокам. Ничего ниже её огибающей каркасу нельзя.

    // Балки не должны зарываться ниже плоскости земли. Допуск epsFlat
    // прощает касание, но не проникновение.
    foreach (n; f.nodes)
        if (n.pos.z < groundZ - epsFlat)
            return 0.0f;

    // Балка не должна зарываться в землю и резать покрышку: оба отказа
    // в заезде структурные, поэтому отсекаем их ещё до физики.
    float beamMargin;
    foreach (b; f.beams)
    {
        const beam = cast(Beam) b;
        if (beam is null)
            continue;
        beamMargin = max(beamMargin, beam.radius);
        const float low = min(f.nodes[beam.a].pos.z, f.nodes[beam.b].pos.z)
            - beam.radius;
        if (low < groundZ - beamGroundEps)
            return 0.0f;
    }
    foreach (a; f.anchors)
        if (beamHitsTyre(f, a.node, a.radius, beamMargin))
            return 0.0f;

    // Кабина неприкосновенна: корпуса не касается ни одна балка и ни одно
    // колесо. Землю она тоже не касается: её низ (узел 0) — узел каркаса,
    // узлы же ниже опорной плоскости отброшены гейтом выше.
    if (frameCabinContact(f) != RunOutcome.none)
        return 0.0f;

    // ---- Слоты морфологии ----
    float phiSym = 1.0f;
    float phiDrive = 1.0f;
    if (symmetryFitnessEnabled)
    {
        const float nodeSym = symmetryRatio(f);
        const float wheelSym = wheelSymmetry(f);
        const float pairSym = beamMassSymmetry(f);
        const float base = 0.5f * nodeSym + 0.3f * wheelSym + 0.2f * pairSym;
        phiSym = 0.5f + 0.5f * base;
        phiDrive = 0.5f + 0.5f * motorBalance(f);
    }

    const size_t cycles = cyclomaticNumber(f); // μ = E - V + c
    const float phiRigid = 0.5f + 0.5f * (1.0f - exp(-0.4f * cast(float) cycles));

    // Габаритный ящик — единый потолок размера: параллелепипед
    // 3(курс) × 2.5(поперёк) × 2.5(высота над землёй), центр по колёсному
    // footprint. Доля узлов за его гранью гасит фитнес экспоненциально —
    // каркас не должен обрастать элементами за пределами габарита, а быть
    // меньше ящика — свободно.
    const float cx = 0.5f * (xmin + xmax);
    const float cy = 0.5f * (ymin + ymax);
    float outsideBox = 0;
    foreach (n; f.nodes)
    {
        const bool inBox = abs(n.pos.x - cx) <= boxWidthHalf + epsFlat
            && abs(n.pos.y - cy) <= boxCourseHalf + epsFlat
            && n.pos.z >= groundZ - epsFlat && n.pos.z <= groundZ + boxHeight + epsFlat;
        if (!inBox)
            outsideBox += 1.0f;
    }
    const float boxViolation = outsideBox / cast(float) f.nodes.length;
    const float phiBox = max(exp(-3.0f * boxViolation), morphologyFloor);

    return phiSym * phiRigid * phiDrive
        * phiBox;
}

/// Минимальный зазор между нижними ободами пар якорных колёс каркаса:
/// расстояние между центрами минус сумма генетических радиусов. Отрицателен
/// при перекрытии, нуль — колеса касаются друг друга.
float wheelAnchorSpacing(const Frame f)
{
    float best = float.max;
    foreach (i, a; f.anchors)
        foreach (j, b; f.anchors)
            if (j > i)
            {
                const float gap = distance(f.nodes[a.node].pos, f.nodes[b.node].pos)
                    - (a.radius + b.radius);
                best = min(best, gap);
            }
    return best;
}

/// Первое касание корпуса кабины в каркасе: none — никто её не трогает.
/// Запретная зона — параллелепипед от узла 0 (ЦМ кабины, совмещён с началом
/// координат меша) по AABB меша, пол по профилю днища. Эфемерные
/// балки крепления корпуса зону не проверяют: они не входят в каркас.
private RunOutcome frameCabinContact(const Frame f)
{
    if (f.nodes.length == 0)
        return RunOutcome.none;

    foreach (b; f.beams)
    {
        if (cast(Beam) b is null)
            continue;
        if (beamHitsCabin(f, f.nodes[b.a].pos, f.nodes[b.b].pos))
            return RunOutcome.cabinPierce;
    }

    foreach (a; f.anchors)
        if (wheelHitsCabin(f, f.nodes[a.node].pos, a.radius))
            return RunOutcome.cabinWheel;

    return RunOutcome.none;
}

enum double physicsSimSeconds = 120.0; ///< окно заезда, 2 минуты
enum float physicsNominalSpeed = 4.0f;    ///< м/с фитнеса — дистанция-норма
enum float physicsSpeedCap = 10.0f;       ///< потолок счёта
enum double physicsTimeTiebreak = 0.05;   ///< бонус за более ранний доезд
/// Сход стоит чуть больше любого бонуса за скорость: при равной дистанции
/// выжившая машина всегда выигрывает, а дистанция остаётся главным критерием.
enum double physicsCrashMargin = 0.03;
enum double physicsCrashPenalty = physicsTimeTiebreak + physicsCrashMargin;
enum double physicsEnergyRate = 12000.0; ///< Дж/с нормы затрат  ///< Дж/с нормы затрат
enum double physicsEnergyWeight = 1.0;   ///< вес штрафа за энергию

struct PhysicsResult
{
    float score = 0.0f;
    bool survived = false;
    double distance = 0.0;
    double reachTime = 0.0;
    double energy = 0.0;
    size_t wheels = 0;
    size_t beams = 0;
    RunOutcome why = RunOutcome.none;
}

/// Снимок заезда: мир плюс внешний прогресс, который живёт в фитнесе.
struct FitnessSnapshot
{
    double time;
    /// Прогресс по маршруту для откатов по расстоянию.
    double progress;
    WorldSnapshot world;
    Route route;
    double farthest;
    double reachTime;
    float lateral;
    bool passedStart;
    double energy;
}

alias FitnessHistory = History!FitnessSnapshot;

/// Счёт — средний темп продвижения по дуге маршрута (в долях номинала),
/// ослабленный мягким штрафом за съезд с коридора.
PhysicsResult physicsFitness(const Buggy buggy, double seconds)
{
    import physics_world.engineselect: simLock;
    // Движок, миры которого нельзя крутить из нескольких потоков, требует
    // заезда целиком под замком — иначе сцена одного мира портит соседний.
    if (auto lk = simLock)
        synchronized (lk)
            return physicsFitnessRun(buggy, seconds);
    return physicsFitnessRun(buggy, seconds);
}

private PhysicsResult physicsFitnessRun(const Buggy buggy, double seconds)
{
    PhysicsResult r;
    r.wheels = buggy.frame.anchors.length;

    if (buggy.frame.anchors.length < 2)
    {
        r.why = RunOutcome.singleWheel;
        return r;
    }

    if (!canDrive(buggy.frame))
    {
        r.why = RunOutcome.noDrive;
        return r;
    }

    auto world = acquireWorld();
    scope (exit) releaseWorld(world);

    auto physics = new BuggyPhysics(buggy, world, sharedTerrain());
    scope (exit) physics.dispose();

    // Усадки-ворота нет: падение с dropHeight — часть заезда, и державшаяся
    // полсекунды машина получает свою малую дистанцию, а не ноль.

    // Кабина неприкосновенна и в заезде: рама — монолит, взаимоположение
    // кабины и каркаса не меняется, поэтому геометрия корпуса проверяется
    // один раз; живым остаётся только касание земли (см. cabinGroundContact).
    const cabinWhy = frameCabinContact(buggy.frame);
    if (cabinWhy != RunOutcome.none)
    {
        r.why = cabinWhy;
        return r;
    }

    // Шаг заезда берём у движка: столько раз в секунду он считает устойчиво.
    const double dt = 1.0 / physics.updateRate;

    r.beams = physics.beamStates().length;

    // Прогресс — дуговая координата фокуса машины, спроецированного на
    // фиксированный маршрут. Вне коридора прогресс замирает (см. routeProgress).
    Route route = fixedRoute();

    // Стартовые два тайла рельефа: не прошёл их - машина не тронулась.
    const TerrainConfig tcfg = sharedTerrain().config;
    const TileIndex startTile = tileIndexAt(physics.wheelFocus(), tcfg);
    bool passedStart = false;

    double farthest = 0.0;
    double reachTime = seconds;
    float lateral = 0.0f;
    double energy = 0.0;

    FitnessHistory history;
    RetryState retry;

    bool restoreFitness(FitnessSnapshot* snap)
    {
        physics.restoreState(snap.world);
        route = snap.route.clone;
        farthest = snap.farthest;
        reachTime = snap.reachTime;
        lateral = snap.lateral;
        passedStart = snap.passedStart;
        energy = snap.energy;
        retry.noteRestore(physics.time);
        history.truncateAfter(snap.time);
        return true;
    }

    while (physics.time < seconds)
    {
        physics.step(dt, retry.throttle(physics.time));
        retry.observe(physics.time, farthest,
            abs(alongCourse(physics.masterBody.velocity)));

        RunOutcome stepFailure = runFailure(physics);
        if (stepFailure == RunOutcome.none && physics.cabinTouchesGround())
            stepFailure = RunOutcome.cabinGround;
        if (stepFailure != RunOutcome.none)
        {
            if (retryable(stepFailure) && retry.canRetry(farthest))
            {
                retry.beginFailure(stepFailure, physics.time, farthest);
                FitnessSnapshot* snap;
                double releaseStart, releaseEnd;
                if (retry.select(history, snap, releaseStart, releaseEnd,
                    physics.time))
                {
                    if (snap !is null)
                        restoreFitness(snap);
                    else
                        history.truncateAfter(physics.time);
                    continue;
                }
            }
            history.clear();
            r.why = stepFailure;
            break;
        }

        if (retry.outOfTime(physics.time))
        {
            if (!retry.canRetry(farthest))
            {
                history.clear();
                r.why = RunOutcome.stalled;
                break;
            }
            FitnessSnapshot* snap;
            double releaseStart, releaseEnd;
            if (retry.noProgress(history, snap, releaseStart, releaseEnd, physics.time))
            {
                if (snap !is null)
                    restoreFitness(snap);
                else
                    history.truncateAfter(physics.time);
                continue;
            }
            history.clear();
            r.why = RunOutcome.stalled;
            break;
        }

        if (retry.succeeded(farthest))
            retry.reset();

        const focus = physics.wheelFocus();
        const tile = tileIndexAt(focus, tcfg);
        if (tile.tx >= startTile.tx + 2)
            passedStart = true;
        const progress = routeProgress(route, focus, farthest);
        if (progress > farthest)
        {
            farthest = progress;
            reachTime = physics.time;
        }
        lateral = max(lateral, route.project(focus).distance);

        if (history.due(physics.time))
        {
            FitnessSnapshot snap;
            snap.time = physics.time;
            snap.progress = farthest;
            snap.world = physics.saveState();
            snap.route = route.clone;
            snap.farthest = farthest;
            snap.reachTime = reachTime;
            snap.lateral = lateral;
            snap.passedStart = passedStart;
            history.capture(snap, physics.time);
        }
    }

    r.distance = farthest;
    r.reachTime = reachTime;
    r.energy = energy;
    if (!passedStart)
    {
        r.score = 0.0f;
        return r;
    }
    // Зачёт — дожившим и остановившимся (переворот, застревание, кабина
    // коснулась земли) по пройденной дистанции; развалившийся каркас — 0.
    if (!structuralFailure(r.why))
        r.score = finishScore(farthest, seconds, reachTime, lateral, energy,
            r.why == RunOutcome.none);
    if (r.why != RunOutcome.none)
        return r;

    r.survived = true;
    return r;
}

/// Счёт заезда: дистанция главная; при равной дистанции выигрывает более
/// быстрый доезд (бонус не более physicsTimeTiebreak). Сход до конца окна
/// стоит physicsCrashPenalty - больше любого бонуса за скорость, поэтому
/// невыжившая машина при равной дистанции всегда проигрывает выжившей.
float finishScore(double farthest, double seconds, double reachTime,
    float lateral, double energy, bool survived)
{
    const double ratio = farthest / (physicsNominalSpeed * seconds);
    const double early = 1.0 - clamp(reachTime / seconds, 0.0, 1.0);
    const double crash = survived ? 1.0 : (1.0 - physicsCrashPenalty);
    return clamp(cast(float)(ratio * corridorFactor(lateral)
            * (1.0 + physicsTimeTiebreak * early) * crash),
        0.0f, physicsSpeedCap);
}

unittest
{
    // Интактные остановки засчитываются, развал каркаса — нет.
    assert(structuralFailure(RunOutcome.rolledOver) == false);
    assert(structuralFailure(RunOutcome.stalled) == false);
    assert(structuralFailure(RunOutcome.cabinGround) == false);
    assert(structuralFailure(RunOutcome.none) == false);
    assert(structuralFailure(RunOutcome.wheelWheel));
    assert(structuralFailure(RunOutcome.noWheels));
    assert(structuralFailure(RunOutcome.beamGround));
}

unittest
{
    // finishScore: дистанция главная, равная дистанция решается скоростью,
    // сход наказывается сильнее бонуса за скорость, энергия не влияет.
    const float eps = 1e-5f;
    assert(abs(finishScore(12.0, 3.0, 3.0, 0.0f, 0.0, true) - 1.0f) < eps);
    assert(abs(finishScore(6.0, 3.0, 3.0, 0.0f, 0.0, true) - 0.5f) < eps);
    assert(finishScore(12.0, 3.0, 2.0, 0.0f, 0.0, true)
        > finishScore(12.0, 3.0, 3.0, 0.0f, 0.0, true));
    assert(finishScore(13.0, 3.0, 3.0, 0.0f, 0.0, true)
        > finishScore(12.0, 3.0, 0.0, 0.0f, 0.0, true));
    assert(finishScore(12.0, 3.0, 0.0, 0.0f, 0.0, true)
        > finishScore(12.0, 3.0, 0.0, 0.0f, 0.0, false));
    assert(abs(finishScore(18.0, 3.0, 2.0, 0.0f, 60000.0, true)
        - finishScore(18.0, 3.0, 2.0, 0.0f, 0.0, true)) < eps);
    assert(finishScore(12.0, 3.0, 3.0, 100.0f, 0.0, true) < 0.01f);
    assert(abs(finishScore(0.0, 3.0, 3.0, 0.0f, 0.0, true) - 0.0f) < eps);
}

/// Доля узлов, у которых есть зеркальный партнёр через плоскость X=0.
/// Узел на плоскости считается собственным зеркалом.
float symmetryRatio(const Frame f)
{
    const size_t V = f.nodes.length;
    const float diag = aabbDiagonal(f);
    const float eps = max(0.02f * diag, 1e-3f);

    bool[] used = new bool[V];
    size_t matched = 0;

    foreach (i; 0 .. V)
    {
        if (used[i])
            continue;
        const vec3 p = f.nodes[i].pos;
        const vec3 m = vec3(-p.x, p.y, p.z);

        if (distance(p, m) < eps) // узел на плоскости
        {
            used[i] = true;
            matched += 1;
            continue;
        }

        size_t best = V;
        float bestD = eps;
        foreach (j; 0 .. V)
            if (!used[j] && j != i)
            {
                const float d = distance(f.nodes[j].pos, m);
                if (d < bestD)
                {
                    bestD = d;
                    best = j;
                }
            }
        if (best < V)
        {
            used[i] = used[best] = true;
            matched += 2;
        }
    }

    return cast(float) matched / V;
}

/// Доля колёс, у которых есть колесо на зеркальной позиции.
float wheelSymmetry(const Frame f)
{
    const float diag = aabbDiagonal(f);
    const float eps = max(0.02f * diag, 1e-3f);

    size_t matched = 0;
    foreach (i, a; f.anchors)
    {
        const vec3 p = f.nodes[a.node].pos;
        const vec3 m = vec3(-p.x, p.y, p.z);
        if (distance(p, m) < eps)
        {
            matched += 1;
            continue;
        }
        foreach (j, b; f.anchors)
            if (j != i && distance(f.nodes[b.node].pos, m) < eps)
            {
                matched += 1;
                break;
            }
    }

    return cast(float) matched / f.anchors.length;
}

/// Доля массы балок, зеркально парных с балкой того же радиуса (по массе
/// `r²·len`), включая самосимметричные: балку на плоскости и балку,
/// пересекающую плоскость своими зеркальными концами. Штрафует и позиционную,
/// и радиальную (след Nodal/Lefty) асимметрию.
float beamMassSymmetry(const Frame f)
{
    if (f.beams.length == 0)
        return 1.0f;

    const float diag = aabbDiagonal(f);
    const float eps = max(0.02f * diag, 1e-3f);

    // Масса есть только у обычной балки: эфемерная не участвует.
    float mass(size_t i) {
        auto beam = cast(Beam) f.beams[i];
        if (beam is null)
            return 0.0f;
        const vec3 a = f.nodes[f.beams[i].a].pos;
        const vec3 c = f.nodes[f.beams[i].b].pos;
        return beam.radius * beam.radius * (c - a).length;
    }

    bool[] used = new bool[f.beams.length];
    float total = 0.0f, matched = 0.0f;

    foreach (i; 0 .. f.beams.length)
    {
        const float m = mass(i);
        total += m;
        if (used[i])
        {
            matched += m;
            continue;
        }
        // Эфемерная балка массы не имеет и пару обычной не занимает.
        const auto bi = cast(Beam) f.beams[i];
        if (bi is null)
            continue;

        const vec3 a = f.nodes[f.beams[i].a].pos;
        const vec3 c = f.nodes[f.beams[i].b].pos;
        const vec3 ma = vec3(-a.x, a.y, a.z);
        const vec3 mc = vec3(-c.x, c.y, c.z);

        if ((distance(a, ma) < eps && distance(c, mc) < eps)
            || (distance(a, mc) < eps && distance(c, ma) < eps))
        {
            used[i] = true;
            matched += m;
            continue;
        }

        size_t best = f.beams.length;
        float bestD = eps;
        foreach (j; 0 .. f.beams.length)
        {
            if (j == i || used[j])
                continue;
            const auto bj = cast(Beam) f.beams[j];
            if (bj is null)
                continue;
            if (abs(bj.radius - bi.radius) > 0.02f * bi.radius + 1e-4f)
                continue;
            const vec3 da = f.nodes[f.beams[j].a].pos;
            const vec3 dc = f.nodes[f.beams[j].b].pos;
            const float d1 = distance(da, ma) + distance(dc, mc);
            const float d2 = distance(da, mc) + distance(dc, ma);
            if (min(d1, d2) < bestD)
            {
                bestD = min(d1, d2);
                best = j;
            }
        }
        if (best < f.beams.length)
        {
            used[i] = used[best] = true;
            matched += m;
        }
    }

    return total > 0.0f ? matched / total : 1.0f;
}

/// Цикломатическое число графа балок μ = E - V + c (число независимых петель).
size_t cyclomaticNumber(const Frame f)
{
    const size_t V = f.nodes.length;
    size_t[] parent = new size_t[V];
    foreach (i; 0 .. V)
        parent[i] = i;

    size_t root(size_t x) { while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; } return x; }
    void join(size_t a, size_t b) { const ra = root(a); const rb = root(b); if (ra != rb) parent[ra] = rb; }

    foreach (b; f.beams)
        if (b.a < V && b.b < V)
            join(b.a, b.b);

    size_t comps = 0;
    foreach (i; 0 .. V)
        if (root(i) == i)
            comps += 1;

    // μ = E - V + c ⩾ 0: в каждой компоненте E ≥ V_c - 1 (петли дают прирост).
    const ptrdiff_t mu = cast(ptrdiff_t) f.beams.length + cast(ptrdiff_t) comps - cast(ptrdiff_t) V;
    return mu > 0 ? cast(size_t) mu : 0;
}

/// Диагональ ограничивающего бокса всех узлов.
float aabbDiagonal(const Frame f)
{
    if (f.nodes.length == 0)
        return 0.0f;

    vec3 lo = f.nodes[0].pos;
    vec3 hi = f.nodes[0].pos;
    foreach (n; f.nodes)
    {
        lo.x = min(lo.x, n.pos.x); lo.y = min(lo.y, n.pos.y); lo.z = min(lo.z, n.pos.z);
        hi.x = max(hi.x, n.pos.x); hi.y = max(hi.y, n.pos.y); hi.z = max(hi.z, n.pos.z);
    }
    return (hi - lo).length;
}

/// Баланс ведущих колёс по сторонам: 1 — парами, 0 — только с одной стороны.
/// Колёса на плоскости симметрии не считаются.
float motorBalance(const Frame f)
{
    size_t left = 0, right = 0;
    foreach (a; f.anchors)
        if (a.kind == AnchorKind.motorWheel)
        {
            const float x = f.nodes[a.node].pos.x;
            if (x > epsFlat)
                right += 1;
            else if (x < -epsFlat)
                left += 1;
        }

    const size_t total = left + right;
    return 1.0f - cast(float) (left > right ? left - right : right - left) / max(1.0f, cast(float) total);
}

unittest
{
    // Стартовый каркас — правдоподобная машина с положительным фитнесом.
    assert(buggyFitness(symmetricBuggyFrame()) > 0.0f,
        "стартовый багги должен получать положительный фитнес");

    // Пустой каркас — не машина.
    Frame emptyFrame;
    assert(buggyFitness(emptyFrame) == 0.0f);

    // Каркас без колёс — 0.
    Frame noWheels;
    noWheels.nodes ~= Node(origin);
    noWheels.nodes ~= Node(right);
    noWheels.beams ~= new Beam(0, 1, 0.05f);
    assert(buggyFitness(noWheels) == 0.0f);

    // Колеса есть, но нет ведущего — 0.
    Frame noMotor = noWheels;
    noMotor.anchors ~= Anchor(0, AnchorKind.wheel);
    noMotor.anchors ~= Anchor(1, AnchorKind.wheel);
    assert(buggyFitness(noMotor) == 0.0f);

    // Разорванный каркас (две несвязанные половины) — 0.
    Frame split = noMotor;
    split.nodes ~= Node(vec3(5.0f, 5.0f, 0.3f));
    split.nodes ~= Node(vec3(5.0f, 6.0f, 0.3f));
    split.beams ~= new Beam(2, 3, 0.04f);
    assert(!isConnected(split));
    assert(buggyFitness(split) == 0.0f);

    // Балки, торчащие ниже колёс: узел опускается под плоскость земли
    // (под нижнюю точку колёс) — физическая отбраковка. Земля на нижних
    // ободах: колёса на (−1.0..1.0, ±., −0.745), радиус 0.3 → z=−1.045.
    Frame underGround = symmetricBuggyFrame();
    underGround.nodes ~= Node(vec3(1.0f, 0.55f, -1.1f));
    underGround.beams ~= new Beam(2, underGround.nodes.length - 1, 0.04f);
    assert(buggyFitness(underGround) == 0.0f,
        "балка ниже уровня земли должна отбраковываться");

    // Тот же каркас, у которого поверхность балки лишь касается земли
    // (радиус 0.04 над отметкой -1.045), — не отбраковка.
    Frame boundary = symmetricBuggyFrame();
    boundary.nodes ~= Node(vec3(1.0f, 0.55f, -1.005f));
    boundary.beams ~= new Beam(2, boundary.nodes.length - 1, 0.04f);
    assert(buggyFitness(boundary) > 0.0f,
        "касание плоскости земли в пределах допуска не отбраковывается");

    // Слой симметрии включён, поэтому симметричная машина в фитнесе ценнее
    // асимметричной — обе физически выполнимы, различие даёт phiSym*phiDrive.
    const float fitSym = buggyFitness(symmetricBuggyFrame());
    const float fitAsym = buggyFitness(asymmetricBuggyFrame());
    assert(fitSym > 0.0f && fitAsym > 0.0f,
        "обе машины физически выполнимы");
    assert(symmetryFitnessEnabled, "слой симметрии влияет на фитнес");
    assert(fitSym > fitAsym,
        "симметричный каркас должен быть ценнее асимметричного");

    // Балки за габаритом: идентичные каркасы, отличающиеся только одним
    // узлом (внутри ящика против выступающего наружу), — выступающий
    // получает меньший фитнес. Отличие — phiBox.
    Frame inside = symmetricBuggyFrame();
    inside.nodes ~= Node(vec3(0.5f, 0.3f, -0.9f));
    inside.beams ~= new Beam(2, inside.nodes.length - 1, 0.04f);
    Frame outside = symmetricBuggyFrame();
    outside.nodes ~= Node(vec3(1.6f, 0.3f, -0.9f));
    outside.beams ~= new Beam(2, outside.nodes.length - 1, 0.04f);
    assert(outside.nodes[$ - 1].pos.x > boxWidthHalf + epsFlat,
        "узел теста обязан выступать за полуширину ящика (1.25)");
    assert(buggyFitness(inside) > 0.0f && buggyFitness(outside) > 0.0f);
    assert(buggyFitness(inside) > buggyFitness(outside),
        "балка за пределами габаритного параллелепипеда должна понижать фитнес");
}

unittest
{
    // Парность массы: симметричный багги полностью парен, асимметричный — нет.
    assert(beamMassSymmetry(symmetricBuggyFrame()) > 0.99f,
        "симметричный багги — полная зеркальная парность массы");
    assert(beamMassSymmetry(asymmetricBuggyFrame()) < 0.99f,
        "асимметричный багги не имеет пары части массы");

    // Зеркальность узлов, колёс и баланс ведущих — свойства самого слоя,
    // поэтому проверяются напрямую, а не через фитнес.
    assert(symmetryRatio(symmetricBuggyFrame()) > symmetryRatio(asymmetricBuggyFrame()),
        "зеркальность узлов измеряется зеркальностью узлов");
    assert(wheelSymmetry(symmetricBuggyFrame()) > wheelSymmetry(asymmetricBuggyFrame()),
        "зеркальность колёс измеряется зеркальностью колёс");
    assert(motorBalance(symmetricBuggyFrame()) > 0.99f,
        "ведущие колёса попарно по сторонам");
    assert(motorBalance(asymmetricBuggyFrame()) < 1.0f,
        "ведущие колёса только с одной стороны — баланс ниже единицы");
}

unittest
{
    // Физический слой: заезд простейшего багги конечен, счёт не выше
    // потолка physicsSpeedCap и не зависит от статики. Пустой каркас — 0.
    const p = physicsFitness(new Buggy(placedFrame(symmetricBuggyFrame())), 1.0).score;
    assert(isFinite(p) && p >= 0.0f && p <= physicsSpeedCap,
        "счёт заезда нормирован и не разлетается");

    Frame empty;
    assert(physicsFitness(new Buggy(placedFrame(empty)), 1.0).score == 0.0f,
        "каркас без колёс не выезжает из нуля");
}

unittest
{
    // Кабина неприкосновенна: балка или колесо внутри корпуса отбраковывают
    // каркас, а крепёж ниже пола — нет.

    // Контроль: канонический багги кабину не трогает.
    assert(buggyFitness(symmetricBuggyFrame()) > 0.0f);

    // Балка из киля (под днищем) вертикально в корпус кабины — отбраковка.
    Frame pierce = symmetricBuggyFrame();
    pierce.nodes ~= Node(vec3(0.0f, 0.0f, 0.8f));
    pierce.beams ~= new Beam(1, pierce.nodes.length - 1, 0.04f);
    assert(frameCabinContact(pierce) == RunOutcome.cabinPierce,
        "балка сквозь корпус кабины не должна проходить");
    assert(buggyFitness(pierce) == 0.0f);

    // Балка в плоскости пола кабины (граница зоны) — не касание.
    Frame mount = symmetricBuggyFrame();
    mount.nodes ~= Node(vec3(0.7f, 0.3f, -0.695f));
    mount.beams ~= new Beam(1, mount.nodes.length - 1, 0.04f);
    assert(frameCabinContact(mount) == RunOutcome.none,
        "балка в плоскости пола не считается касанием");
    assert(buggyFitness(mount) > 0.0f);

    // Колесо, заходящее в корпус кабины, — отбраковка.
    Frame wheelInside = symmetricBuggyFrame();
    const wi = wheelInside.nodes.length; // добавить якорь в кабине
    wheelInside.nodes ~= Node(vec3(0.1f, 0.2f, 0.5f));
    wheelInside.anchors ~= Anchor(wi, AnchorKind.wheel);
    assert(frameCabinContact(wheelInside) == RunOutcome.cabinWheel,
        "колесо внутри кабины не должно проходить");
    assert(buggyFitness(wheelInside) == 0.0f);
}

private Frame symmetricBuggyFrame()
{
    Frame f;
    size_t node(vec3 p)
    {
        f.nodes ~= Node(p);
        return f.nodes.length - 1;
    }

    const c = node(origin); // 0 — ЦМ кабины
    const k = node(vec3(0.0f, -0.205f, -0.745f)); // 1 — киль под днищем
    const fl = node(vec3(1.0f, 0.55f, -0.745f)); // 2
    const fr = node(vec3(-1.0f, 0.55f, -0.745f)); // 3
    const rl = node(vec3(1.0f, -0.35f, -0.745f)); // 4
    const rr = node(vec3(-1.0f, -0.35f, -0.745f)); // 5

    f.beams ~= new EphemeralBeam(c, k); // крепёж кабины не входит в каркас
    f.beams ~= new Beam(k, fl, 0.045f);
    f.beams ~= new Beam(k, fr, 0.045f);
    f.beams ~= new Beam(k, rl, 0.05f);
    f.beams ~= new Beam(k, rr, 0.05f);
    f.beams ~= new Beam(fl, fr, 0.045f); // передняя ось: петля
    f.beams ~= new Beam(rl, rr, 0.05f);  // задняя ось: петля

    f.anchors ~= Anchor(fl, AnchorKind.wheel);
    f.anchors ~= Anchor(fr, AnchorKind.wheel);
    f.anchors ~= Anchor(rl, AnchorKind.motorWheel);
    f.anchors ~= Anchor(rr, AnchorKind.motorWheel);
    f.motorPower = initialMotorPower;
    return f;
}

private Frame asymmetricBuggyFrame()
{
    Frame f;
    size_t node(vec3 p)
    {
        f.nodes ~= Node(p);
        return f.nodes.length - 1;
    }

    const c = node(origin); // 0
    const k = node(vec3(0.0f, -0.205f, -0.745f)); // 1
    const fl = node(vec3(1.0f, 0.55f, -0.745f)); // 2
    const fr = node(vec3(-1.0f, 0.55f, -0.745f)); // 3
    const rl = node(vec3(1.0f, -0.35f, -0.745f)); // 4

    f.beams ~= new EphemeralBeam(c, k);
    f.beams ~= new Beam(k, fl, 0.045f);
    f.beams ~= new Beam(k, fr, 0.045f);
    f.beams ~= new Beam(k, rl, 0.05f);
    f.beams ~= new Beam(fl, fr, 0.045f);

    f.anchors ~= Anchor(fl, AnchorKind.wheel);
    f.anchors ~= Anchor(fr, AnchorKind.wheel);
    f.anchors ~= Anchor(rl, AnchorKind.motorWheel);
    return f;
}

unittest
{
    // Откаты не должны зацикливаться: почти неподвижная машина сходит,
    // история кончается, и заезд завершается с причиной схода.
    auto frame = symmetricBuggyFrame();
    frame.motorPower = minMotorPower + 0.1f;
    auto buggy = new Buggy(placedFrame(frame));

    const auto r = physicsFitnessRun(buggy, 12.0);
    assert(r.why != RunOutcome.none,
        "слабая машина должна сойти, а не ехать до конца окна");
}
