/**
 * Мост к GPU-батчу MuJoCo Warp.
 *
 * D считает каркас, масса/инерция рамы и рельеф, затем отдаёт их компактным
 * бинарным пакетом внешнему воркеру; воркер возвращает итоги заездов. Один
 * пакет на поколение, без пошагового обмена с хостом.
 */
module physics_world.mjwarp;

import std.algorithm : min, max;
import std.bitmanip : littleEndianToNative, nativeToLittleEndian;
import std.conv : to;
import std.exception : enforce;
import std.format : format;
import std.file : read, write;
import std.process : Pid, Pipe, pipe, spawnProcess, wait;
import std.stdio;

import dlib.math.vector;
import dlib.math.quaternion;

import frame.frame : Frame, Node, Beam, Anchor, AnchorKind, asBeam,
    origin, frameUp = up, frameForward = forward, frameRight = right,
    heightOf, mobileJoints;
import frame.cockpit : cockpitMass, cockpitInertia;
import physics_world.car : Buggy, canDrive;
import physics_world.physics : wheelRadius, wheelInnerRadius, wheelWidth,
    wheelDensity, beamDensity, steerNodeIndex, placedFrame, RunOutcome;
import physics_world.wheel : wheelAxle;
import physics_world.terrain : TerrainConfig, terrainHeightAt;

enum uint mjMagic = 0x42574A4D;  // "MJWB"
enum uint mjMaxBeams = 64;
enum uint mjMaxHinge = 12;
enum uint mjMaxBall = 0; // ВРЕМЕННО: шары отключены; TODO включить и доделать
enum uint mjMaxJoints = mjMaxHinge + mjMaxBall;
enum uint mjMaxWheels = 6;
enum size_t mjPoolWorlds = 100;  ///< POOL_WORLDS воркера
/// Базовый кэш аналитических высот на GPU: 513×513 с шагом 0.25 м (±64 м).
enum uint mjGridRows = 513;
enum float mjGridCell = 0.25f;
uint mjHfieldRows()
{
    import std.process : environment;
    return environment.get("MJWARP_HFIELD_ROWS", "3").to!uint;
}

float mjHfieldExtent()
{
    import std.process : environment;
    return environment.get("MJWARP_HFIELD_EXTENT", "8.0").to!float;
}

/// Итог одного заезда из воркера, в том же смысле, что PhysicsResult.
struct MjRunResult
{
    float score;
    double distance;
    double reachTime;
    uint wheels;
    uint beams;
    uint outcome;
    bool survived;
}

private void putU32(ref ubyte[] b, uint v)
{
    b ~= nativeToLittleEndian(v);
}

private void putF32(ref ubyte[] b, float v)
{
    b ~= nativeToLittleEndian(v);
}

private void putVec3(ref ubyte[] b, Vector3f v)
{
    putF32(b, v.x);
    putF32(b, v.y);
    putF32(b, v.z);
}

private float tyreMass(float r)
{
    const float ir = wheelInnerRadius * r / wheelRadius;
    const float w = wheelWidth * r / wheelRadius;
    return cast(float)(wheelDensity * 3.14159265f * (r * r - ir * ir) * w);
}

/// Масса, ЦМ и главные моменты инерции монолитной рамы вместе с кабиной.
/// Те же формулы, что в BuggyPhysics.buildFrame для мастер-тела.
private void frameMassProperties(const Frame f, out Vector3f comTotal,
    out float totalMassC, out Vector3f inertia, out bool steered)
{
    float totalMass = 0.0f;
    Vector3f sumM = Vector3f(0.0f, 0.0f, 0.0f);
    foreach (i, b; f.beams)
    {
        const Beam beam = asBeam(b);
        if (beam is null)
            continue;
        const Vector3f a = f.nodes[beam.a].pos;
        const Vector3f c = f.nodes[beam.b].pos;
        const float len = (c - a).length;
        if (len < 1e-5f)
            continue;
        const float m = cast(float)(beamDensity * 3.14159265f
            * beam.radius * beam.radius * len);
        totalMass += m;
        sumM += (a + c) * 0.5f * m;
    }
    if (totalMass <= 0.0f)
        totalMass = 1.0f;
    const Vector3f com = sumM / totalMass;
    const Vector3f comCabin = f.nodes[0].pos;
    totalMassC = totalMass + cockpitMass;
    comTotal = (sumM + comCabin * cockpitMass) / totalMassC;

    Vector3f minP = Vector3f(float.max, float.max, float.max);
    Vector3f maxP = Vector3f(-float.max, -float.max, -float.max);
    foreach (n; f.nodes)
    {
        const Vector3f p = n.pos;
        minP.x = min(minP.x, p.x);
        minP.y = min(minP.y, p.y);
        minP.z = min(minP.z, p.z);
        maxP.x = max(maxP.x, p.x);
        maxP.y = max(maxP.y, p.y);
        maxP.z = max(maxP.z, p.z);
    }
    const Vector3f box = maxP - minP;
    const float width = max(box.x, 0.05f);
    const float length = max(box.y, 0.05f);
    const float height = max(box.z, 0.05f);

    const Vector3f dFrame = com - comTotal;
    const Vector3f dCabin = comCabin - comTotal;
    const float iWidthFrame = (length * length + height * height) / 3.0f
        * totalMass + totalMass * (dFrame.y * dFrame.y + dFrame.z * dFrame.z);
    const float iLengthFrame = (width * width + height * height) / 3.0f
        * totalMass + totalMass * (dFrame.x * dFrame.x + dFrame.z * dFrame.z);
    const float iHeightFrame = (width * width + length * length) / 3.0f
        * totalMass + totalMass * (dFrame.x * dFrame.x + dFrame.y * dFrame.y);

    const float Mc = cockpitMass;
    const float iWidthCabin = cockpitInertia.x
        + Mc * (dCabin.y * dCabin.y + dCabin.z * dCabin.z);
    const float iLengthCabin = cockpitInertia.y
        + Mc * (dCabin.x * dCabin.x + dCabin.z * dCabin.z);
    const float iHeightCabin = cockpitInertia.z
        + Mc * (dCabin.x * dCabin.x + dCabin.y * dCabin.y);

    inertia = Vector3f(iWidthFrame + iWidthCabin,
        iLengthFrame + iLengthCabin, iHeightFrame + iHeightCabin);

    // Рулевая сборка пока не выделена в отдельное тело MJWarp: помечаем,
    // чтобы воркер не применял неверную модель к рулевым особям.
    steered = false;
    if (steerNodeIndex < f.nodes.length)
        foreach (b; f.beams)
        {
            const Beam beam = asBeam(b);
            if (beam is null)
                continue;
            if (beam.a != steerNodeIndex && beam.b != steerNodeIndex)
                continue;
            const size_t other = beam.a == steerNodeIndex ? beam.b : beam.a;
            if (other < f.nodes.length
                && dot(f.nodes[other].pos - f.nodes[steerNodeIndex].pos,
                    frameForward) > 0.0f)
                steered = true;
        }
}

/**
 * Собрать входной пакет для воркера. Порядок полей жёстко совпадает с
 * `tools/mjwarp/worker.py`.
 */
void writeMjWarpBatch(string path, const Buggy[] buggies, double seconds,
    const TerrainConfig tcfg)
{
    enforce(buggies.length <= 100, "в MJWarp-батче не больше 100 особей");

    ubyte[] b;
    b.reserve(1024 * 1024);
    putU32(b, mjMagic);
    putU32(b, cast(uint) buggies.length);
    putF32(b, cast(float) seconds);
    putU32(b, mjMaxBeams);
    putU32(b, mjMaxWheels);
    const uint rows = mjHfieldRows();
    putU32(b, rows);
    putU32(b, rows);
    putF32(b, mjHfieldExtent());

    foreach (buggy; buggies)
    {
        const Frame f = buggy.frame;
        enforce(f.nodes.length > 0, "пустой каркас в MJWarp-батче");

        float minX = float.max, minY = float.max, minZ = float.max;
        float maxX = -float.max, maxY = -float.max, maxZ = -float.max;
        foreach (n; f.nodes)
        {
            minX = min(minX, n.pos.x);
            minY = min(minY, n.pos.y);
            minZ = min(minZ, n.pos.z);
            maxX = max(maxX, n.pos.x);
            maxY = max(maxY, n.pos.y);
            maxZ = max(maxZ, n.pos.z);
        }
        const Vector3f minP = Vector3f(minX, minY, minZ);
        const Vector3f maxP = Vector3f(maxX, maxY, maxZ);

        float minBottom = float.max;
        foreach (a; f.anchors)
            minBottom = min(minBottom, heightOf(f.nodes[a.node].pos) - a.radius);
        const float dz = (minBottom < float.max) ? 0.15f - minBottom : 0.0f;
        const Vector3f place = Vector3f(-(minX + maxX) * 0.5f,
            -(minY + maxY) * 0.5f, dz);

        Vector3f com;
        float mass;
        Vector3f inertia;
        bool steered;
        frameMassProperties(f, com, mass, inertia, steered);

        putVec3(b, place);
        putVec3(b, com);
        putF32(b, mass);
        putVec3(b, inertia);
        putF32(b, f.motorPower);
        putU32(b, canDrive(f) ? 1 : 0);
        putU32(b, steered ? 1 : 0);
        putVec3(b, steerNodeIndex < f.nodes.length
            ? f.nodes[steerNodeIndex].pos : place);
        putU32(b, cast(uint) f.beams.length);
        putU32(b, cast(uint) f.anchors.length);
        putVec3(b, minP);
        putVec3(b, maxP);

        foreach (i; 0 .. mjMaxBeams)
        {
            Vector3f center = Vector3f(0, 0, -100);
            Vector3f dir = Vector3f(0, 0, 1);
            float rad = 1e-4f, halfLen = 1e-4f;
            if (i < f.beams.length)
            {
                const Beam beam = asBeam(f.beams[i]);
                if (beam !is null && beam.a < f.nodes.length
                    && beam.b < f.nodes.length)
                {
                    const Vector3f a = f.nodes[beam.a].pos;
                    const Vector3f c = f.nodes[beam.b].pos;
                    const Vector3f d = c - a;
                    const float len = d.length;
                    if (len > 1e-5f)
                    {
                        center = (a + c) * 0.5f;
                        dir = d / len;
                        rad = beam.radius;
                        halfLen = 0.5f * len;
                    }
                }
            }
            putVec3(b, center);
            putVec3(b, dir);
            putF32(b, rad);
            putF32(b, halfLen);
        }

        foreach (i; 0 .. mjMaxWheels)
        {
            Vector3f pos = Vector3f(0, 0, -100);
            Vector3f axle = Vector3f(0, 0, 1);
            float r = wheelRadius, width = wheelWidth, wm = 0.1f;
            float axial = 0.1f, perp = 0.1f;
            uint motor = 0, active = 0;
            if (i < f.anchors.length && f.anchors[i].node < f.nodes.length)
            {
                const Anchor a = f.anchors[i];
                pos = f.nodes[a.node].pos;
                axle = wheelAxle(frameForward, frameUp, pos);
                r = a.radius;
                const float scale = r / wheelRadius;
                width = wheelWidth * scale;
                const float ir = wheelInnerRadius * scale;
                wm = tyreMass(r);
                const float r2 = r * r, ri2 = ir * ir, h2 = width * width;
                perp = (3.0f * (r2 + ri2) + h2) / 12.0f * wm;
                axial = 0.5f * (r2 + ri2) * wm;
                motor = (a.kind == AnchorKind.motorWheel) ? 1 : 0;
                active = 1;
            }
            putVec3(b, pos);
            putVec3(b, axle);
            putF32(b, r);
            putF32(b, width);
            putF32(b, wm);
            putF32(b, axial);
            putF32(b, perp);
            putU32(b, motor);
            putU32(b, active);
        }
        const mobile = f.joints.mobileJoints;
        putU32(b, cast(uint) mobile.length);
        foreach (j; mobile)
        {
            putU32(b, cast(uint) j.type);
            putU32(b, cast(uint) j.pivot);
            putVec3(b, j.pivot < f.nodes.length
                ? Vector3f(f.nodes[j.pivot].pos.x, f.nodes[j.pivot].pos.y,
                           f.nodes[j.pivot].pos.z)
                : Vector3f(0, 0, 0));
            putVec3(b, Vector3f(j.axis.x, j.axis.y, j.axis.z));
            putF32(b, j.minAngle);
            putF32(b, j.maxAngle);
            putF32(b, j.stiffness);
            putF32(b, j.damping);
            putU32(b, cast(uint) j.childNodes.length);
            foreach (n; j.childNodes)
                putU32(b, cast(uint) n);
        }
        putU32(b, cast(uint) f.nodes.length);
        foreach (n; f.nodes)
            putVec3(b, Vector3f(n.pos.x, n.pos.y, n.pos.z));
        putU32(b, cast(uint) f.beams.length);
        foreach (bm; f.beams)
        {
            putU32(b, cast(uint) bm.a);
            putU32(b, cast(uint) bm.b);
        }
        putU32(b, cast(uint) f.anchors.length);
        foreach (a; f.anchors)
            putU32(b, cast(uint) a.node);
    }

    b ~= staticTail(seconds, tcfg);
    write(path, b);
}

/// Хвост пакета (хfield, маршрут, сетка высот) не меняется между поколениями.
private __gshared ubyte[] cachedTail_;
private __gshared double cachedTailSeconds_ = -1.0;
private __gshared int cachedTailSeed_ = int.min;

private ubyte[] staticTail(double seconds, const TerrainConfig tcfg)
{
    if (cachedTail_.length != 0 && cachedTailSeconds_ == seconds
        && cachedTailSeed_ == tcfg.seed)
        return cachedTail_;

    ubyte[] b;
    b.reserve(1024 * 1024);
    // Формальный хfield для MuJoCo: все его геомы с contype=0.
    const uint rows = mjHfieldRows();
    const float extent = mjHfieldExtent();
    const float cell = extent / (rows - 1);
    foreach (row; 0 .. rows)
        foreach (col; 0 .. rows)
        {
            const Vector3f p = origin
                + frameForward * (cast(float) row * cell - 0.5f * extent)
                + frameRight * (cast(float) col * cell - 0.5f * extent);
            putF32(b, terrainHeightAt(tcfg, p));
        }

    // Полилиния маршрута с шагом 1 м по дуге: руль в GPU-ядре считает
    // ту же проекцию и прицел, что и физика Jolt.
    import physics_world.route : Route, fixedRoute, ensureRouteAhead;
    Route route = fixedRoute();
    ensureRouteAhead(route, 400.0f);
    putU32(b, cast(uint) route.points.length);
    foreach (p; route.points)
    {
        putF32(b, p.x);
        putF32(b, p.y);
    }

    const float gridExtent = max(64.0f, cast(float) seconds * 4.0f + 16.0f);
    const uint cacheRows = gridExtent > 64.0f ? 1025u : mjGridRows;
    const float gridStep = 2.0f * gridExtent / (cacheRows - 1);
    writeTerrainGrid(b, tcfg, Vector3f(0.0f, 0.0f, 0.0f), cacheRows, gridStep);

    cachedTail_ = b;
    cachedTailSeconds_ = seconds;
    cachedTailSeed_ = tcfg.seed;
    return cachedTail_;
}

/// Записать сетку аналитических высот вокруг `center` (ряд → +Y, столбец → +X).
void writeTerrainGrid(ref ubyte[] b, const TerrainConfig tcfg,
    const Vector3f center, uint rows, float cell)
{
    const float ox = center.x - 0.5f * (rows - 1) * cell;
    const float oy = center.y - 0.5f * (rows - 1) * cell;
    putU32(b, rows);
    putF32(b, cell);
    putF32(b, ox);
    putF32(b, oy);
    foreach (row; 0 .. rows)
        foreach (col; 0 .. rows)
            putF32(b, terrainHeightAt(tcfg,
                vec3(ox + cast(float) col * cell,
                    oy + cast(float) row * cell, 0.0f)));
}

/// Обновить кэш рельефа в живом воркере при уходе машины за пределы окна.
void mjLiveGrid(const Vector3f center, const TerrainConfig tcfg)
{
    synchronized (serverLock_)
    {
        enforce(server_ !is null, "mjwarp live не инициализирован");
        ubyte[] b;
        b.reserve(1024 * 1024);
        writeTerrainGrid(b, tcfg, center, mjGridRows, mjGridCell);
        write(server_.gridPath, b);
        server_.command("LIVE_GRID %.4f %.4f".format(center.x, center.y));
    }
}

private uint getU32(const(ubyte)[] raw, size_t off)
{
    ubyte[4] v;
    v[] = raw[off .. off + 4];
    return littleEndianToNative!uint(v);
}

private float getF32(const(ubyte)[] raw, size_t off)
{
    ubyte[4] v;
    v[] = raw[off .. off + 4];
    return littleEndianToNative!float(v);
}

private double getF64(const(ubyte)[] raw, size_t off)
{
    ubyte[8] v;
    v[] = raw[off .. off + 8];
    return littleEndianToNative!double(v);
}

/// Прочитать итоги воркера.
MjRunResult[] readMjWarpResults(string path)
{
    const ubyte[] raw = cast(const(ubyte)[]) read(path);
    enforce(raw.length >= 4, "пустой файл итогов MJWarp");
    size_t off = 0;
    const uint n = getU32(raw, off);
    off += 4;
    enforce(n <= 100 && raw.length == 4 + n * 36,
        "неверный размер файла итогов MJWarp");
    auto res = new MjRunResult[n];
    foreach (i; 0 .. n)
    {
        res[i].score = getF32(raw, off);
        res[i].distance = getF64(raw, off + 4);
        res[i].reachTime = getF64(raw, off + 12);
        res[i].wheels = getU32(raw, off + 20);
        res[i].beams = getU32(raw, off + 24);
        res[i].outcome = getU32(raw, off + 28);
        res[i].survived = cast(bool) getU32(raw, off + 32);
        off += 36;
    }
    return res;
}

/// Код исхода из воркера в RunOutcome.
RunOutcome mjOutcome(uint code)
{
    switch (code)
    {
        case 1: return RunOutcome.rolledOver;
        case 2: return RunOutcome.stalled;
        case 3: return RunOutcome.offCourse;
        case 4: return RunOutcome.beamGround;
        case 5: return RunOutcome.wheelUnderground;
        default: return RunOutcome.none;
    }
}

/// Постоянный воркер: один CUDA-граф на все поколения, без JIT на каждом.
private final class MjWarpServer
{
    Pipe toWorker;
    Pipe fromWorker;
    Pid pid;
    string inPath;
    string outPath;
    string gridPath;
    string workDir;
    double seconds;

    this(string worker, string inPath, string outPath, string workDir, double seconds)
    {
        this.inPath = inPath;
        this.outPath = outPath;
        this.gridPath = workDir ~ "/mjwarp_grid.bin";
        this.workDir = workDir;
        this.seconds = seconds;
        toWorker = pipe();
        fromWorker = pipe();
        pid = spawnProcess(["python3", worker, "--serve", inPath, outPath],
            toWorker.readEnd, fromWorker.writeEnd, std.stdio.stderr);
        toWorker.readEnd.close();
        fromWorker.writeEnd.close();
    }

    string commandValue(string cmd)
    {
        import std.string : strip, startsWith;
        synchronized (serverLock_)
        {
            toWorker.writeEnd.writeln(cmd);
            toWorker.writeEnd.flush();
            string reply;
            bool ok = false;
            try
            {
                while (true)
                {
                    const string line = fromWorker.readEnd.readln().strip;
                    if (line.length == 0 || line.startsWith("MJWARP_OK"))
                    {
                        ok = line == "MJWARP_OK" || line.startsWith("MJWARP_OK ");
                        if (ok && line.length > "MJWARP_OK".length)
                            reply = line["MJWARP_OK ".length .. $];
                        break;
                    }
                }
            }
            catch (Exception)
            {}
            enforce(ok, "воркер MJWarp закрыл канал без ответа");
            return reply;
        }
    }

    void command(string cmd)
    {
        commandValue(cmd);
    }

    ~this()
    {
        try
        {
            toWorker.writeEnd.writeln("QUIT");
            toWorker.writeEnd.flush();
        }
        catch (Exception)
        {}
        wait(pid);
    }
}

private __gshared MjWarpServer server_;
private __gshared Object serverLock_ = new Object();

private void ensureServer(const Buggy sample, double seconds,
    const TerrainConfig tcfg, string workDir)
{
    synchronized (serverLock_)
    ensureServerImpl(sample, seconds, tcfg, workDir);
}

private void ensureServerImpl(const Buggy sample, double seconds,
    const TerrainConfig tcfg, string workDir)
{
    import std.file : mkdirRecurse;
    mkdirRecurse(workDir);
    if (server_ !is null)
        return;
    const string inPath = workDir ~ "/mjwarp_in.bin";
    const string outPath = workDir ~ "/mjwarp_out.bin";
    writeMjWarpBatch(inPath, [sample], seconds, tcfg);
    enum string srcPath = __FILE__;
    enum size_t rootLen = srcPath.length - "source/physics_world/mjwarp.d".length;
    static assert(srcPath[rootLen .. $] == "source/physics_world/mjwarp.d");
    const string worker = srcPath[0 .. rootLen] ~ "tools/mjwarp/worker.py";
    server_ = new MjWarpServer(worker, inPath, outPath, workDir, seconds);
}

/// Каталог обмена с воркером; отдельный путь позволяет гонять несколько
/// процессов одновременно без перетирания общих файлов.
private string defaultWorkDir()
{
    import std.process : environment;
    return environment.get("GCAR_MJWARP_DIR", "/var/tmp/opencode");
}

/// Запустить пакет на GPU-воркере; воркер живёт до выхода процесса D.
MjRunResult[] runMjWarpBatch(const Buggy[] buggies, double seconds,
    const TerrainConfig tcfg, string workDir = defaultWorkDir())
{
    synchronized (serverLock_)
        return runMjWarpBatchImpl(buggies, seconds, tcfg, workDir);
}

/// Метка прогресса для откатов в headless: та же политика, что в liveHistory.
private struct StepSnap
{
    double time;
    double progress;
}

private MjRunResult[] runMjWarpBatchImpl(const Buggy[] buggies, double seconds,
    const TerrainConfig tcfg, string workDir)
{
    import std.algorithm : map;
    import std.math : abs, lround;
    import std.array : array, join;
    import genetics.fitness : finishScore;
    import physics_world.history : History;
    import physics_world.retry : RetryState, retryable;

    enforce(buggies.length > 0, "пустой MJWarp-пакет");
    const size_t n = buggies.length;
    ensureServer(buggies[0], seconds, tcfg, workDir);
    writeMjWarpBatch(server_.inPath, buggies, server_.seconds, tcfg);
    server_.command("RUN_INIT");

    auto retries = new RetryState[n];
    auto history = new History!StepSnap[n];
    foreach (ref h; history)
    {
        h.interval = 0.25;
        h.span = 120.0;
    }
    auto far = new double[n], reach = new double[n], stall = new double[n];
    auto lat = new double[n], simTime = new double[n];
    auto prevFar = new double[n], prevTime = new double[n];
    auto step = new int[n], done = new int[n], outcome = new int[n];
    auto mask = new ubyte[n], restoreStep = new int[n];
    auto thrText = new string[n];

    const double dt = 1.0 / 120.0;
    const size_t chunk = 30;
    const int maxStep = cast(int) lround(seconds / dt);

    while (true)
    {
        int hi = 0;
        foreach (s; step)
            if (s > hi) hi = s;
        if (hi >= maxStep)
            break;

        foreach (w; 0 .. n)
            thrText[w] = format("%.6f", retries[w].throttle(simTime[w]));
        server_.command("RUN_CHUNK %d %s".format(chunk, thrText.join(" ")));

        const ubyte[] raw = cast(const(ubyte)[]) read(server_.outPath);
        size_t off = 0;
        T readLe(T)()
        {
            const ubyte[4] v = raw[off .. off + 4];
            off += 4;
            return littleEndianToNative!T(v);
        }
        const uint nw = readLe!uint();
        enforce(nw == n, "неверное число миров в ответе чанка MJWarp");
        foreach (w; 0 .. n)
        {
            step[w] = readLe!int();
            far[w] = readLe!float();
            reach[w] = readLe!float();
            stall[w] = readLe!float();
            lat[w] = readLe!float();
            done[w] = readLe!int();
            outcome[w] = readLe!int();
        }
        enforce(off == raw.length, "короткий ответ чанка MJWarp");

        mask[] = 0;
        bool anyRestore;
        foreach (w; 0 .. n)
        {
            simTime[w] = step[w] * dt;
            const double span = simTime[w] - prevTime[w];
            const double speed = span > 0.0
                ? abs(far[w] - prevFar[w]) / span : 0.0;
            retries[w].observe(simTime[w], far[w], speed);
            prevFar[w] = far[w];
            prevTime[w] = simTime[w];
            if (done[w] == 0)
                history[w].maybeCapture(
                    StepSnap(simTime[w], far[w]), simTime[w]);

            if (done[w] != 0)
            {
                const RunOutcome why = mjOutcome(cast(uint) outcome[w]);
                if (retryable(why) && retries[w].canRetry(far[w]))
                {
                    retries[w].beginFailure(why, simTime[w], far[w]);
                    StepSnap* snap;
                    double from, to;
                    if (retries[w].select(history[w], snap, from, to, simTime[w]))
                    {
                        const auto last = snap !is null ? snap : history[w].latest();
                        if (last !is null)
                        {
                            mask[w] = 1;
                            restoreStep[w] = cast(int) lround(last.time / dt);
                            simTime[w] = last.time;
                            prevFar[w] = last.progress;
                            prevTime[w] = last.time;
                            anyRestore = true;
                        }
                        else
                            history[w].truncateAfter(simTime[w]);
                        retries[w].noteRestore(simTime[w]);
                        continue;
                    }
                    retries[w].reset();
                }
                done[w] = 1;
            }
            else if (retries[w].outOfTime(simTime[w]))
            {
                if (retries[w].canRetry(far[w]))
                {
                    StepSnap* snap;
                    double from, to;
                    if (retries[w].noProgress(history[w], snap, from, to,
                        simTime[w]))
                    {
                        const auto last = snap !is null ? snap : history[w].latest();
                        if (last !is null)
                        {
                            mask[w] = 1;
                            restoreStep[w] = cast(int) lround(last.time / dt);
                            simTime[w] = last.time;
                            prevFar[w] = last.progress;
                            prevTime[w] = last.time;
                            anyRestore = true;
                        }
                        else
                            history[w].truncateAfter(simTime[w]);
                        retries[w].noteRestore(simTime[w]);
                        continue;
                    }
                }
                retries[w].reset();
                done[w] = 1;
            }
            else if (retries[w].succeeded(far[w]))
                retries[w].reset();
        }

        if (anyRestore)
        {
            string hex;
            size_t restoreLen = max(n, mjPoolWorlds);
            ubyte[] fullMask = new ubyte[restoreLen];
            int[] fullSteps = new int[restoreLen];
            fullMask[0 .. n] = mask[];
            fullSteps[0 .. n] = restoreStep[0 .. n];
            foreach (b; fullMask)
                hex ~= format("%02x", b);
            server_.command("RESTORE %s %s".format(hex,
                fullSteps.map!(v => format("%d", v)).array.join(" ")));
            foreach (w; 0 .. n)
                if (mask[w]) step[w] = restoreStep[w];
        }
    }

    MjRunResult[] res;
    foreach (w; 0 .. n)
    {
        const float score = far[w] >= 16.0
            ? finishScore(far[w], seconds, reach[w], cast(float) lat[w], 0.0)
            : 0.0f;
        res ~= MjRunResult(score, far[w], reach[w],
            cast(uint) buggies[w].frame.anchors.length,
            cast(uint) buggies[w].frame.beams.length,
            cast(uint) outcome[w], done[w] == 0);
    }
    return res;
}

/// Поза одного колеса из GPU-снимка, в порядке якорей каркаса.
struct MjWheelPose
{
    bool active;
    Vector3f position;
    Quaternionf orientation;
    Vector3f velocity;
}

/// Снимок живого заезда из того же GPU-ядра, что и отбор.
struct MjLiveSnapshot
{
    Vector3f framePos;
    Quaternionf frameRot;
    Vector3f steerPos;
    Quaternionf steerRot;
    Vector3f frameVel;
    Vector3f frameAngVel;
    MjWheelPose[mjMaxWheels] wheels;
    bool[mjMaxJoints] jointActive;
    Vector3f[mjMaxJoints] jointPos;
    Quaternionf[mjMaxJoints] jointRot;
    Vector3f[mjMaxJoints] jointVel;
    Vector3f[mjMaxJoints] jointAngVel;
    float farthest;
    float reachTime;
    float stall;
    float lateral;
    bool done;
    uint outcome;
}

/// Инициализировать живой заезд той же моделью и окном, что и headless.
void mjLiveInit(const Buggy buggy, const TerrainConfig tcfg,
    double seconds = 5.0, string workDir = defaultWorkDir())
{
    synchronized (serverLock_)
    {
    ensureServerImpl(buggy, seconds, tcfg, workDir);
    writeMjWarpBatch(server_.inPath, [buggy], server_.seconds, tcfg);
    server_.command("LIVE_INIT");
    }
}

/// Сохранить состояние GPU-воркера для отката; возвращает номер шага.
ubyte[] mjLiveSave()
{
    synchronized (serverLock_)
    {
        enforce(server_ !is null, "mjwarp live не инициализирован");
        import std.string : representation;
        return server_.commandValue("LIVE_SAVE").representation.dup;
    }
}

/// Откатить GPU-воркер к сохранённому состоянию (не позже `step`).
bool mjLiveRestore(const ubyte[] image)
{
    synchronized (serverLock_)
    {
        enforce(server_ !is null, "mjwarp live не инициализирован");
        import std.conv : to;
        import std.string : representation;
        const string step = image.length ? cast(string) image : "2000000000";
        const string reply = server_.commandValue("LIVE_RESTORE " ~ step);
        return reply.length > 0 && reply.to!int >= 0;
    }
}

/// Продвинуть живой заезд на `nsteps` тактов 120 Гц и вернуть снимок.
MjLiveSnapshot mjLiveStep(uint nsteps, float throttle = 1.0f)
{
    synchronized (serverLock_)
    {
    enforce(server_ !is null, "mjwarp live не инициализирован");
    import std.format : format;
    server_.command("LIVE_STEP %d %.6f".format(nsteps, throttle));
    const ubyte[] raw = cast(const(ubyte)[]) read(server_.outPath);
    enforce(raw.length == 1040, "неверный размер снимка MJWarp live");
    size_t off = 0;

    Vector3f readVec()
    {
        const ubyte[12] v = raw[off .. off + 12];
        off += 12;
        return Vector3f(littleEndianToNative!float(v[0 .. 4]),
            littleEndianToNative!float(v[4 .. 8]),
            littleEndianToNative!float(v[8 .. 12]));
    }

    Quaternionf readQuat()
    {
        const ubyte[16] v = raw[off .. off + 16];
        off += 16;
        // d.xquat / d.geom_xquat отдают (w, x, y, z), dlib.Quaternionf - (x, y, z, w).
        const float w = littleEndianToNative!float(v[0 .. 4]);
        return Quaternionf(littleEndianToNative!float(v[4 .. 8]),
            littleEndianToNative!float(v[8 .. 12]),
            littleEndianToNative!float(v[12 .. 16]), w);
    }

    MjLiveSnapshot s;
    s.framePos = readVec();
    s.frameRot = readQuat();
    s.steerPos = readVec();
    s.steerRot = readQuat();
    s.frameVel = readVec();
    s.frameAngVel = readVec();
    foreach (i; 0 .. mjMaxWheels)
    {
        const ubyte[4] a = raw[off .. off + 4];
        off += 4;
        s.wheels[i].active = cast(bool) littleEndianToNative!uint(a);
        s.wheels[i].position = readVec();
        s.wheels[i].orientation = readQuat();
        s.wheels[i].velocity = readVec();
    }
    const ubyte[24] m = raw[off .. off + 24];
    off += 24;
    foreach (side; 0 .. mjMaxJoints)
    {
        const ubyte[4] a = raw[off .. off + 4];
        off += 4;
        s.jointActive[side] = cast(bool) littleEndianToNative!uint(a);
    }
    foreach (side; 0 .. mjMaxJoints)
    {
        s.jointPos[side] = readVec();
        s.jointRot[side] = readQuat();
        s.jointAngVel[side] = readVec();
        s.jointVel[side] = readVec();
    }
    s.farthest = littleEndianToNative!float(m[0 .. 4]);
    s.reachTime = littleEndianToNative!float(m[4 .. 8]);
    s.stall = littleEndianToNative!float(m[8 .. 12]);
    s.lateral = littleEndianToNative!float(m[12 .. 16]);
    s.done = cast(bool) littleEndianToNative!float(m[16 .. 20]);
    s.outcome = cast(uint) littleEndianToNative!float(m[20 .. 24]);
    return s;
    }
}
