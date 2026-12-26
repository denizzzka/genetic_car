module genetics.persistence;

import std.algorithm : min, canFind;
import std.array : join;
import std.exception : enforce;
import std.file : read, write;
import std.format : format;
import std.math : abs, round;
import std.typecons : Nullable;

import dlib.math.vector : vec3;
import dlib.math.quaternion : Quaternionf;

import physics_world.state : WorldSnapshot, BodySnapshot, worldStateVersion;
import physics_world.route : Route;
import physics_world.terrain : TerrainConfig;

import frame.frame : Anchor, AnchorKind, Beam, BeamKind, EphemeralBeam,
    Frame, JointType, Node, frameError, frameVersion;
import genetics.chromosome : Chromosome, SegmentGenes, alleles, maxSegments,
    chromosomeError, chromosomeVersion, segmentGeneCount, speciesGeneCount;
import genetics.growth : develop, growthGrammarVersion;
import genetics.selection : Individual;

/// Версия файла багги: старая версия не читается молча.
enum uint buggyFileVersion = 3;

/// Исходники, от которых зависит выращивание потомков загруженного генома.
/// Хэш по ним ловит изменение кода, даже если кто-то забыл поднять версию.
private enum string[] growthSources = [
    import("source/genetics/chromosome.d"),
    import("source/genetics/growth.d"),
    import("source/genetics/founder_tuning.d"),
    import("source/genetics/initial_data.d"),
    import("source/genetics/selection.d"),
    import("source/genetics/generation.d"),
    import("source/frame/frame.d"),
    import("source/physics_world/wheel.d"),
    import("source/physics_world/physics.d"),
];

private ulong growthFingerprintCalc()
{
    ulong h = 1469598103934665603UL;
    foreach (src; growthSources)
    {
        foreach (c; src)
        {
            h ^= c;
            h *= 1099511628211UL;
        }
    }
    return h;
}

/// Отпечаток всего кода, влияющего на разворачивание генов в каркас.
enum ulong growthFingerprint = growthFingerprintCalc();

/// "GCAR" в little-endian.
private enum uint buggyFileMagic = 0x52414347;
/// "GCGN" в little-endian: целое поколение.
private enum uint generationFileMagic = 0x4E474347;
enum uint generationFileVersion = 1;

/// Загруженный багги: каркас используется как есть, геном - для разведения.
struct SavedBuggy
{
    Chromosome chromosome;
    Frame frame;
    uint grammarVersion;
    ulong frameHash;
}

/// Собрать багги для встраивания в файл сцены.
SavedBuggy makeSavedBuggy(Chromosome chromosome, Frame frame)
{
    return SavedBuggy(chromosome, frame, growthGrammarVersion,
        frameFingerprint(frame));
}

/// Сохранить геном и каркас в файл. Каркас обязателен: при загрузке он
/// используется напрямую, без `develop`.
void saveBuggy(string path, const Chromosome chromosome, const Frame frame)
{
    ubyte[] bytes;
    putMagic(bytes);
    bytes ~= buggyPayload(chromosome, frame);
    write(path, bytes);
}

/// Тело файла багги без сигнатуры: общее для одиночного файла и файла сцены.
private ubyte[] buggyPayload(const Chromosome chromosome, const Frame frame)
{
    const genomeWhy = chromosomeError(chromosome);
    enforce(genomeWhy is null, "геном: " ~ genomeWhy);
    const frameWhy = frameError(frame);
    enforce(frameWhy is null, "каркас: " ~ frameWhy);

    const ulong hash = frameFingerprint(frame);
    ubyte[] bytes;
    putU32(bytes, buggyFileVersion);
    putU32(bytes, chromosomeVersion);
    putU32(bytes, growthGrammarVersion);
    putU32(bytes, frameVersion);
    putU32(bytes, cast(uint) speciesGeneCount);
    putU32(bytes, cast(uint) segmentGeneCount);
    putU32(bytes, cast(uint) chromosome.segments.length);
    putU64(bytes, hash);
    putU64(bytes, growthFingerprint);
    static foreach (i; 0 .. speciesGeneCount)
        putF32(bytes, chromosome.species.tupleof[i]);
    foreach (seg; chromosome.segments)
        static foreach (i; 0 .. segmentGeneCount)
            putF32(bytes, seg.tupleof[i]);
    bytes ~= serializeFrame(frame);
    return bytes;
}

/// Прочитать багги. Проверяет версии, гены, каркас и хеш; при несовпадении
/// бросает исключение, а не отдаёт другой каркас.
SavedBuggy loadBuggy(string path)
{
    auto raw = cast(ubyte[]) read(path);
    Reader r = Reader(raw);
    enforce(r.u32() == buggyFileMagic, "это не файл багги");
    auto saved = readBuggyPayload(r);
    r.expectEnd();
    return saved;
}

/// Прочитать тело файла багги; вызывающий сам проверяет сигнатуру и хвост.
private SavedBuggy readBuggyPayload(ref Reader r)
{
    const uint fileVersion = r.u32();
    enforce(fileVersion == buggyFileVersion,
        format("версия файла багги %s не поддерживается", fileVersion));
    const uint chrVersion = r.u32();
    enforce(chrVersion == chromosomeVersion,
        format("версия генома %s не поддерживается", chrVersion));
    const uint grammar = r.u32();
    enforce(grammar == growthGrammarVersion,
        format("версия грамматики %s не поддерживается", grammar));
    const uint frameVer = r.u32();
    enforce(frameVer == frameVersion,
        format("версия каркаса %s не поддерживается", frameVer));
    const uint speciesCount = r.u32();
    const uint segmentCount = r.u32();
    enforce(speciesCount == speciesGeneCount && segmentCount == segmentGeneCount,
        "раскладка генов не совпадает с текущей");
    const uint phases = r.u32();
    const ulong hash = r.u64();
    const ulong fingerprint = r.u64();
    enforce(fingerprint == growthFingerprint,
        "код выращивания багги изменился - файл из другой версии программы");

    Chromosome chromosome;
    static foreach (i; 0 .. speciesGeneCount)
        chromosome.species.tupleof[i] = r.f32();
    chromosome.segments = new SegmentGenes[phases];
    foreach (ref seg; chromosome.segments)
        static foreach (i; 0 .. segmentGeneCount)
            seg.tupleof[i] = r.f32();
    const genomeWhy = chromosomeError(chromosome);
    enforce(genomeWhy is null, "геном: " ~ genomeWhy);

    Frame frame;
    const uint nodeCount = r.u32();
    frame.nodes = new Node[nodeCount];
    foreach (ref n; frame.nodes)
        n.pos = vec3(r.f32(), r.f32(), r.f32());
    const uint beamCount = r.u32();
    frame.beams = new EphemeralBeam[beamCount];
    foreach (i; 0 .. beamCount)
    {
        const uint a = r.u32();
        const uint b = r.u32();
        const ubyte isBeam = r.u8();
        const float radius = r.f32();
        const ubyte kind = r.u8();
        enforce(isBeam <= 1, "флаг балки негоден");
        frame.beams[i] = isBeam
            ? new Beam(a, b, radius, cast(BeamKind) kind)
            : new EphemeralBeam(a, b);
    }
    const uint anchorCount = r.u32();
    frame.anchors = new Anchor[anchorCount];
    foreach (ref a; frame.anchors)
    {
        a.node = r.u32();
        a.kind = cast(AnchorKind) r.u8();
        a.radius = r.f32();
    }
    frame.motorPower = r.f32();
    const uint jointCount = r.u32();
    enforce(jointCount <= 64, "слишком много шарниров в каркасе");
    frame.joints.length = jointCount;
    foreach (ref j; frame.joints)
    {
        j.type = cast(JointType) r.u8();
        j.pivot = r.u32();
        j.axis = vec3(r.f32(), r.f32(), r.f32());
        j.minAngle = r.f32();
        j.maxAngle = r.f32();
        j.stiffness = r.f32();
        j.damping = r.f32();
        const uint cn = r.u32();
        enforce(cn <= frame.nodes.length, "негодное число узлов дочернего тела");
        j.childNodes.length = cn;
        foreach (k; 0 .. cn)
            j.childNodes[k] = r.u32();
    }

    const frameWhy = frameError(frame);
    enforce(frameWhy is null, "каркас: " ~ frameWhy);
    enforce(frameFingerprint(frame) == hash, "хеш каркаса не совпадает");
    return SavedBuggy(chromosome, frame, grammar, hash);
}

/// Сигнатура файла сцены: "GCSR".
private enum uint runFileMagic = 0x52534347;
enum uint runFileVersion = 2;

/// Положение камеры вьюера, сохранённое вместе со сценой.
struct SceneCamera
{
    vec3 target;
    vec3 rotation;
    float distance;
}

/// Один заезд: багги, физическое состояние, прогресс и камера.
struct SavedRun
{
    SavedBuggy buggy;
    WorldSnapshot world;
    double farthest;
    double reachTime;
    float lateral;
    bool passedStart;
    SceneCamera camera;
}

/// Сохранить сцену: всё, кроме непрозрачного снимка движка (warm start)
/// и геометрии рельефа - они выводятся из конфига и каркаса.
void saveRun(string path, const SavedBuggy buggy, const WorldSnapshot world,
    double farthest, double reachTime, float lateral, bool passedStart,
    const SceneCamera camera)
{
    enforce(world.formatVersion == worldStateVersion,
        "версия снимка мира не поддерживается");
    ubyte[] bytes;
    putU32(bytes, runFileMagic);
    putU32(bytes, runFileVersion);
    bytes ~= buggyPayload(buggy.chromosome, buggy.frame);
    putWorld(bytes, world);
    putF64(bytes, farthest);
    putF64(bytes, reachTime);
    putF32(bytes, lateral);
    bytes ~= cast(ubyte) passedStart;
    putVec(bytes, camera.target);
    putVec(bytes, camera.rotation);
    putF32(bytes, camera.distance);
    write(path, bytes);
}

/// Прочитать сцену. Проверяет те же версии и хэш, что и файл багги.
SavedRun loadRun(string path)
{
    auto raw = cast(ubyte[]) read(path);
    Reader r = Reader(raw);
    enforce(r.u32() == runFileMagic, "это не файл сцены");
    const uint ver = r.u32();
    enforce(ver == runFileVersion,
        format("версия файла сцены %s не поддерживается", ver));

    SavedRun res;
    res.buggy = readBuggyPayload(r);
    res.world = readWorld(r);
    res.farthest = r.f64();
    res.reachTime = r.f64();
    res.lateral = r.f32();
    res.passedStart = r.u8() != 0;
    res.camera.target = readVec(r);
    res.camera.rotation = readVec(r);
    res.camera.distance = r.f32();
    r.expectEnd();
    return res;
}

private void putVec(ref ubyte[] bytes, const vec3 v)
{
    putF32(bytes, v.x);
    putF32(bytes, v.y);
    putF32(bytes, v.z);
}

private vec3 readVec(ref Reader r)
{
    return vec3(r.f32(), r.f32(), r.f32());
}

private void putBody(ref ubyte[] bytes, const BodySnapshot b)
{
    putVec(bytes, b.position);
    putF32(bytes, b.orientation.w);
    putF32(bytes, b.orientation.x);
    putF32(bytes, b.orientation.y);
    putF32(bytes, b.orientation.z);
    putVec(bytes, b.velocity);
    putVec(bytes, b.angularVelocity);
}

private BodySnapshot readBody(ref Reader r)
{
    BodySnapshot b;
    b.position = readVec(r);
    b.orientation.w = r.f32();
    b.orientation.x = r.f32();
    b.orientation.y = r.f32();
    b.orientation.z = r.f32();
    b.velocity = readVec(r);
    b.angularVelocity = readVec(r);
    return b;
}

private void putTerrainConfig(ref ubyte[] bytes, const TerrainConfig c)
{
    putU32(bytes, cast(uint) c.seed);
    putF32(bytes, c.tileSize);
    putU32(bytes, c.cells);
    putF32(bytes, c.rampLength);
    putF32(bytes, c.baseAmplitude);
    putF32(bytes, c.maxAmplitude);
    putF32(bytes, c.baseFrequency);
    putF32(bytes, c.maxFrequency);
    putF32(bytes, c.detailAmplitude);
    putF32(bytes, c.detailFrequency);
    putF32(bytes, c.mountainAmplitude);
    putF32(bytes, c.mountainFrequency);
    putU32(bytes, c.mountainOctaves);
    putU32(bytes, c.mainOctaves);
    putU32(bytes, c.detailOctaves);
    putF32(bytes, c.lacunarity);
    putF32(bytes, c.gain);
    putU64(bytes, cast(ulong) c.cacheCap);
}

private TerrainConfig readTerrainConfig(ref Reader r)
{
    TerrainConfig c;
    c.seed = cast(int) r.u32();
    c.tileSize = r.f32();
    c.cells = r.u32();
    c.rampLength = r.f32();
    c.baseAmplitude = r.f32();
    c.maxAmplitude = r.f32();
    c.baseFrequency = r.f32();
    c.maxFrequency = r.f32();
    c.detailAmplitude = r.f32();
    c.detailFrequency = r.f32();
    c.mountainAmplitude = r.f32();
    c.mountainFrequency = r.f32();
    c.mountainOctaves = r.u32();
    c.mainOctaves = r.u32();
    c.detailOctaves = r.u32();
    c.lacunarity = r.f32();
    c.gain = r.f32();
    c.cacheCap = cast(size_t) r.u64();
    return c;
}

private void putRoute(ref ubyte[] bytes, const Route r)
{
    putU32(bytes, cast(uint) r.points.length);
    foreach (p; r.points)
        putVec(bytes, p);
    putU32(bytes, cast(uint) r.arc.length);
    foreach (s; r.arc)
        putF32(bytes, s);
    putF32(bytes, r.baseS);
    putU32(bytes, cast(uint) r.nextSegment);
    putVec(bytes, r.tailHeading);
    putU32(bytes, cast(uint) r.cursor);
}

private Route readRoute(ref Reader r)
{
    Route route;
    const uint n = r.u32();
    route.points = new vec3[n];
    foreach (ref p; route.points)
        p = readVec(r);
    const uint m = r.u32();
    route.arc = new float[m];
    foreach (ref s; route.arc)
        s = r.f32();
    route.baseS = r.f32();
    route.nextSegment = r.u32();
    route.tailHeading = readVec(r);
    route.cursor = r.u32();
    return route;
}

private void putWorld(ref ubyte[] bytes, const WorldSnapshot w)
{
    putU32(bytes, w.formatVersion);
    putBody(bytes, w.master);
    bytes ~= cast(ubyte) w.hasSteer;
    if (w.hasSteer)
        putBody(bytes, w.steer);
    putU32(bytes, cast(uint) w.wheels.length);
    foreach (wheel; w.wheels)
        putBody(bytes, wheel);
    putF32(bytes, w.steerTargetYaw);
    bytes ~= cast(ubyte) w.autoSteer;
    putF64(bytes, w.stallTime);
    putF64(bytes, w.forwardTravel);
    putF64(bytes, w.time);
    putF64(bytes, w.progress);
    putF32(bytes, w.lastThrottle);
    bytes ~= cast(ubyte) w.hasTerrain;
    if (w.hasTerrain)
        putTerrainConfig(bytes, w.terrainConfig);
    bytes ~= cast(ubyte) w.hasTerrainWindow;
    putU32(bytes, cast(uint) w.groundTx);
    putU32(bytes, cast(uint) w.groundTy);
    putRoute(bytes, w.route);
}

private WorldSnapshot readWorld(ref Reader r)
{
    WorldSnapshot w;
    w.formatVersion = r.u32();
    enforce(w.formatVersion == worldStateVersion,
        "версия снимка мира в файле не поддерживается");
    w.master = readBody(r);
    w.hasSteer = r.u8() != 0;
    if (w.hasSteer)
        w.steer = readBody(r);
    const uint n = r.u32();
    w.wheels = new BodySnapshot[n];
    foreach (ref wheel; w.wheels)
        wheel = readBody(r);
    w.steerTargetYaw = r.f32();
    w.autoSteer = r.u8() != 0;
    w.stallTime = r.f64();
    w.forwardTravel = r.f64();
    w.time = r.f64();
    w.progress = r.f64();
    w.lastThrottle = r.f32();
    w.hasTerrain = r.u8() != 0;
    if (w.hasTerrain)
        w.terrainConfig = readTerrainConfig(r);
    w.hasTerrainWindow = r.u8() != 0;
    w.groundTx = cast(int) r.u32();
    w.groundTy = cast(int) r.u32();
    w.route = readRoute(r);
    w.hasEngineSnapshot = false;
    w.engineSnapshot = null;
    return w;
}

/// Проверить сохранённый каркас повторным выращиванием из генома.
bool verifyByRegrow(const SavedBuggy saved, out string why)
{
    const grown = develop(saved.chromosome);
    if (grown.isNull)
    {
        why = "геном не вырастает в каркас";
        return false;
    }
    if (frameFingerprint(grown.get) != saved.frameHash)
    {
        why = "каркас разошёлся с сохранённым: " ~ frameMismatch(grown.get, saved.frame);
        return false;
    }
    why = null;
    return true;
}

/// Допуск сравнения: отпечаток считается по значениям, квантованным шагом 1e-5.
private enum float frameCompareEps = 1e-5f;

/// Показать, чем выращенный каркас отличается от сохранённого. Первые
/// несколько отличий по каждой категории, чтобы сообщение осталось читаемым.
private string frameMismatch(const Frame grown, const Frame saved)
{
    string[] parts;
    if (grown.nodes.length != saved.nodes.length)
        parts ~= format("узлов %d вместо %d", saved.nodes.length, grown.nodes.length);
    if (grown.beams.length != saved.beams.length)
        parts ~= format("балок %d вместо %d", saved.beams.length, grown.beams.length);
    if (grown.anchors.length != saved.anchors.length)
        parts ~= format("якорей %d вместо %d", saved.anchors.length, grown.anchors.length);

    size_t shown;
    foreach (i; 0 .. min(grown.nodes.length, saved.nodes.length))
    {
        if (shown >= 4)
            break;
        const vec3 a = grown.nodes[i].pos;
        const vec3 b = saved.nodes[i].pos;
        if (abs(a.x - b.x) > frameCompareEps || abs(a.y - b.y) > frameCompareEps
            || abs(a.z - b.z) > frameCompareEps)
        {
            parts ~= format("узел %d (%.4f,%.4f,%.4f) вместо (%.4f,%.4f,%.4f)",
                i, b.x, b.y, b.z, a.x, a.y, a.z);
            ++shown;
        }
    }

    shown = 0;
    foreach (i; 0 .. min(grown.beams.length, saved.beams.length))
    {
        if (shown >= 4)
            break;
        auto g = cast(Beam) grown.beams[i];
        auto s = cast(Beam) saved.beams[i];
        if (grown.beams[i].a != saved.beams[i].a
            || grown.beams[i].b != saved.beams[i].b
            || (g is null) != (s is null)
            || (g !is null && (abs(g.radius - s.radius) > frameCompareEps
                || g.kind != s.kind)))
        {
            parts ~= format("балка %d %d-%d вместо %d-%d", i,
                grown.beams[i].a, grown.beams[i].b,
                saved.beams[i].a, saved.beams[i].b);
            ++shown;
        }
    }

    shown = 0;
    foreach (i; 0 .. min(grown.anchors.length, saved.anchors.length))
    {
        if (shown >= 4)
            break;
        const auto g = grown.anchors[i];
        const auto s = saved.anchors[i];
        if (g.node != s.node || g.kind != s.kind
            || abs(g.radius - s.radius) > frameCompareEps)
        {
            parts ~= format("якорь %d: узел %d вместо %d", i, s.node, g.node);
            ++shown;
        }
    }

    if (abs(grown.motorPower - saved.motorPower) > frameCompareEps)
        parts ~= format("мощность %.4f вместо %.4f",
            saved.motorPower, grown.motorPower);
    if (grown.joints.length != saved.joints.length)
        parts ~= format("шарниров %d вместо %d",
            saved.joints.length, grown.joints.length);
    else foreach (i, g; grown.joints)
    {
        const auto t = saved.joints[i];
        if (g.type != t.type || g.pivot != t.pivot
            || g.childNodes != t.childNodes
            || abs(g.minAngle - t.minAngle) > frameCompareEps
            || abs(g.maxAngle - t.maxAngle) > frameCompareEps
            || abs(g.stiffness - t.stiffness) > frameCompareEps
            || abs(g.damping - t.damping) > frameCompareEps
            || (g.axis - t.axis).length > frameCompareEps)
            parts ~= format("шарнир %d не совпал", i);
    }
    return parts.join("; ");
}

/// Отпечаток каркаса по квантованным значениям: сравнивает сохранённый и
/// свежевыращенный каркас, не ловя шум libm.
private ulong frameFingerprint(const Frame frame)
{
    const bytes = serializeFrameQuantized(frame);
    ulong h = 1469598103934665603UL;
    foreach (c; bytes)
    {
        h ^= c;
        h *= 1099511628211UL;
    }
    return h;
}

private ubyte[] serializeFrame(const Frame frame)
{
    ubyte[] bytes;
    putU32(bytes, cast(uint) frame.nodes.length);
    foreach (n; frame.nodes)
    {
        putF32(bytes, n.pos.x);
        putF32(bytes, n.pos.y);
        putF32(bytes, n.pos.z);
    }
    putU32(bytes, cast(uint) frame.beams.length);
    foreach (b; frame.beams)
    {
        const beam = cast(Beam) b;
        putU32(bytes, cast(uint) b.a);
        putU32(bytes, cast(uint) b.b);
        bytes ~= cast(ubyte) (beam !is null);
        putF32(bytes, beam is null ? 0.0f : beam.radius);
        bytes ~= cast(ubyte) (beam is null ? 0 : beam.kind);
    }
    putU32(bytes, cast(uint) frame.anchors.length);
    foreach (a; frame.anchors)
    {
        putU32(bytes, cast(uint) a.node);
        bytes ~= cast(ubyte) a.kind;
        putF32(bytes, a.radius);
    }
    putF32(bytes, frame.motorPower);
    putU32(bytes, cast(uint) frame.joints.length);
    foreach (j; frame.joints)
    {
        bytes ~= cast(ubyte) j.type;
        putU32(bytes, cast(uint) j.pivot);
        putF32(bytes, j.axis.x);
        putF32(bytes, j.axis.y);
        putF32(bytes, j.axis.z);
        putF32(bytes, j.minAngle);
        putF32(bytes, j.maxAngle);
        putF32(bytes, j.stiffness);
        putF32(bytes, j.damping);
        putU32(bytes, cast(uint) j.childNodes.length);
        foreach (n; j.childNodes)
            putU32(bytes, cast(uint) n);
    }
    return bytes;
}

private ubyte[] serializeFrameQuantized(const Frame frame)
{
    ubyte[] bytes;
    putU32(bytes, cast(uint) frame.nodes.length);
    foreach (n; frame.nodes)
    {
        putQuantized(bytes, n.pos.x);
        putQuantized(bytes, n.pos.y);
        putQuantized(bytes, n.pos.z);
    }
    putU32(bytes, cast(uint) frame.beams.length);
    foreach (b; frame.beams)
    {
        const beam = cast(Beam) b;
        putU32(bytes, cast(uint) b.a);
        putU32(bytes, cast(uint) b.b);
        bytes ~= cast(ubyte) (beam !is null);
        putQuantized(bytes, beam is null ? 0.0f : beam.radius);
        bytes ~= cast(ubyte) (beam is null ? 0 : beam.kind);
    }
    putU32(bytes, cast(uint) frame.anchors.length);
    foreach (a; frame.anchors)
    {
        putU32(bytes, cast(uint) a.node);
        bytes ~= cast(ubyte) a.kind;
        putQuantized(bytes, a.radius);
    }
    putQuantized(bytes, frame.motorPower);
    putU32(bytes, cast(uint) frame.joints.length);
    foreach (j; frame.joints)
    {
        bytes ~= cast(ubyte) j.type;
        putU32(bytes, cast(uint) j.pivot);
        putQuantized(bytes, j.axis.x);
        putQuantized(bytes, j.axis.y);
        putQuantized(bytes, j.axis.z);
        putQuantized(bytes, j.minAngle);
        putQuantized(bytes, j.maxAngle);
        putQuantized(bytes, j.stiffness);
        putQuantized(bytes, j.damping);
        putU32(bytes, cast(uint) j.childNodes.length);
        foreach (n; j.childNodes)
            putU32(bytes, cast(uint) n);
    }
    return bytes;
}

private void putQuantized(ref ubyte[] bytes, float value)
{
    putU32(bytes, cast(uint) cast(int) round(value * 100000.0f));
}

private void putMagic(ref ubyte[] bytes)
{
    bytes ~= cast(ubyte) 'G';
    bytes ~= cast(ubyte) 'C';
    bytes ~= cast(ubyte) 'A';
    bytes ~= cast(ubyte) 'R';
}

private void putU32(ref ubyte[] bytes, uint v)
{
    bytes ~= cast(ubyte) (v & 0xFF);
    bytes ~= cast(ubyte) ((v >> 8) & 0xFF);
    bytes ~= cast(ubyte) ((v >> 16) & 0xFF);
    bytes ~= cast(ubyte) ((v >> 24) & 0xFF);
}

private void putU64(ref ubyte[] bytes, ulong v)
{
    putU32(bytes, cast(uint) (v & 0xFFFFFFFF));
    putU32(bytes, cast(uint) (v >> 32));
}

private void putF32(ref ubyte[] bytes, float v)
{
    union Bits
    {
        float f;
        uint u;
    }
    Bits bits;
    bits.f = v;
    putU32(bytes, bits.u);
}

private void putF64(ref ubyte[] bytes, double v)
{
    union Bits
    {
        double f;
        ulong u;
    }
    Bits bits;
    bits.f = v;
    putU64(bytes, bits.u);
}

private struct Reader
{
    const(ubyte)[] data;
    size_t pos;

    ubyte u8()
    {
        enforce(pos < data.length, "файл обрезан");
        return cast(ubyte) data[pos++];
    }

    uint u32()
    {
        enforce(pos + 4 <= data.length, "файл обрезан");
        const uint v = cast(uint) data[pos]
            | (cast(uint) data[pos + 1] << 8)
            | (cast(uint) data[pos + 2] << 16)
            | (cast(uint) data[pos + 3] << 24);
        pos += 4;
        return v;
    }

    ulong u64()
    {
        const ulong lo = u32();
        const ulong hi = u32();
        return lo | (hi << 32);
    }

    float f32()
    {
        union Bits
        {
            float f;
            uint u;
        }
        Bits bits;
        bits.u = u32();
        return bits.f;
    }

    double f64()
    {
        union Bits
        {
            double f;
            ulong u;
        }
        Bits bits;
        bits.u = u64();
        return bits.f;
    }

    void expectEnd()
    {
        enforce(pos == data.length, "лишние байты в файле");
    }
}

/// Сохранённое поколение: особи с геномами, каркасами и фитнесом.
struct SavedGeneration
{
    Individual[] individuals;
    size_t generation;
    double simulateSeconds;
}

/// Записать всё поколение. Каркасы хранятся как есть, без перевыращивания.
void saveGeneration(string path, const Individual[] pop,
    size_t generation, double seconds)
{
    const ulong fingerprint = growthFingerprint;
    ubyte[] bytes;
    putU32(bytes, generationFileMagic);
    putU32(bytes, generationFileVersion);
    putU32(bytes, chromosomeVersion);
    putU32(bytes, growthGrammarVersion);
    putU32(bytes, frameVersion);
    putU32(bytes, cast(uint) speciesGeneCount);
    putU32(bytes, cast(uint) segmentGeneCount);
    putU64(bytes, fingerprint);
    putU64(bytes, cast(ulong) generation);
    putF64(bytes, seconds);
    putU32(bytes, cast(uint) pop.length);
    foreach (e; pop)
    {
        enforce(!e.frame.isNull, "поколение: у особи нет каркаса");
        putChromosome(bytes, e.chromosome);
        bytes ~= serializeFrame(e.frame.get);
        putF32(bytes, e.fitness);
    }
    write(path, bytes);
}

/// Прочитать поколение; проверяет версии, отпечаток кода роста и гены.
SavedGeneration loadGeneration(string path)
{
    auto raw = cast(ubyte[]) read(path);
    Reader r = Reader(raw);
    enforce(r.u32() == generationFileMagic, "это не файл поколения");
    enforce(r.u32() == generationFileVersion,
        "версия файла поколения не поддерживается");
    enforce(r.u32() == chromosomeVersion, "версия генома не поддерживается");
    enforce(r.u32() == growthGrammarVersion,
        "версия грамматики не поддерживается");
    enforce(r.u32() == frameVersion, "версия каркаса не поддерживается");
    enforce(r.u32() == speciesGeneCount && r.u32() == segmentGeneCount,
        "раскладка генов не совпадает с текущей");
    enforce(r.u64() == growthFingerprint,
        "код выращивания багги изменился - файл из другой версии программы");
    import std.stdio : writeln;
    SavedGeneration outGen;
    outGen.generation = cast(size_t) r.u64();
    outGen.simulateSeconds = r.f64();
    const uint count = r.u32();
    enforce(count <= 1000, "негодное число особей в поколении");
    outGen.individuals.length = count;
    foreach (ref e; outGen.individuals)
    {
        e.chromosome = readChromosome(r);
        e.frame = Nullable!Frame(readFrame(r));
        e.fitness = r.f32();
        const why = chromosomeError(e.chromosome);
        enforce(why is null, "геном: " ~ why);
        const frameWhy = frameError(e.frame.get);
        enforce(frameWhy is null, "каркас: " ~ frameWhy);
    }
    r.expectEnd();
    return outGen;
}

private void putChromosome(ref ubyte[] bytes, const Chromosome c)
{
    static foreach (i; 0 .. speciesGeneCount)
        putF32(bytes, c.species.tupleof[i]);
    putU32(bytes, cast(uint) c.segments.length);
    foreach (seg; c.segments)
        static foreach (i; 0 .. segmentGeneCount)
            putF32(bytes, seg.tupleof[i]);
}

private Chromosome readChromosome(ref Reader r)
{
    Chromosome c;
    static foreach (i; 0 .. speciesGeneCount)
        c.species.tupleof[i] = r.f32();
    const uint phases = r.u32();
    import std.stdio : writeln;
    enforce(phases <= maxSegments, "негодное число фаз в геноме");
    c.segments = new SegmentGenes[phases];
    foreach (ref seg; c.segments)
        static foreach (i; 0 .. segmentGeneCount)
            seg.tupleof[i] = r.f32();
    return c;
}

private Frame readFrame(ref Reader r)
{
    Frame f;
    const uint nodeCount = r.u32();
    enforce(nodeCount <= 10000, "негодное число узлов каркаса");
    f.nodes.length = nodeCount;
    foreach (ref n; f.nodes)
        n.pos = vec3(r.f32(), r.f32(), r.f32());
    const uint beamCount = r.u32();
    enforce(beamCount <= 10000, "негодное число балок каркаса");
    f.beams.length = beamCount;
    foreach (i; 0 .. beamCount)
    {
        const uint a = r.u32();
        const uint b = r.u32();
        const ubyte isBeam = r.u8();
        const float radius = r.f32();
        const ubyte kind = r.u8();
        enforce(isBeam <= 1, "флаг балки негоден");
        f.beams[i] = isBeam
            ? cast(EphemeralBeam) new Beam(a, b, radius, cast(BeamKind) kind)
            : new EphemeralBeam(a, b);
    }
    const uint anchorCount = r.u32();
    enforce(anchorCount <= 10000, "негодное число колёс каркаса");
    f.anchors.length = anchorCount;
    foreach (ref a; f.anchors)
    {
        a.node = r.u32();
        a.kind = cast(AnchorKind) r.u8();
        a.radius = r.f32();
    }
    f.motorPower = r.f32();
    const uint jointCount = r.u32();
    enforce(jointCount <= 64, "слишком много шарниров в каркасе");
    f.joints.length = jointCount;
    foreach (ref j; f.joints)
    {
        j.type = cast(JointType) r.u8();
        j.pivot = r.u32();
        j.axis = vec3(r.f32(), r.f32(), r.f32());
        j.minAngle = r.f32();
        j.maxAngle = r.f32();
        j.stiffness = r.f32();
        j.damping = r.f32();
        const uint cn = r.u32();
        enforce(cn <= f.nodes.length, "негодное число узлов дочернего тела");
        j.childNodes.length = cn;
        foreach (k; 0 .. cn)
            j.childNodes[k] = r.u32();
    }
    return f;
}

unittest
{
    import std.exception : assertThrown;
    import std.file : exists, read, remove, write;
    import genetics.growth : develop;
    import genetics.initial_data : startChromosome;

    const chromosome = startChromosome();
    const grown = develop(chromosome);
    assert(!grown.isNull, "основатель должен вырасти");
    const Frame frame = grown.get;

    enum string path = "/tmp/opencode/buggy-persistence.gcar";
    scope (exit)
        if (exists(path))
            remove(path);

    saveBuggy(path, chromosome, frame);
    const loaded = loadBuggy(path);
    assert(alleles(loaded.chromosome) == alleles(chromosome),
        "геном не пережил файл");
    assert(loaded.frame.nodes.length == frame.nodes.length,
        "каркас не пережил файл");
    assert(frameFingerprint(loaded.frame) == frameFingerprint(frame),
        "отпечаток каркаса изменился");

    string why;
    assert(verifyByRegrow(loaded, why), why);

    // Порча файла ловится, а не отдаёт половину каркаса.
    auto raw = cast(ubyte[]) read(path);
    raw[4] ^= 0xFF;
    write(path, raw);
    assertThrown!Exception(loadBuggy(path));

    // Геном вне границ не сохраняется.
    Chromosome bad = startChromosome();
    bad.species.beamRadius = 1.0f;
    assertThrown!Exception(saveBuggy(path, bad, frame));
}

unittest
{
    import std.file : exists, remove;
    import std.random : Random;
    import std.typecons : Nullable;
    import genetics.growth : develop;
    import genetics.initial_data : startChromosome;
    import genetics.selection : EvolutionConfig;
    import genetics.generation : tryCreateViableMutant;

    enum string path = "/tmp/opencode/buggy-evolution.gcar";
    scope (exit)
        if (exists(path))
            remove(path);

    const chromosome = startChromosome();
    const grown = develop(chromosome);
    assert(!grown.isNull);
    saveBuggy(path, chromosome, grown.get);
    auto loaded = loadBuggy(path);

    auto rnd = Random(42);
    auto child = tryCreateViableMutant(loaded.chromosome,
        EvolutionConfig.init, rnd, Nullable!Frame(loaded.frame));
    assert(!child.frame.isNull, "загруженный багги должен давать потомство");
}

unittest
{
    import std.exception : assertThrown;
    import std.file : exists, read, remove, write;
    import genetics.growth : develop;
    import genetics.initial_data : startChromosome;

    enum string path = "/tmp/opencode/buggy-fingerprint.gcar";
    scope (exit)
        if (exists(path))
            remove(path);

    const chromosome = startChromosome();
    const grown = develop(chromosome);
    assert(!grown.isNull);
    saveBuggy(path, chromosome, grown.get);
    assert(loadBuggy(path).grammarVersion == growthGrammarVersion);

    // Хэш кода выращивания лежит сразу после хэша каркаса: 4+4+4+4+4+4+4+4+8 = 40.
    auto raw = cast(ubyte[]) read(path);
    raw[40] ^= 0xFF;
    write(path, raw);
    assertThrown!Exception(loadBuggy(path));
}

unittest
{
    import genetics.growth : develop;
    import genetics.initial_data : startChromosome;

    auto chromosome = startChromosome();
    auto grown = develop(chromosome);
    assert(!grown.isNull);
    Frame other = grown.get;
    other.motorPower *= 2.0f;

    SavedBuggy saved = SavedBuggy(chromosome, other,
        growthGrammarVersion, frameFingerprint(other));
    string why;
    assert(!verifyByRegrow(saved, why), "чужой каркас не должен проходить проверку");
    assert(why.length, "причина расхождения должна быть заполнена");
    assert(canFind(why, "мощность"), "причина должна называть конкретное поле: " ~ why);
}

unittest
{
    import std.file : exists, remove;
    import std.random : Random;
    import genetics.growth : develop;
    import genetics.initial_data : startChromosome;
    import genetics.selection : EvolutionConfig;
    import genetics.generation : tryCreateViableMutant;

    enum string path = "/tmp/opencode/buggy-lineage.gcar";
    scope (exit)
        if (exists(path))
            remove(path);

    auto original = startChromosome();
    auto grown = develop(original);
    assert(!grown.isNull);
    saveBuggy(path, original, grown.get);
    auto loaded = loadBuggy(path);

    // Каркас из файла совпадает с выращенным из того же генома.
    auto regrown = develop(loaded.chromosome);
    assert(!regrown.isNull);
    assert(frameFingerprint(regrown.get) == frameFingerprint(loaded.frame),
        "каркас после загрузки отличается от выращенного");

    // Линия потомков с одинаковым seed совпадает: загрузка не меняет эволюцию.
    foreach (seed; [1u, 7u, 42u])
    {
        auto rndOriginal = Random(seed);
        auto rndLoaded = Random(seed);
        foreach (_; 0 .. 5)
        {
            auto childOriginal = tryCreateViableMutant(original,
                EvolutionConfig.init, rndOriginal);
            auto childLoaded = tryCreateViableMutant(loaded.chromosome,
                EvolutionConfig.init, rndLoaded);
            assert(childOriginal.frame.isNull == childLoaded.frame.isNull,
                "потомок после загрузки иначе вырастает");
            if (!childLoaded.frame.isNull)
                assert(frameFingerprint(childOriginal.frame.get)
                    == frameFingerprint(childLoaded.frame.get),
                    "потомок после загрузки отличается каркасом");
            original = childOriginal.chromosome;
            loaded.chromosome = childLoaded.chromosome;
        }
    }
}

unittest
{
    import std.file : exists, remove;
    import genetics.growth : develop;
    import genetics.initial_data : startChromosome;
    import physics_world.car : Buggy, BuggyPhysics;
    import physics_world.physics : placedFrame;
    import physics_world.terrain : sharedTerrain;

    enum string path = "/tmp/opencode/scene-roundtrip.gcar";
    scope (exit)
        if (exists(path))
            remove(path);

    auto chromosome = startChromosome();
    auto grown = develop(chromosome);
    assert(!grown.isNull);
    Frame frame = grown.get;

    auto physics = new BuggyPhysics(new Buggy(placedFrame(frame)),
        sharedTerrain());
    scope (exit) physics.dispose();
    physics.settle(1.0 / 60.0, 30);
    const auto world = physics.saveState();

    SceneCamera camera;
    camera.target = vec3(1.0f, -2.0f, 3.0f);
    camera.rotation = vec3(15.0f, -30.0f, 0.0f);
    camera.distance = 17.5f;

    auto saved = SavedBuggy(chromosome, frame, growthGrammarVersion,
        frameFingerprint(frame));
    saveRun(path, saved, world, 12.5, 3.0, 0.2f, true, camera);
    const auto loaded = loadRun(path);

    assert(loaded.world.wheels.length == world.wheels.length,
        "число колёс сцены не совпало");
    assert(loaded.world.master.position == world.master.position,
        "положение мастера не пережило файл");
    assert(loaded.world.route.points == world.route.points,
        "маршрут сцены не пережил файл");
    assert(loaded.world.time == world.time, "время сцены не пережило файл");
    assert(loaded.farthest == 12.5 && loaded.passedStart,
        "прогресс заезда не пережил файл");
    assert(loaded.camera.target == camera.target
        && loaded.camera.distance == camera.distance,
        "камера не пережила файл");
    assert(frameFingerprint(loaded.buggy.frame) == saved.frameHash,
        "каркас сцены не пережил файл");
}

unittest
{
    import std.file : remove;

    Frame f;
    f.nodes ~= Node(vec3(0.0f, 0.0f, 0.5f));
    f.nodes ~= Node(vec3(0.6f, 0.0f, 0.3f));
    f.nodes ~= Node(vec3(-0.6f, 0.0f, 0.3f));
    f.beams ~= new Beam(1, 2);
    f.beams ~= new Beam(0, 1);
    f.anchors ~= Anchor(1, AnchorKind.motorWheel);
    f.anchors ~= Anchor(2, AnchorKind.wheel);
    f.motorPower = 100.0f;

    Individual[] pop = [
        Individual(Chromosome.init, Nullable!Frame(f), 0.42f),
        Individual(Chromosome.init, Nullable!Frame(f), 0.17f),
    ];
    const path = "/var/tmp/opencode/gen_roundtrip.gcar";
    saveGeneration(path, pop, 7, 15.0);
    const auto loaded = loadGeneration(path);
    assert(loaded.generation == 7 && loaded.simulateSeconds == 15.0);
    assert(loaded.individuals.length == 2);
    assert(loaded.individuals[0].fitness == 0.42f);
    assert(loaded.individuals[1].fitness == 0.17f);
    assert(frameFingerprint(loaded.individuals[0].frame.get)
        == frameFingerprint(f));
    remove(path);
}
