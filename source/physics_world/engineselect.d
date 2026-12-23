/**
 * Выбор физического движка.
 *
 * Модель машины не знает про движки: она просит `createPhysWorld` и получает
 * `PhysWorld`. Кто за этим стоит - Newton, Jolt или Box3D - решает здесь, один
 * раз на процесс, до того как вьюер и генетический драйвер создадут первые миры.
 *
 * Выбор приходит из командной строки (`--engine jolt|newton|box3d|physx`) и разбирается
 * ДО старта dagon: dagon свои аргументы командной строки не разбирает, но
 * лишний флаг в `args` вьюеру лучше не отдавать.
 */
module physics_world.engineselect;

import std.algorithm : startsWith;
import std.array : array;
import std.exception : enforce;

import physics_world.engine;
import physics_world.engine_box3d;
import physics_world.engine_jolt;
import physics_world.engine_newton;
import physics_world.engine_physx;

/// Выбранный движок. Читается после `selectEngine`; до него — `jolt`: Jolt
/// выбран движком по умолчанию.
version (unittest)
private __gshared PhysicsEngine selected_ = PhysicsEngine.jolt;
else
private __gshared PhysicsEngine selected_ = PhysicsEngine.physx;

/// Движок назвали в командной строке — тогда своё мнение не навязываем.
private __gshared bool chosen_;

/// Материалы и мотор шарнира теперь совпадают с Jolt; коэффициент
/// компенсирует только разницу солверов PhysX и Jolt на одном и том же заезде.
enum float physXDriveScale = 1.2f;

enum PhysicsEngine
{
    newton,
    jolt,
    box3d,
    physx,
    mjwarp,
}

/// Имя движка для вывода и разбора командной строки.
string engineName(PhysicsEngine e) @property
{
    final switch (e)
    {
        case PhysicsEngine.newton: return "newton";
        case PhysicsEngine.jolt: return "jolt";
        case PhysicsEngine.box3d: return "box3d";
        case PhysicsEngine.physx: return "physx";
        case PhysicsEngine.mjwarp: return "mjwarp";
    }
}

PhysicsEngine selectedEngine() @property
{
    return selected_;
}

/// Разобрать `--engine <имя>` (или `--engine=<имя>`) и вернуть args без
/// разобранного флага: лишние аргументы вьюеру dagon передавать не нужно.
/// Неизвестное имя — исключение, а не молчаливый откат: иначе прогон, который
/// просили вести на Jolt, тихо уехал бы на Newton.
string[] selectEngine(string[] args)
{
    size_t i;
    for (; i < args.length; ++i)
    {
        const string arg = args[i];
        string name;
        string[] tail;
        if (arg == "--engine" || arg == "-engine")
        {
            enforce(i + 1 < args.length, "--engine без имени движка");
            name = args[i + 1];
            tail = args[(i + 2) .. $];   // вырезаем и флаг, и имя
        }
        else if (arg.startsWith("--engine="))
        {
            name = arg["--engine=".length .. $];
            tail = args[(i + 1) .. $];   // вырезаем только флаг
        }
        else
            continue;
        enforce(name == "jolt" || name == "newton" || name == "box3d"
            || name == "physx" || name == "mjwarp",
            "неизвестный движок: " ~ name
            ~ " (доступны jolt, newton, box3d, physx, mjwarp)");
        switch (name)
        {
            case "jolt": selected_ = PhysicsEngine.jolt; break;
            case "newton": selected_ = PhysicsEngine.newton; break;
            case "box3d": selected_ = PhysicsEngine.box3d; break;
            case "physx": selected_ = PhysicsEngine.physx; break;
            case "mjwarp": selected_ = PhysicsEngine.mjwarp; break;
            default: assert(false);
        }
        chosen_ = true;
        return (args[0 .. i] ~ tail).array;
    }
    return args;
}

/**
 * Движок по умолчанию - PhysX 5 GPU; остальные доступны явным `--engine`.
 */
void defaultEngine(PhysicsEngine e)
{
    if (!chosen_)
        selected_ = e;
}

/// Имя выбранного движка: для вывода в прологе прогона.
string selectedEngineName() @property
{
    return engineName(selected_);
}

/// Мир выбранного движка — единственное место в коде, где бэкенд выбирается.
PhysWorld createPhysWorld()
{
    final switch (selected_)
    {
        case PhysicsEngine.newton:
            return physics_world.engine_newton.createPhysWorld();
        case PhysicsEngine.jolt:
            return physics_world.engine_jolt.createPhysWorld();
        case PhysicsEngine.box3d:
            return physics_world.engine_box3d.createPhysWorld();
        case PhysicsEngine.physx:
            try
                return new PhysXWorld();
            catch (Exception e)
            {
                import std.stdio : writefln;
                writefln("physx GPU недоступен (%s), откат на jolt", e.msg);
                return new JoltPhysWorld();
            }
        case PhysicsEngine.mjwarp:
            throw new Exception("mjwarp работает только в пакетном прогоне отбора");
    }
}

/// Замок движка на время заезда. У Jolt миры из разных потоков портят друг
/// друга, поэтому заезд идёт под замком; у Newton и Box3D своего общего
/// состояния нет, и там возвращается null: заезды идут параллельно.
Object simLock() @property
{
    return selected_ == PhysicsEngine.jolt ? joltLock : null;
}
