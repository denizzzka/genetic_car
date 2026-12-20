module physics_world.fleet;
import dlib.math.vector : vec3;

import frame.frame : origin, frameRight = right;
import physics_world.car : Buggy, BuggyPhysics;
import physics_world.engine : PhysWorld;
import physics_world.terrain : TerrainSurface;
import physics_world.terrainworld : TerrainWorld;
import physics_world.worldpool : acquireWorld, releaseWorld;

/**
 * Несколько машин в одной сцене PhysX с общей землёй.
 *
 * Тайлы рельефа общие для всего поколения, поэтому окно земли строится один
 * раз. Машины разведены по группам столкновений: земля (группа 0) контактирует
 * со всеми, а машины друг друга не видят. Один simulate обслуживает всех.
 */
final class BuggyFleet
{
    private PhysWorld world_;
    private TerrainWorld[] terrains_;
    private BuggyPhysics[] cars_;
    private bool released_;

    this(const Buggy[] buggies, TerrainSurface terrain)
    {
        world_ = acquireWorld();
        // Разведение по высоте: 1 км на особь. Курсы не пересекаются, рельеф
        // у всех один и тот же, копия просто сдвинута по Z - геометрия общая.
        const float laneSpacing = 1000.0f;
        // Сначала все окна земли: при создании heightfield движок поднимает
        // тела, оказавшиеся под поверхностью. Если строить окна по очереди с
        // машинами, каждое новое окно тащило бы предыдущие машины к себе.
        foreach (i; 0 .. buggies.length)
        {
            const vec3 shift = vec3(0.0f, 0.0f, cast(float) i * laneSpacing);
            auto tw = new TerrainWorld(world_, terrain, terrain.config);
            tw.windowRadius(2);
            tw.shiftOrigin(shift);
            tw.updateAround(origin);
            terrains_ ~= tw;
        }
        foreach (i, buggy; buggies)
        {
            const vec3 shift = vec3(0.0f, 0.0f, cast(float) i * laneSpacing);
            auto car = new BuggyPhysics(buggy, world_, terrains_[i], terrain,
                shift);
            car.setCollisionGroup(cast(uint)(i + 1));
            cars_ ~= car;
        }
    }

    @property size_t length() const { return cars_.length; }

    BuggyPhysics car(size_t i) { return cars_[i]; }

    /// Один шаг для всего батча: управление по каждой машине, затем один шаг
    /// мира и чтение состояний всех машин.
    void step(double dt, const(float)[] throttles)
    {
        foreach (i, c; cars_)
            c.control(dt, throttles[i]);
        world_.step(dt);
        foreach (c; cars_)
            c.afterStep(dt);

    }

    void release()
    {
        if (released_)
            return;
        released_ = true;
        foreach (c; cars_)
            c.dispose();
        cars_ = null;
        foreach (tw; terrains_)
            tw.dispose();
        terrains_ = null;
        if (world_ !is null)
        {
            releaseWorld(world_);
            world_ = null;
        }
    }

    ~this()
    {
        release();
    }
}

unittest
{
    import genetics.growth : develop;
    import genetics.initial_data : startChromosome;
    import physics_world.car : Buggy;
    import physics_world.physics : placedFrame;
    import physics_world.terrain : sharedTerrain;

    const grown = develop(startChromosome());
    assert(!grown.isNull);
    Buggy[] buggies;
    buggies ~= new Buggy(placedFrame(grown.get));
    buggies ~= new Buggy(placedFrame(grown.get));

    auto fleet = new BuggyFleet(buggies, sharedTerrain());
    scope (exit) fleet.release();
    assert(fleet.length == 2);
    float[2] gas = [1.0f, 1.0f];
    fleet.step(1.0 / 120.0, gas[]);
    foreach (i; 0 .. fleet.length)
    {
        const p = fleet.car(i).wheelFocus();
        assert(p.x == p.x && p.y == p.y && p.z == p.z,
            "позиция в батче не конечна");
    }
}
