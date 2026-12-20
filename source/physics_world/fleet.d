module physics_world.fleet;

import frame.frame : origin;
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
    private TerrainWorld terrain_;
    private BuggyPhysics[] cars_;
    private bool released_;

    this(const Buggy[] buggies, TerrainSurface terrain)
    {
        world_ = acquireWorld();
        terrain_ = new TerrainWorld(world_, terrain, terrain.config);
        terrain_.updateAround(origin);
        foreach (i, buggy; buggies)
        {
            auto car = new BuggyPhysics(buggy, world_, terrain_, terrain);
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
        if (terrain_ !is null && cars_.length)
            terrain_.updateAround(cars_[0].wheelFocus());
    }

    void release()
    {
        if (released_)
            return;
        released_ = true;
        foreach (c; cars_)
            c.dispose();
        cars_ = null;
        if (terrain_ !is null)
        {
            terrain_.dispose();
            terrain_ = null;
        }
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
    foreach (_; 0 .. 120)
        fleet.step(1.0 / 120.0, gas[]);

    foreach (i; 0 .. fleet.length)
    {
        const p = fleet.car(i).wheelFocus();
        assert(p.x == p.x && p.y == p.y && p.z == p.z,
            "катастрофа в батче: позиция не конечна");
    }
}
