module physics_world.gpu_run;

import std.stdio : writefln;

import dlib.math.vector : vec3;

import frame.frame : Frame;
import genetics.fitness : PhysicsResult, physicsNominalSpeed;
import physics_world.car : Buggy;
import physics_world.gpubatch : GpuBatch;
import physics_world.physics : RunOutcome, baseThrottle;

/**
 * GPU-прототип: все багги поколения идут в одной сцене PhysX 5.
 * Тело заменяет шасси с приводом, рельеф - плоскость. Это замер пропускной
 * способности, а не замена полного заезда: балки, колёса и шарниры пока не
 * представлены, поэтому фитнес несравним с CPU-движком.
 */
void runPhysicsGpu(const Buggy[] buggies, double seconds, PhysicsResult[] runs)
{
    const size_t n = buggies.length;
    assert(runs.length == n);
    if (n == 0)
        return;

    const uint count = cast(uint)n;
    auto batch = GpuBatch(count, 8.0f);
    const float dt = 1.0f / 60.0f;
    const size_t steps = cast(size_t)(seconds / dt);

    auto fx = new float[count];
    auto fz = new float[count];
    auto pos = new float[count * 3];
    auto start = new float[count * 3];
    foreach (i, buggy; buggies)
    {
        fx[i] = 0.0f;
        fz[i] = buggy.frame.motorPower * baseThrottle;
    }

    batch.read(start);
    foreach (_; 0 .. steps)
        batch.step(dt, fx, fz);
    batch.read(pos);

    foreach (i, buggy; buggies)
    {
        PhysicsResult r;
        r.wheels = buggy.frame.anchors.length;
        r.beams = buggy.frame.beams.length;
        const double distance = pos[i * 3 + 2] - start[i * 3 + 2];
        r.distance = distance;
        r.reachTime = seconds;
        r.survived = distance > 0.0;
        r.score = r.survived
            ? cast(float)(distance / (physicsNominalSpeed * seconds))
            : 0.0f;
        r.why = r.survived ? RunOutcome.none : RunOutcome.stalled;
        runs[i] = r;
    }
}
