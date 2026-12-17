module physics_world.gpu_run;

import std.algorithm : max;
import std.stdio : writefln;

import dlib.math.vector : vec3;

import frame.frame : Frame;
import genetics.fitness : PhysicsResult, physicsNominalSpeed;
import physics_world.car : Buggy;
import physics_world.gpubatch : GpuBatch;
import physics_world.physics : RunOutcome, baseThrottle, stallSeconds;
import physics_world.retry : RetryState;

private struct GpuSlot
{
    double time;
    uint slot;
}

/// CPU-зеркало GPU-слотов: RetryState выбирает снимок по времени.
private struct GpuHistory
{
    enum size_t maxSlots = 7;
    alias Value = GpuSlot;

    private GpuSlot[maxSlots] items;
    private size_t count;

    void capture(double time, uint slot)
    {
        if (count == maxSlots)
        {
            foreach (i; 1 .. maxSlots)
                items[i - 1] = items[i];
            --count;
        }
        items[count] = GpuSlot(time, slot);
        ++count;
    }

    GpuSlot* latestBefore(double time)
    {
        foreach_reverse (ref item; items[0 .. count])
            if (item.time < time)
                return &item;
        return null;
    }

    GpuSlot* oldest()
    {
        return count ? &items[0] : null;
    }

    void truncateAfter(double time)
    {
        while (count && items[count - 1].time > time)
            --count;
    }
}

/**
 * GPU-прототип: все багги поколения идут в одной сцене PhysX 5.
 * Тело заменяет шасси с приводом, рельеф - плоскость. Откаты работают по
 * той же политике RetryState: снимок раз в 5 с симуляции лежит в device-буфере,
 * при застое он копируется обратно через setRigidDynamicData.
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
    const double snapshotPeriod = 5.0;

    auto fx = new float[count];
    auto fz = new float[count];
    auto pos = new float[count * 3];
    auto baseline = new float[count * 3];
    auto retries = new RetryState[count];
    auto histories = new GpuHistory[count];
    auto farthest = new double[count];
    auto lastProgress = new double[count];
    auto failed = new bool[count];
    size_t retryCount;

    foreach (i, buggy; buggies)
    {
        fx[i] = 0.0f;
        fz[i] = buggy.frame.motorPower * baseThrottle;
    }
    batch.read(baseline);
    foreach (i; 0 .. count)
    {
        farthest[i] = 0.0;
        lastProgress[i] = 0.0;
    }

    double nextSnapshot = snapshotPeriod;
    foreach (step; 0 .. steps)
    {
        const double time = (step + 1) * dt;
        foreach (i; 0 .. count)
        {
            const float gas = retries[i].throttle(time);
            fz[i] = failed[i] ? 0.0f : buggies[i].frame.motorPower * gas;
        }
        batch.step(dt, fx, fz);

        if (time + 1e-9 < nextSnapshot && step + 1 != steps)
            continue;
        nextSnapshot += snapshotPeriod;

        const uint slot = cast(uint)((cast(uint)(time / snapshotPeriod)) % GpuHistory.maxSlots);
        foreach (i; 0 .. count)
            batch.snapshotBody(slot, cast(uint)i);
        batch.read(pos);

        foreach (i; 0 .. count)
        {
            if (failed[i])
                continue;
            const double advance = pos[i * 3 + 2] - baseline[i * 3 + 2];
            if (advance > farthest[i])
            {
                farthest[i] = advance;
                lastProgress[i] = time;
                if (retries[i].succeeded(time))
                    retries[i].reset();
            }
            histories[i].capture(time, slot);

            if (time - lastProgress[i] <= stallSeconds)
                continue;

            retries[i].beginFailure(RunOutcome.stalled, time);
            GpuSlot* snap;
            double releaseStart, releaseEnd;
            if (!retries[i].select(histories[i], snap, releaseStart, releaseEnd))
            {
                failed[i] = true;
                continue;
            }
            batch.restoreBody(snap.slot, cast(uint)i);
            ++retryCount;
            histories[i].truncateAfter(snap.time);
            batch.read(pos);
            const float z = pos[i * 3 + 2];
            farthest[i] = 0.0;
            lastProgress[i] = snap.time;
            baseline[i * 3 + 2] = z;
        }
    }

    if (retryCount)
        writefln("physx GPU: откатов за поколение: %d", retryCount);

    foreach (i, buggy; buggies)
    {
        PhysicsResult r;
        r.wheels = buggy.frame.anchors.length;
        r.beams = buggy.frame.beams.length;
        r.distance = max(farthest[i], 0.0);
        r.reachTime = seconds;
        r.survived = !failed[i];
        r.score = cast(float)(r.distance / (physicsNominalSpeed * seconds));
        r.why = failed[i] ? RunOutcome.stalled : RunOutcome.none;
        runs[i] = r;
    }
}

unittest
{
    GpuHistory history;
    foreach (i; 0 .. 4)
        history.capture(5.0 * i, cast(uint)i);

    RetryState retry;
    retry.beginFailure(RunOutcome.stalled, 12.0);
    GpuSlot* snap;
    double releaseStart, releaseEnd;
    assert(retry.select(history, snap, releaseStart, releaseEnd));
    assert(snap.slot == 1, "первый откат застоя - снимок на 5 секунд назад");
    assert(releaseStart == 7.0 && releaseEnd == 13.0);

    retry.beginFailure(RunOutcome.stalled, 13.0);
    assert(retry.select(history, snap, releaseStart, releaseEnd));
    assert(snap.slot == 0, "следующий откат уходит старее");

    history.truncateAfter(snap.time);
    assert(history.latestBefore(0.0) is null, "старые снимки обрезаны");
}
