module physics_world.gpu_run;

import std.algorithm : max;
import std.process : environment;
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
    double progress;
    uint slot;
}

/// CPU-зеркало GPU-слотов: RetryState выбирает снимок по времени.
private struct GpuHistory
{
    enum size_t maxSlots = 7;
    alias Value = GpuSlot;

    private GpuSlot[maxSlots] items;
    private size_t count;

    void capture(double time, uint slot, double progress)
    {
        if (count == maxSlots)
        {
            foreach (i; 1 .. maxSlots)
                items[i - 1] = items[i];
            --count;
        }
        items[count] = GpuSlot(time, progress, slot);
        ++count;
    }

    GpuSlot* latestBefore(double time)
    {
        foreach_reverse (ref item; items[0 .. count])
            if (item.time < time)
                return &item;
        return null;
    }

    GpuSlot* latestBeforeProgress(double progress)
    {
        foreach_reverse (ref item; items[0 .. count])
            if (item.progress <= progress)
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

    void clear()
    {
        count = 0;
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
    auto progressPrev = new double[count];
    auto progressAbs = new double[count];
    auto progressAtRestore = new double[count];
    auto lastProgress = new double[count];
    auto failed = new bool[count];
    const bool stallProbe = environment.get("GENETIC_CAR_GPU_STALL") == "1";
    size_t retryCount;
    size_t maxAttempts;

    foreach (i, buggy; buggies)
    {
        fx[i] = 0.0f;
        fz[i] = buggy.frame.motorPower * baseThrottle;
    }
    batch.read(baseline);
    foreach (i; 0 .. count)
    {
        farthest[i] = 0.0;
        progressPrev[i] = 0.0;
        progressAbs[i] = 0.0;
        progressAtRestore[i] = 0.0;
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
            // Диагностика: каждый десятый багги стоит без газа и застревает.
            if (stallProbe && i % 10 == 0)
                fz[i] = 0.0f;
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
            }
            progressAbs[i] = max(progressAbs[i], progressAtRestore[i] + farthest[i]);
            retries[i].observe(time, progressAbs[i],
                (farthest[i] - progressPrev[i]) / dt);
            progressPrev[i] = farthest[i];
            // Успех - продвижение по дуге, а не просто время без схода:
            // иначе активный откат висит, пока машина стоит на месте.
            if (retries[i].outOfTime(time))
            {
                if (!retries[i].canRetry(progressAbs[i]))
                {
                    retries[i].reset();
                    histories[i].clear();
                    failed[i] = true;
                    continue;
                }
                GpuSlot* next;
                double from, to;
                if (!retries[i].noProgress(histories[i], next, from, to, time))
                {
                    retries[i].reset();
                    histories[i].clear();
                    failed[i] = true;
                    continue;
                }
                if (next !is null)
                {
                    batch.restoreBody(next.slot, cast(uint)i);
                    progressAtRestore[i] = next.progress;
                    progressAbs[i] = next.progress;
                    batch.read(pos);
                    baseline[i * 3 + 2] = pos[i * 3 + 2];
                    farthest[i] = 0.0;
                    retries[i].shiftWindow(time);
                }
                retries[i].noteRestore(time);
                ++retryCount;
                histories[i].truncateAfter(next !is null ? next.time : time);
                lastProgress[i] = next !is null ? next.time : time;
                continue;
            }
            if (retries[i].succeeded(progressAbs[i]))
                retries[i].reset();
            histories[i].capture(time, slot, progressAbs[i]);

            if (time - lastProgress[i] <= stallSeconds)
                continue;

            if (!retries[i].canRetry(progressAbs[i]))
            {
                failed[i] = true;
                continue;
            }
            retries[i].beginFailure(RunOutcome.stalled, time, progressAbs[i]);
            GpuSlot* snap;
            double releaseStart, releaseEnd;
            if (!retries[i].select(histories[i], snap, releaseStart, releaseEnd,
                time))
            {
                retries[i].reset();
                histories[i].clear();
                failed[i] = true;
                continue;
            }
            if (snap !is null)
            {
                batch.restoreBody(snap.slot, cast(uint)i);
                progressAtRestore[i] = snap.progress;
                progressAbs[i] = snap.progress;
                batch.read(pos);
                farthest[i] = 0.0;
                baseline[i * 3 + 2] = pos[i * 3 + 2];
                retries[i].shiftWindow(time);
            }
            retries[i].noteRestore(time);
            ++retryCount;
            maxAttempts = max(maxAttempts, cast(size_t)retries[i].attempts);
            histories[i].truncateAfter(snap !is null ? snap.time : time);
            lastProgress[i] = snap !is null ? snap.time : time;
        }
    }

    if (retryCount)
        writefln("physx GPU: откатов за поколение: %d, макс попыток у одного: %d",
            retryCount, maxAttempts);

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
        history.capture(5.0 * i, cast(uint)i, 5.0 * i);

    RetryState retry;
    foreach (i; 0 .. 21)
        retry.observe(1.0 * i, 2.0 * i, 2.0);
    assert(retry.calibrated, "замер distances завершён");
    retry.beginFailure(RunOutcome.stalled, 20.0, 40.0);
    GpuSlot* snap;
    double releaseStart, releaseEnd;
    assert(retry.select(history, snap, releaseStart, releaseEnd, 20.0));
    assert(snap is null, "газ на месте не требует снимка");
    assert(releaseStart == 20.0 && releaseEnd == 25.0);

    retry.beginFailure(RunOutcome.stalled, 21.0, 40.0);
    assert(retry.select(history, snap, releaseStart, releaseEnd, 21.0));
    assert(snap is null, "вторая попытка тоже на месте");

    history.truncateAfter(21.0);
    assert(history.latestBefore(0.0) is null, "старые снимки обрезаны");
}

// Откат проверяется по фитнесу, а не по бит-в-бит совпадению поз: warm start
// не восстанавливается, поэтому требуем только близкий результат заезда.
unittest
{
    import std.math : abs;

    if (!GpuBatch.available())
        return;

    enum uint n = 8;
    enum float dt = 1.0f / 60.0f;
    auto fx = new float[n];
    auto fz = new float[n];
    fz[] = 10.0f;
    auto pos = new float[n * 3];
    auto base = new float[n * 3];

    double distPlain;
    {
        auto plain = GpuBatch(n, 8.0f);
        plain.read(base);
        foreach (_; 0 .. 300)
            plain.step(dt, fx, fz);
        plain.read(pos);
        distPlain = pos[2] - base[2];
    }

    double distRollback;
    {
        auto rollback = GpuBatch(n, 8.0f);
        rollback.read(base);
        foreach (_; 0 .. 60)
            rollback.step(dt, fx, fz);
        foreach (i; 0 .. n)
            rollback.snapshotBody(0, cast(uint)i);
        foreach (_; 0 .. 240)
            rollback.step(dt, fx, fz);
        foreach (i; 0 .. n)
            rollback.restoreBody(0, cast(uint)i);
        foreach (_; 0 .. 240)
            rollback.step(dt, fx, fz);
        rollback.read(pos);
        distRollback = pos[2] - base[2];
    }

    assert(distPlain > 0.0);
    assert(abs(distRollback - distPlain) <= 0.05 * distPlain,
        "откат должен давать близкий фитнес, а не бит-в-бит позы");
}
