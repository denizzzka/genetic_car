module genetics.fitnessbatch;

import std.algorithm : max, min;
import std.math : abs, isNaN;

import dlib.math.vector;
import frame.frame;
import physics_world;
import genetics.fitness : PhysicsResult, FitnessHistory, FitnessSnapshot,
    finishScore;
import physics_world.car : canDrive;
import physics_world.fleet : BuggyFleet;
import physics_world.retry : RetryState, retryable;

private struct Slot
{
    PhysicsResult r;
    Route route;
    double farthest;
    double reachTime;
    float lateral;
    bool passedStart;
    bool dead;
    TileIndex startTile;
    FitnessHistory history;
    RetryState retry;
}

/// Заезд всего поколения в одной сцене PhysX: один simulate на все машины.
PhysicsResult[] physicsFitnessBatch(const Buggy[] buggies, double seconds)
{
    auto results = new PhysicsResult[buggies.length];
    if (buggies.length == 0)
        return results;

    auto fleet = new BuggyFleet(buggies, sharedTerrain());
    scope (exit) fleet.release();

    auto slots = new Slot[buggies.length];
    const TerrainConfig tcfg = sharedTerrain().config;
    foreach (i, buggy; buggies)
    {
        auto physics = fleet.car(i);
        slots[i].r.wheels = buggy.frame.anchors.length;
        slots[i].r.beams = physics.beamStates().length;
        slots[i].route = fixedRoute();
        slots[i].farthest = 0.0;
        slots[i].reachTime = seconds;
        slots[i].startTile = tileIndexAt(physics.wheelFocus(), tcfg);
        if (buggy.frame.anchors.length < 2 || !canDrive(buggy.frame))
        {
            slots[i].r.why = buggy.frame.anchors.length < 2
                ? RunOutcome.singleWheel : RunOutcome.noDrive;
            slots[i].dead = true;
        }
    }

    const double dt = 1.0 / fleet.car(0).updateRate;
    bool anyAlive = true;
    while (anyAlive)
    {
        anyAlive = false;
        auto gas = new float[slots.length];
        foreach (i, ref slot; slots)
            if (!slot.dead && fleet.car(i).time < seconds)
            {
                anyAlive = true;
                gas[i] = slot.retry.throttle(fleet.car(i).time);
            }
        if (!anyAlive)
            break;

        fleet.step(dt, gas);

        foreach (i, ref slot; slots)
        {
            if (slot.dead || fleet.car(i).time >= seconds)
                continue;
            auto physics = fleet.car(i);
            slot.retry.observe(physics.time, slot.farthest,
                abs(alongCourse(physics.masterBody.velocity)));

            RunOutcome why = runFailure(physics);
            if (why == RunOutcome.none && physics.cabinTouchesGround())
                why = RunOutcome.cabinGround;
            if (why != RunOutcome.none)
            {
                if (retryable(why) && slot.retry.canRetry(slot.farthest))
                {
                    slot.retry.beginFailure(why, physics.time, slot.farthest);
                    FitnessSnapshot* snap;
                    double from, to;
                    if (slot.retry.select(slot.history, snap, from, to,
                        physics.time))
                    {
                        if (snap !is null)
                        {
                            physics.restoreState(snap.world);
                            slot.route = snap.route.clone;
                            slot.farthest = snap.farthest;
                            slot.reachTime = snap.reachTime;
                            slot.lateral = snap.lateral;
                            slot.passedStart = snap.passedStart;
                            slot.retry.noteRestore(physics.time);
                            slot.history.truncateAfter(snap.time);
                        }
                        else
                            slot.history.truncateAfter(physics.time);
                        continue;
                    }
                }
                slot.history.clear();
                slot.r.why = why;
                slot.dead = true;
                continue;
            }

            if (slot.retry.outOfTime(physics.time))
            {
                if (!slot.retry.canRetry(slot.farthest))
                {
                    slot.history.clear();
                    slot.r.why = RunOutcome.stalled;
                    slot.dead = true;
                    continue;
                }
                FitnessSnapshot* snap;
                double from, to;
                if (slot.retry.noProgress(slot.history, snap, from, to,
                    physics.time))
                {
                    if (snap !is null)
                    {
                        physics.restoreState(snap.world);
                        slot.route = snap.route.clone;
                        slot.farthest = snap.farthest;
                        slot.reachTime = snap.reachTime;
                        slot.lateral = snap.lateral;
                        slot.passedStart = snap.passedStart;
                        slot.retry.noteRestore(physics.time);
                        slot.history.truncateAfter(snap.time);
                    }
                    else
                        slot.history.truncateAfter(physics.time);
                    continue;
                }
                slot.history.clear();
                slot.r.why = RunOutcome.stalled;
                slot.dead = true;
                continue;
            }

            if (slot.retry.succeeded(slot.farthest))
                slot.retry.reset();

            const focus = physics.wheelFocus();
            const tile = tileIndexAt(focus, tcfg);
            if (tile.tx >= slot.startTile.tx + 2)
                slot.passedStart = true;
            const progress = routeProgress(slot.route, focus, slot.farthest);
            if (progress > slot.farthest)
            {
                slot.farthest = progress;
                slot.reachTime = physics.time;
            }
            float d = slot.route.project(focus).distance;
            if (isNaN(d))
                d = 0.0f;
            if (isNaN(slot.lateral) || d > slot.lateral)
                slot.lateral = d;

            if (slot.history.due(physics.time))
            {
                FitnessSnapshot snap;
                snap.time = physics.time;
                snap.progress = slot.farthest;
                snap.world = physics.saveState();
                snap.route = slot.route.clone;
                snap.farthest = slot.farthest;
                snap.reachTime = slot.reachTime;
                snap.lateral = slot.lateral;
                snap.passedStart = slot.passedStart;
                slot.history.capture(snap, physics.time);
            }
        }
    }

    foreach (i, ref slot; slots)
    {
        auto r = &slot.r;
        r.distance = slot.farthest;
        r.reachTime = slot.reachTime;
        if (!slot.passedStart)
            r.score = 0.0f;
        else if (!structuralFailure(r.why))
            r.score = finishScore(slot.farthest, seconds, slot.reachTime,
                slot.lateral);
        if (r.why == RunOutcome.none && slot.passedStart)
            r.survived = true;
        results[i] = *r;
    }

    return results;
}
