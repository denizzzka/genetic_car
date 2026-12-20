module physics_world.retry;

import std.algorithm : max, min;
import std.math : abs;
import std.process : environment;
import std.stdio : writefln;

import physics_world.physics : RunOutcome, baseThrottle;

/// Газ в окне, когда машину учат выбираться из застоя.
enum float gasThrottle = 1.0f;

/// Полпериода раскачивания: полный газ, потом задний ход.
enum double rockSeconds = 0.8;

/// Сколько метров по маршруту считается выходом из застоя.
enum double successProgress = 0.5;

/// Сколько секунд даётся на это продвижение при газе.
enum double progressWindow = 5.0;

/// Раскачка только начинает выкатываться за 5 с, поэтому ей даётся больше.
enum double rockProgressWindow = 12.0;

/// Запас сверх времени, за которое участок был пройден изначально.
enum double timeoutMargin = 1.5;

/// Сход в первые секунды после отката - это ещё тот же сход, не новый.
enum double retryGrace = 1.0;

/// Попыток на каждом шаге лестницы.
enum uint triesPerStage = 3;

/// Бюджет откатов одного застревания: 5 шагов по 3 попытки. Сбрасывается,
/// когда машина проехала 0.5 м от точки восстановления.
enum uint retryBudget = 5 * triesPerStage;

/// Предел всех откатов за заезд: защита от бесконечных повторов.
enum uint maxTotalRetries = 100;

/// Скорость, с которой заезд считается разогнавшимся, м/с.
enum double calmMinSpeed = 1.0;

/// Сколько секунд скорость должна держаться почти постоянной.
enum double calmStableWindow = 0.5;

/// Доля изменения скорости, всё ещё считаемая стабильной.
enum double calmStableFraction = 0.1;

/// PX_RETRY_LOG=1 печатает начало и конец замера distances и причины отказов.
private bool retryLog() @property
{
    return environment.get("PX_RETRY_LOG", "0") == "1";
}

/// Первые метры маршрута - прямая дорога: сход там значит, что машина
/// не едет, и откаты её не спасут. Повторы разрешаем только дальше.
enum double retryMinProgress = 15.0;

/// Сходы, которые имеет смысл лечить откатом.
bool retryable(RunOutcome why)
{
    return why == RunOutcome.beamGround || why == RunOutcome.cabinGround
        || why == RunOutcome.stalled || why == RunOutcome.offCourse
        || why == RunOutcome.rolledOver;
}

/// Что делает откат в своём окне.
enum RetryAction
{
    /// Касание земли: отпустить газ.
    release,
    /// Застой: дать полный газ.
    gas,
    /// Чередование газа и заднего хода, чтобы выкачаться из ямы.
    rock,
}

/// Шаги лестницы от самого вероятного способа к самому крайнему.
enum RetryStage
{
    /// Газ на месте застревания, без отката.
    inPlace,
    /// Раскачивание на месте застревания - второй способ, без отката.
    rocking,
    /// Откат на расстояние, пройденное за 3 с спокойного хода.
    backD3,
    /// Откат на расстояние, пройденное за 5 с спокойного хода.
    backD5,
    /// Откат на расстояние, пройденное за 10 с спокойного хода.
    backD10,
}

/**
 * Политика отката при сходе. Перед откатами машина разгоняется, затем в
 * спокойном ходу измеряются три расстояния: за 3, 5 и 10 с. Сход до конца
 * замера не лечится. Лестница: на месте (сброс газа при касании, газ при
 * застое), раскачивание на месте, затем откат на d3, d5, d10 - по три
 * попытки на шаг.
 * Успех - продвижение на `successProgress` метров от точки восстановления.
 * Бюджет 15 откатов общий на заезд.
 */
struct RetryState
{
    double lead = 1.0;
    double hold = 1.0;

    bool active;
    uint attempts;
    double failTime;
    double releaseStart;
    double releaseEnd;
    RetryAction action;
    RetryStage stage;
    /// Откат в метрах для текущей попытки: 0 для безоткатных стратегий.
    double rewindMeters;

    private double deadline;
    private double failProgress_;
    private double window_ = progressWindow;
    private bool failureInWindow_;
    private bool newAttempt_;
    private bool rockActive_;
    private double lastRestore_ = -1.0;
    private double calmStart_ = -1.0;
    private double calmProgress_;
    private double calmD3_ = -1.0;
    private double calmD5_ = -1.0;
    private double calmD10_ = -1.0;
    private double speedRef_;
    private double stableSince_ = -1.0;
    private uint stageTries_;
    private uint retriesUsed;
    private uint totalRetries;
    private RunOutcome lastWhy;

    /// Наблюдение за заездом: дождаться стабильной скорости, затем замерить
    /// три расстояния. Пока замер не закончен, откаты запрещены.
    void observe(double time, double progress, double speed)
    {
        if (calmStart_ < 0.0)
        {
            if (speed < calmMinSpeed)
            {
                speedRef_ = speed;
                stableSince_ = -1.0;
                return;
            }
            if (stableSince_ < 0.0
                || abs(speed - speedRef_) > calmStableFraction * max(speedRef_, calmMinSpeed))
            {
                speedRef_ = speed;
                stableSince_ = time;
                return;
            }
            if (time - stableSince_ >= calmStableWindow)
            {
                calmStart_ = time;
                calmProgress_ = progress;
                if (retryLog)
                    writefln("RETRY start t=%.2f progress=%.2f speed=%.2f",
                        time, progress, speed);
            }
            return;
        }

        const double travelled = progress - calmProgress_;
        if (calmD3_ < 0.0 && time >= calmStart_ + 3.0)
        {
            calmD3_ = travelled;
            if (retryLog)
                writefln("RETRY d3=%.2f t=%.2f progress=%.2f",
                    travelled, time, progress);
        }
        if (calmD5_ < 0.0 && time >= calmStart_ + 5.0)
        {
            calmD5_ = travelled;
            if (retryLog)
                writefln("RETRY d5=%.2f t=%.2f progress=%.2f",
                    travelled, time, progress);
        }
        if (calmD10_ < 0.0 && time >= calmStart_ + 10.0)
        {
            calmD10_ = travelled;
            if (retryLog)
                writefln("RETRY d10=%.2f t=%.2f progress=%.2f",
                    travelled, time, progress);
        }
    }

    bool calibrated() const @property
    {
        return calmD10_ >= 0.0;
    }

    bool canRetry(double progress) const @property
    {
        return calibrated() && progress >= retryMinProgress;
    }

    /// Метка шага лестницы для лога.
    string stageLabel() const @property
    {
        final switch (stage)
        {
            case RetryStage.inPlace: return "на месте";
            case RetryStage.rocking: return "раскачка";
            case RetryStage.backD3: return "d3";
            case RetryStage.backD5: return "d5";
            case RetryStage.backD10: return "d10";
        }
    }

    /// Зафиксировать сход и его прогресс: откат считается от этой точки.
    void beginFailure(RunOutcome why, double now, double progress)
    {
        if (retryLog)
            writefln("RETRY failure why=%s t=%.2f progress=%.2f calibrated=%s canRetry=%s",
                cast(string) why, now, progress, calibrated(),
                canRetry(progress));
        lastWhy = why;
        if (!active)
        {
            active = true;
            attempts = 0;
            // Время и точка схода фиксируются на весь эпизод: они задают
            // и цель лестницы, и время проезда откатываемого участка.
            failTime = now;
            failProgress_ = progress;
            stage = RetryStage.inPlace;
            stageTries_ = 0;
        }
        else if (now < lastRestore_ + retryGrace)
            failureInWindow_ = true;
    }

    /// Выбрать снимок и окно действия. Восстановление мира и внешнего
    /// состояния делает вызывающий: у живого заезда и фитнеса они разные.
    bool select(H, T)(ref H history, out T* snapshot,
        out double releaseStart, out double releaseEnd, double now)
    {
        static assert(is(H.Value == T),
            "снимок должен быть типом значения истории");
        if (!active || retriesUsed >= retryBudget
            || totalRetries >= maxTotalRetries || !calibrated())
        {
            active = false;
            return false;
        }
        // Повторный сход внутри уже идущего окна не начинает новую попытку:
        // иначе машину телепортируют назад на каждом шаге, а фаза раскачки
        // вечно остаётся в первом полупериоде газа.
        if (failureInWindow_)
        {
            failureInWindow_ = false;
            newAttempt_ = false;
            snapshot = null;
            releaseStart = this.releaseStart;
            releaseEnd = this.releaseEnd;
            return true;
        }
        return selectLadder(history, snapshot, releaseStart, releaseEnd, now);
    }

    private bool selectLadder(H, T)(ref H history, out T* snapshot,
        out double releaseStart, out double releaseEnd, double now)
    {
        if (stage == RetryStage.backD10 && stageTries_ >= triesPerStage)
        {
            active = false;
            return false;
        }
        double target = failProgress_;
        final switch (stage)
        {
            case RetryStage.inPlace:
                action = lastWhy == RunOutcome.stalled
                    ? RetryAction.gas : RetryAction.release;
                break;
            case RetryStage.backD3:
                action = RetryAction.gas;
                target = failProgress_ - calmD3_;
                break;
            case RetryStage.backD5:
                action = RetryAction.gas;
                target = failProgress_ - calmD5_;
                break;
            case RetryStage.backD10:
                action = RetryAction.gas;
                target = failProgress_ - calmD10_;
                break;
            case RetryStage.rocking:
                action = RetryAction.rock;
                break;
        }
        // Откат ниже 15 м разрешён: главное - не поставить машину на
        // отрицательную отметку маршрута.
        if (stage == RetryStage.backD3 || stage == RetryStage.backD5
            || stage == RetryStage.backD10)
            target = max(target, 0.0);
        // «На месте» и раскачка продолжают текущее состояние: откат к
        // последнему снимку возвращал машину уже в сломанную позу и заезд
        // обрывался через доли секунды. Пустой снимок означает «не трогать».
        if (stage == RetryStage.rocking && rockActive_ && now < deadline)
        {
            // Раскачка уже идёт: не перезапускаем окно и не сдвигаем фазу.
            newAttempt_ = false;
            snapshot = null;
            releaseStart = this.releaseStart;
            releaseEnd = this.releaseEnd;
            return true;
        }
        if (stage == RetryStage.inPlace || stage == RetryStage.rocking)
        {
            snapshot = null;
            if (stage == RetryStage.rocking)
                rockActive_ = true;
            window_ = action == RetryAction.rock
                ? rockProgressWindow : progressWindow;
            rewindMeters = 0.0;
            newAttempt_ = true;
            this.releaseStart = now;
            this.releaseEnd = now + window_;
            releaseStart = this.releaseStart;
            releaseEnd = this.releaseEnd;
            noteRestore(now);
            ++attempts;
            ++retriesUsed;
            ++totalRetries;
            if (retryLog)
                writefln("RETRY in place stage=%s action=%s fail=%.2f t=%.2f",
                    stage, action, failProgress_, now);
            ++stageTries_;
            if (stageTries_ >= triesPerStage && stage != RetryStage.backD10)
            {
                ++stage;
                stageTries_ = 0;
            }
            return true;
        }
        auto snap = history.latestBeforeProgress(target);
        if (snap is null)
            snap = history.oldest();
        if (snap is null)
        {
            active = false;
            return false;
        }
        // Время исходного проезда участка известно из меток снимка и схода:
        // за столько машина уже проезжала этот отрезок до поломки.
        const double travelTime = failTime - snap.time;
        window_ = max(progressWindow, travelTime + timeoutMargin);
        if (retryLog)
            writefln("RETRY pick stage=%s fail=%.2f target=%.2f snapT=%.2f snapP=%.2f travel=%.2f window=%.2f",
                stage, failProgress_, target, snap.time,
                cast(double) snap.progress, travelTime, window_);
        setWindow(snap, releaseStart, releaseEnd);
        ++stageTries_;
        if (stageTries_ >= triesPerStage && stage != RetryStage.backD10)
        {
            ++stage;
            stageTries_ = 0;
        }
        snapshot = cast(T*) snap;
        return true;
    }

    private void setWindow(T)(T* snap, out double from, out double to)
    {
        from = snap.time;
        to = snap.time + window_;
        rewindMeters = failProgress_ - cast(double) snap.progress;
        releaseStart = from;
        releaseEnd = to;
        newAttempt_ = true;
        ++attempts;
        ++retriesUsed;
        ++totalRetries;
        if (retryLog)
            writefln("RETRY attempt stage=%s action=%s used=%d/%d total=%d/%d",
                stage, action, retriesUsed, retryBudget,
                totalRetries, maxTotalRetries);
    }

    /// Газ на попытке: стратегия действия внутри окна, вне окна - базовый.
    float throttle(double time) const
    {
        if (!active || time < releaseStart || time >= releaseEnd)
            return baseThrottle;
        final switch (action)
        {
            case RetryAction.release:
                return 0.0f;
            case RetryAction.gas:
                return gasThrottle;
            case RetryAction.rock:
                const double phase = time % (2.0 * rockSeconds);
                return phase < rockSeconds ? gasThrottle : -gasThrottle;
        }
    }

    /// Сдвинуть окно газа к текущему времени. Нужно движкам, у которых
    /// восстановление не отматывает globals-счётчик времени (GPU-прототип).
    void shiftWindow(double now)
    {
        const double span = releaseEnd - releaseStart;
        releaseStart = now;
        releaseEnd = now + span;
    }

    /// Отметить момент восстановления: окно действия отсчитывается от него,
    /// а успех - от точки схода, чтобы повторный проезд того же участка
    /// не сбрасывал попытки.
    void noteRestore(double now)
    {
        if (active && now < deadline && !newAttempt_)
            return;
        newAttempt_ = false;
        lastRestore_ = now;
        deadline = now + window_;
    }

    /// Откат удался: машина продвинулась по маршруту, а не просто простояла
    /// положенное время без нового схода.
    bool succeeded(double progress) const
    {
        const bool ok = active && progress >= failProgress_ + successProgress;
        if (ok && retryLog)
            writefln("RETRY success progress=%.2f used=%d total=%d",
                progress, retriesUsed, totalRetries);
        return ok;
    }

    /// Прогресса нет, а время на него вышло.
    bool outOfTime(double time) const
    {
        return active && time > deadline;
    }

    /// Попытка закончилась по таймауту без прогресса: следующий шаг лестницы.
    bool noProgress(H, T)(ref H history, out T* snapshot,
        out double releaseStart, out double releaseEnd, double now)
    {
        return select(history, snapshot, releaseStart, releaseEnd, now);
    }

    /// Сброс попыток после удачного отката: замер distances и бюджет остаются.
    void reset()
    {
        active = false;
        attempts = 0;
        failTime = 0.0;
        releaseStart = 0.0;
        releaseEnd = 0.0;
        action = RetryAction.release;
        stage = RetryStage.inPlace;
        rewindMeters = 0.0;
        stageTries_ = 0;
        retriesUsed = 0;
        deadline = 0.0;
        failProgress_ = 0.0;
        window_ = progressWindow;
        failureInWindow_ = false;
        newAttempt_ = false;
        rockActive_ = false;
        lastRestore_ = -1.0;
    }
}

unittest
{
    import physics_world.history : History;

    assert(retryable(RunOutcome.beamGround));
    assert(retryable(RunOutcome.cabinGround));
    assert(retryable(RunOutcome.stalled));
    assert(retryable(RunOutcome.offCourse));
    assert(retryable(RunOutcome.rolledOver));
    assert(!retryable(RunOutcome.frameBroke));

    struct Slot
    {
        double time;
        double progress;
        int value;
    }

    History!Slot history;
    history.interval = 1.0;
    history.span = 45.0;
    foreach (i; 0 .. 31)
        history.capture(Slot(1.0 * i, 2.0 * i, cast(int) i), 1.0 * i);

    RetryState retry;
    foreach (i; 0 .. 21)
        retry.observe(1.0 * i, 2.0 * i, 2.0);
    assert(retry.calibrated(), "после разгона замер завершён");
    assert(retry.canRetry(retryMinProgress));

    // Сход до конца замера не лечится.
    RetryState early;
    early.observe(0.0, 0.0, 2.0);
    early.beginFailure(RunOutcome.stalled, 1.0, 2.0);
    Slot* snap;
    double from, to;
    assert(!early.select(history, snap, from, to, 1.0));

    // Откаты идут по расстоянию от схода: d3=6, d5=10, d10=20.
    retry.beginFailure(RunOutcome.cabinGround, 20.0, 40.0);
    static const RetryStage[5] stages = [
        RetryStage.inPlace, RetryStage.rocking, RetryStage.backD3,
        RetryStage.backD5, RetryStage.backD10];
    static const RetryAction[5] acts = [
        RetryAction.release, RetryAction.rock, RetryAction.gas,
        RetryAction.gas, RetryAction.gas];
    static const double[5] targets = [40.0, 40.0, 34.0, 30.0, 20.0];
    foreach (i; 0 .. retryBudget)
    {
        const RetryStage stageBefore = retry.stage;
        assert(stageBefore == stages[i / triesPerStage]);
        assert(retry.select(history, snap, from, to, 20.0 + 20.0 * i));
        assert(retry.action == acts[i / triesPerStage]);
        const bool inPlaceOrRock = stageBefore == RetryStage.inPlace
            || stageBefore == RetryStage.rocking;
        assert((snap is null) == inPlaceOrRock,
            "на месте и раскачка не требуют восстановления");
        if (snap !is null)
            assert(snap.progress <= targets[i / triesPerStage] + 1e-6,
                "снимок должен быть не дальше целевого расстояния");
    }
    double beyond = 100.0;
    while (retry.select(history, snap, from, to, beyond))
        beyond += 20.0;
    assert(!retry.active, "бюджет 15 исчерпан");

    // После проезда 0.5 м бюджет шагов сбрасывается, общий счётчик - нет.
    retry.active = true;
    retry.noteRestore(20.0);
    assert(retry.succeeded(40.6));
    retry.reset();
    assert(retry.totalRetries == retryBudget);
    retry.beginFailure(RunOutcome.stalled, 21.0, 45.0);
    double next = 20.0;
    while (retry.select(history, snap, from, to, next))
        next += 20.0;
    assert(retry.totalRetries == 2 * retryBudget);

    // Повторный проезд того же участка после отката успехом не считается:
    // машина должна проехать 0.5 м за точкой схода.
    RetryState again;
    foreach (i; 0 .. 21)
        again.observe(1.0 * i, 2.0 * i, 2.0);
    again.beginFailure(RunOutcome.stalled, 20.0, 40.0);
    again.noteRestore(18.0);
    assert(!again.succeeded(38.6));
    assert(again.succeeded(40.6));

    // Общий предел останавливает откаты даже после сброса бюджета.
    retry.reset();
    retry.totalRetries = maxTotalRetries - 1;
    retry.beginFailure(RunOutcome.stalled, 22.0, 50.0);
    assert(retry.select(history, snap, from, to, 20.0));
    assert(!retry.select(history, snap, from, to, 20.0),
        "общий счётчик 100 откатов исчерпан");

    // Застой начинается с газа, касание - со сброса.
    RetryState stall;
    foreach (i; 0 .. 21)
        stall.observe(1.0 * i, 2.0 * i, 2.0);
    stall.beginFailure(RunOutcome.stalled, 20.0, 40.0);
    assert(stall.select(history, snap, from, to, 20.0));
    assert(stall.action == RetryAction.gas);

    // Глубокий откат получает окно по времени исходного проезда участка:
    // fail=20, t=20, снимок d10 имеет t=10, значит окно 10 + запас.
    RetryState timed;
    foreach (i; 0 .. 21)
        timed.observe(1.0 * i, 2.0 * i, 2.0);
    timed.beginFailure(RunOutcome.stalled, 20.0, 40.0);
    foreach (i; 0 .. 5 * triesPerStage - 1)
        assert(timed.select(history, snap, from, to, 20.0 + 20.0 * i));
    assert(timed.stage == RetryStage.backD10);
    assert(snap.progress == 20.0, "откат d10 идёт на 20 м");
    assert(to - from > 10.0, "окно должно покрывать время проезда участка");
    timed.noteRestore(from);

    // Раскачка чередует газ и задний ход и не сбрасывает фазу на сходе.
    RetryState rock;
    foreach (i; 0 .. 21)
        rock.observe(1.0 * i, 2.0 * i, 2.0);
    rock.beginFailure(RunOutcome.stalled, 20.0, 40.0);
    double rt = 20.0;
    while (rock.stage != RetryStage.rocking)
    {
        assert(rock.select(history, snap, from, to, rt));
        rt += 20.0;
    }
    assert(rock.select(history, snap, from, to, rt));
    const double rockStart = rock.releaseStart;
    rock.beginFailure(RunOutcome.cabinGround, rt + 5.0, 40.0);
    assert(rock.select(history, snap, from, to, rt + 5.0));
    assert(rock.releaseStart == rockStart, "сход не должен сбрасывать фазу раскачки");
    assert(rock.throttle(rockStart + 0.1) != rock.throttle(rockStart + 0.9),
        "раскачка должна чередовать газ и задний ход");

    // Откат ниже 15 м разрешён, но не ставит машину на отрицательную отметку.
    RetryState clamp;
    foreach (i; 0 .. 21)
        clamp.observe(1.0 * i, 2.0 * i, 2.0);
    clamp.beginFailure(RunOutcome.stalled, 12.0, 18.0);
    size_t used;
    double ct = 12.0;
    while (clamp.select(history, snap, from, to, ct))
    {
        ++used;
        assert(snap is null || snap.progress >= 0.0,
            "откат не должен уйти ниже нуля");
        ct += 20.0;
    }
    assert(used == retryBudget, "откат ниже 15 м не должен обрывать эпизод");
}
