module physics_world.retry;

import std.algorithm : max;

import physics_world.physics : RunOutcome, baseThrottle;

/// Газ в окне, когда машину учат выбираться из застоя.
enum float gasThrottle = 1.0f;

/// Короткий толчок перед возвратом к базовому газу.
enum double impulseSeconds = 0.5;

/// Полпериода раскачивания: полный газ, потом задний ход.
enum double rockSeconds = 0.8;

/// Сколько метров по маршруту считается выходом из застоя.
enum double successProgress = 0.5;

/// Сколько секунд даётся на это продвижение при газе.
enum double progressWindow = 5.0;

/// Раскачка только начинает выкатываться за 5 с, поэтому ей даётся больше.
enum double rockProgressWindow = 12.0;

/// Попыток на каждом шаге лестницы.
enum uint triesPerStage = 3;

/// Общий бюджет откатов на один заезд: 4 шага лестницы по 3 попытки.
/// Не сбрасывается при удачном откате, иначе машина вечно возвращается
/// к стартовому снимку после каждого нового схода.
enum uint retryBudget = 4 * triesPerStage;

/// Первые метры маршрута - прямая дорога: сход там значит, что машина
/// не едет, и откаты её не спасут. Повторы разрешаем только дальше.
enum double retryMinProgress = 15.0;

/// Шаги лестницы от самого вероятного способа к самому крайнему.
enum RetryStage
{
    /// Газ на месте застревания, без отката.
    inPlace,
    /// Откат на 1 с и газ с разгона.
    backOne,
    /// Откат на 5 с и газ с разгона.
    backFive,
    /// Раскачивание на месте застревания - последний способ.
    rocking,
}

/// Если снимок - самый первый (t≈0), старее брать нечего. вместо этого
/// разрешаем ещё две попытки старта с полным газом.
enum uint startAttemptLimit = 3;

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
    /// Короткий толчок, потом базовый газ - сорвать машину с места.
    impulse,
    /// Чередование газа и заднего хода, чтобы выкачаться из ямы.
    rock,
}

/**
 * Политика отката при сходе. `T` - время последнего схода.
 *
 * Первая попытка берёт снимок не позже `T - lead` и меняет газ с
 * `T - lead` до `T + hold`: при касании земли отпускает до нуля, при застое
 * даёт полный. Следующая попытка берёт снимок старее и держит окно от него,
 * чтобы машина подошла медленнее или успела разогнаться. Успех - продвижение
 * по маршруту на `successProgress` метров за `progressWindow` секунд; если
 * его нет, на той же точке пробуются импульс и раскачивание, затем берётся
 * более старый снимок. Кончились - сход остаётся окончательным.
 */
struct RetryState
{
    double lead = 1.0;
    /// Шаг отката при застое: сначала T-5, потом T-10 и так до окна истории.
    double stallLead = 5.0;
    double hold = 1.0;

    bool active;
    uint attempts;
    double failTime;
    double releaseStart;
    double releaseEnd;
    RetryAction action;
    RetryStage stage;

    private double lead_;
    private double cursor_;
    private bool first_;
    private uint startAttempts_;
    private double progressBase;
    private double deadline;
    private double savedSnapTime;
    private double stuckTime_;
    private uint stageTries_;
    private uint retriesUsed;
    private RunOutcome lastWhy;

    /// Зафиксировать сход: первый раз запоминает момент застревания и
    /// начинает лестницу, повторный только обновляет время последнего схода.
    void beginFailure(RunOutcome why, double now)
    {
        lastWhy = why;
        if (why != RunOutcome.stalled)
            action = RetryAction.release;
        if (!active)
        {
            active = true;
            attempts = 0;
            failTime = now;
            stuckTime_ = now;
            stage = why == RunOutcome.stalled
                ? RetryStage.inPlace : RetryStage.backOne;
            stageTries_ = 0;
            first_ = true;
            startAttempts_ = 0;
            lead_ = lead;
            cursor_ = now - lead;
        }
        else
        {
            failTime = now;
            first_ = false;
        }
    }

    /// Выбрать снимок и окно действия. Восстановление мира и внешнего
    /// состояния делает вызывающий: у живого заезда и фитнеса они разные.
    bool select(H, T)(ref H history, out T* snapshot,
        out double releaseStart, out double releaseEnd)
    {
        static assert(is(H.Value == T),
            "снимок должен быть типом значения истории");
        if (!active || retriesUsed >= retryBudget)
        {
            active = false;
            return false;
        }
        if (lastWhy == RunOutcome.stalled)
            return selectStall(history, snapshot, releaseStart, releaseEnd);

        auto snap = history.latestBefore(cursor_);
        if (snap is null && first_)
            snap = history.oldest();
        if (snap is null)
        {
            active = false;
            return false;
        }

        const double snapTime = snap.time;
        savedSnapTime = snapTime;
        releaseStart = first_ ? max(snapTime, failTime - lead_) : snapTime;
        releaseEnd = failTime + hold;
        if (snapTime <= 0.05 && action == RetryAction.release)
        {
            if (startAttempts_ >= startAttemptLimit)
            {
                active = false;
                return false;
            }
            ++startAttempts_;
            action = RetryAction.gas;
            cursor_ = 0.0;
        }
        else
            cursor_ = snapTime - 1e-6;
        this.releaseStart = releaseStart;
        this.releaseEnd = releaseEnd;
        ++attempts;
        ++retriesUsed;
        snapshot = cast(T*) snap;
        return true;
    }

    /// Лестница застоя: три попытки газа на месте, три после отката на 1 с,
    /// три после отката на 5 с и три раскачивания на месте застревания.
    private bool selectStall(H, T)(ref H history, out T* snapshot,
        out double releaseStart, out double releaseEnd)
    {
        if (stage == RetryStage.rocking && stageTries_ >= triesPerStage)
        {
            active = false;
            return false;
        }
        action = stage == RetryStage.rocking
            ? RetryAction.rock : RetryAction.gas;
        double target;
        final switch (stage)
        {
            case RetryStage.inPlace:
                target = stuckTime_ - 1e-6;
                break;
            case RetryStage.backOne:
                target = stuckTime_ - lead - 1e-6;
                break;
            case RetryStage.backFive:
                target = stuckTime_ - stallLead - 1e-6;
                break;
            case RetryStage.rocking:
                target = stuckTime_ - 1e-6;
                break;
        }
        auto snap = history.latestBefore(target);
        if (snap is null)
            snap = history.oldest();
        if (snap is null)
        {
            active = false;
            return false;
        }
        savedSnapTime = snap.time;
        setWindow(snap, releaseStart, releaseEnd);
        ++stageTries_;
        if (stageTries_ >= triesPerStage && stage < RetryStage.rocking)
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
        to = snap.time + (action == RetryAction.rock
            ? rockProgressWindow : progressWindow);
        releaseStart = from;
        releaseEnd = to;
        ++attempts;
        ++retriesUsed;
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
            case RetryAction.impulse:
                return time < releaseStart + impulseSeconds
                    ? gasThrottle : baseThrottle;
            case RetryAction.rock:
                const double phase = (time - releaseStart) % (2.0 * rockSeconds);
                return phase < rockSeconds ? gasThrottle : -gasThrottle;
        }
    }

    /// Отметить момент восстановления и исходный прогресс по маршруту.
    void noteRestore(double now, double progress)
    {
        progressBase = progress;
        deadline = now + (action == RetryAction.rock
            ? rockProgressWindow : progressWindow);
    }

    /// Откат удался: машина продвинулась по маршруту, а не просто простояла
    /// положенное время без нового схода.
    bool succeeded(double progress) const
    {
        return active && progress >= progressBase + successProgress;
    }

    /// Прогресса нет, а время на него вышло.
    bool outOfTime(double time) const
    {
        return active && time > deadline;
    }

    /// На том же снимке пробуем импульс, потом раскачивание; если и это не
    /// помогло - уходим к более старому снимку.
    /// Откаты разрешены только после первого участка прямой дороги.
    bool canRetry(double progress) const @property
    {
        return progress >= retryMinProgress;
    }

    /// Попытка закончилась по таймауту без прогресса: просто берём следующий
    /// шаг лестницы. `failTime` не трогаем - откаты считаются от момента
    /// застревания, а не от времени последней неудачной попытки.
    bool noProgress(H, T)(ref H history, out T* snapshot,
        out double releaseStart, out double releaseEnd, double now)
    {
        return select(history, snapshot, releaseStart, releaseEnd);
    }

    void reset()
    {
        active = false;
        attempts = 0;
        failTime = 0.0;
        releaseStart = 0.0;
        releaseEnd = 0.0;
        action = RetryAction.release;
        lead_ = 0.0;
        cursor_ = 0.0;
        first_ = false;
        startAttempts_ = 0;
        progressBase = 0.0;
        deadline = 0.0;
        savedSnapTime = 0.0;
        stuckTime_ = 0.0;
        stageTries_ = 0;
        stage = RetryStage.inPlace;
        lastWhy = RunOutcome.none;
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
    assert(!RetryState.init.canRetry(0.0));
    assert(!RetryState.init.canRetry(retryMinProgress - 0.1));
    assert(RetryState.init.canRetry(retryMinProgress));

    struct Slot
    {
        double time;
        int value;
    }

    History!Slot history;
    history.interval = 5.0;
    history.span = 30.0;
    foreach (i; 0 .. 4)
        history.capture(Slot(5.0 * i, cast(int) (5.0 * i)), 5.0 * i);

    RetryState r;
    r.beginFailure(RunOutcome.beamGround, 12.0);
    Slot* snap;
    double releaseStart, releaseEnd;
    assert(r.select(history, snap, releaseStart, releaseEnd));
    assert(snap.value == 10, "первый откат - снимок не позже T-1");
    assert(releaseStart == 11.0 && releaseEnd == 13.0);
    assert(r.attempts == 1);
    assert(r.throttle(10.5) == baseThrottle);
    assert(r.throttle(11.5) == 0.0f);
    assert(r.throttle(13.0) == baseThrottle);
    r.noteRestore(12.0, 0.0);
    assert(!r.succeeded(0.4));
    assert(r.succeeded(0.6));

    r.beginFailure(RunOutcome.beamGround, 12.5);
    assert(r.select(history, snap, releaseStart, releaseEnd));
    assert(snap.value == 5, "следующий откат уходит старее");
    assert(releaseStart == 5.0 && releaseEnd == 13.5);
    assert(r.attempts == 2);

    r.beginFailure(RunOutcome.beamGround, 13.0);
    assert(r.select(history, snap, releaseStart, releaseEnd));
    assert(snap.value == 0);
    assert(releaseStart == 0.0 && releaseEnd == 14.0);
    assert(r.action == RetryAction.gas, "старт лечится газом, а не его сбросом");

    // Стартовый снимок повторяется ещё два раза, потом откат заканчивается.
    r.beginFailure(RunOutcome.beamGround, 14.0);
    assert(r.select(history, snap, releaseStart, releaseEnd));
    assert(snap.value == 0);
    r.beginFailure(RunOutcome.beamGround, 15.0);
    assert(r.select(history, snap, releaseStart, releaseEnd));
    assert(snap.value == 0);
    r.beginFailure(RunOutcome.beamGround, 16.0);
    assert(!r.select(history, snap, releaseStart, releaseEnd));
    assert(!r.active, "снимков старше нет - откат заканчивается");

    r.reset();
    assert(!r.active && r.attempts == 0);

    // Застой: первые три попытки - газ на месте у снимка застревания.
    RetryState gas;
    gas.beginFailure(RunOutcome.stalled, 12.0);
    assert(gas.select(history, snap, releaseStart, releaseEnd));
    assert(snap.value == 10, "газ на месте: снимок у застревания");
    assert(gas.action == RetryAction.gas);
    assert(releaseStart == 10.0 && releaseEnd == 15.0);
    assert(gas.throttle(10.5) == gasThrottle);
}

unittest
{
    import physics_world.history : History;

    struct Slot
    {
        double time;
        int value;
    }

    History!Slot history;
    history.interval = 1.0;
    history.span = 45.0;
    foreach (i; 0 .. 41)
        history.capture(Slot(1.0 * i, cast(int) i), 1.0 * i);

    RetryState ways;
    Slot* snap;
    double releaseStart, releaseEnd;

    ways.beginFailure(RunOutcome.stalled, 22.0);

    // Три попытки газа на месте: снимок у момента застревания (21 с).
    foreach (_; 0 .. 3)
    {
        assert(ways.stage == RetryStage.inPlace);
        assert(ways.select(history, snap, releaseStart, releaseEnd));
        assert(ways.action == RetryAction.gas);
        assert(snap.time == 21.0);
    }
    // Три попытки после отката на 1 с (снимок 20 с).
    foreach (_; 0 .. 3)
    {
        assert(ways.stage == RetryStage.backOne);
        assert(ways.select(history, snap, releaseStart, releaseEnd));
        assert(snap.time == 20.0);
    }
    // Три попытки после отката на 5 с (снимок 16 с).
    foreach (_; 0 .. 3)
    {
        assert(ways.stage == RetryStage.backFive);
        assert(ways.select(history, snap, releaseStart, releaseEnd));
        assert(snap.time == 16.0);
    }
    // Три попытки раскачивания на месте застревания.
    foreach (_; 0 .. 3)
    {
        assert(ways.stage == RetryStage.rocking);
        assert(ways.select(history, snap, releaseStart, releaseEnd));
        assert(ways.action == RetryAction.rock);
        assert(snap.time == 21.0);
        assert(releaseEnd - releaseStart == rockProgressWindow,
            "раскачке нужно больше времени, чем обычному газу");
        assert(ways.throttle(releaseStart + 0.1) == gasThrottle);
        assert(ways.throttle(releaseStart + 1.0) == -gasThrottle,
            "вторая половина периода - задний ход");
        ways.noteRestore(releaseStart, 0.0);
        assert(!ways.outOfTime(releaseStart + 5.0));
        assert(ways.outOfTime(releaseStart + 13.0));
    }
    assert(!ways.select(history, snap, releaseStart, releaseEnd),
        "после двенадцати попыток откатов больше нет");
}
