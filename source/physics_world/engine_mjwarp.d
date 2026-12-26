/**
 * Живой бэкенд MuJoCo Warp: тот же GPU-воркер и то же ядро управления, что и
 * headless-отбор (`--engine mjwarp`). Тела D и шарниры нужны только модели
 * машины и рендеру; управления и контакты считает воркер на GPU.
 */
module physics_world.engine_mjwarp;

import std.algorithm : max;
import std.exception : enforce;

import dlib.math.vector;
import dlib.math.quaternion;

import frame.frame : Frame;
import physics_world.engine;
import physics_world.physics : placedFrame;
import physics_world.mjwarp : MjLiveSnapshot, mjLiveInit, mjLiveStep,
    mjLiveSave, mjLiveRestore, mjLiveGrid, mjOutcome, mjMaxWheels,
    mjMaxJoints;
import physics_world.physics : RunOutcome;
import physics_world.terrain : TerrainConfig;

private final class MjWarpShape : PhysShape
{
    vec3 halfExtent;
    float radius;
    float height;
}

private final class MjWarpBody : PhysBody
{
    private MjWarpWorld world_;
    private BodyRole role_;
    private PhysShape shape_;
    private size_t tag_;
    private Vector3f pos_;
    private Quaternionf rot_ = Quaternionf(0.0f, 0.0f, 0.0f, 1.0f);
    private Vector3f vel_;
    private Vector3f angVel_;
    private Vector3f localCom_;
    private float mass_;
    private Vector3f inertia_;
    private float gravity_ = 9.80665f;
    private float linDamp_;
    private Vector3f angDamp_;
    private bool collidable_ = true;

    this(MjWarpWorld w, BodyRole role, PhysShape shape)
    {
        world_ = w;
        role_ = role;
        shape_ = shape;
    }

    PhysWorld physWorld() @property { return world_; }
    BodyRole role() @property const { return role_; }
    PhysShape shape() @property { return shape_; }
    void tag(size_t t) @property { tag_ = t; }
    size_t tag() @property const { return tag_; }

    Vector3f worldPosition() @property { return pos_; }
    Quaternionf worldRotation() @property { return rot_; }
    Quaternionf worldFrameRotation() @property { return rot_; }
    void worldRotation(Quaternionf carRot) @property { rot_ = carRot; }
    void worldTransform(const vec3 carPos, const Quaternionf carRot) @property
    {
        pos_ = Vector3f(carPos.x, carPos.y, carPos.z);
        rot_ = carRot;
    }
    void setWorldPosition(const vec3 carPos)
    {
        pos_ = Vector3f(carPos.x, carPos.y, carPos.z);
    }

    Vector3f velocity() @property { return vel_; }
    void velocity(Vector3f v) @property { vel_ = v; }
    Vector3f angularVelocity() @property { return angVel_; }
    void angularVelocity(Vector3f w) @property { angVel_ = w; }

    Vector3f worldCenterOfMass() @property { return pos_ + rot_.rotate(localCom_); }
    void localCenterOfMass(Vector3f offset) @property { localCom_ = offset; }
    void mass(float m) @property { mass_ = m; }
    void inertia(Vector3f principal) @property { inertia_ = principal; }
    void gravity(float accel) @property { gravity_ = accel; }
    void linearDamping(float damping) @property { linDamp_ = damping; }
    void angularDamping(Vector3f damping) @property { angDamp_ = damping; }
    void collidable(bool on) @property { collidable_ = on; }

    void addForce(Vector3f f) {}
    void addTorque(Vector3f t) {}
    void syncPose() {}
}

private final class MjWarpJoint : PhysSteerJoint
{
    private PhysBody a_, b_;
    private float targetYaw_;

    this(PhysBody a, PhysBody b)
    {
        a_ = a;
        b_ = b;
    }

    PhysBody bodyA() @property { return a_; }
    PhysBody bodyB() @property { return b_; }
    void targetYaw(float yaw) @property { targetYaw_ = yaw; }
    float targetYaw() @property const { return targetYaw_; }
    float yawNow() @property const { return targetYaw_; }
}

/// Мир-MJWarp: один живой заезд, шагающий тем же GPU-ядром, что и отбор.
final class MjWarpWorld : PhysWorld
{
    private Frame frame_;
    private TerrainConfig cfg_;
    private bool initialized_;
    private MjLiveSnapshot snap_;
    private MjWarpBody[] bodies_;
    private ContactPair[] emptyContacts_;
    private double simTime_;
    private float throttle_ = 1.0f;
    private Vector3f gridCenter_;
    private bool relCaptured_;
    private Vector3f frameRelPos_;
    private Quaternionf frameRelRot_;
    private Vector3f steerRelPos_;
    private Quaternionf steerRelRot_;
    private Vector3f[mjMaxJoints] bogieRelPos_;
    private Quaternionf[mjMaxJoints] bogieRelRot_;
    private bool[mjMaxJoints] bogieCaptured_;

    /// Каркас и рельеф задаёт вьюер при старте живого заезда.
    void configureLive(const Frame frame, const TerrainConfig cfg)
    {
        frame_ = placedFrame(frame);
        cfg_ = cfg;
        initialized_ = false;
        simTime_ = 0.0;
        throttle_ = 1.0f;
        gridCenter_ = Vector3f(0.0f, 0.0f, 0.0f);
        relCaptured_ = false;
        bogieCaptured_[] = false;
    }

    /// Вердикт GPU-ядра за последний шаг, без догадок на стороне D.
    bool liveDone() @property const { return initialized_ && snap_.done; }
    RunOutcome liveOutcome() @property
    {
        return initialized_ ? mjOutcome(snap_.outcome) : RunOutcome.none;
    }
    double liveTime() @property const { return simTime_; }
    double liveProgress() @property const { return initialized_ ? snap_.farthest : 0.0; }

    /// Газ живого заезда: в обычном режиме 1.0, во время отката - из политики D.
    void liveThrottle(float value) @property { throttle_ = value; }

    private void ensureInit()
    {
        if (initialized_)
            return;
        enforce(frame_.nodes.length > 0, "mjwarp live: каркас не задан");
        import physics_world.car : Buggy;
        mjLiveInit(new Buggy(frame_), cfg_);
        initialized_ = true;
        // Захват смещений до первого шага: иначе первая поза тележки
        // сохраняет ошибку накопившегося поворота рамы.
        applySnapshot(mjLiveStep(0));
    }

    private void applySnapshot(const MjLiveSnapshot s)
    {
        snap_ = s;
        import std.math : abs;
        // Кэш высот на GPU покрывает ±64 м: перецентрируем заранее, пока машина
        // не подошла к краю, иначе в ядре включится медленный аналитический фолбэк.
        if (initialized_
            && (abs(s.framePos.x - gridCenter_.x) > 32.0f
                || abs(s.framePos.y - gridCenter_.y) > 32.0f))
        {
            gridCenter_ = Vector3f(s.framePos.x, s.framePos.y, 0.0f);
            mjLiveGrid(gridCenter_, cfg_);
        }
        // Ось колеса в MuJoCo - локальный Z геома, в меше и модели D - локальный Y.
        // dlib.Quaternionf задаётся как (x, y, z, w): поворот +90° вокруг X.
        Quaternionf wheelAxisFix =
            Quaternionf(0.70710678f, 0.0f, 0.0f, 0.70710678f);

        // Мастер D стоит в ЦМ рамы, а тело frame в MuJoCo - в начале каркаса;
        // вилка D имеет собственный базис сборки. Оба смещения неизменны и
        // захватываются до первого шага.
        if (!relCaptured_)
        {
            MjWarpBody frameBody, steerBody;
            foreach (b; bodies_)
                if (b.role == BodyRole.master)
                {
                    if (frameBody is null)
                        frameBody = b;
                    else
                    {
                        steerBody = b;
                        break;
                    }
                }
            Quaternionf gpuFrame = s.frameRot;
            if (frameBody !is null && steerBody !is null)
            {
                frameRelPos_ = gpuFrame.conj.rotate(
                    frameBody.pos_ - Vector3f(s.framePos.x, s.framePos.y, s.framePos.z));
                frameRelRot_ = gpuFrame.conj * frameBody.rot_;
                Quaternionf gpuSteer = s.steerRot;
                steerRelPos_ = gpuSteer.conj.rotate(
                    steerBody.pos_ - Vector3f(s.steerPos.x, s.steerPos.y, s.steerPos.z));
                steerRelRot_ = gpuSteer.conj * steerBody.rot_;
                relCaptured_ = true;
            }
        }

        foreach (side; 0 .. mjMaxJoints)
        {
            if (!s.jointActive[side] || bogieCaptured_[side])
                continue;
            MjWarpBody bb;
            foreach (b; bodies_)
                if (b.role == BodyRole.bogie && b.tag == side)
                {
                    bb = b;
                    break;
                }
            if (bb !is null)
            {
                Quaternionf gpuBogie = s.jointRot[side];
                bogieRelPos_[side] = gpuBogie.conj.rotate(
                    bb.pos_ - Vector3f(s.jointPos[side].x,
                        s.jointPos[side].y, s.jointPos[side].z));
                bogieRelRot_[side] = gpuBogie.conj * bb.rot_;
                bogieCaptured_[side] = true;
            }
        }

        Vector3f framePos;
        Quaternionf frameRot;
        size_t masterIdx = 0;
        foreach (b; bodies_)
        {
            if (b.role == BodyRole.master)
            {
                if (masterIdx == 0)
                {
                    frameRot = s.frameRot;
                    framePos = Vector3f(s.framePos.x, s.framePos.y, s.framePos.z)
                        + frameRot.rotate(frameRelPos_);
                    b.pos_ = framePos;
                    b.rot_ = frameRot * frameRelRot_;
                    b.vel_ = Vector3f(s.frameVel.x, s.frameVel.y, s.frameVel.z);
                    b.angVel_ = Vector3f(s.frameAngVel.x, s.frameAngVel.y, s.frameAngVel.z);
                }
                else if (masterIdx == 1 && relCaptured_)
                {
                    Quaternionf gpuSteer = s.steerRot;
                    b.pos_ = Vector3f(s.steerPos.x, s.steerPos.y, s.steerPos.z)
                        + gpuSteer.rotate(steerRelPos_);
                    b.rot_ = gpuSteer * steerRelRot_;
                }
                masterIdx++;
            }
            else if (b.role == BodyRole.bogie && b.tag < mjMaxJoints
                && bogieCaptured_[b.tag])
            {
                const size_t side = b.tag;
                Quaternionf gb = s.jointRot[side];
                b.pos_ = Vector3f(s.jointPos[side].x, s.jointPos[side].y,
                    s.jointPos[side].z) + gb.rotate(bogieRelPos_[side]);
                b.rot_ = gb * bogieRelRot_[side];
            }
            else if (b.role == BodyRole.wheel && b.tag < mjMaxWheels
                && s.wheels[b.tag].active)
            {
                const wp = s.wheels[b.tag];
                Quaternionf qWheel = wp.orientation;
                b.pos_ = Vector3f(wp.position.x, wp.position.y, wp.position.z);
                b.rot_ = qWheel * wheelAxisFix;
                b.vel_ = Vector3f(wp.velocity.x, wp.velocity.y, wp.velocity.z);
            }
        }
    }

    void step(double dt)
    {
        ensureInit();
        applySnapshot(mjLiveStep(1, throttle_));
        simTime_ += dt;
    }

    void stepBatch(double dt, uint count)
    {
        ensureInit();
        applySnapshot(mjLiveStep(count, throttle_));
        simTime_ += dt * count;
    }

    double updateRate() @property { return 120.0; }
    void useCallingThread() {}

    immutable vec3 right() @property { return vec3(1.0f, 0.0f, 0.0f); }
    immutable vec3 forward() @property { return vec3(0.0f, -1.0f, 0.0f); }
    immutable vec3 up() @property { return vec3(0.0f, 0.0f, 1.0f); }

    vec3 toEnginePos(const vec3 carPos) { return carPos; }
    vec3 toCarPos(const vec3 enginePos) { return enginePos; }
    vec3 toEngineDir(const vec3 carDir) { return carDir; }
    vec3 toCarDir(const vec3 engineDir) { return engineDir; }
    Quaternionf toEngineRot(const Quaternionf carRot) { return carRot; }
    Quaternionf toCarRot(const Quaternionf engineRot) { return engineRot; }

    PhysShape boxShape(const vec3 halfExtent)
    {
        auto s = new MjWarpShape;
        s.halfExtent = halfExtent;
        return s;
    }

    PhysShape cylinderShape(float radius1, float radius2, float height)
    {
        auto s = new MjWarpShape;
        s.radius = max(radius1, radius2);
        s.height = height;
        return s;
    }

    PhysShape tubeShape(float outerRadius, float innerRadius, float height)
    {
        auto s = new MjWarpShape;
        s.radius = outerRadius;
        s.height = height;
        return s;
    }

    PhysShape triangleMeshShape(const float[] vertices, const float[] normals,
        const uint[] indices)
    {
        return new MjWarpShape;
    }

    PhysBody createFlatGround(float halfExtent, uint cells, float topZ)
    {
        auto b = new MjWarpBody(this, BodyRole.ground, null);
        bodies_ ~= b;
        return b;
    }

    PhysBody createHeightfieldGround(const float[] heights, uint dims, float cell,
        const vec3 origin)
    {
        auto b = new MjWarpBody(this, BodyRole.ground, null);
        bodies_ ~= b;
        return b;
    }

    PhysBody createBody(BodyRole role, BodyMotion motion, PhysShape shape,
        float mass)
    {
        auto b = new MjWarpBody(this, role, shape);
        b.mass(mass);
        bodies_ ~= b;
        return b;
    }

    void destroyBody(PhysBody body) {}
    void destroyShape(PhysShape shape) {}

    PhysAxleJoint newAxleJoint(PhysBody wheel, PhysBody master,
        const vec3 pivotMaster)
    {
        return new MjWarpJoint(master, wheel);
    }

    PhysSteerJoint newSteerJoint(PhysBody steer, PhysBody master,
        const vec3 pivotSteer, const vec3 pivotMaster, const vec3 armUp,
        float limit)
    {
        return new MjWarpJoint(master, steer);
    }

    override void newRevoluteJoint(PhysBody a, PhysBody b, const vec3 pivotCar,
        const vec3 axisCar, float minAngle, float maxAngle,
        float stiffness = 0.0f, float damping = 0.0f, bool limited = true)
    {
    }

    override void newBallJoint(PhysBody a, PhysBody b, const vec3 pivotCar)
    {
    }

    void setInteraction(in Interaction rule) {}
    const(ContactPair)[] contacts() const { return emptyContacts_; }
    bool supportsSnapshot() @property { return initialized_; }
    ubyte[] saveSnapshot()
    {
        return initialized_ ? mjLiveSave() : null;
    }
    bool restoreSnapshot(const ubyte[] image)
    {
        if (!initialized_)
            return false;
        if (!mjLiveRestore(image))
            return false;
        import std.conv : to;
        if (image.length)
            simTime_ = (cast(string) image).to!double / 120.0;
        applySnapshot(mjLiveStep(0));
        return true;
    }

    void clearScene()
    {
        bodies_ = null;
        initialized_ = false;
        simTime_ = 0.0;
        throttle_ = 1.0f;
        gridCenter_ = Vector3f(0.0f, 0.0f, 0.0f);
        relCaptured_ = false;
        bogieCaptured_[] = false;
    }

    void dispose()
    {
        clearScene();
    }
}
