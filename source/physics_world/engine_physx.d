/**
 * Бэкенд PhysX 5 GPU по контракту PhysWorld.
 *
 * Тела, формы и шаги идут через C-слой `libphysx_world_shim.so`; оси каркаса
 * переводятся в оси PhysX (вверх Y) так же, как в бэкенде Jolt. Шарниры пока
 * ведутся на стороне D позиционной подтяжкой: C-слой отдаёт тела, а не
 * низкоуровневые joint-объекты PhysX.
 */
module physics_world.engine_physx;

import core.sys.posix.dlfcn : dlopen, dlsym, RTLD_NOW;
import std.math : lround;
import std.string : toStringz;

import dlib.math.quaternion : Quaternionf;
import dlib.math.utils : clamp;
import dlib.math.vector : Vector3f, vec3;

import physics_world.contactlog : ContactLog;
import physics_world.engine;

extern(C) alias WorldCreateFn = void* function(float);
extern(C) alias WorldStepFn = void function(void*, float);
extern(C) alias WorldStepBatchFn = void function(void*, float, uint);
extern(C) alias WorldContactsFn = uint function(void*, void**, uint);
extern(C) alias WorldDestroyFn = void function(void*);
extern(C) alias WorldSetGroundEnabledFn = void function(void*, int);
extern(C) alias BodySetGroupFn = void function(void*, uint);
extern(C) alias BodyGpuSlotFn = int function(void*);
extern(C) alias WorldSetControlFn = void function(void*, uint, uint, const(int)*,
    const(float)*, int, float, float, float, float, float, float, float, float,
    float, float, float, float, const(float)*, const(float)*);
extern(C) alias WorldSetReadbackFn = void function(void*, int);
extern(C) alias WorldSetRouteFn = void function(void*, const(float)*, uint);
extern(C) alias ShapeFn = void* function(float, float, float);
extern(C) alias HeightFieldFn = void* function(const(float)*, uint, float);
extern(C) alias ShapeDestroyFn = void function(void*);
extern(C) alias BodyCreateFn = void* function(void*, void*, float, int, int,
    const(float)*, const(float)*);
extern(C) alias BodyDestroyFn = void function(void*);
extern(C) alias WorldForgetFn = void function(void*, void*);
extern(C) alias BodyStateFn = void function(void*, float*, float*, float*, float*);
extern(C) alias WorldStatesFn = void function(void*, void**, uint, float*);
extern(C) alias BodySetStateFn = void function(void*, const(float)*, const(float)*,
    const(float)*, const(float)*);
extern(C) alias BodyVectorFn = void function(void*, float, float, float);
extern(C) alias BodyCollidableFn = void function(void*, int);
extern(C) alias BodySetupFn = void function(void*, void*, float, const(float)*,
    float, float, float, float, float, float);
extern(C) alias JointCreateFn = void* function(void*, void*, const(float)*,
    const(float)*, const(float)*);
extern(C) alias JointDriveFn = void function(void*, float, float);
extern(C) alias JointLimitFn = void function(void*, float);
extern(C) alias JointAngleFn = float function(void*);
extern(C) alias JointDestroyFn = void function(void*);
extern(C) alias InteractionFn = void function(int, int, int);
extern(C) alias ErrorFn = const(char)* function();

private __gshared PhysXLib lib_;
private __gshared bool tried_;
private __gshared Object pxInitLock_ = new Object();

private struct PhysXLib
{
    void* handle;
    WorldCreateFn worldCreate;
    WorldStepFn worldStep;
    WorldStepBatchFn worldStepBatch;
    WorldContactsFn worldContacts;
    WorldDestroyFn worldDestroy;
    WorldSetGroundEnabledFn setGroundEnabled;
    BodySetGroupFn bodySetGroup;
    BodyGpuSlotFn bodyGpuSlot;
    WorldSetControlFn worldSetControl;
    WorldSetReadbackFn worldSetReadback;
    WorldSetRouteFn worldSetRoute;
    ShapeFn shapeBox;
    ShapeFn shapeCylinder;
    ShapeFn shapeTube;
    HeightFieldFn shapeHeightField;
    ShapeDestroyFn shapeDestroy;
    BodyCreateFn bodyCreate;
    BodyDestroyFn bodyDestroy;
    WorldForgetFn worldForgetBody;
    BodyStateFn bodyState;
    WorldStatesFn worldStates;
    BodySetStateFn bodySetState;
    BodyVectorFn bodyForce;
    BodyVectorFn bodyTorque;
    BodyCollidableFn bodyCollidable;
    BodySetupFn bodySetup;
    InteractionFn setInteraction;
    JointCreateFn jointCreate;
    JointDriveFn jointDrive;
    JointLimitFn jointLimit;
    JointAngleFn jointAngle;
    JointDestroyFn jointDestroy;
    ErrorFn lastError;

    static PhysXLib* instance()
    {
        if (tried_)
            return lib_.handle ? &lib_ : null;
        synchronized (pxInitLock_)
            return init();
    }

    private static PhysXLib* init()
    {
        if (tried_)
            return lib_.handle ? &lib_ : null;
        tried_ = true;
        lib_.handle = dlopen("libphysx_world_shim.so".toStringz, RTLD_NOW);
        if (lib_.handle is null)
            return null;
        lib_.worldCreate = cast(WorldCreateFn) sym(lib_.handle, "pxw_world_create");
        lib_.worldStep = cast(WorldStepFn) sym(lib_.handle, "pxw_world_step");
        lib_.worldStepBatch = cast(WorldStepBatchFn) sym(lib_.handle,
            "pxw_world_step_batch");
        lib_.worldContacts = cast(WorldContactsFn) sym(lib_.handle, "pxw_world_contacts");
        lib_.worldDestroy = cast(WorldDestroyFn) sym(lib_.handle, "pxw_world_destroy");
        lib_.setGroundEnabled = cast(WorldSetGroundEnabledFn) sym(lib_.handle,
            "pxw_world_set_ground_enabled");
        lib_.bodySetGroup = cast(BodySetGroupFn) sym(lib_.handle,
            "pxw_body_set_group");
        lib_.bodyGpuSlot = cast(BodyGpuSlotFn) sym(lib_.handle,
            "pxw_body_gpu_slot");
        lib_.worldSetControl = cast(WorldSetControlFn) sym(lib_.handle,
            "pxw_world_set_control");
        lib_.worldSetReadback = cast(WorldSetReadbackFn) sym(lib_.handle,
            "pxw_world_set_readback");
        lib_.worldSetRoute = cast(WorldSetRouteFn) sym(lib_.handle,
            "pxw_world_set_route");
        lib_.shapeBox = cast(ShapeFn) sym(lib_.handle, "pxw_shape_box");
        lib_.shapeCylinder = cast(ShapeFn) sym(lib_.handle, "pxw_shape_cylinder");
        lib_.shapeTube = cast(ShapeFn) sym(lib_.handle, "pxw_shape_tube");
        lib_.shapeHeightField = cast(HeightFieldFn) sym(lib_.handle,
            "pxw_shape_heightfield");
        lib_.shapeDestroy = cast(ShapeDestroyFn) sym(lib_.handle, "pxw_shape_destroy");
        lib_.bodyCreate = cast(BodyCreateFn) sym(lib_.handle, "pxw_body_create");
        lib_.bodyDestroy = cast(BodyDestroyFn) sym(lib_.handle, "pxw_body_destroy");
        lib_.worldForgetBody = cast(WorldForgetFn) sym(lib_.handle,
            "pxw_world_forget_body");
        lib_.bodyState = cast(BodyStateFn) sym(lib_.handle, "pxw_body_state");
        lib_.worldStates = cast(WorldStatesFn) sym(lib_.handle, "pxw_world_states");
        lib_.bodySetState = cast(BodySetStateFn) sym(lib_.handle, "pxw_body_set_state");
        lib_.bodyForce = cast(BodyVectorFn) sym(lib_.handle, "pxw_body_force");
        lib_.bodyTorque = cast(BodyVectorFn) sym(lib_.handle, "pxw_body_torque");
        lib_.bodyCollidable = cast(BodyCollidableFn) sym(lib_.handle,
            "pxw_body_set_collidable");
        lib_.bodySetup = cast(BodySetupFn) sym(lib_.handle, "pxw_body_setup");
        lib_.setInteraction = cast(InteractionFn) sym(lib_.handle, "pxw_set_interaction");
        lib_.jointCreate = cast(JointCreateFn) sym(lib_.handle, "pxw_joint_hinge");
        lib_.jointDrive = cast(JointDriveFn) sym(lib_.handle, "pxw_joint_set_drive");
        lib_.jointLimit = cast(JointLimitFn) sym(lib_.handle, "pxw_joint_set_limit");
        lib_.jointAngle = cast(JointAngleFn) sym(lib_.handle, "pxw_joint_angle");
        lib_.jointDestroy = cast(JointDestroyFn) sym(lib_.handle, "pxw_joint_destroy");
        lib_.lastError = cast(ErrorFn) sym(lib_.handle, "pxw_last_error");
        if (lib_.worldCreate is null || lib_.worldStep is null
            || lib_.bodyCreate is null || lib_.bodyState is null)
        {
            lib_.handle = null;
            return null;
        }
        return &lib_;
    }

    private static void* sym(void* h, string name)
    {
        return dlsym(h, name.toStringz);
    }
}

immutable Quaternionf carToPhysXQuat =
    Quaternionf(-0.70710678f, 0.0f, 0.0f, 0.70710678f);
immutable Quaternionf physXToCarQuat =
    Quaternionf(0.70710678f, 0.0f, 0.0f, 0.70710678f);

/// Jolt сам держит целевой угол шарнира; PhysX требует подавать привод
/// каждый физический шаг, иначе зажатая между тактами скорость уводит руль.
void applySteerDrive(PhysSteerJoint joint)
{
    if (auto px = cast(PhysXJoint)joint)
        px.driveToTarget();
}

private int roleCode(BodyRole role)
{
    final switch (role)
    {
        case BodyRole.ground: return 0;
        case BodyRole.master: return 1;
        case BodyRole.wheel: return 2;
        case BodyRole.beam: return 3;
        case BodyRole.obstacle: return 4;
    }
}

private struct State
{
    float[3] pos;
    float[4] quat;
    float[3] vel;
    float[3] angvel;
}

private class PhysXShape: PhysShape
{
    void* handle;
    this(void* h)
    {
        handle = h;
    }
    ~this()
    {
        if (handle !is null && PhysXLib.instance() !is null)
            PhysXLib.instance().shapeDestroy(handle);
    }
}

final class PhysXBody: PhysBody
{
    PhysXWorld world_;
    void* handle;
    BodyRole role_;
    size_t tag_;
    PhysShape shape_;
    BodyMotion motion_;
    Vector3f comOffset_;
    Vector3f pos_;
    Quaternionf rot_;
    Vector3f vel_;
    Vector3f angvel_;
    float gravity_;
    float mass_;
    Vector3f inertia_;
    float linearDamping_;
    float angularDamping_;

    this(PhysXWorld world, void* handle, BodyRole role, BodyMotion motion,
        PhysShape shape, const vec3 carPos, const Quaternionf carRot)
    {
        world_ = world;
        this.handle = handle;
        role_ = role;
        motion_ = motion;
        shape_ = shape;
        pos_ = carPos;
        rot_ = carRot;
        mass_ = 10.0f;
        inertia_ = vec3(1.0f, 1.0f, 1.0f);
        vel_ = vec3(0.0f, 0.0f, 0.0f);
        angvel_ = vec3(0.0f, 0.0f, 0.0f);
        comOffset_ = vec3(0.0f, 0.0f, 0.0f);
        linearDamping_ = 0.0f;
        angularDamping_ = 0.0f;
        gravity_ = 9.81f;
    }

    override PhysWorld physWorld() @property { return world_; }
    override BodyRole role() @property const { return role_; }
    override PhysShape shape() @property { return shape_; }
    override void tag(size_t t) @property { tag_ = t; }
    override size_t tag() @property const { return tag_; }

    override Vector3f worldPosition() @property { return pos_; }
    override Quaternionf worldRotation() @property { return rot_; }
    override Quaternionf worldFrameRotation() @property { return rot_; }
    override Vector3f velocity() @property { return vel_; }
    override Vector3f angularVelocity() @property { return angvel_; }
    override Vector3f worldCenterOfMass() @property { return pos_ + comOffset_; }

    override void worldRotation(Quaternionf carRot) @property
    {
        rot_ = carRot;
        push();
    }

    override void worldTransform(const vec3 carPos, const Quaternionf carRot) @property
    {
        pos_ = carPos;
        rot_ = carRot;
        push();
    }

    override void setWorldPosition(const vec3 carPos)
    {
        pos_ = carPos;
        push();
    }

    override void velocity(Vector3f v) @property
    {
        vel_ = v;
        push();
    }

    override void angularVelocity(Vector3f w) @property
    {
        angvel_ = w;
        push();
    }

    override void localCenterOfMass(Vector3f offset) @property
    {
        comOffset_ = offset;
        pushSetup();
    }

    override void mass(float m) @property
    {
        mass_ = m;
        pushSetup();
    }
    override void inertia(Vector3f principal) @property
    {
        inertia_ = principal;
        pushSetup();
    }
    override void gravity(float accel) @property
    {
        gravity_ = accel;
        pushSetup();
    }
    override void linearDamping(float damping) @property
    {
        linearDamping_ = damping;
        pushSetup();
    }
    override void angularDamping(Vector3f damping) @property
    {
        angularDamping_ = damping.x;
        pushSetup();
    }
    override void collidable(bool on) @property
    {
        PhysXLib.instance().bodyCollidable(handle, on ? 1 : 0);
    }

    override void addForce(Vector3f f)
    {
        const Vector3f e = world_.toEngineDir(f);
        synchronized (world_.lock_)
            PhysXLib.instance().bodyForce(handle, e.x, e.y, e.z);
    }

    override void addTorque(Vector3f t)
    {
        const Vector3f e = world_.toEngineDir(t);
        synchronized (world_.lock_)
            PhysXLib.instance().bodyTorque(handle, e.x, e.y, e.z);
    }

    override void syncPose() { push(); }

    /// Кинематическая балка: вся поза и скорости одним вызовом в движок.
    void setKinematicState(const vec3 carPos, const Quaternionf carRot,
        Vector3f carVel, Vector3f carAngVel)
    {
        pos_ = carPos;
        rot_ = carRot;
        vel_ = carVel;
        angvel_ = carAngVel;
        push();
    }

    private void push()
    {
        const Vector3f p = world_.toEnginePos(pos_);
        const Quaternionf r = world_.toEngineRot(rot_);
        const Vector3f v = world_.toEngineDir(vel_);
        const Vector3f w = world_.toEngineDir(angvel_);
        float[3] fp = [p.x, p.y, p.z];
        float[4] fq = [r.x, r.y, r.z, r.w];
        float[3] fv = [v.x, v.y, v.z];
        float[3] fw = [w.x, w.y, w.z];
        synchronized (world_.lock_)
            PhysXLib.instance().bodySetState(handle, fp.ptr, fq.ptr, fv.ptr, fw.ptr);
    }

    private void pull()
    {
        State s;
        PhysXLib.instance().bodyState(handle, s.pos.ptr, s.quat.ptr,
            s.vel.ptr, s.angvel.ptr);
        pos_ = world_.toCarPos(vec3(s.pos[0], s.pos[1], s.pos[2]));
        rot_ = world_.toCarRot(Quaternionf(s.quat[0], s.quat[1], s.quat[2], s.quat[3]));
        vel_ = world_.toCarDir(vec3(s.vel[0], s.vel[1], s.vel[2]));
        angvel_ = world_.toCarDir(vec3(s.angvel[0], s.angvel[1], s.angvel[2]));
    }

    private void pullFrom(const(float)* s)
    {
        pos_ = world_.toCarPos(vec3(s[0], s[1], s[2]));
        rot_ = world_.toCarRot(Quaternionf(s[3], s[4], s[5], s[6]));
        vel_ = world_.toCarDir(vec3(s[7], s[8], s[9]));
        angvel_ = world_.toCarDir(vec3(s[10], s[11], s[12]));
    }

    private void pushSetup()
    {
        // Масса, инерция и демпфирование задаются при создании тела; здесь
        // значения лишь фиксируются повторно через C-слой.
        float[3] inertia = [inertia_.x, inertia_.y, inertia_.z];
        const Vector3f e = world_.toEngineDir(comOffset_);
        synchronized (world_.lock_)
            PhysXLib.instance().bodySetup(world_.handle_, handle, mass_, inertia.ptr,
                linearDamping_, angularDamping_, e.x, e.y, e.z, gravity_);
    }
}

private class PhysXJoint: PhysSteerJoint
{
    PhysBody bodyA_;
    PhysBody bodyB_;
    void* handle_;
    float limit_;
    float target_;

    this(PhysXWorld world, PhysBody a, PhysBody b, const vec3 pointCar,
        const vec3 axisCar, const vec3 refCar, float limit)
    {
        bodyA_ = a;
        bodyB_ = b;
        limit_ = limit;
        target_ = 0.0f;

        const vec3 ep = world.toEnginePos(pointCar);
        const vec3 ea = world.toEngineDir(axisCar);
        const vec3 er = world.toEngineDir(refCar);
        float[3] fp = [ep.x, ep.y, ep.z];
        float[3] fa = [ea.x, ea.y, ea.z];
        float[3] fr = [er.x, er.y, er.z];
        handle_ = PhysXLib.instance().jointCreate(
            (cast(PhysXBody)a).handle, (cast(PhysXBody)b).handle,
            fp.ptr, fa.ptr, fr.ptr);
        if (limit > 0.0f)
            PhysXLib.instance().jointLimit(handle_, limit);
    }

    override PhysBody bodyA() @property { return bodyA_; }
    override PhysBody bodyB() @property { return bodyB_; }
    override void targetYaw(float yaw) @property
    {
        target_ = clamp(yaw, -limit_, limit_);
    }

    /// Привод к цели считается каждый физический шаг: цель угла меняется
    /// редко, а удерживать её надо непрерывно.
    void driveToTarget()
    {
        // Jolt: пружина 4 Гц, момент до 60 Нм. 2π·4 - круговая частота
        // той же пружины, переведённая в целевую скорость привода PhysX.
        const float error = target_ - yawNow();
        PhysXLib.instance().jointDrive(handle_, -error * 25.13274f, 60.0f);
    }
    override float targetYaw() @property const { return target_; }
    override float yawNow() @property const
    {
        return -PhysXLib.instance().jointAngle(cast(void*)handle_);
    }

    private void dispose()
    {
        if (handle_ !is null)
            PhysXLib.instance().jointDestroy(handle_);
        handle_ = null;
    }
}

final class PhysXWorld: PhysWorld
{
    private void* handle_;
    private PhysXBody[] bodies_;
    private PhysXShape[] shapes_;
    private PhysXJoint[] joints_;
    private PhysXBody[void*] byHandle_;
    private ContactLog* log_;
    private bool disposed_;
    private Object lock_ = new Object();
    private void*[] stateHandles_;
    private float[] stateBuf_;

    this()
    {
        synchronized (lock_)
        {
        auto lib = PhysXLib.instance();
        if (lib is null)
            throw new Exception("нет libphysx_world_shim.so");
        handle_ = lib.worldCreate(9.81f);
        if (handle_ is null)
        {
            const char* p = lib.lastError !is null ? lib.lastError() : null;
            import core.stdc.string : strlen;
            const string msg = p is null ? "создание PhysX-мира не удалось"
                : cast(string) p[0 .. strlen(p)].idup;
            throw new Exception(msg);
        }
        import dlib.core.memory : New;
        log_ = New!ContactLog();
        }
    }

    override void step(double dt)
    {
        synchronized (lock_)
        {
        auto lib = PhysXLib.instance();
        lib.worldStep(handle_, cast(float)dt);
        readStates(*lib);
        }
    }

    override void stepBatch(double dt, uint count)
    {
        synchronized (lock_)
        {
        auto lib = PhysXLib.instance();
        if (lib.worldStepBatch !is null)
            lib.worldStepBatch(handle_, cast(float)dt, count);
        else
            foreach (_; 0 .. count)
                lib.worldStep(handle_, cast(float)dt);
        readStates(*lib);
        }
    }

    private void readStates(ref PhysXLib lib)
    {
        if (stateHandles_.length != bodies_.length)
        {
            stateHandles_ = new void*[bodies_.length];
            stateBuf_ = new float[bodies_.length * 13];
        }
        // Тела пересоздаются при смене окна рельефа - обновляем указатели.
        foreach (i, body; bodies_)
            stateHandles_[i] = body.handle;
        lib.worldStates(handle_, stateHandles_.ptr,
            cast(uint)bodies_.length, stateBuf_.ptr);
        foreach (i, body; bodies_)
            body.pullFrom(stateBuf_.ptr + i * 13);
        void*[2048] found;
        const uint n = lib.worldContacts(handle_, found.ptr, cast(uint)found.length);
        log_.clear();
        foreach (i; 0 .. n / 2)
        {
            auto a = found[i * 2] in byHandle_;
            auto b = found[i * 2 + 1] in byHandle_;
            if (a !is null && b !is null)
                log_.add(*a, *b);
        }
    }

    void setBodyGroup(PhysBody body, uint group)
    {
        auto lib = PhysXLib.instance();
        if (lib.bodySetGroup !is null)
        {
            auto px = cast(PhysXBody) body;
            if (px !is null)
                lib.bodySetGroup(px.handle, group);
        }
    }

    int gpuSlot(PhysBody body)
    {
        auto lib = PhysXLib.instance();
        if (lib.bodyGpuSlot is null)
            return -1;
        auto px = cast(PhysXBody) body;
        return px !is null ? lib.bodyGpuSlot(px.handle) : -1;
    }

    void setGpuControl(uint car, const(int)[] slots, const(float)[] signs,
        int master, float throttle, float motorPower, float desiredX,
        float desiredZ, float steerGain, float dampGain, float maxWheelTorque,
        float maxSteerTorque, float slipRatio, float launchSpeed,
        float spinGain, float maxAccel, const(float)[] radii,
        const(float)[] inertias)
    {
        auto lib = PhysXLib.instance();
        if (lib.worldSetControl !is null)
            lib.worldSetControl(handle_, car, cast(uint)slots.length,
                slots.ptr, signs.ptr, master, throttle, motorPower,
                desiredX, desiredZ, steerGain, dampGain, maxWheelTorque,
                maxSteerTorque, slipRatio, launchSpeed, spinGain, maxAccel,
                radii.ptr, inertias.ptr);
    }

    void setGpuReadback(bool on)
    {
        auto lib = PhysXLib.instance();
        if (lib.worldSetReadback !is null)
            lib.worldSetReadback(handle_, on ? 1 : 0);
    }

    void setGpuRoute(const(float)[] points)
    {
        auto lib = PhysXLib.instance();
        if (lib.worldSetRoute !is null && points.length >= 4)
            lib.worldSetRoute(handle_, points.ptr, cast(uint)(points.length / 2));
    }

    override double updateRate() @property { return 120.0; }
    override void useCallingThread() {}
    override immutable vec3 right() @property { return vec3(1, 0, 0); }
    override immutable vec3 forward() @property { return vec3(0, -1, 0); }
    override immutable vec3 up() @property { return vec3(0, 0, 1); }

    override vec3 toEnginePos(const vec3 carPos)
    {
        return vec3(carPos.x, carPos.z, -carPos.y);
    }

    override vec3 toCarPos(const vec3 enginePos)
    {
        return vec3(enginePos.x, -enginePos.z, enginePos.y);
    }

    override vec3 toEngineDir(const vec3 carDir)
    {
        return vec3(carDir.x, carDir.z, -carDir.y);
    }

    override vec3 toCarDir(const vec3 engineDir)
    {
        Quaternionf c = carToPhysXQuat;
        return c.conj.rotate(engineDir);
    }

    override Quaternionf toEngineRot(const Quaternionf carRot)
    {
        Quaternionf c = carToPhysXQuat;
        Quaternionf cr = carRot;
        return c * cr;
    }

    override Quaternionf toCarRot(const Quaternionf engineRot)
    {
        Quaternionf c = carToPhysXQuat;
        Quaternionf er = engineRot;
        return c.conj * er;
    }

    override PhysShape boxShape(const vec3 halfExtent)
    {
        auto s = new PhysXShape(PhysXLib.instance().shapeBox(
            halfExtent.x, halfExtent.y, halfExtent.z));
        shapes_ ~= s;
        return s;
    }

    override PhysShape cylinderShape(float radius1, float radius2, float height)
    {
        auto s = new PhysXShape(PhysXLib.instance().shapeCylinder(radius1, radius2, height));
        shapes_ ~= s;
        return s;
    }

    override PhysShape tubeShape(float outerRadius, float innerRadius, float height)
    {
        auto s = new PhysXShape(PhysXLib.instance().shapeTube(outerRadius, innerRadius, height));
        shapes_ ~= s;
        return s;
    }

    override PhysShape triangleMeshShape(const float[] vertices,
        const float[] normals, const uint[] indices)
    {
        // Cooking для triangle mesh пока не делаем: кабина аппроксимируется ящиком.
        return boxShape(vec3(0.3f, 0.3f, 0.3f));
    }

    override PhysBody createFlatGround(float halfExtent, uint cells, float topZ)
    {
        PhysXLib.instance().setGroundEnabled(handle_, 1);
        auto shape = boxShape(vec3(halfExtent, 0.05f, halfExtent));
        // Пол в C-слое уже лежит в y=0; тело создаётся статическим.
        return createBody(BodyRole.ground, BodyMotion.staticBody, shape, 0.0f);
    }

    override PhysBody createHeightfieldGround(const float[] heights, uint dims,
        float cell, const vec3 origin)
    {
        auto shape = new PhysXShape(PhysXLib.instance().shapeHeightField(
            heights.ptr, dims, cell));
        shapes_ ~= shape;
        auto body = createBody(BodyRole.ground, BodyMotion.staticBody, shape, 0.0f);
        // Меш построен в осях движка: поворот каркаса его перекосил бы.
        body.worldTransform(origin, physXToCarQuat);
        PhysXLib.instance().setGroundEnabled(handle_, 0);

        // Новое окно может оказаться выше машины: mesh не выталкивает тела,
        // уже оказавшиеся под поверхностью, поэтому поднимаем их над ней.
        vec3 focus;
        bool haveFocus;
        float lowest = float.max;
        foreach (b; bodies_)
        {
            if (b.role == BodyRole.master)
            {
                focus = b.worldPosition;
                haveFocus = true;
            }
            if (b.role == BodyRole.wheel)
                lowest = lowest < b.worldPosition.z - 0.3f
                    ? lowest : b.worldPosition.z - 0.3f;
        }
        if (haveFocus && lowest < float.max)
        {
            const int r = cast(int)lround((focus.x - origin.x) / cell);
            const int f = cast(int)lround((origin.y - focus.y) / cell);
            if (r >= 0 && r < dims && f >= 0 && f < dims)
            {
                const float h = heights[cast(size_t)f * dims + r];
                if (lowest < h - 0.01f)
                {
                    const float dy = h - lowest + 0.01f;
                    foreach (b; bodies_)
                        if (b.motion_ == BodyMotion.dynamicBody)
                            b.setWorldPosition(b.worldPosition + vec3(0, 0, dy));
                }
            }
        }
        return body;
    }

    override PhysBody createBody(BodyRole role, BodyMotion motion,
        PhysShape shape, float mass)
    {
        auto pxShape = cast(PhysXShape)shape;
        const vec3 p = vec3(0.0f, 0.0f, 0.0f);
        const Quaternionf r = Quaternionf.identity;
        const Vector3f ep = toEnginePos(p);
        const Quaternionf er = toEngineRot(r);
        float[3] fp = [ep.x, ep.y, ep.z];
        float[4] fq = [er.x, er.y, er.z, er.w];
        void* h;
        synchronized (lock_)
            h = PhysXLib.instance().bodyCreate(handle_, pxShape.handle, mass,
                motion == BodyMotion.kinematicBody ? 1 : 0,
                roleCode(role), fp.ptr, fq.ptr);
        if (h is null)
            throw new Exception("PhysX: не удалось создать тело");
        auto body = new PhysXBody(this, h, role, motion, shape, p, r);
        body.mass_ = mass;
        body.pushSetup();
        bodies_ ~= body;
        byHandle_[h] = body;
        return body;
    }

    override void destroyBody(PhysBody body)
    {
        auto b = cast(PhysXBody)body;
        if (b is null)
            return;
        byHandle_.remove(b.handle);
        synchronized (lock_)
        {
            PhysXLib.instance().worldForgetBody(handle_, b.handle);
            PhysXLib.instance().bodyDestroy(b.handle);
        }
        b.handle = null;
        foreach (i, x; bodies_)
            if (x is b)
            {
                bodies_ = bodies_[0 .. i] ~ bodies_[i + 1 .. $];
                break;
            }
    }

    override void destroyShape(PhysShape shape)
    {
        auto s = cast(PhysXShape)shape;
        if (s !is null)
            s.handle = null;
    }

    override PhysAxleJoint newAxleJoint(PhysBody wheel, PhysBody master,
        const vec3 pivotMaster)
    {
        const vec3 pointCar = master.worldPosition
            + master.worldRotation.rotate(pivotMaster);
        const vec3 axleCar = wheel.worldRotation.rotate(vec3(0.0f, 1.0f, 0.0f));
        const vec3 upCar = master.worldRotation.rotate(vec3(0.0f, 0.0f, 1.0f));
        auto j = new PhysXJoint(this, master, wheel, pointCar, axleCar,
            upCar, 0.0f);
        joints_ ~= j;
        return j;
    }

    override PhysSteerJoint newSteerJoint(PhysBody steer, PhysBody master,
        const vec3 pivotSteer, const vec3 pivotMaster, const vec3 armUp,
        float limit)
    {
        const vec3 pointCar = master.worldPosition
            + master.worldRotation.rotate(pivotMaster);
        // Как в Jolt: ось шарнира - armUp в осях рулевого тела, а не рамы.
        const vec3 axisCar = steer.worldRotation.rotate(armUp);
        const vec3 frontCar = master.worldRotation.rotate(vec3(0.0f, -1.0f, 0.0f));
        auto j = new PhysXJoint(this, master, steer, pointCar, axisCar,
            frontCar, limit);
        joints_ ~= j;
        return j;
    }

    override void setInteraction(in Interaction rule)
    {
        const int mode = rule.response == ContactResponse.ignore ? 0
            : rule.response == ContactResponse.resolveAndReport ? 2 : 1;
        PhysXLib.instance().setInteraction(roleCode(rule.a), roleCode(rule.b), mode);
    }

    override const(ContactPair)[] contacts() const
    {
        return log_.pairs;
    }

    override bool supportsSnapshot() @property { return true; }

    override ubyte[] saveSnapshot()
    {
        ubyte[] bytes;
        foreach (body; bodies_)
        {
            State s;
            PhysXLib.instance().bodyState(body.handle, s.pos.ptr, s.quat.ptr,
                s.vel.ptr, s.angvel.ptr);
            foreach (v; s.pos) putFloat(bytes, v);
            foreach (v; s.quat) putFloat(bytes, v);
            foreach (v; s.vel) putFloat(bytes, v);
            foreach (v; s.angvel) putFloat(bytes, v);
        }
        return bytes;
    }

    private static void putFloat(ref ubyte[] dst, float v)
    {
        const ubyte* p = cast(const(ubyte)*)&v;
        dst ~= p[0 .. float.sizeof];
    }

    override bool restoreSnapshot(const ubyte[] image)
    {
        const size_t per = 13 * float.sizeof;
        if (image.length != bodies_.length * per)
            return false;
        size_t off;
        foreach (body; bodies_)
        {
            State s;
            foreach (ref v; s.pos) { v = *cast(float*)image[off .. off + 4].ptr; off += 4; }
            foreach (ref v; s.quat) { v = *cast(float*)image[off .. off + 4].ptr; off += 4; }
            foreach (ref v; s.vel) { v = *cast(float*)image[off .. off + 4].ptr; off += 4; }
            foreach (ref v; s.angvel) { v = *cast(float*)image[off .. off + 4].ptr; off += 4; }
            PhysXLib.instance().bodySetState(body.handle, s.pos.ptr, s.quat.ptr,
                s.vel.ptr, s.angvel.ptr);
            body.pull();
        }
        return true;
    }

    override void clearScene()
    {
        synchronized (lock_)
            foreach (body; bodies_)
                if (body.handle !is null)
                {
                    PhysXLib.instance().worldForgetBody(handle_, body.handle);
                    PhysXLib.instance().bodyDestroy(body.handle);
                }
        bodies_ = null;
        foreach (joint; joints_)
            joint.dispose();
        joints_ = null;
        byHandle_ = null;
        log_.clear();
    }

    override void dispose()
    {
        if (disposed_)
            return;
        clearScene();
        synchronized (lock_)
            PhysXLib.instance().worldDestroy(handle_);
        handle_ = null;
        disposed_ = true;
    }
}
