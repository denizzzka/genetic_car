// extern "C" слой PhysX 5 GPU для контракта PhysWorld.
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "PxPhysicsAPI.h"
#include "cooking/PxCooking.h"
#include "extensions/PxD6Joint.h"
#include "extensions/PxSimpleFactory.h"
#include "cudamanager/PxCudaContext.h"

using namespace physx;

namespace {

PxFoundation* gFoundation = nullptr;
PxPhysics* gPhysics = nullptr;
PxMaterial* gMaterial = nullptr;
PxDefaultCpuDispatcher* gDispatcher = nullptr;
PxCudaContextManager* gCudaManager = nullptr;
PxDefaultAllocator gAllocator;
PxDefaultErrorCallback gErrorCallback;
const char* gError = "";
bool gInitFailed = false;
// Материалы по ролям - те же значения, что Jolt берёт из Interaction.
PxMaterial* gGroundMaterial = nullptr;
PxMaterial* gWheelMaterial = nullptr;
PxMaterial* gOtherMaterial = nullptr;

PxMaterial* createPhysicsMaterial()
{
    if (!gMaterial)
    {
        // колесо-грунт: static 0.7, kinetic 0.55, restitution 0.05
        gMaterial = gPhysics->createMaterial(0.7f, 0.55f, 0.05f);
        gGroundMaterial = gMaterial;
        gWheelMaterial = gPhysics->createMaterial(0.7f, 0.55f, 0.05f);
        gOtherMaterial = gPhysics->createMaterial(0.9f, 0.9f, 0.0f);
        gMaterial->setFrictionCombineMode(PxCombineMode::eAVERAGE);
        gWheelMaterial->setFrictionCombineMode(PxCombineMode::eAVERAGE);
        gOtherMaterial->setFrictionCombineMode(PxCombineMode::eAVERAGE);
    }
    return gMaterial;
}

PxMaterial* materialForRole(int role)
{
    createPhysicsMaterial();
    return role == 0 ? gGroundMaterial
        : role == 2 ? gWheelMaterial : gOtherMaterial;
}

enum { roles = 6, maxContacts = 2048 };
int gInteractions[roles][roles];

struct Shape
{
    std::vector<PxShape*> shapes;
    PxHeightField* heightField = nullptr;
};

struct BodyGravity
{
    PxRigidDynamic* body;
    float accel;
};

struct World
{
    PxScene* scene;
    PxMaterial* material;
    PxRigidStatic* ground;
    std::vector<PxRigidActor*> contacts;
    std::vector<BodyGravity> gravities;
};

struct ContactListener: PxSimulationEventCallback
{
    World* world;

    void onConstraintBreak(PxConstraintInfo*, PxU32) override {}
    void onWake(PxActor**, PxU32) override {}
    void onSleep(PxActor**, PxU32) override {}
    void onTrigger(PxTriggerPair*, PxU32) override {}
    void onAdvance(const PxRigidBody* const*, const PxTransform*, PxU32) override {}

    void onContact(const PxContactPairHeader& header, const PxContactPair* pairs,
        PxU32 count) override
    {
        if (!world)
            return;
        for (PxU32 i = 0; i < count; ++i)
        {
            if (!(pairs[i].events & PxPairFlag::eNOTIFY_TOUCH_FOUND))
                continue;
            world->contacts.push_back(static_cast<PxRigidActor*>(header.actors[0]));
            world->contacts.push_back(static_cast<PxRigidActor*>(header.actors[1]));
        }
    }
};

bool ensureInit()
{
    if (gPhysics)
        return true;
    if (gInitFailed)
        return false;
    gFoundation = PxCreateFoundation(PX_PHYSICS_VERSION, gAllocator, gErrorCallback);
    gPhysics = gFoundation
        ? PxCreatePhysics(PX_PHYSICS_VERSION, *gFoundation, PxTolerancesScale())
        : nullptr;
    PxCudaContextManagerDesc desc;
    gCudaManager = gPhysics ? PxCreateCudaContextManager(*gFoundation, desc) : nullptr;
    if (!gPhysics || !gCudaManager || !gCudaManager->contextIsValid())
    {
        gError = "PhysX GPU init failed";
        gInitFailed = true;
        return false;
    }
    gDispatcher = PxDefaultCpuDispatcherCreate(1);
    for (int i = 0; i < roles; ++i)
        for (int j = 0; j < roles; ++j)
            gInteractions[i][j] = 1;
    gInteractions[3][3] = 0; // beam-beam не сталкивается
    gInteractions[3][2] = 0; // beam-wheel не сталкивается
    gInteractions[2][3] = 0;
    for (int i = 0; i < roles; ++i)
    {
        gInteractions[5][i] = 0; // роль 5 - бестелесный мастер
        gInteractions[i][5] = 0;
    }
    return true;
}

PxFilterFlags filterShader(PxFilterObjectAttributes, PxFilterData data0,
    PxFilterObjectAttributes, PxFilterData data1, PxPairFlags& pairFlags,
    const void*, PxU32)
{
    const int a = static_cast<int>(data0.word0);
    const int b = static_cast<int>(data1.word0);
    if (a < 0 || a >= roles || b < 0 || b >= roles)
        return PxFilterFlags();
    const int rule = gInteractions[a][b];
    if (rule == 0)
        return PxFilterFlags(PxFilterFlag::eKILL);
    // Без eSOLVE_CONTACT и eDETECT_DISCRETE_CONTACT контакты не решаются,
    // колёса висят в воздухе даже при визуальном пересечении с землёй.
    pairFlags = PxPairFlag::eSOLVE_CONTACT | PxPairFlag::eDETECT_DISCRETE_CONTACT;
    if (rule == 2)
        pairFlags |= PxPairFlag::eNOTIFY_TOUCH_FOUND;
    return PxFilterFlags();
}

void fail(const char* message)
{
    gError = message;
}

} // namespace

extern "C" const char* pxw_last_error()
{
    return gError;
}

extern "C" void pxw_set_interaction(int a, int b, int mode)
{
    if (a >= 0 && a < roles && b >= 0 && b < roles)
    {
        gInteractions[a][b] = mode;
        gInteractions[b][a] = mode;
    }
}

extern "C" void* pxw_world_create(float gravity)
{
    gError = "";
    if (!ensureInit())
        return nullptr;
    PxSceneDesc desc(gPhysics->getTolerancesScale());
    desc.gravity = PxVec3(0.0f, -gravity, 0.0f);
    desc.cpuDispatcher = gDispatcher;
    desc.filterShader = filterShader;
    if (std::getenv("PX_GPU"))
    {
        desc.cudaContextManager = gCudaManager;
        desc.flags |= PxSceneFlag::eENABLE_GPU_DYNAMICS;
        desc.broadPhaseType = PxBroadPhaseType::eGPU;
    }
    desc.flags |= PxSceneFlag::eDISABLE_SLEEPING;
    PxScene* scene = gPhysics->createScene(desc);
    if (!scene)
    {
        fail("createScene failed");
        return nullptr;
    }
    World* w = new World();
    w->scene = scene;
    w->material = createPhysicsMaterial();
    scene->setSimulationEventCallback(new ContactListener());
    static_cast<ContactListener*>(scene->getSimulationEventCallback())->world = w;
    // Большой плоский ящик вместо бесконечной плоскости: его позу можно
    // двигать под локальный наклон и высоту рельефа без пересоздания формы.
    PxShape* groundShape = gPhysics->createShape(
        PxBoxGeometry(500.0f, 0.5f, 500.0f), *w->material);
    w->ground = PxCreateStatic(*gPhysics,
        PxTransform(PxVec3(0.0f, -0.55f, 0.0f)), *groundShape);
    scene->addActor(*w->ground);
    return w;
}

extern "C" void pxw_world_set_ground_enabled(void* handle, int on)
{
    World* w = static_cast<World*>(handle);
    if (!w || !w->ground)
        return;
    const float y = on ? -0.55f : -1000.0f;
    w->ground->setGlobalPose(PxTransform(PxVec3(0.0f, y, 0.0f)));
}

extern "C" void pxw_world_step(void* handle, float dt)
{
    World* w = static_cast<World*>(handle);
    if (!w)
        return;
    w->contacts.clear();
    for (const BodyGravity& g: w->gravities)
        if (g.accel != 9.81f && g.accel > 0.0f
            && !g.body->getRigidBodyFlags().isSet(PxRigidBodyFlag::eKINEMATIC))
            g.body->addForce(PxVec3(0.0f, -g.accel * g.body->getMass(), 0.0f));
    w->scene->simulate(dt);
    w->scene->fetchResults(true);
}

extern "C" unsigned pxw_world_contacts(void* handle, void** out, unsigned max)
{
    World* w = static_cast<World*>(handle);
    if (!w)
        return 0;
    const unsigned n = static_cast<unsigned>(
        w->contacts.size() < max ? w->contacts.size() : max);
    for (unsigned i = 0; i < n; ++i)
        out[i] = w->contacts[i];
    return n;
}

extern "C" void pxw_world_forget_body(void* worldHandle, void* bodyHandle)
{
    World* w = static_cast<World*>(worldHandle);
    if (!w || !bodyHandle)
        return;
    for (size_t i = 0; i < w->gravities.size(); ++i)
        if (w->gravities[i].body == bodyHandle)
        {
            w->gravities[i] = w->gravities.back();
            w->gravities.pop_back();
            return;
        }
}

extern "C" void pxw_world_destroy(void* handle)
{
    World* w = static_cast<World*>(handle);
    if (!w)
        return;
    PxSimulationEventCallback* cb = w->scene->getSimulationEventCallback();
    w->scene->setSimulationEventCallback(nullptr);
    delete cb;
    PX_RELEASE(w->scene);
    delete w;
}

extern "C" void* pxw_shape_box(float hx, float hy, float hz)
{
    Shape* s = new Shape();
    s->shapes.push_back(gPhysics->createShape(PxBoxGeometry(hx, hy, hz),
        *createPhysicsMaterial()));
    return s;
}

// У PhysX нет примитива-цилиндра: делаем составной из брусьев, как Jolt
// делает tubeSegment. Сигнатура три числа - (radius1, radius2, height).
extern "C" void* pxw_shape_cylinder(float radius1, float radius2, float height)
{
    Shape* s = new Shape();
    const float radius = 0.5f * (radius1 + radius2);
    const float half = radius * 0.5f;
    const float tangent = half * tanf(PxPi / 16.0f) * 1.2f;
    for (int i = 0; i < 16; ++i)
    {
        const float angle = i * 2.0f * PxPi / 16.0f;
        const PxTransform pose(
            PxVec3(half * cosf(angle), 0.0f, half * sinf(angle)),
            PxQuat(angle, PxVec3(0.0f, 1.0f, 0.0f)));
        PxShape* part = gPhysics->createShape(
            PxBoxGeometry(half, height * 0.5f, tangent),
            *createPhysicsMaterial());
        part->setLocalPose(pose);
        s->shapes.push_back(part);
    }
    return s;
}

// Точная геометрия Jolt tubeSegment: 16 брусьев, наружный радиус = outer.
extern "C" void* pxw_shape_tube(float outerRadius, float innerRadius, float height)
{
    Shape* s = new Shape();
    const float rm = 0.5f * (outerRadius + innerRadius);
    const float hr = 0.5f * (outerRadius - innerRadius);
    const float ht = rm * tanf(PxPi / 16.0f) * 1.2f;
    for (int i = 0; i < 16; ++i)
    {
        const float angle = i * 2.0f * PxPi / 16.0f;
        const PxTransform pose(
            PxVec3(rm * cosf(angle), 0.0f, rm * sinf(angle)),
            PxQuat(angle, PxVec3(0.0f, 1.0f, 0.0f)));
        PxShape* part = gPhysics->createShape(
            PxBoxGeometry(hr, height * 0.5f, ht),
            *createPhysicsMaterial());
        part->setLocalPose(pose);
        s->shapes.push_back(part);
    }
    return s;
}

// Высоты приходят как [forward·dims + right]. У heightfield строка идёт по
// локальному X (вправо), столбец по локальному Z (вперёд): транспонируем.
// Нативный heightfield готовится почти мгновенно, в отличие от cooking
// triangle mesh на 73 тыс. треугольников, и не тормозит смену поколений.
extern "C" void* pxw_shape_heightfield(const float* heights, unsigned dims,
    float cell)
{
    if (!gPhysics || !heights || dims < 2)
        return nullptr;
    constexpr float heightScale = 0.001f;
    PxHeightFieldSample* samples = new PxHeightFieldSample[dims * dims];
    for (unsigned f = 0; f < dims; ++f)
        for (unsigned r = 0; r < dims; ++r)
        {
            PxHeightFieldSample& sample = samples[r * dims + f];
            sample.height = static_cast<PxI16>(std::lround(
                heights[f * dims + r] / heightScale));
            sample.materialIndex0 = 0;
            sample.materialIndex1 = 0;
            sample.clearTessFlag();
        }
    PxHeightFieldDesc desc;
    desc.setToDefault();
    desc.nbRows = dims;
    desc.nbColumns = dims;
    desc.format = PxHeightFieldFormat::eS16_TM;
    desc.samples.data = samples;
    desc.samples.stride = sizeof(PxHeightFieldSample);
    PxHeightField* hf = PxCreateHeightField(desc,
        gPhysics->getPhysicsInsertionCallback());
    delete[] samples;
    if (!hf)
        return nullptr;
    Shape* s = new Shape();
    s->heightField = hf;
    s->shapes.push_back(gPhysics->createShape(
        PxHeightFieldGeometry(hf, PxMeshGeometryFlags(), heightScale, cell, cell),
        *createPhysicsMaterial()));
    return s;
}

extern "C" void pxw_shape_destroy(void* handle)
{
    Shape* s = static_cast<Shape*>(handle);
    if (!s)
        return;
    // Формы уже освобождены вместе с телом (actor->release()).
    if (s->heightField)
        s->heightField->release();
    delete s;
}

extern "C" void* pxw_body_create(void* worldHandle, void* shapeHandle,
    float mass, int kinematic, int role, const float* pos, const float* quat)
{
    World* w = static_cast<World*>(worldHandle);
    Shape* s = static_cast<Shape*>(shapeHandle);
    if (!w || !s)
        return nullptr;
    PxTransform pose(PxVec3(pos[0], pos[1], pos[2]),
        PxQuat(quat[0], quat[1], quat[2], quat[3]));
    PxRigidActor* actor = nullptr;
    if (role == 0)
        actor = gPhysics->createRigidStatic(pose);
    else
        actor = gPhysics->createRigidDynamic(pose);
    if (role == 1 && s->shapes.empty())
    {
        // Master - чистая масса без формы; PhysX не считает тела без формы,
        // поэтому вешаем крошечный неконтактирующий ящик.
        PxShape* stub = gPhysics->createShape(PxBoxGeometry(0.01f, 0.01f, 0.01f),
            *w->material);
        PxFilterData data;
        data.word0 = 5;
        stub->setSimulationFilterData(data);
        actor->attachShape(*stub);
    }
    // Опора уже задана plane в world_create; второй огромный box
    // только мешает контактам колёс.
    const bool skipGround = role == 0 && !s->heightField;
    for (PxShape* shape: s->shapes)
    {
        if (skipGround)
            continue;
        // Балки в Jolt - сенсоры: они не толкают тела. В PhysX триггеры с
        // GPU-шиной нестабильны, поэтому формы просто выводим из симуляции.
        if (role == 3)
            shape->setFlag(PxShapeFlag::eSIMULATION_SHAPE, false);
        PxMaterial* mat = materialForRole(role);
        shape->setMaterials(&mat, 1);
        PxFilterData data;
        data.word0 = static_cast<PxU32>(role);
        shape->setSimulationFilterData(data);
        actor->attachShape(*shape);
    }
    if (PxRigidDynamic* body = actor->is<PxRigidDynamic>())
    {
        body->setMass(mass);
        if (kinematic)
            body->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC, true);
    }
    w->scene->addActor(*actor);
    return actor;
}

extern "C" void* pxw_joint_hinge(void* bodyAHandle, void* bodyBHandle,
    const float* point, const float* axis, const float* reference)
{
    PxRigidActor* a = static_cast<PxRigidActor*>(bodyAHandle);
    PxRigidActor* b = static_cast<PxRigidActor*>(bodyBHandle);
    if (!a || !b)
        return nullptr;
    PxVec3 x(axis[0], axis[1], axis[2]);
    if (x.magnitudeSquared() < 1e-12f)
        return nullptr;
    x.normalize();
    // Ось X frame-а - шарнир, ось Y - проекция курса: так нуль угла
    // совпадает с направлением рамы, как в Jolt.
    PxVec3 y(reference[0], reference[1], reference[2]);
    y -= x * x.dot(y);
    if (y.magnitudeSquared() < 1e-12f)
        y = x.cross(PxVec3(0.0f, 1.0f, 0.0f));
    y.normalize();
    const PxVec3 z = x.cross(y);
    const PxQuat q(PxMat33(x, y, z));
    const PxTransform worldFrame(PxVec3(point[0], point[1], point[2]), q);
    const PxTransform frameA = a->getGlobalPose().transformInv(worldFrame);
    const PxTransform frameB = b->getGlobalPose().transformInv(worldFrame);
    PxD6Joint* joint = PxD6JointCreate(*gPhysics, a, frameA, b, frameB);
    if (!joint)
        return nullptr;
    // D6 - единственный шарнир PhysX с GPU-совместимым солвером. Включаем
    // только вращение вокруг X (twist); остальные степени жёстко заперты.
    joint->setMotion(PxD6Axis::eX, PxD6Motion::eLOCKED);
    joint->setMotion(PxD6Axis::eY, PxD6Motion::eLOCKED);
    joint->setMotion(PxD6Axis::eZ, PxD6Motion::eLOCKED);
    joint->setMotion(PxD6Axis::eSWING1, PxD6Motion::eLOCKED);
    joint->setMotion(PxD6Axis::eSWING2, PxD6Motion::eLOCKED);
    joint->setMotion(PxD6Axis::eTWIST, PxD6Motion::eFREE);
    return joint;
}

extern "C" void pxw_joint_set_drive(void* handle, float velocity, float forceLimit)
{
    PxD6Joint* joint = static_cast<PxD6Joint*>(handle);
    if (!joint)
        return;
    // Жёсткость 0 и большое затухание дают чисто скоростной привод, как у
    // PxRevoluteJoint: крутильный момент до forceLimit.
    joint->setDrive(PxD6Drive::eTWIST,
        PxD6JointDrive(0.0f, 1000.0f, forceLimit, true));
    // У D6 знак угловой цели противоположен revolution joint: момент
    // прикладывается к телу B относительно тела A.
    joint->setDriveVelocity(PxVec3(0.0f), PxVec3(-velocity, 0.0f, 0.0f));
}

extern "C" void pxw_joint_set_limit(void* handle, float limit)
{
    PxD6Joint* joint = static_cast<PxD6Joint*>(handle);
    if (!joint)
        return;
    joint->setMotion(PxD6Axis::eTWIST, PxD6Motion::eLIMITED);
    joint->setTwistLimit(PxJointAngularLimitPair(-limit, limit));
}

extern "C" float pxw_joint_angle(void* handle)
{
    PxD6Joint* joint = static_cast<PxD6Joint*>(handle);
    return joint ? joint->getTwistAngle() : 0.0f;
}

extern "C" void pxw_joint_destroy(void* handle)
{
    PxD6Joint* joint = static_cast<PxD6Joint*>(handle);
    if (joint)
        joint->release();
}

extern "C" void pxw_body_destroy(void* handle)
{
    PxRigidActor* actor = static_cast<PxRigidActor*>(handle);
    if (actor)
        actor->release();
}

extern "C" void pxw_world_states(void* worldHandle, void** handles,
    unsigned n, float* out)
{
    (void)worldHandle;
    for (unsigned i = 0; i < n; ++i)
    {
        PxRigidActor* actor = static_cast<PxRigidActor*>(handles[i]);
        float* dst = out + static_cast<size_t>(i) * 13;
        if (!actor)
        {
            for (int k = 0; k < 13; ++k) dst[k] = 0.0f;
            continue;
        }
        const PxTransform p = actor->getGlobalPose();
        dst[0] = p.p.x; dst[1] = p.p.y; dst[2] = p.p.z;
        dst[3] = p.q.x; dst[4] = p.q.y; dst[5] = p.q.z; dst[6] = p.q.w;
        dst[7] = dst[8] = dst[9] = 0.0f;
        dst[10] = dst[11] = dst[12] = 0.0f;
        if (PxRigidDynamic* body = actor->is<PxRigidDynamic>())
        {
            const PxVec3 v = body->getLinearVelocity();
            const PxVec3 av = body->getAngularVelocity();
            dst[7] = v.x; dst[8] = v.y; dst[9] = v.z;
            dst[10] = av.x; dst[11] = av.y; dst[12] = av.z;
        }
    }
}

extern "C" void pxw_body_state(void* handle, float* pos, float* quat,
    float* vel, float* angvel)
{
    PxRigidActor* actor = static_cast<PxRigidActor*>(handle);
    if (!actor)
        return;
    const PxTransform p = actor->getGlobalPose();
    pos[0] = p.p.x; pos[1] = p.p.y; pos[2] = p.p.z;
    quat[0] = p.q.x; quat[1] = p.q.y; quat[2] = p.q.z; quat[3] = p.q.w;
    vel[0] = 0.0f; vel[1] = 0.0f; vel[2] = 0.0f;
    angvel[0] = 0.0f; angvel[1] = 0.0f; angvel[2] = 0.0f;
    if (PxRigidDynamic* body = actor->is<PxRigidDynamic>())
    {
        PxVec3 v = body->getLinearVelocity();
        vel[0] = v.x; vel[1] = v.y; vel[2] = v.z;
        PxVec3 av = body->getAngularVelocity();
        angvel[0] = av.x; angvel[1] = av.y; angvel[2] = av.z;
    }
}

extern "C" void pxw_body_set_state(void* handle, const float* pos,
    const float* quat, const float* vel, const float* angvel)
{
    PxRigidActor* actor = static_cast<PxRigidActor*>(handle);
    if (!actor)
        return;
    actor->setGlobalPose(PxTransform(PxVec3(pos[0], pos[1], pos[2]),
        PxQuat(quat[0], quat[1], quat[2], quat[3])));
    if (PxRigidDynamic* body = actor->is<PxRigidDynamic>())
    {
        body->setLinearVelocity(PxVec3(vel[0], vel[1], vel[2]));
        body->setAngularVelocity(PxVec3(angvel[0], angvel[1], angvel[2]));
    }
}

extern "C" void pxw_body_set_collidable(void* handle, int on)
{
    PxRigidActor* actor = static_cast<PxRigidActor*>(handle);
    if (!actor)
        return;
    const PxU32 n = actor->getNbShapes();
    PxShape* shapes[64];
    if (n == 0 || n > 64)
        return;
    actor->getShapes(shapes, n);
    for (PxU32 i = 0; i < n; ++i)
    {
        const PxFilterData data = shapes[i]->getSimulationFilterData();
        if (data.word0 == 3 || data.word0 == 5)
            continue;
        shapes[i]->setFlag(PxShapeFlag::eSIMULATION_SHAPE, on != 0);
    }
}

extern "C" void pxw_body_force(void* handle, float x, float y, float z)
{
    PxRigidActor* actor = static_cast<PxRigidActor*>(handle);
    if (PxRigidDynamic* body = actor ? actor->is<PxRigidDynamic>() : nullptr)
        body->addForce(PxVec3(x, y, z));
}

extern "C" void pxw_body_torque(void* handle, float x, float y, float z)
{
    PxRigidActor* actor = static_cast<PxRigidActor*>(handle);
    if (PxRigidDynamic* body = actor ? actor->is<PxRigidDynamic>() : nullptr)
        body->addTorque(PxVec3(x, y, z));
}

extern "C" void pxw_body_setup(void* worldHandle, void* handle, float mass,
    const float* inertia, float linearDamping, float angularDamping,
    float cmOffsetX, float cmOffsetY, float cmOffsetZ, float gravityAccel)
{
    World* world = static_cast<World*>(worldHandle);
    PxRigidActor* actor = static_cast<PxRigidActor*>(handle);
    PxRigidDynamic* body = actor ? actor->is<PxRigidDynamic>() : nullptr;
    if (!body || !world)
        return;
    body->setMass(mass > 0.0f ? mass : 1.0f);
    body->setMassSpaceInertiaTensor(PxVec3(inertia[0], inertia[1], inertia[2]));
    body->setLinearDamping(linearDamping);
    body->setAngularDamping(angularDamping);
    body->setCMassLocalPose(PxTransform(PxVec3(cmOffsetX, cmOffsetY, cmOffsetZ)));
    // У PhysX нет gravity factor; нестандартную гравитацию даём силой.
    const bool custom = gravityAccel != 9.81f;
    body->setActorFlag(PxActorFlag::eDISABLE_GRAVITY, custom);
    for (size_t i = 0; i < world->gravities.size(); ++i)
        if (world->gravities[i].body == body)
        {
            world->gravities[i].accel = gravityAccel;
            return;
        }
    world->gravities.push_back(BodyGravity{body, gravityAccel});
}
