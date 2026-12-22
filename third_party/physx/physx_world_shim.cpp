#include <cstdio>
// extern "C" слой PhysX 5 GPU для контракта PhysWorld.
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <cstdint>
#include <vector>

#include "PxPhysicsAPI.h"
#include "cooking/PxCooking.h"
#include "extensions/PxD6Joint.h"
#include "extensions/PxSimpleFactory.h"
#include "cudamanager/PxCudaContext.h"

using namespace physx;

// CUDA-контроль: структуры должны совпадать с gpu_control.cu.
struct GpuControlData
{
    int wheelSlot[8];
    float wheelSign[8];
    float wheelRadius[8];
    float wheelInertia[8];
    int nWheels;
    int steerSlot;
    float throttle;
    float motorPower;
    float desiredX;
    float desiredZ;
    float steerGain;
    float dampGain;
    float maxWheelTorque;
    float maxSteerTorque;
    float slipRatio;
    float launchSpeed;
    float spinGain;
    float maxAccel;
    float lookahead;
    int hasRoute;
};

extern "C" void launchComputeControl(const PxTransform*, const PxVec3*,
    const PxVec3*, const GpuControlData*, int, const float*, unsigned, PxVec3*);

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
static std::mutex gGpuMutex;
static std::mutex gHeightFieldMutex;

// Окна рельефа у всех машин одинаковые: высоты берутся из общего кэша тайлов.
// Один PxHeightField может использоваться несколькими формами, поэтому считаем ссылки.
struct HeightFieldKey
{
    unsigned dims;
    uint64_t cellBits;
    uint64_t hash;

    bool operator==(const HeightFieldKey& o) const
    {
        return dims == o.dims && cellBits == o.cellBits && hash == o.hash;
    }
};

struct HeightFieldKeyHash
{
    size_t operator()(const HeightFieldKey& k) const
    {
        return static_cast<size_t>(k.hash ^ (k.hash >> 32) ^ k.cellBits ^ k.dims);
    }
};

struct CachedHeightField
{
    PxHeightField* field = nullptr;
    unsigned refs = 0;
};

static std::unordered_map<HeightFieldKey, CachedHeightField, HeightFieldKeyHash>
    gHeightFields;

// Все вызовы CUDA/DirectGPU идут под одним локом и с текущим контекстом:
// движок сам снимает контекст после simulate, а соответствия между потоками
// воркеров и мирами из пула нет.
struct GpuGuard
{
    explicit GpuGuard(bool enabled): enabled_(enabled)
    {
        if (enabled_)
        {
            gGpuMutex.lock();
            if (gCudaManager && gCudaManager->contextIsValid())
                gCudaManager->acquireContext();
        }
    }
    ~GpuGuard()
    {
        if (enabled_)
        {
            if (gCudaManager && gCudaManager->contextIsValid())
                gCudaManager->releaseContext();
            gGpuMutex.unlock();
        }
    }
    bool enabled_;
};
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
    bool cachedHeightField = false;
    HeightFieldKey heightFieldKey;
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

    // DirectGPU API: состояние тел живёт на GPU, host-вызовы его не видят.
    bool gpuDirect = false;
    // Дескрипторы DirectGPU обновляются только реальным simulate после
    // добавления тел; до него запись даёт нулевые скорости.
    bool gpuActorsDirty = false;
    bool gpuStateDirty = false;
    std::vector<PxRigidDynamic*> dynamics;
    std::unordered_map<PxRigidActor*, size_t> gpuIndex;
    CUdeviceptr devIndices = 0;
    CUdeviceptr devPoses = 0;
    CUdeviceptr devLinear = 0;
    CUdeviceptr devAngular = 0;
    CUdeviceptr devForces = 0;
    CUdeviceptr devTorques = 0;
    PxRigidDynamicGPUIndex* hostIndices = nullptr;
    PxTransform* hostPoses = nullptr;
    PxVec3* hostLinear = nullptr;
    PxVec3* hostAngular = nullptr;
    PxVec3* hostForces = nullptr;
    PxVec3* hostTorques = nullptr;
    size_t gpuCapacity = 0;
    CUevent gpuEvent = nullptr;
    CUevent torqueEvent = nullptr;
    CUdeviceptr devControls = 0;
    GpuControlData* hostControls = nullptr;
    size_t controlCapacity = 0;
    unsigned controlCount = 0;
    bool readbackWanted = true;
    CUdeviceptr devRoute = 0;
    float* hostRoute = nullptr; // пары (x,right ; z,forward) в PhysX плоскости
    unsigned routePointCount = 0;
    size_t routeCapacity = 0;
};

std::unordered_map<PxRigidActor*, World*> gBodyWorld;

World* worldOf(PxRigidActor* actor)
{
    auto it = gBodyWorld.find(actor);
    return it == gBodyWorld.end() ? nullptr : it->second;
}

/// GPU-состояние тела в host-зеркале после шага; null, если тело не на GPU.
const size_t* gpuIdx(PxRigidActor* actor)
{
    World* w = worldOf(actor);
    if (!w || !w->gpuDirect)
        return nullptr;
    auto it = w->gpuIndex.find(actor);
    return it == w->gpuIndex.end() ? nullptr : &it->second;
}

void ensureGpuCapacity(World* w, size_t need)
{
    if (!w->gpuDirect || need <= w->gpuCapacity)
        return;
    size_t cap = w->gpuCapacity ? w->gpuCapacity * 2 : 128;
    while (cap < need)
        cap *= 2;
    PxCudaContext* cuda = gCudaManager->getCudaContext();
    if (w->devIndices)
    {
        cuda->memFree(w->devIndices);
        cuda->memFree(w->devPoses);
        cuda->memFree(w->devLinear);
        cuda->memFree(w->devAngular);
        cuda->memFree(w->devForces);
        cuda->memFree(w->devTorques);
        cuda->memFree(w->devControls);
    }
    cuda->memAlloc(&w->devIndices, cap * sizeof(PxRigidDynamicGPUIndex));
    cuda->memAlloc(&w->devPoses, cap * sizeof(PxTransform));
    cuda->memAlloc(&w->devLinear, cap * sizeof(PxVec3));
    cuda->memAlloc(&w->devAngular, cap * sizeof(PxVec3));
    cuda->memAlloc(&w->devForces, cap * sizeof(PxVec3));
    cuda->memAlloc(&w->devTorques, cap * sizeof(PxVec3));
    cuda->memAlloc(&w->devControls, cap * sizeof(GpuControlData));
    delete[] w->hostIndices;
    delete[] w->hostPoses;
    delete[] w->hostLinear;
    delete[] w->hostAngular;
    delete[] w->hostForces;
    delete[] w->hostTorques;
    w->hostIndices = new PxRigidDynamicGPUIndex[cap];
    w->hostPoses = new PxTransform[cap];
    w->hostLinear = new PxVec3[cap];
    w->hostAngular = new PxVec3[cap];
    w->hostForces = new PxVec3[cap];
    w->hostTorques = new PxVec3[cap];
    w->hostControls = new GpuControlData[cap];
    w->gpuCapacity = cap;
}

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
    // Машины одного заезда находятся в разных группах и не сталкиваются
    // друг с другом; земля (группа 0) контактирует со всеми.
    if (data0.word1 != 0 && data1.word1 != 0 && data0.word1 != data1.word1)
        return PxFilterFlags(PxFilterFlag::eKILL);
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
    const bool useGpu = std::getenv("PX_GPU") != nullptr;
    if (useGpu && gCudaManager && gCudaManager->contextIsValid())
    {
        desc.cudaContextManager = gCudaManager;
        desc.flags |= PxSceneFlag::eENABLE_GPU_DYNAMICS;
        desc.flags |= PxSceneFlag::eENABLE_DIRECT_GPU_API;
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
    w->gpuDirect = desc.flags.isSet(PxSceneFlag::eENABLE_DIRECT_GPU_API);
    // DirectGPU инициализируется первым шагом после добавления тел
    // (см. gpuActorsDirty в pxw_world_step); здесь шаг не нужен.
    if (w->gpuDirect)
    {
        GpuGuard guard(true);
        PxCudaContext* cuda = gCudaManager->getCudaContext();
        cuda->eventCreate(&w->gpuEvent, 0);
        cuda->eventCreate(&w->torqueEvent, 0);
    }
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

extern "C" int pxw_body_gpu_slot(void* handle)
{
    PxRigidActor* actor = static_cast<PxRigidActor*>(handle);
    World* w = worldOf(actor);
    if (!w || !w->gpuDirect)
        return -1;
    auto it = w->gpuIndex.find(actor);
    return it == w->gpuIndex.end() ? -1 : static_cast<int>(it->second);
}

extern "C" void pxw_world_set_route(void* handle, const float* points,
    unsigned pointCount)
{
    World* w = static_cast<World*>(handle);
    if (!w || !w->gpuDirect || !points || pointCount < 2)
        return;
    GpuGuard guard(true);
    const size_t bytes = static_cast<size_t>(pointCount) * 2 * sizeof(float);
    if (pointCount > w->routeCapacity)
    {
        if (w->devRoute)
            gCudaManager->getCudaContext()->memFree(w->devRoute);
        delete[] w->hostRoute;
        gCudaManager->getCudaContext()->memAlloc(&w->devRoute, bytes);
        w->hostRoute = new float[pointCount * 2];
        w->routeCapacity = pointCount;
    }
    std::memcpy(w->hostRoute, points, bytes);
    gCudaManager->getCudaContext()->memcpyHtoD(w->devRoute, w->hostRoute, bytes);
    w->routePointCount = pointCount;
}

extern "C" void pxw_world_set_control(void* handle, unsigned car,
    unsigned nWheels, const int* wheelSlots, const float* wheelSigns,
    int masterSlot, float throttle, float motorPower, float desiredX,
    float desiredZ, float steerGain, float dampGain, float maxWheelTorque,
    float maxSteerTorque, float slipRatio, float launchSpeed, float spinGain,
    float maxAccel, const float* radii, const float* inertias)
{
    World* w = static_cast<World*>(handle);
    if (!w || !w->gpuDirect || car >= 64)
        return;
    GpuGuard guard(true);
    ensureGpuCapacity(w, car + 1);
    GpuControlData& c = w->hostControls[car];
    c.nWheels = static_cast<int>(nWheels < 8 ? nWheels : 8);
    for (unsigned i = 0; i < 8; ++i)
    {
        c.wheelSlot[i] = i < nWheels ? wheelSlots[i] : -1;
        c.wheelSign[i] = i < nWheels ? wheelSigns[i] : 0.0f;
        c.wheelRadius[i] = i < nWheels ? radii[i] : 1.0f;
        c.wheelInertia[i] = i < nWheels ? inertias[i] : 1.0f;
    }
    c.steerSlot = masterSlot;
    c.throttle = throttle;
    c.motorPower = motorPower;
    c.desiredX = desiredX;
    c.desiredZ = desiredZ;
    c.steerGain = steerGain;
    c.dampGain = dampGain;
    c.maxWheelTorque = maxWheelTorque;
    c.maxSteerTorque = maxSteerTorque;
    c.slipRatio = slipRatio;
    c.launchSpeed = launchSpeed;
    c.spinGain = spinGain;
    c.maxAccel = maxAccel;
    c.lookahead = 3.0f;
    c.hasRoute = w->routePointCount >= 2 ? 1 : 0;
    if (car + 1 > w->controlCount)
        w->controlCount = car + 1;
}

extern "C" void pxw_world_set_readback(void* handle, int on)
{
    World* w = static_cast<World*>(handle);
    if (w)
        w->readbackWanted = on != 0;
}

static void worldStepImpl(World* w, float dt, unsigned count)
{
    if (!w)
        return;
    GpuGuard guard(w->gpuDirect);
    w->contacts.clear();
    for (const BodyGravity& g: w->gravities)
        if (g.accel != 9.81f && g.accel > 0.0f
            && !g.body->getRigidBodyFlags().isSet(PxRigidBodyFlag::eKINEMATIC))
        {
            const PxVec3 extra(0.0f, -g.accel * g.body->getMass(), 0.0f);
            if (w->gpuDirect)
            {
                auto it = w->gpuIndex.find(g.body);
                if (it != w->gpuIndex.end())
                    w->hostForces[it->second] += extra;
            }
            else
                g.body->addForce(extra);
        }

    if (w->gpuDirect && !w->dynamics.empty())
    {
        if (w->gpuActorsDirty)
        {
            // Дескрипторы новых тел появляются только после реального шага;
            // до него любые DirectGPU-записи дают illegal address.
            w->scene->simulate(1e-6f);
            w->scene->fetchResults(true);
            w->gpuActorsDirty = false;
        }
        PxCudaContext* cuda = gCudaManager->getCudaContext();
        ensureGpuCapacity(w, w->dynamics.size());
        const PxU32 n = static_cast<PxU32>(w->dynamics.size());
        for (size_t i = 0; i < w->dynamics.size(); ++i)
            w->hostIndices[i] = w->dynamics[i]->getGPUIndex();
        cuda->memcpyHtoD(w->devIndices, w->hostIndices,
            n * sizeof(PxRigidDynamicGPUIndex));
        PxDirectGPUAPI& api = w->scene->getDirectGPUAPI();
        if (w->gpuStateDirty)
        {
            cuda->memcpyHtoD(w->devPoses, w->hostPoses, n * sizeof(PxTransform));
            cuda->memcpyHtoD(w->devLinear, w->hostLinear, n * sizeof(PxVec3));
            cuda->memcpyHtoD(w->devAngular, w->hostAngular, n * sizeof(PxVec3));
            api.setRigidDynamicData(reinterpret_cast<const void*>(w->devPoses),
                reinterpret_cast<const PxRigidDynamicGPUIndex*>(w->devIndices),
                PxRigidDynamicGPUAPIWriteType::eGLOBAL_POSE, n, nullptr, w->gpuEvent);
            api.setRigidDynamicData(reinterpret_cast<const void*>(w->devLinear),
                reinterpret_cast<const PxRigidDynamicGPUIndex*>(w->devIndices),
                PxRigidDynamicGPUAPIWriteType::eLINEAR_VELOCITY, n, nullptr, w->gpuEvent);
            api.setRigidDynamicData(reinterpret_cast<const void*>(w->devAngular),
                reinterpret_cast<const PxRigidDynamicGPUIndex*>(w->devIndices),
                PxRigidDynamicGPUAPIWriteType::eANGULAR_VELOCITY, n, nullptr, w->gpuEvent);
            w->gpuStateDirty = false;
        }
        cuda->memcpyHtoD(w->devForces, w->hostForces, n * sizeof(PxVec3));
        api.setRigidDynamicData(reinterpret_cast<const void*>(w->devForces),
            reinterpret_cast<const PxRigidDynamicGPUIndex*>(w->devIndices),
            PxRigidDynamicGPUAPIWriteType::eFORCE, n, nullptr, w->gpuEvent);
        // Host-моменты (привод/антипробуксовка) - базовые; GPU может добавить
        // поверх, например руль. Так смешанный режим не теряет привод.
        cuda->memcpyHtoD(w->devTorques, w->hostTorques, n * sizeof(PxVec3));
        if (w->controlCount)
        {
            cuda->memcpyHtoD(w->devControls, w->hostControls,
                w->controlCount * sizeof(GpuControlData));
            launchComputeControl(
                reinterpret_cast<const PxTransform*>(w->devPoses),
                reinterpret_cast<const PxVec3*>(w->devLinear),
                reinterpret_cast<const PxVec3*>(w->devAngular),
                reinterpret_cast<const GpuControlData*>(w->devControls),
                static_cast<int>(w->controlCount),
                reinterpret_cast<const float*>(w->devRoute),
                w->routePointCount,
                reinterpret_cast<PxVec3*>(w->devTorques));
            cuda->eventRecord(w->torqueEvent, 0);
        }
        api.setRigidDynamicData(reinterpret_cast<const void*>(w->devTorques),
            reinterpret_cast<const PxRigidDynamicGPUIndex*>(w->devIndices),
            PxRigidDynamicGPUAPIWriteType::eTORQUE, n,
                w->controlCount ? w->torqueEvent : nullptr, w->gpuEvent);
        std::memset(w->hostForces, 0, n * sizeof(PxVec3));
        std::memset(w->hostTorques, 0, n * sizeof(PxVec3));

        for (unsigned k = 0; k < count; ++k)
        {
            // Силы и моменты живут только до следующего simulate: повторяем
            // запись из уже загруженного GPU-буфера без host-копирований.
            if (k)
            {
                api.setRigidDynamicData(reinterpret_cast<const void*>(w->devForces),
                    reinterpret_cast<const PxRigidDynamicGPUIndex*>(w->devIndices),
                    PxRigidDynamicGPUAPIWriteType::eFORCE, n, nullptr, w->gpuEvent);
                api.setRigidDynamicData(reinterpret_cast<const void*>(w->devTorques),
                    reinterpret_cast<const PxRigidDynamicGPUIndex*>(w->devIndices),
                    PxRigidDynamicGPUAPIWriteType::eTORQUE, n,
                w->controlCount ? w->torqueEvent : nullptr, w->gpuEvent);
            }
            w->scene->simulate(dt);
            w->scene->fetchResults(true);
        }

        if (w->readbackWanted)
        {
            api.getRigidDynamicData(reinterpret_cast<void*>(w->devPoses),
                reinterpret_cast<const PxRigidDynamicGPUIndex*>(w->devIndices),
                PxRigidDynamicGPUAPIReadType::eGLOBAL_POSE, n, nullptr, w->gpuEvent);
            api.getRigidDynamicData(reinterpret_cast<void*>(w->devLinear),
                reinterpret_cast<const PxRigidDynamicGPUIndex*>(w->devIndices),
                PxRigidDynamicGPUAPIReadType::eLINEAR_VELOCITY, n, nullptr, w->gpuEvent);
            api.getRigidDynamicData(reinterpret_cast<void*>(w->devAngular),
                reinterpret_cast<const PxRigidDynamicGPUIndex*>(w->devIndices),
                PxRigidDynamicGPUAPIReadType::eANGULAR_VELOCITY, n, nullptr, w->gpuEvent);
            cuda->eventSynchronize(w->gpuEvent);
            cuda->memcpyDtoH(w->hostPoses, w->devPoses, n * sizeof(PxTransform));
            cuda->memcpyDtoH(w->hostLinear, w->devLinear, n * sizeof(PxVec3));
            cuda->memcpyDtoH(w->hostAngular, w->devAngular, n * sizeof(PxVec3));
        }
    }
    else
    {
        for (unsigned k = 0; k < count; ++k)
        {
            w->scene->simulate(dt);
            w->scene->fetchResults(true);
        }
    }
}

extern "C" void pxw_world_step(void* handle, float dt)
{
    worldStepImpl(static_cast<World*>(handle), dt, 1);
}

extern "C" void pxw_world_step_batch(void* handle, float dt, unsigned count)
{
    worldStepImpl(static_cast<World*>(handle), dt, count ? count : 1);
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

extern "C" void pxw_body_set_group(void* handle, unsigned group)
{
    PxRigidActor* actor = static_cast<PxRigidActor*>(handle);
    if (!actor)
        return;
    const PxU32 n = actor->getNbShapes();
    for (PxU32 i = 0; i < n; ++i)
    {
        PxShape* shape = nullptr;
        actor->getShapes(&shape, 1, i);
        if (!shape)
            continue;
        PxFilterData data = shape->getSimulationFilterData();
        data.word1 = group;
        shape->setSimulationFilterData(data);
    }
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
    if (w->gpuDirect)
    {
        GpuGuard guard(true);
        PxCudaContext* cuda = gCudaManager->getCudaContext();
        if (w->gpuEvent)
            cuda->eventDestroy(w->gpuEvent);
        if (w->torqueEvent)
            cuda->eventDestroy(w->torqueEvent);
    }
    if (w->gpuDirect && w->devIndices)
    {
        GpuGuard guard(true);
        PxCudaContext* cuda = gCudaManager->getCudaContext();
        cuda->memFree(w->devIndices);
        cuda->memFree(w->devPoses);
        cuda->memFree(w->devLinear);
        cuda->memFree(w->devAngular);
        cuda->memFree(w->devForces);
        cuda->memFree(w->devTorques);
        if (w->devControls)
            cuda->memFree(w->devControls);
    }
    delete[] w->hostIndices;
    delete[] w->hostPoses;
    delete[] w->hostLinear;
    delete[] w->hostAngular;
    delete[] w->hostForces;
    delete[] w->hostTorques;
    delete[] w->hostControls;
    for (PxRigidActor* actor: w->dynamics)
        gBodyWorld.erase(actor);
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
    uint64_t hash = 1469598103934665603ull;
    for (unsigned f = 0; f < dims; ++f)
        for (unsigned r = 0; r < dims; ++r)
        {
            PxHeightFieldSample& sample = samples[r * dims + f];
            sample.height = static_cast<PxI16>(std::lround(
                heights[f * dims + r] / heightScale));
            sample.materialIndex0 = 0;
            sample.materialIndex1 = 0;
            sample.clearTessFlag();
            hash ^= static_cast<uint64_t>(
                static_cast<uint16_t>(sample.height)) + 0x9e3779b97f4a7c15ull;
            hash *= 1099511628211ull;
        }
    HeightFieldKey key;
    key.dims = dims;
    std::memcpy(&key.cellBits, &cell, sizeof(cell));
    key.hash = hash;

    PxHeightField* hf = nullptr;
    {
        std::lock_guard<std::mutex> lock(gHeightFieldMutex);
        auto it = gHeightFields.find(key);
        if (it != gHeightFields.end())
        {
            ++it->second.refs;
            hf = it->second.field;
        }
    }
    if (!hf)
    {
        PxHeightFieldDesc desc;
        desc.setToDefault();
        desc.nbRows = dims;
        desc.nbColumns = dims;
        desc.format = PxHeightFieldFormat::eS16_TM;
        desc.samples.data = samples;
        desc.samples.stride = sizeof(PxHeightFieldSample);
        hf = PxCreateHeightField(desc,
            gPhysics->getPhysicsInsertionCallback());
        if (hf)
        {
            std::lock_guard<std::mutex> lock(gHeightFieldMutex);
            CachedHeightField cached;
            cached.field = hf;
            cached.refs = 1;
            gHeightFields.emplace(key, cached);
        }
    }
    delete[] samples;
    if (!hf)
        return nullptr;
    Shape* s = new Shape();
    s->heightField = hf;
    s->cachedHeightField = true;
    s->heightFieldKey = key;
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
    if (s->heightField && s->cachedHeightField)
    {
        std::lock_guard<std::mutex> lock(gHeightFieldMutex);
        auto it = gHeightFields.find(s->heightFieldKey);
        if (it != gHeightFields.end() && --it->second.refs == 0)
        {
            it->second.field->release();
            gHeightFields.erase(it);
        }
    }
    else if (s->heightField)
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
    // Динамические тела в DirectGPU добавляются в сцену только после
    // set_state: созданные в нуле, они не могут быть подвинуты host-API.
    // Статическая земля добавляется сразу - у неё нет set_state.
    if (!w->gpuDirect || !actor->is<PxRigidDynamic>())
        w->scene->addActor(*actor);
    if (PxRigidDynamic* body = actor->is<PxRigidDynamic>())
    {
        if (w->gpuDirect)
        {
            GpuGuard guard(true);
            ensureGpuCapacity(w, w->dynamics.size() + 1);
            const size_t i = w->dynamics.size();
            w->gpuIndex[actor] = i;
            w->dynamics.push_back(body);
            w->hostIndices[i] = body->getGPUIndex();
            w->hostForces[i] = PxVec3(0.0f);
            w->hostTorques[i] = PxVec3(0.0f);
            w->gpuActorsDirty = true;
        }
    }
    gBodyWorld[actor] = w;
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
    if (!actor)
        return;
    World* w = worldOf(actor);
    if (w && w->gpuDirect)
    {
        GpuGuard guard(true);
        w->gpuActorsDirty = true;
    }
    if (w)
    {
        w->gpuIndex.erase(actor);
        for (size_t i = 0; i < w->dynamics.size(); ++i)
            if (w->dynamics[i] == actor)
            {
                w->dynamics.erase(w->dynamics.begin() + static_cast<long>(i));
                break;
            }
        w->gpuIndex.clear();
        for (size_t i = 0; i < w->dynamics.size(); ++i)
            w->gpuIndex[w->dynamics[i]] = i;
    }
    gBodyWorld.erase(actor);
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
        const size_t* idx = gpuIdx(actor);
        World* w = worldOf(actor);
        if (idx && w)
        {
            const PxTransform& p = w->hostPoses[*idx];
            dst[0] = p.p.x; dst[1] = p.p.y; dst[2] = p.p.z;
            dst[3] = p.q.x; dst[4] = p.q.y; dst[5] = p.q.z; dst[6] = p.q.w;
            const PxVec3& v = w->hostLinear[*idx];
            const PxVec3& av = w->hostAngular[*idx];
            dst[7] = v.x; dst[8] = v.y; dst[9] = v.z;
            dst[10] = av.x; dst[11] = av.y; dst[12] = av.z;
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
    const size_t* idx = gpuIdx(actor);
    World* w = worldOf(actor);
    if (idx && w)
    {
        const PxTransform& p = w->hostPoses[*idx];
        pos[0] = p.p.x; pos[1] = p.p.y; pos[2] = p.p.z;
        quat[0] = p.q.x; quat[1] = p.q.y; quat[2] = p.q.z; quat[3] = p.q.w;
        const PxVec3& v = w->hostLinear[*idx];
        const PxVec3& av = w->hostAngular[*idx];
        vel[0] = v.x; vel[1] = v.y; vel[2] = v.z;
        angvel[0] = av.x; angvel[1] = av.y; angvel[2] = av.z;
        return;
    }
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
    const size_t* idx = gpuIdx(actor);
    World* w = worldOf(actor);
    if (idx && w)
    {
        const size_t i = *idx;
        const PxTransform target(PxVec3(pos[0], pos[1], pos[2]),
            PxQuat(quat[0], quat[1], quat[2], quat[3]));
        if (!actor->getScene())
        {
            // Пока тело вне сцены, host-запись разрешена даже после инициализации
            // DirectGPU: так стартовая поза не схлопывает тела в нуле.
            actor->setGlobalPose(target);
            if (PxRigidDynamic* body = actor->is<PxRigidDynamic>())
            {
                body->setLinearVelocity(PxVec3(vel[0], vel[1], vel[2]));
                body->setAngularVelocity(PxVec3(angvel[0], angvel[1], angvel[2]));
            }
            w->scene->addActor(*actor);
        }
        w->hostPoses[i] = target;
        w->hostLinear[i] = PxVec3(vel[0], vel[1], vel[2]);
        w->hostAngular[i] = PxVec3(angvel[0], angvel[1], angvel[2]);
        w->gpuStateDirty = true;
        return;
    }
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
    const size_t* idx = gpuIdx(actor);
    World* w = worldOf(actor);
    if (idx && w)
        w->hostForces[*idx] += PxVec3(x, y, z);
    else if (PxRigidDynamic* body = actor ? actor->is<PxRigidDynamic>() : nullptr)
        body->addForce(PxVec3(x, y, z));
}

extern "C" void pxw_body_torque(void* handle, float x, float y, float z)
{
    PxRigidActor* actor = static_cast<PxRigidActor*>(handle);
    const size_t* idx = gpuIdx(actor);
    World* w = worldOf(actor);
    if (idx && w)
        w->hostTorques[*idx] += PxVec3(x, y, z);
    else if (PxRigidDynamic* body = actor ? actor->is<PxRigidDynamic>() : nullptr)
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
