// extern "C" слой над PhysX 5 GPU: D видит только эти функции.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <new>

#include "PxPhysicsAPI.h"
#include "cudamanager/PxCudaContext.h"

using namespace physx;

namespace {

struct Batch
{
    PxFoundation* foundation;
    PxPhysics* physics;
    PxDefaultCpuDispatcher* dispatcher;
    PxCudaContextManager* cudaManager;
    PxScene* scene;
    PxMaterial* material;
    PxU32 count;
    PxU32* indicesHost;
    CUdeviceptr indicesDevice;
    CUdeviceptr posesDevice;
    CUdeviceptr forcesDevice;
    CUdeviceptr* snapPoses;
    CUdeviceptr* snapLinVel;
    CUdeviceptr* snapAngVel;
    CUdeviceptr* bodyPoses;
    CUdeviceptr* bodyLinVel;
    CUdeviceptr* bodyAngVel;
    PxRigidDynamic** bodies;
    PxTransform* posesHost;
    enum { snapshotSlots = 7 };
};

PxDefaultAllocator allocator;
PxDefaultErrorCallback errorCallback;
const char* lastError = "";

void fail(const char* message)
{
    lastError = message;
}

} // namespace

extern "C" const char* px_last_error()
{
    return lastError;
}

extern "C" void* px_batch_create(PxU32 count, PxReal spacing)
{
    lastError = "";
    if (count == 0 || count > 10000)
    {
        fail("invalid body count");
        return nullptr;
    }

    Batch* b = new Batch();
    std::memset(b, 0, sizeof(Batch));
    b->count = count;

    b->foundation = PxCreateFoundation(PX_PHYSICS_VERSION,
        allocator, errorCallback);
    if (!b->foundation)
    {
        fail("PxCreateFoundation failed");
        return nullptr;
    }
    b->physics = PxCreatePhysics(PX_PHYSICS_VERSION, *b->foundation,
        PxTolerancesScale());
    if (!b->physics)
    {
        fail("PxCreatePhysics failed");
        return nullptr;
    }

    PxCudaContextManagerDesc cudaDesc;
    b->cudaManager = PxCreateCudaContextManager(*b->foundation, cudaDesc);
    if (!b->cudaManager || !b->cudaManager->contextIsValid())
    {
        fail("CUDA context unavailable");
        return nullptr;
    }

    PxSceneDesc sceneDesc(b->physics->getTolerancesScale());
    sceneDesc.gravity = PxVec3(0.0f, -9.81f, 0.0f);
    b->dispatcher = PxDefaultCpuDispatcherCreate(1);
    sceneDesc.cpuDispatcher = b->dispatcher;
    sceneDesc.filterShader = PxDefaultSimulationFilterShader;
    sceneDesc.cudaContextManager = b->cudaManager;
    sceneDesc.flags |= PxSceneFlag::eENABLE_GPU_DYNAMICS;
    sceneDesc.flags |= PxSceneFlag::eENABLE_DIRECT_GPU_API;
    sceneDesc.flags |= PxSceneFlag::eDISABLE_SLEEPING;
    sceneDesc.broadPhaseType = PxBroadPhaseType::eGPU;
    b->scene = b->physics->createScene(sceneDesc);
    if (!b->scene)
    {
        fail("createScene failed");
        return nullptr;
    }

    b->material = b->physics->createMaterial(0.8f, 0.8f, 0.6f);
    PxRigidStatic* ground = PxCreatePlane(*b->physics,
        PxPlane(0.0f, 1.0f, 0.0f, 0.0f), *b->material);
    b->scene->addActor(*ground);

    b->bodies = new PxRigidDynamic*[count];
    b->indicesHost = new PxU32[count];
    b->posesHost = new PxTransform[count];
    const PxU32 side = static_cast<PxU32>(ceilf(sqrtf(static_cast<float>(count))));
    for (PxU32 i = 0; i < count; ++i)
    {
        const PxReal x = static_cast<PxReal>(i % side) * spacing;
        const PxReal z = static_cast<PxReal>(i / side) * spacing;
        const PxTransform pose(PxVec3(x, 0.5f, z));
        PxRigidDynamic* body = b->physics->createRigidDynamic(pose);
        PxShape* shape = b->physics->createShape(
            PxBoxGeometry(0.4f, 0.3f, 0.25f), *b->material);
        body->attachShape(*shape);
        shape->release();
        PxRigidBodyExt::updateMassAndInertia(*body, 10.0f);
        body->setAngularDamping(0.5f);
        b->scene->addActor(*body);
        b->bodies[i] = body;
        b->indicesHost[i] = body->getGPUIndex();
        b->posesHost[i] = pose;
    }

    PxCudaContext* cuda = b->cudaManager->getCudaContext();
    cuda->memAlloc(reinterpret_cast<CUdeviceptr*>(&b->indicesDevice),
        count * sizeof(PxU32));
    cuda->memcpyHtoD(b->indicesDevice, b->indicesHost, count * sizeof(PxU32));
    cuda->memAlloc(&b->posesDevice, count * sizeof(PxTransform));
    cuda->memAlloc(&b->forcesDevice, count * sizeof(PxVec3));

    b->snapPoses = new CUdeviceptr[Batch::snapshotSlots];
    b->snapLinVel = new CUdeviceptr[Batch::snapshotSlots];
    b->snapAngVel = new CUdeviceptr[Batch::snapshotSlots];
    const PxU32 bodySlots = count * Batch::snapshotSlots;
    b->bodyPoses = new CUdeviceptr[bodySlots];
    b->bodyLinVel = new CUdeviceptr[bodySlots];
    b->bodyAngVel = new CUdeviceptr[bodySlots];
    std::memset(b->bodyPoses, 0, bodySlots * sizeof(CUdeviceptr));
    std::memset(b->bodyLinVel, 0, bodySlots * sizeof(CUdeviceptr));
    std::memset(b->bodyAngVel, 0, bodySlots * sizeof(CUdeviceptr));
    for (PxU32 slot = 0; slot < Batch::snapshotSlots; ++slot)
    {
        cuda->memAlloc(&b->snapPoses[slot], count * sizeof(PxTransform));
        cuda->memAlloc(&b->snapLinVel[slot], count * sizeof(PxVec3));
        cuda->memAlloc(&b->snapAngVel[slot], count * sizeof(PxVec3));
    }

    // Direct GPU API 데이터 доступен только после первого шага.
    b->scene->simulate(1.0f / 60.0f);
    b->scene->fetchResults(true);

    return b;
}

extern "C" void px_batch_step(void* handle, PxReal dt,
    const PxReal* forcesX, const PxReal* forcesZ, PxU32 n)
{
    Batch* b = static_cast<Batch*>(handle);
    if (!b || n != b->count)
        return;

    PxVec3* host = new PxVec3[n];
    for (PxU32 i = 0; i < n; ++i)
        host[i] = PxVec3(forcesX[i], 0.0f, forcesZ[i]);
    PxCudaContext* cuda = b->cudaManager->getCudaContext();
    cuda->memcpyHtoD(b->forcesDevice, host, n * sizeof(PxVec3));
    delete[] host;

    b->scene->getDirectGPUAPI().setRigidDynamicData(
        reinterpret_cast<const void*>(b->forcesDevice),
        reinterpret_cast<const PxRigidDynamicGPUIndex*>(b->indicesDevice),
        PxRigidDynamicGPUAPIWriteType::eFORCE, n);

    b->scene->simulate(dt);
    b->scene->fetchResults(true);
}

extern "C" void px_batch_read(void* handle, PxReal* out, PxU32 n)
{
    Batch* b = static_cast<Batch*>(handle);
    if (!b || n != b->count)
        return;
    b->scene->getDirectGPUAPI().getRigidDynamicData(
        reinterpret_cast<void*>(b->posesDevice),
        reinterpret_cast<const PxRigidDynamicGPUIndex*>(b->indicesDevice),
        PxRigidDynamicGPUAPIReadType::eGLOBAL_POSE, n);
    PxCudaContext* cuda = b->cudaManager->getCudaContext();
    cuda->memcpyDtoH(b->posesHost, b->posesDevice, n * sizeof(PxTransform));
    for (PxU32 i = 0; i < n; ++i)
    {
        out[i * 3 + 0] = b->posesHost[i].p.x;
        out[i * 3 + 1] = b->posesHost[i].p.y;
        out[i * 3 + 2] = b->posesHost[i].p.z;
    }
}

extern "C" void px_batch_snapshot(void* handle, PxU32 slot)
{
    Batch* b = static_cast<Batch*>(handle);
    if (!b || slot >= Batch::snapshotSlots)
        return;
    PxCudaContext* cuda = b->cudaManager->getCudaContext();
    if (b->snapPoses[slot] == 0)
    {
        cuda->memAlloc(&b->snapPoses[slot], b->count * sizeof(PxTransform));
        cuda->memAlloc(&b->snapLinVel[slot], b->count * sizeof(PxVec3));
        cuda->memAlloc(&b->snapAngVel[slot], b->count * sizeof(PxVec3));
    }
    auto& api = b->scene->getDirectGPUAPI();
    auto indices = reinterpret_cast<const PxRigidDynamicGPUIndex*>(b->indicesDevice);
    api.getRigidDynamicData(reinterpret_cast<void*>(b->snapPoses[slot]),
        indices, PxRigidDynamicGPUAPIReadType::eGLOBAL_POSE, b->count);
    api.getRigidDynamicData(reinterpret_cast<void*>(b->snapLinVel[slot]),
        indices, PxRigidDynamicGPUAPIReadType::eLINEAR_VELOCITY, b->count);
    api.getRigidDynamicData(reinterpret_cast<void*>(b->snapAngVel[slot]),
        indices, PxRigidDynamicGPUAPIReadType::eANGULAR_VELOCITY, b->count);
}

extern "C" void px_batch_restore(void* handle, PxU32 slot)
{
    Batch* b = static_cast<Batch*>(handle);
    if (!b || slot >= Batch::snapshotSlots || b->snapPoses[slot] == 0)
        return;
    auto& api = b->scene->getDirectGPUAPI();
    auto indices = reinterpret_cast<const PxRigidDynamicGPUIndex*>(b->indicesDevice);
    api.setRigidDynamicData(reinterpret_cast<const void*>(b->snapPoses[slot]),
        indices, PxRigidDynamicGPUAPIWriteType::eGLOBAL_POSE, b->count);
    api.setRigidDynamicData(reinterpret_cast<const void*>(b->snapLinVel[slot]),
        indices, PxRigidDynamicGPUAPIWriteType::eLINEAR_VELOCITY, b->count);
    api.setRigidDynamicData(reinterpret_cast<const void*>(b->snapAngVel[slot]),
        indices, PxRigidDynamicGPUAPIWriteType::eANGULAR_VELOCITY, b->count);
}

extern "C" void px_batch_snapshot_body(void* handle, PxU32 slot, PxU32 index)
{
    Batch* b = static_cast<Batch*>(handle);
    if (!b || slot >= Batch::snapshotSlots || index >= b->count)
        return;
    const PxU32 k = slot * b->count + index;
    PxCudaContext* cuda = b->cudaManager->getCudaContext();
    if (b->bodyPoses[k] == 0)
    {
        cuda->memAlloc(&b->bodyPoses[k], sizeof(PxTransform));
        cuda->memAlloc(&b->bodyLinVel[k], sizeof(PxVec3));
        cuda->memAlloc(&b->bodyAngVel[k], sizeof(PxVec3));
    }
    const PxRigidDynamicGPUIndex* idx = reinterpret_cast<const PxRigidDynamicGPUIndex*>(
        b->indicesDevice + index * sizeof(PxU32));
    auto& api = b->scene->getDirectGPUAPI();
    api.getRigidDynamicData(reinterpret_cast<void*>(b->bodyPoses[k]), idx,
        PxRigidDynamicGPUAPIReadType::eGLOBAL_POSE, 1);
    api.getRigidDynamicData(reinterpret_cast<void*>(b->bodyLinVel[k]), idx,
        PxRigidDynamicGPUAPIReadType::eLINEAR_VELOCITY, 1);
    api.getRigidDynamicData(reinterpret_cast<void*>(b->bodyAngVel[k]), idx,
        PxRigidDynamicGPUAPIReadType::eANGULAR_VELOCITY, 1);
}

extern "C" void px_batch_restore_body(void* handle, PxU32 slot, PxU32 index)
{
    Batch* b = static_cast<Batch*>(handle);
    if (!b || slot >= Batch::snapshotSlots || index >= b->count)
        return;
    const PxU32 k = slot * b->count + index;
    if (b->bodyPoses[k] == 0)
        return;
    const PxRigidDynamicGPUIndex* idx = reinterpret_cast<const PxRigidDynamicGPUIndex*>(
        b->indicesDevice + index * sizeof(PxU32));
    auto& api = b->scene->getDirectGPUAPI();
    api.setRigidDynamicData(reinterpret_cast<const void*>(b->bodyPoses[k]), idx,
        PxRigidDynamicGPUAPIWriteType::eGLOBAL_POSE, 1);
    api.setRigidDynamicData(reinterpret_cast<const void*>(b->bodyLinVel[k]), idx,
        PxRigidDynamicGPUAPIWriteType::eLINEAR_VELOCITY, 1);
    api.setRigidDynamicData(reinterpret_cast<const void*>(b->bodyAngVel[k]), idx,
        PxRigidDynamicGPUAPIWriteType::eANGULAR_VELOCITY, 1);
}

extern "C" void px_batch_destroy(void* handle)
{
    Batch* b = static_cast<Batch*>(handle);
    if (!b)
        return;
    PxCudaContext* cuda = b->cudaManager ? b->cudaManager->getCudaContext() : nullptr;
    if (cuda)
    {
        cuda->memFree(b->indicesDevice);
        cuda->memFree(b->posesDevice);
        cuda->memFree(b->forcesDevice);
        for (PxU32 slot = 0; slot < Batch::snapshotSlots; ++slot)
        {
            if (b->snapPoses[slot]) cuda->memFree(b->snapPoses[slot]);
            if (b->snapLinVel[slot]) cuda->memFree(b->snapLinVel[slot]);
            if (b->snapAngVel[slot]) cuda->memFree(b->snapAngVel[slot]);
        }
        const PxU32 bodySlots = b->count * Batch::snapshotSlots;
        for (PxU32 k = 0; k < bodySlots; ++k)
        {
            if (b->bodyPoses[k]) cuda->memFree(b->bodyPoses[k]);
            if (b->bodyLinVel[k]) cuda->memFree(b->bodyLinVel[k]);
            if (b->bodyAngVel[k]) cuda->memFree(b->bodyAngVel[k]);
        }
    }
    delete[] b->bodyPoses;
    delete[] b->bodyLinVel;
    delete[] b->bodyAngVel;
    delete[] b->snapPoses;
    delete[] b->snapLinVel;
    delete[] b->snapAngVel;
    delete[] b->bodies;
    delete[] b->indicesHost;
    delete[] b->posesHost;
    PX_RELEASE(b->material);
    PX_RELEASE(b->scene);
    PX_RELEASE(b->dispatcher);
    PX_RELEASE(b->cudaManager);
    PX_RELEASE(b->physics);
    PX_RELEASE(b->foundation);
    delete b;
}
