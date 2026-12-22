// CUDA-контроль багги: момент мотора и доводка руля.
// Позы и скорости читаются напрямую из GPU-буферов PhysX.
#include <cuda_runtime.h>

struct GpuTransform
{
    float4 q;
    float3 p;
};

struct GpuControl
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
    float dt;
};

__device__ static float3 add3(const float3 a, const float3 b)
{
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__device__ static float3 scale(float s, const float3 v)
{
    return make_float3(s * v.x, s * v.y, s * v.z);
}

__device__ static float3 cross3(const float3 a, const float3 b)
{
    return make_float3(a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

__device__ static float3 rotate(const float4 q, const float3 v)
{
    const float3 u = make_float3(q.x, q.y, q.z);
    const float3 a = scale(2.0f, cross3(u, v));
    return add3(add3(v, scale(q.w, a)), cross3(u, a));
}

__device__ static void routeDesired(const float* route, unsigned count,
    float px, float pz, float lookahead, float& dx, float& dz)
{
    dx = 0.0f; dz = 1.0f;
    if (count < 2)
        return;
    float bestD2 = 1e30f;
    float bestS = 0.0f;
    float acc = 0.0f;
    for (unsigned i = 0; i + 1 < count; ++i)
    {
        const float ax = route[i * 2], az = route[i * 2 + 1];
        const float bx = route[i * 2 + 2], bz = route[i * 2 + 3];
        const float vx = bx - ax, vz = bz - az;
        const float len2 = vx * vx + vz * vz;
        float t = 0.0f;
        if (len2 > 1e-8f)
            t = fminf(1.0f, fmaxf(0.0f, ((px - ax) * vx + (pz - az) * vz) / len2));
        const float qx = ax + vx * t;
        const float qz = az + vz * t;
        const float ddx = px - qx;
        const float ddz = pz - qz;
        const float d2 = ddx * ddx + ddz * ddz;
        const float segLen = sqrtf(len2);
        if (d2 < bestD2)
        {
            bestD2 = d2;
            bestS = acc + segLen * t;
        }
        acc += segLen;
    }
    float targetS = bestS + lookahead;
    acc = 0.0f;
    for (unsigned i = 0; i + 1 < count; ++i)
    {
        const float ax = route[i * 2], az = route[i * 2 + 1];
        const float bx = route[i * 2 + 2], bz = route[i * 2 + 3];
        const float vx = bx - ax, vz = bz - az;
        const float segLen = sqrtf(vx * vx + vz * vz);
        if (acc + segLen >= targetS || i + 2 >= count)
        {
            const float t = segLen > 1e-8f ? (targetS - acc) / segLen : 0.0f;
            const float tx = ax + vx * t;
            const float tz = az + vz * t;
            dx = tx - px;
            dz = tz - pz;
            return;
        }
        acc += segLen;
    }
}

extern "C" __global__ void computeControlKernel(
    const GpuTransform* poses,
    const float3* linear,
    const float3* angular,
    const GpuControl* controls,
    int controlCount,
    const float* route,
    unsigned routeCount,
    float3* torques)
{
    const int car = blockIdx.x * blockDim.x + threadIdx.x;
    if (car >= controlCount)
        return;
    const GpuControl c = controls[car];

    // Момент на моторные колёса вдоль оси цилиндра (локальная Y).
    for (int k = 0; k < c.nWheels && k < 8; ++k)
    {
        const int slot = c.wheelSlot[k];
        if (slot < 0)
            continue;
        const float3 axle = rotate(poses[slot].q,
            make_float3(0.0f, 1.0f, 0.0f));
        float t = c.throttle * c.motorPower / 0.7f * c.wheelSign[k];
        if (t > c.maxWheelTorque) t = c.maxWheelTorque;
        if (t < -c.maxWheelTorque) t = -c.maxWheelTorque;
        float3 out = torques[slot];
        out = make_float3(out.x + axle.x * t,
            out.y + axle.y * t, out.z + axle.z * t);
        torques[slot] = out;

        // Антипробуксовка с усилением controlPeriod, как на CPU.
        if (c.spinGain > 0.0f && c.wheelRadius[k] > 1e-4f)
        {
            const float3 w = angular[slot];
            const float spin = axle.x * w.x + axle.y * w.y + axle.z * w.z;
            const float speed = fabsf(linear[slot].z);
            const float allowed = fmaxf(speed * (1.0f + c.slipRatio),
                c.launchSpeed) / c.wheelRadius[k];
            const float excess = fabsf(spin) - allowed;
            if (excess > 0.0f)
            {
                const float gain = fminf(c.spinGain,
                    0.75f * 2.0f * c.wheelInertia[k] / c.dt);
                // CPU держит момент 8 шагов (15 Гц), ядро считает каждый шаг:
                // ослабляем, чтобы не поставить P-петлю на границу устойчивости.
                float ct = fminf(excess * gain * 0.01f, c.wheelInertia[k] * c.maxAccel);
                if (spin > 0.0f) ct = -ct;
                torques[slot] = make_float3(out.x + axle.x * ct,
                    out.y + axle.y * ct, out.z + axle.z * ct);
            }
        }
    }

    // Руль: момент на steer-сборке вокруг её локальной Y (ось шарнира).
    if (c.steerSlot >= 0 && c.steerGain > 0.0f)
    {
        const float3 hinge = rotate(poses[c.steerSlot].q,
            make_float3(0.0f, 1.0f, 0.0f));
        const float3 nose = rotate(poses[c.steerSlot].q,
            make_float3(0.0f, 0.0f, 1.0f));
        float desiredX = c.desiredX;
        float desiredZ = c.desiredZ;
        if (c.hasRoute && route && routeCount >= 2)
            routeDesired(route, routeCount, poses[c.steerSlot].p.x,
                poses[c.steerSlot].p.z, c.lookahead, desiredX, desiredZ);
        const float desiredLen = sqrtf(desiredX * desiredX + desiredZ * desiredZ);
        if (desiredLen > 1e-5f)
        {
            const float dx = desiredX / desiredLen;
            const float dz = desiredZ / desiredLen;
            const float err = nose.x * dz - nose.z * dx;
            float t = c.steerGain * err - c.dampGain * angular[c.steerSlot].y;
            if (t > c.maxSteerTorque) t = c.maxSteerTorque;
            if (t < -c.maxSteerTorque) t = -c.maxSteerTorque;
            float3 out = torques[c.steerSlot];
            torques[c.steerSlot] = make_float3(out.x + hinge.x * t,
                out.y + hinge.y * t, out.z + hinge.z * t);
        }
    }
    (void)linear;
}

extern "C" void launchComputeControl(const GpuTransform* poses,
    const float3* linear, const float3* angular, const GpuControl* controls,
    int count, const float* route, unsigned routeCount, float3* torques)
{
    computeControlKernel<<<1, 1>>>(poses, linear, angular, controls, count,
        route, routeCount, torques);
}
