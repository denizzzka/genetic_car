#!/bin/bash
# Собирает C-слой PhysX 5 GPU в libphysx_shim.so рядом с бинарником.
set -e
root="$(cd "$(dirname "$0")/../.." && pwd)"
physx="${PHYSX_INSTALL:-/home/denizzz/Dev/PhysX/install}"

if [ ! -d "$physx/include" ] || [ ! -f "$physx/lib/libPhysXGpu_64.so" ]; then
    echo "PhysX SDK не найден в $physx - GPU-бэкенд пропущен" >&2
    exit 0
fi

g++ -std=c++17 -O2 -fPIC -shared \
    -I"$physx/include" \
    "$root/third_party/physx/physx_shim.cpp" \
    -o "$root/libphysx_shim.so" \
    -L"$physx/lib" \
    -lPhysX_static_64 -lPhysXCommon_static_64 -lPhysXFoundation_static_64 \
    -lPhysXExtensions_static_64 -lPhysXGpu_64 -lcudart -lcuda

nvcc -O2 -arch=sm_61 -Xcompiler -fPIC -c \
    "$root/third_party/physx/gpu_control.cu" \
    -o "$root/third_party/physx/gpu_control.o"

g++ -std=c++17 -O2 -fPIC -shared \
    -I"$physx/include" \
    "$root/third_party/physx/physx_world_shim.cpp" \
    "$root/third_party/physx/gpu_control.o" \
    -o "$root/libphysx_world_shim.so" \
    -L"$physx/lib" \
    -lPhysX_static_64 -lPhysXCommon_static_64 -lPhysXFoundation_static_64 \
    -lPhysXExtensions_static_64 -lPhysXGpu_64 -lcudart -lcuda

if [ ! -f "$root/libPhysXGpu_64.so" ]; then
    cp "$physx/lib/libPhysXGpu_64.so" "$root/libPhysXGpu_64.so"
fi
