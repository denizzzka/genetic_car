"""GPU-кольцевой буфер состояний для откатов: общий для headless и live.

Хранит все `nworld` миров: qpos(20) + qvel(19) + time(1) + метрики(8)
= 77 float на мир. Слот определяется номером шага: гонок за указатель нет.
"""

import warp as wp

STATE_PER_WORLD = 104
NQ = 48
NV = 47
CAPACITY = 480
SAVE_EVERY = 30


@wp.kernel(module="unique", enable_backward=False)
def save_state_kernel(
    buf: wp.array3d[float],
    qpos: wp.array2d[float],
    qvel: wp.array2d[float],
    dtime: wp.array1d[float],
    m0: wp.array1d[float],
    m1: wp.array1d[float],
    m2: wp.array1d[float],
    m3: wp.array1d[float],
    m4: wp.array1d[float],
    m5: wp.array1d[wp.int32],
    m6: wp.array1d[wp.int32],
    m7: wp.array1d[wp.int32],
    m8: wp.array1d[float],
):
    w = wp.tid()
    step = int(m7[w])
    if step % SAVE_EVERY == 0:
        slot = (step // SAVE_EVERY) % buf.shape[0]
        for k in range(NQ):
            buf[slot, w, k] = qpos[w, k]
        for k in range(NV):
            buf[slot, w, NQ + k] = qvel[w, k]
        buf[slot, w, NQ + NV] = dtime[0]
        buf[slot, w, NQ + NV + 1 + 0] = m0[w]
        buf[slot, w, NQ + NV + 1 + 1] = m1[w]
        buf[slot, w, NQ + NV + 1 + 2] = m2[w]
        buf[slot, w, NQ + NV + 1 + 3] = m3[w]
        buf[slot, w, NQ + NV + 1 + 4] = m4[w]
        buf[slot, w, NQ + NV + 1 + 5] = float(m5[w])
        buf[slot, w, NQ + NV + 1 + 6] = float(m6[w])
        buf[slot, w, NQ + NV + 1 + 7] = float(m7[w])
        buf[slot, w, NQ + NV + 1 + 8] = m8[w]


@wp.kernel(module="unique", enable_backward=False)
def restore_state_kernel(
    buf: wp.array3d[float],
    step_arr: wp.array1d[wp.int32],
    qpos: wp.array2d[float],
    qvel: wp.array2d[float],
    dtime: wp.array1d[float],
    m0: wp.array1d[float],
    m1: wp.array1d[float],
    m2: wp.array1d[float],
    m3: wp.array1d[float],
    m4: wp.array1d[float],
    m5: wp.array1d[wp.int32],
    m6: wp.array1d[wp.int32],
    m7: wp.array1d[wp.int32],
    m8: wp.array1d[float],
):
    w = wp.tid()
    s = (int(step_arr[w]) // SAVE_EVERY) % buf.shape[0]
    for k in range(NQ):
        qpos[w, k] = buf[s, w, k]
    for k in range(NV):
        qvel[w, k] = buf[s, w, NQ + k]
    dtime[0] = buf[s, w, NQ + NV]
    m0[w] = buf[s, w, NQ + NV + 1 + 0]
    m1[w] = buf[s, w, NQ + NV + 1 + 1]
    m2[w] = buf[s, w, NQ + NV + 1 + 2]
    m3[w] = buf[s, w, NQ + NV + 1 + 3]
    m4[w] = buf[s, w, NQ + NV + 1 + 4]
    m5[w] = int(buf[s, w, NQ + NV + 1 + 5])
    m6[w] = int(buf[s, w, NQ + NV + 1 + 6])
    m7[w] = int(buf[s, w, NQ + NV + 1 + 7])
    m8[w] = buf[s, w, NQ + NV + 1 + 8]


@wp.kernel(module="unique", enable_backward=False)
def restore_world_kernel(
    buf: wp.array3d[float],
    step_arr: wp.array1d[int],
    mask: wp.array1d[int],
    qpos: wp.array2d[float],
    qvel: wp.array2d[float],
    dtime: wp.array1d[float],
    m0: wp.array1d[float],
    m1: wp.array1d[float],
    m2: wp.array1d[float],
    m3: wp.array1d[float],
    m4: wp.array1d[float],
    m5: wp.array1d[int],
    m6: wp.array1d[int],
    m7: wp.array1d[int],
    m8: wp.array1d[float],
):
    w = wp.tid()
    if mask[w] == 0:
        return
    s = (int(step_arr[w]) // SAVE_EVERY) % buf.shape[0]
    for k in range(NQ):
        qpos[w, k] = buf[s, w, k]
    for k in range(NV):
        qvel[w, k] = buf[s, w, NQ + k]
    dtime[0] = buf[s, w, NQ + NV]
    m0[w] = buf[s, w, NQ + NV + 1 + 0]
    m1[w] = buf[s, w, NQ + NV + 1 + 1]
    m2[w] = buf[s, w, NQ + NV + 1 + 2]
    m3[w] = buf[s, w, NQ + NV + 1 + 3]
    m4[w] = buf[s, w, NQ + NV + 1 + 4]
    m5[w] = int(buf[s, w, NQ + NV + 1 + 5])
    m6[w] = int(buf[s, w, NQ + NV + 1 + 6])
    m7[w] = int(buf[s, w, NQ + NV + 1 + 7])
    m8[w] = buf[s, w, NQ + NV + 1 + 8]
