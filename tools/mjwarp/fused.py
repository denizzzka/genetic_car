"""Слитый шаг физики для канонического дерева багги (6+1+4 активных DOF).

Заменяет пошаговый mjw.step: разреженный LU масс-матрицы, RNE-производные и
десятки мелких ядер заменяются одним Warp-ядром с прямой масс-матрицей и
пружинными контактами. Константы и управление берутся из worker.py.
"""

import numpy as np
import warp as wp

try:
    import worker
except ImportError:
    from tools.mjwarp import worker

GRAVITY = worker.GRAVITY
DT = worker.DT
CONTACT_K = worker.CONTACT_K
CONTACT_D = worker.CONTACT_D
FRICTION_MU = worker.FRICTION_MU
FRICTION_K_LONG = worker.FRICTION_K_LONG
FRICTION_K_LAT = worker.FRICTION_K_LAT
WHEEL_SPIN_GAIN = worker.WHEEL_SPIN_GAIN
WHEEL_SPIN_MARGIN = worker.WHEEL_SPIN_MARGIN
WHEEL_SLIP_RATIO = worker.WHEEL_SLIP_RATIO
WHEEL_LAUNCH_SURFACE_SPEED = worker.WHEEL_LAUNCH_SURFACE_SPEED
MJ_MAX_WHEEL_ANG_ACCEL = worker.MJ_MAX_WHEEL_ANG_ACCEL
STEER_GAIN = worker.STEER_GAIN
STEER_LIMIT_RAD = worker.STEER_LIMIT_RAD
LOOKAHEAD_BASE = worker.LOOKAHEAD_BASE
LOOKAHEAD_PER_SPEED = worker.LOOKAHEAD_PER_SPEED
ROUTE_MAX_LATERAL = worker.ROUTE_MAX_LATERAL
MAX_TILT_DEG = worker.MAX_TILT_DEG
STALL_SECONDS = worker.STALL_SECONDS
STALL_PROGRESS_EPS = worker.STALL_PROGRESS_EPS
BEAM_GROUND_EPS = worker.BEAM_GROUND_EPS
WHEEL_BELOW = worker.WHEEL_BELOW
BODY_DAMPING = worker.BODY_DAMPING
AIR_DRAG = worker.AIR_DRAG
TIRE_ROLL_DAMPING = worker.TIRE_ROLL_DAMPING
STEER_DAMPING = worker.STEER_DAMPING
BASE_THROTTLE = worker.BASE_THROTTLE
MAX_WHEELS = worker.MAX_WHEELS


@wp.func
def qrot(q: wp.quat, v: wp.vec3) -> wp.vec3:
    return worker.rot_vec_quat(v, q)


@wp.func
def qmul(a: wp.quat, b: wp.quat) -> wp.quat:
    # MuJoCo Warp хранит кватернион как (w, x, y, z) в полях [0..3].
    aw, ax, ay, az = a[0], a[1], a[2], a[3]
    bw, bx, by, bz = b[0], b[1], b[2], b[3]
    return wp.quat(aw * bw - ax * bx - ay * by - az * bz,
                   aw * bx + ax * bw + ay * bz - az * by,
                   aw * by - ax * bz + ay * bw + az * bx,
                   aw * bz + ax * by - ay * bx + az * bw)


@wp.func
def qaxis(axis: wp.vec3, angle: float) -> wp.quat:
    half = 0.5 * angle
    s = wp.sin(half) / wp.max(wp.length(axis), 1e-9)
    return wp.quat(wp.cos(half), axis.x * s, axis.y * s, axis.z * s)


@wp.func
def height_sample(x: float, y: float, grid: wp.array1d[float],
                  meta: wp.array1d[float]) -> float:
    ox = meta[0]
    oy = meta[1]
    inv = meta[2]
    n = meta[3]
    fx = wp.clamp((x - ox) * inv, 0.0, n - 1.001)
    fy = wp.clamp((y - oy) * inv, 0.0, n - 1.001)
    c0 = int(fx)
    r0 = int(fy)
    tx = fx - float(c0)
    ty = fy - float(r0)
    i0 = r0 * int(n) + c0
    i1 = i0 + int(n)
    return ((grid[i0] * (1.0 - tx) + grid[i0 + 1] * tx) * (1.0 - ty)
            + (grid[i1] * (1.0 - tx) + grid[i1 + 1] * tx) * ty)


@wp.func
def solve3(A: wp.mat33, b: wp.vec3) -> wp.vec3:
    # Симметричная 3x3: разложение LDL^T в регистрах.
    d0 = wp.max(A[0, 0], 1e-6)
    l10 = A[1, 0] / d0
    l20 = A[2, 0] / d0
    d1 = wp.max(A[1, 1] - l10 * l10 * d0, 1e-6)
    l21 = (A[2, 1] - l20 * l10 * d0) / d1
    d2 = wp.max(A[2, 2] - l20 * l20 * d0 - l21 * l21 * d1, 1e-6)
    y0 = b.x
    y1 = b.y - l10 * y0
    y2 = b.z - l20 * y0 - l21 * y1
    z2 = y2 / d2
    z1 = y1 / d1 - l21 * z2
    z0 = y0 / d0 - l10 * z1 - l20 * z2
    return wp.vec3(z0, z1, z2)


@wp.func
def route_sample(focus: wp.vec2, route: wp.array2d[float],
                 nroute: int, lookahead: float) -> wp.vec4:
    best_d2 = float(1e30)
    best_s = float(0.0)
    for i in range(nroute - 1):
        ax = route[i, 0]
        ay = route[i, 1]
        dx = route[i + 1, 0] - ax
        dy = route[i + 1, 1] - ay
        t = float(((focus.x - ax) * dx + (focus.y - ay) * dy) / max(dx * dx + dy * dy, 1e-6))
        if t < 0.0:
            t = 0.0
        if t > 1.0:
            t = 1.0
        ex = focus.x - ax - t * dx
        ey = focus.y - ay - t * dy
        d2 = ex * ex + ey * ey
        if d2 < best_d2:
            best_d2 = d2
            best_s = float(i) + t
    s = best_s + lookahead
    j = int(s)
    if j < 0:
        j = 0
    if j > nroute - 2:
        j = nroute - 2
    u = wp.clamp(s - float(j), 0.0, 1.0)
    return wp.vec4(best_s, wp.sqrt(best_d2),
                   route[j, 0] * (1.0 - u) + route[j + 1, 0] * u,
                   route[j, 1] * (1.0 - u) + route[j + 1, 1] * u)


@wp.func
def beam_grounded(center: wp.vec3, s: wp.vec3, half: float, rad: float,
                  q: wp.quat, grid: wp.array1d[float],
                  meta: wp.array1d[float]) -> bool:
    e0 = worker.rot_vec_quat(s * half, q) + center
    e1 = worker.rot_vec_quat(s * -half, q) + center
    g0 = height_sample(e0.x, e0.y, grid, meta)
    g1 = height_sample(e1.x, e1.y, grid, meta)
    gc = height_sample(center.x, center.y, grid, meta)
    return ((e0.z - rad < g0 - BEAM_GROUND_EPS)
            or (e1.z - rad < g1 - BEAM_GROUND_EPS)
            or (center.z - rad < gc - BEAM_GROUND_EPS))


@wp.func
def solve3(A: wp.mat33, b: wp.vec3) -> wp.vec3:
    # Симметричная 3x3: разложение LDL^T в регистрах.
    d0 = wp.max(A[0, 0], 1e-6)
    l10 = A[1, 0] / d0
    l20 = A[2, 0] / d0
    d1 = wp.max(A[1, 1] - l10 * l10 * d0, 1e-6)
    l21 = (A[2, 1] - l20 * l10 * d0) / d1
    d2 = wp.max(A[2, 2] - l20 * l20 * d0 - l21 * l21 * d1, 1e-6)
    y0 = b.x
    y1 = b.y - l10 * y0
    y2 = b.z - l20 * y0 - l21 * y1
    z2 = y2 / d2
    z1 = y1 / d1 - l21 * z2
    z0 = y0 / d0 - l10 * z1 - l20 * z2
    return wp.vec3(z0, z1, z2)


@wp.func
def route_target(focus: wp.vec2, route: wp.array2d[float],
                 nroute: int, lookahead: float) -> wp.vec2:
    best_d2 = float(1e30)
    best_s = float(0.0)
    for i in range(nroute - 1):
        ax = route[i, 0]
        ay = route[i, 1]
        dx = route[i + 1, 0] - ax
        dy = route[i + 1, 1] - ay
        t = float(((focus.x - ax) * dx + (focus.y - ay) * dy) / max(dx * dx + dy * dy, 1e-6))
        if t < 0.0:
            t = 0.0
        if t > 1.0:
            t = 1.0
        ex = focus.x - ax - t * dx
        ey = focus.y - ay - t * dy
        d2 = ex * ex + ey * ey
        if d2 < best_d2:
            best_d2 = d2
            best_s = float(i) + t
    s = best_s + lookahead
    j = int(s)
    if j < 0:
        j = 0
    if j > nroute - 2:
        j = nroute - 2
    u = wp.clamp(s - float(j), 0.0, 1.0)
    return wp.vec2(route[j, 0] * (1.0 - u) + route[j + 1, 0] * u,
                   route[j, 1] * (1.0 - u) + route[j + 1, 1] * u)


@wp.func
def write_poses(
    w: int, qpos: wp.array2d[float], qvel: wp.array2d[float],
    xpos: wp.array2d[wp.vec3], xquat: wp.array2d[wp.quat],
    cvel: wp.array2d[wp.spatial_vector],
    frame_mass: wp.array1d[float], frame_com: wp.array2d[float],
    pivot_local: wp.array2d[float], steer_mass: wp.array1d[float],
    wheel_m: wp.array2d[float],
    wheel_pos: wp.array3d[float], wheel_axle: wp.array3d[float],
    p_active: wp.array2d[wp.int32], wheel_sw: wp.array2d[wp.int32],
    root: wp.vec3, q: wp.quat, vcom: wp.vec3, omega: wp.vec3,
    theta: float, omega_steer: float, com_local: wp.vec3, piv: wp.vec3,
):
    com_world = root + qrot(q, com_local)
    xpos[w, worker.B_FRAME] = root
    xquat[w, worker.B_FRAME] = q
    cvel[w, worker.B_FRAME] = wp.spatial_vector(
        omega, vcom - wp.cross(omega, qrot(q, com_local)))
    pivot_w = root + qrot(q, piv)
    s_axis = qrot(q, wp.vec3(0.0, 0.0, 1.0))
    q_steer = qaxis(s_axis, theta)
    q_front = qmul(q_steer, q)
    xpos[w, worker.B_STEER] = pivot_w
    xquat[w, worker.B_STEER] = q_front
    cvel[w, worker.B_STEER] = wp.spatial_vector(
        omega + omega_steer * s_axis, vcom + wp.cross(omega, pivot_w - com_world))
    for i in range(MAX_WHEELS):
        if p_active[w, i] == 0:
            continue
        is_sw = wheel_sw[w, i] == 1
        bid = worker.B_SW + i if is_sw else worker.B_FW + i
        parent_q = q_front if is_sw else q
        wp_rel = wp.vec3(wheel_pos[w, i, 0] - piv.x,
                         wheel_pos[w, i, 1] - piv.y,
                         wheel_pos[w, i, 2] - piv.z)
        center = pivot_w + qrot(q_steer, qrot(q, wp_rel)) if is_sw \
            else root + qrot(q, wp.vec3(wheel_pos[w, i, 0],
                                        wheel_pos[w, i, 1],
                                        wheel_pos[w, i, 2]))
        axle = wp.normalize(qrot(parent_q, wp.vec3(
            wheel_axle[w, i, 0], wheel_axle[w, i, 1], wheel_axle[w, i, 2])))
        spin = qvel[w, worker.D_SW + i if is_sw else worker.D_FW + i]
        w_ang = omega + (omega_steer * s_axis if is_sw else wp.vec3(0.0)) + spin * axle
        w_vel = vcom + wp.cross(omega, center - com_world)
        if is_sw:
            w_vel += wp.cross(omega_steer * s_axis, center - pivot_w)
        axle_local = wp.normalize(wp.vec3(
            wheel_axle[w, i, 0], wheel_axle[w, i, 1], wheel_axle[w, i, 2]))
        spin_angle = qpos[w, worker.Q_SW + i if is_sw else worker.Q_FW + i]
        xpos[w, bid] = center
        xquat[w, bid] = qmul(parent_q, qaxis(axle_local, spin_angle))
        cvel[w, bid] = wp.spatial_vector(w_ang, w_vel)


@wp.kernel(module="unique", enable_backward=False)
def fused_pose_kernel(
    qpos: wp.array2d[float], qvel: wp.array2d[float],
    xpos: wp.array2d[wp.vec3], xquat: wp.array2d[wp.quat],
    cvel: wp.array2d[wp.spatial_vector],
    frame_mass: wp.array1d[float], frame_com: wp.array2d[float],
    pivot_local: wp.array2d[float], steer_mass: wp.array1d[float],
    wheel_m: wp.array2d[float],
    wheel_pos: wp.array3d[float], wheel_axle: wp.array3d[float],
    p_active: wp.array2d[wp.int32], wheel_sw: wp.array2d[wp.int32],
):
    w = wp.tid()
    root = wp.vec3(qpos[w, 0], qpos[w, 1], qpos[w, 2])
    q = wp.quat(qpos[w, 3], qpos[w, 4], qpos[w, 5], qpos[w, 6])
    vcom = wp.vec3(qvel[w, 0], qvel[w, 1], qvel[w, 2])
    omega = wp.vec3(qvel[w, 3], qvel[w, 4], qvel[w, 5])
    piv = wp.vec3(pivot_local[w, 0], pivot_local[w, 1], pivot_local[w, 2])
    cm = frame_mass[w] * wp.vec3(frame_com[w, 0], frame_com[w, 1],
                                 frame_com[w, 2]) + steer_mass[w] * piv
    for i in range(MAX_WHEELS):
        if p_active[w, i] != 0:
            cm += wheel_m[w, i] * wp.vec3(wheel_pos[w, i, 0],
                                          wheel_pos[w, i, 1],
                                          wheel_pos[w, i, 2])
    mtot = frame_mass[w] + steer_mass[w]
    for i in range(MAX_WHEELS):
        if p_active[w, i] != 0:
            mtot += wheel_m[w, i]
    com_local = cm / wp.max(mtot, 1e-6)
    write_poses(w, qpos, qvel, xpos, xquat, cvel, frame_mass, frame_com,
                pivot_local, steer_mass, wheel_m, wheel_pos, wheel_axle,
                p_active, wheel_sw, root, q, vcom,
                omega, qpos[w, worker.Q_STEER], qvel[w, worker.D_STEER],
                com_local, piv)


@wp.kernel(module="unique", enable_backward=False)
def fused_step(
    qpos: wp.array2d[float],
    qvel: wp.array2d[float],
    qfrc_applied: wp.array2d[float],
    xpos: wp.array2d[wp.vec3],
    xquat: wp.array2d[wp.quat],
    cvel: wp.array2d[wp.spatial_vector],
    frame_mass: wp.array1d[float],
    frame_com: wp.array2d[float],
    frame_inertia: wp.array2d[float],
    pivot_local: wp.array2d[float],
    steer_mass: wp.array1d[float],
    steer_inertia: wp.array1d[float],
    wheel_pos: wp.array3d[float],
    wheel_axle: wp.array3d[float],
    wheel_r: wp.array2d[float],
    wheel_m: wp.array2d[float],
    wheel_iax: wp.array2d[float],
    wheel_iperp: wp.array2d[float],
    wheel_motor: wp.array2d[wp.int32],
    wheel_sw: wp.array2d[wp.int32],
    wheel_drive_sign: wp.array2d[float],
    p_active: wp.array2d[wp.int32],
    p_power: wp.array1d[float],
    p_can_drive: wp.array1d[wp.int32],
    p_steered: wp.array1d[wp.int32],
    p_beam_c: wp.array3d[float],
    p_beam_dir: wp.array3d[float],
    p_beam_half: wp.array2d[float],
    p_beam_rad: wp.array2d[float],
    p_beam_body: wp.array2d[wp.int32],
    grid: wp.array1d[float],
    grid_meta: wp.array1d[float],
    route: wp.array2d[float],
    m_farthest: wp.array1d[float],
    m_reach_time: wp.array1d[float],
    m_stall: wp.array1d[float],
    m_last_prog: wp.array1d[float],
    m_lateral: wp.array1d[float],
    m_done: wp.array1d[int],
    m_outcome: wp.array1d[int],
    m_step: wp.array1d[int],
    m_energy: wp.array1d[float],
    throttle_arr: wp.array1d[float],
    nroute: int,
    seconds: float,
    dt: float,
    nsub: int,
):
    w = wp.tid()
    for dof in range(19):
        qfrc_applied[w, dof] = 0.0
    root = wp.vec3(qpos[w, 0], qpos[w, 1], qpos[w, 2])
    q = wp.quat(qpos[w, 3], qpos[w, 4], qpos[w, 5], qpos[w, 6])
    if m_done[w] != 0:
        return

    step = m_step[w]
    t = float(step) * dt
    up = qrot(q, wp.vec3(0.0, 0.0, 1.0))
    roll = wp.abs(wp.atan2(up.x, up.z)) * 57.2957795
    pitch = wp.abs(wp.atan2(up.y, up.z)) * 57.2957795
    if roll >= MAX_TILT_DEG or pitch >= MAX_TILT_DEG:
        m_done[w] = 1
        m_outcome[w] = 1
        m_step[w] = step + 1
        return
    # qvel[0:3] хранит скорость ЦМ системы (не начала рамы).
    vcom = wp.vec3(qvel[w, 0], qvel[w, 1], qvel[w, 2])
    omega = wp.vec3(qvel[w, 3], qvel[w, 4], qvel[w, 5])
    theta = qpos[w, worker.Q_STEER]
    omega_steer = qvel[w, worker.D_STEER]

    # Суммарная масса и ЦМ системы в осях рамы.
    mtot = frame_mass[w] + steer_mass[w]
    com_rot = wp.vec3(frame_com[w, 0], frame_com[w, 1], frame_com[w, 2])
    cm = frame_mass[w] * com_rot
    piv = wp.vec3(pivot_local[w, 0], pivot_local[w, 1], pivot_local[w, 2])
    cm += steer_mass[w] * piv
    for i in range(MAX_WHEELS):
        if p_active[w, i] == 0:
            continue
        mtot += wheel_m[w, i]
        cm += wheel_m[w, i] * wp.vec3(wheel_pos[w, i, 0],
                                      wheel_pos[w, i, 1], wheel_pos[w, i, 2])
    com_local = cm / wp.max(mtot, 1e-6)

    hdt = dt / float(nsub)
    pivot_w_est = root + qrot(q, piv)
    fsum = wp.vec2(0.0)
    n_active = 0
    for i in range(MAX_WHEELS):
        if p_active[w, i] != 0:
            n_active += 1
            if wheel_sw[w, i] == 1:
                ci = pivot_w_est + qrot(q, wp.vec3(
                    wheel_pos[w, i, 0] - piv.x,
                    wheel_pos[w, i, 1] - piv.y,
                    wheel_pos[w, i, 2] - piv.z))
            else:
                ci = root + qrot(q, wp.vec3(wheel_pos[w, i, 0],
                                            wheel_pos[w, i, 1],
                                            wheel_pos[w, i, 2]))
            fsum += wp.vec2(ci.x, ci.y)
    q_steer_0 = qaxis(qrot(q, wp.vec3(0.0, 0.0, 1.0)), qpos[w, worker.Q_STEER])
    q_front_0 = qmul(q_steer_0, q)
    for bi in range(worker.MAX_BEAMS + worker.MAX_STEER_BEAMS):
        if p_beam_rad[w, bi] <= 0.0:
            continue
        bid = p_beam_body[w, bi]
        lc = wp.vec3(p_beam_c[w, bi, 0], p_beam_c[w, bi, 1], p_beam_c[w, bi, 2])
        if bid == worker.B_STEER:
            rel = wp.vec3(lc.x - piv.x, lc.y - piv.y, lc.z - piv.z)
            bc = pivot_w_est + qrot(q_steer_0, qrot(q, rel))
            bq = q_front_0
        else:
            bc = root + qrot(q, lc)
            bq = q
        if beam_grounded(bc,
                         wp.vec3(p_beam_dir[w, bi, 0], p_beam_dir[w, bi, 1],
                                 p_beam_dir[w, bi, 2]),
                         p_beam_half[w, bi], p_beam_rad[w, bi],
                         bq, grid, grid_meta):
            m_done[w] = 1
            m_outcome[w] = 4
            m_step[w] = step + 1
            return

    focus = fsum / float(n_active) if n_active > 0 else wp.vec2(root.x, root.y)
    rs = route_sample(focus, route, nroute, 0.0)
    prog = rs.x
    lat = rs.y
    if prog > m_farthest[w]:
        m_farthest[w] = prog
        m_reach_time[w] = t
    if lat > m_lateral[w]:
        m_lateral[w] = lat
    if prog > m_last_prog[w] + STALL_PROGRESS_EPS:
        m_last_prog[w] = prog
        m_stall[w] = 0.0
    else:
        m_stall[w] += dt
    if m_stall[w] > STALL_SECONDS:
        m_done[w] = 1
        m_outcome[w] = 2
        m_step[w] = step + 1
        return
    if lat > ROUTE_MAX_LATERAL:
        m_done[w] = 1
        m_outcome[w] = 3
        m_step[w] = step + 1
        return

    for sub in range(nsub):
        com_world = root + qrot(q, com_local)
        pivot_w = root + qrot(q, piv)
        s_axis = qrot(q, wp.vec3(0.0, 0.0, 1.0))
        q_steer = qaxis(s_axis, theta)
        q_front = qmul(q_steer, q)

        # Матрица инерции рамы в мировых осях и момент относительно ЦМ системы.
        ix = frame_inertia[w, 0]
        iy = frame_inertia[w, 1]
        iz = frame_inertia[w, 2]
        c0 = qrot(q, wp.vec3(ix, 0.0, 0.0))
        c1 = qrot(q, wp.vec3(0.0, iy, 0.0))
        c2 = qrot(q, wp.vec3(0.0, 0.0, iz))
        I_com = wp.mat33(c0.x, c1.x, c2.x,
                         c0.y, c1.y, c2.y,
                         c0.z, c1.z, c2.z)
        r_piv = pivot_w - com_world
        dp2 = wp.dot(r_piv, r_piv)
        mp = steer_mass[w]
        I_com += wp.mat33(mp * (dp2 - r_piv.x * r_piv.x), -mp * r_piv.x * r_piv.y, -mp * r_piv.x * r_piv.z,
                          -mp * r_piv.x * r_piv.y, mp * (dp2 - r_piv.y * r_piv.y), -mp * r_piv.y * r_piv.z,
                          -mp * r_piv.x * r_piv.z, -mp * r_piv.y * r_piv.z, mp * (dp2 - r_piv.z * r_piv.z))

        air_speed = wp.sqrt(wp.dot(vcom, vcom))
        F_tot = wp.vec3(0.0, 0.0, -GRAVITY * mtot) - BODY_DAMPING * vcom \
            - AIR_DRAG * air_speed * vcom
        tau_com = wp.vec3(0.0) - BODY_DAMPING * omega
        tau_steer = float(0.0)
        I_steer = steer_inertia[w]

        energy = float(0.0)
        launch = wp.clamp(t / worker.THROTTLE_RAMP_SECONDS, 0.0, 1.0)
        thr = throttle_arr[w]
        thr = thr * launch if thr > 0.0 else thr
        ground_speed = wp.abs(vcom.y)

        for i in range(MAX_WHEELS):
            if p_active[w, i] == 0:
                continue
            is_sw = wheel_sw[w, i] == 1
            dof = worker.D_SW + i if is_sw else worker.D_FW + i
            qid = worker.Q_SW + i if is_sw else worker.Q_FW + i
            parent_q = q_front if is_sw else q
            wp_rel = wp.vec3(wheel_pos[w, i, 0] - piv.x,
                             wheel_pos[w, i, 1] - piv.y,
                             wheel_pos[w, i, 2] - piv.z)
            center = pivot_w + qrot(q_steer, qrot(q, wp_rel)) if is_sw \
                else root + qrot(q, wp.vec3(wheel_pos[w, i, 0],
                                            wheel_pos[w, i, 1],
                                            wheel_pos[w, i, 2]))
            axle = wp.normalize(qrot(parent_q, wp.vec3(
                wheel_axle[w, i, 0], wheel_axle[w, i, 1], wheel_axle[w, i, 2])))
            r = wheel_r[w, i]
            spin = qvel[w, dof]
            I = wheel_iax[w, i]

            # Параллельная ось для колеса относительно ЦМ.
            r_w = center - com_world
            d2 = wp.dot(r_w, r_w)
            m = wheel_m[w, i]
            I_com += wp.mat33(m * (d2 - r_w.x * r_w.x), -m * r_w.x * r_w.y, -m * r_w.x * r_w.z,
                              -m * r_w.x * r_w.y, m * (d2 - r_w.y * r_w.y), -m * r_w.y * r_w.z,
                              -m * r_w.x * r_w.z, -m * r_w.y * r_w.z, m * (d2 - r_w.z * r_w.z))

            # Скорость центра колеса.
            vel = vcom + wp.cross(omega, r_w)
            if is_sw:
                vel += wp.cross(omega_steer * s_axis, center - pivot_w)

            # Пружинный контакт с кэшем высот.
            h = height_sample(center.x, center.y, grid, grid_meta)
            if center.z < h + WHEEL_BELOW:
                m_done[w] = 1
                m_outcome[w] = 5
                m_step[w] = step + 1
                return
            eps = 0.05
            hx = (height_sample(center.x + eps, center.y, grid, grid_meta)
                  - height_sample(center.x - eps, center.y, grid, grid_meta)) / (2.0 * eps)
            hy = (height_sample(center.x, center.y + eps, grid, grid_meta)
                  - height_sample(center.x, center.y - eps, grid, grid_meta)) / (2.0 * eps)
            n = wp.normalize(wp.vec3(-hx, -hy, 1.0))
            pen = r - (center.z - h)
            force = wp.vec3(0.0)
            tau_spin = float(0.0)
            if pen > 0.0:
                pc = wp.vec3(center.x, center.y, h)
                vn = wp.dot(vel, n)
                fn = wp.max(0.0, CONTACT_K * pen - CONTACT_D * vn)
                t_roll = wp.normalize(wp.cross(n, axle))
                t_lat = wp.cross(n, t_roll)
                vt = vel - n * vn + r * spin * t_roll
                cap = FRICTION_MU * fn
                f_roll = wp.clamp(-FRICTION_K_LONG * wp.dot(vt, t_roll), -cap, cap)
                f_lat = wp.clamp(-FRICTION_K_LAT * wp.dot(vt, t_lat), -cap, cap)
                force = n * fn + t_roll * f_roll + t_lat * f_lat
                F_tot += force
                tau_com += wp.cross(pc - com_world, force)
                tau_spin += wp.dot(axle, wp.cross(pc - center, force))
                if is_sw:
                    tau_steer += wp.dot(s_axis, wp.cross(pc - pivot_w, force))

            # Привод + антипробуксовка.
            t = float(0.0)
            if wheel_motor[w, i] == 1 and p_can_drive[w] != 0:
                drive = thr * p_power[w] / BASE_THROTTLE * wheel_drive_sign[w, i]
                cap = I * MJ_MAX_WHEEL_ANG_ACCEL
                if wp.abs(drive) > cap:
                    drive = wp.sign(drive) * cap
                t += drive
                energy += wp.abs(drive * spin) * hdt
            allowed_surface = wp.max(ground_speed * (1.0 + WHEEL_SLIP_RATIO),
                                     WHEEL_LAUNCH_SURFACE_SPEED if wheel_motor[w, i] == 1 else 0.0)
            excess = wp.abs(spin) - allowed_surface / r
            if excess > 0.0:
                gain = wp.min(WHEEL_SPIN_GAIN,
                              WHEEL_SPIN_MARGIN * 2.0 * I / hdt)
                brake = wp.min(excess * gain, I * MJ_MAX_WHEEL_ANG_ACCEL)
                t -= wp.sign(spin) * brake
            t += tau_spin - TIRE_ROLL_DAMPING * spin
            qvel[w, dof] += t / wp.max(I, 1e-6) * hdt
            qpos[w, qid] += qvel[w, dof] * hdt
            if is_sw:
                I_steer += m * wp.dot(center - pivot_w, center - pivot_w)

        # Pure pursuit по кватерниону курса и полилинии маршрута.
        if p_steered[w] != 0:
            focus = wp.vec2(0.0)
            for i in range(MAX_WHEELS):
                if p_active[w, i] != 0:
                    is_sw = wheel_sw[w, i] == 1
                    wp_rel = wp.vec3(wheel_pos[w, i, 0] - piv.x,
                                     wheel_pos[w, i, 1] - piv.y,
                                     wheel_pos[w, i, 2] - piv.z)
                    ci = pivot_w + qrot(q_steer, qrot(q, wp_rel)) if is_sw \
                        else root + qrot(q, wp.vec3(wheel_pos[w, i, 0],
                                                    wheel_pos[w, i, 1],
                                                    wheel_pos[w, i, 2]))
                    focus += wp.vec2(ci.x, ci.y)
            focus = focus / float(n_active)
            lookahead = LOOKAHEAD_BASE + ground_speed * LOOKAHEAD_PER_SPEED
            rs2 = route_sample(focus, route, nroute, lookahead)
            target = wp.vec2(rs2.z, rs2.w)
            heading = qrot(q, wp.vec3(0.0, -1.0, 0.0))
            yaw_h = wp.atan2(heading.x, -heading.y)
            yaw_t = wp.atan2(target.x - focus.x, -(target.y - focus.y))
            alpha = wp.atan2(wp.sin(yaw_t - yaw_h), wp.cos(yaw_t - yaw_h))
            desired = wp.clamp(STEER_GAIN * alpha,
                               -STEER_LIMIT_RAD, STEER_LIMIT_RAD)
            err = desired - theta
            amax = 300.0 / 19.3
            vmax = wp.sqrt(2.0 * amax * wp.abs(err))
            v_des = wp.sign(err) * wp.min(3.0, vmax)
            motor_t = wp.clamp(19.3 * (v_des - omega_steer) / hdt, -300.0, 300.0)
            tau_steer += motor_t
        qvel[w, worker.D_STEER] += (tau_steer - STEER_DAMPING * omega_steer) \
            / wp.max(I_steer, 1e-6) * hdt
        qpos[w, worker.Q_STEER] = wp.clamp(
            qpos[w, worker.Q_STEER] + qvel[w, worker.D_STEER] * hdt,
            -STEER_LIMIT_RAD, STEER_LIMIT_RAD)
        theta = qpos[w, worker.Q_STEER]
        omega_steer = qvel[w, worker.D_STEER]

        vcom += F_tot / wp.max(mtot, 1e-6) * hdt
        tau_com -= wp.cross(omega, I_com * omega)
        omega += solve3(I_com, tau_com) * hdt
        com_world += vcom * hdt
        root = com_world - qrot(q, com_local)
        dq = qmul(wp.quat(0.0, 0.5 * hdt * omega.x,
                          0.5 * hdt * omega.y, 0.5 * hdt * omega.z), q)
        q = wp.normalize(q + dq)
        qpos[w, 0] = root.x
        qpos[w, 1] = root.y
        qpos[w, 2] = root.z
        qpos[w, 3] = q[0]
        qpos[w, 4] = q[1]
        qpos[w, 5] = q[2]
        qpos[w, 6] = q[3]
        qvel[w, 0] = vcom.x
        qvel[w, 1] = vcom.y
        qvel[w, 2] = vcom.z
        qvel[w, 3] = omega.x
        qvel[w, 4] = omega.y
        qvel[w, 5] = omega.z

    write_poses(w, qpos, qvel, xpos, xquat, cvel, frame_mass, frame_com,
        pivot_local, steer_mass, wheel_m, wheel_pos, wheel_axle,
        p_active, wheel_sw, root, q, vcom, omega, theta, omega_steer,
        com_local, piv)
    m_step[w] = step + 1
    m_energy[w] += energy


def make_state(nworld, worlds, route, grid, grid_cell, grid_ox, grid_oy,
               seconds, throttle_arr, metrics):
    """Собрать Warp-массивы состояния и параметров для слитого ядра."""
    w0 = worlds[0]
    place = np.array(w0["place"], dtype=np.float32)

    def W(a, dtype=np.float32):
        is_int = dtype in (np.int32, wp.int32)
        ndtype = np.int32 if is_int else np.float32
        return wp.array(np.asarray(a, dtype=ndtype),
                        dtype=wp.int32 if is_int else float)

    frame_mass = np.full(nworld, w0["mass"], dtype=np.float32)
    frame_com = np.tile(np.array(w0["com"], dtype=np.float32), (nworld, 1))
    frame_inertia = np.tile(np.array(w0["inertia"], dtype=np.float32), (nworld, 1))
    pivot_local = np.tile(np.array(w0["steer_pivot"], dtype=np.float32) - place,
                          (nworld, 1))
    steer_mass = np.full(nworld, 1.0, dtype=np.float32)
    steer_inertia = np.full(nworld, 0.5, dtype=np.float32)
    wp_arr = np.zeros((nworld, MAX_WHEELS, 3), dtype=np.float32)
    wa_arr = np.zeros((nworld, MAX_WHEELS, 3), dtype=np.float32)
    wr = np.zeros((nworld, MAX_WHEELS), dtype=np.float32)
    wm = np.zeros((nworld, MAX_WHEELS), dtype=np.float32)
    wiax = np.zeros((nworld, MAX_WHEELS), dtype=np.float32)
    wiperp = np.zeros((nworld, MAX_WHEELS), dtype=np.float32)
    wmotor = np.zeros((nworld, MAX_WHEELS), dtype=np.int32)
    wsw = np.zeros((nworld, MAX_WHEELS), dtype=np.int32)
    wsign = np.zeros((nworld, MAX_WHEELS), dtype=np.float32)
    p_active = np.zeros((nworld, MAX_WHEELS), dtype=np.int32)
    p_power = np.zeros(nworld, dtype=np.float32)
    p_can_drive = np.zeros(nworld, dtype=np.int32)
    p_steered = np.zeros(nworld, dtype=np.int32)
    beam_c = np.zeros((nworld, worker.MAX_BEAMS + worker.MAX_STEER_BEAMS, 3),
                      dtype=np.float32)
    beam_dir = np.zeros_like(beam_c)
    beam_dir[:, :, 2] = 1.0
    beam_half = np.zeros((nworld, worker.MAX_BEAMS + worker.MAX_STEER_BEAMS),
                         dtype=np.float32)
    beam_rad = np.zeros_like(beam_half)
    beam_body = np.zeros((nworld, worker.MAX_BEAMS + worker.MAX_STEER_BEAMS),
                         dtype=np.int32)

    qpos0 = np.zeros((nworld, worker.NQ_STATE), dtype=np.float32)
    qpos0[:, 0:3] = place
    qpos0[:, 3] = 1.0
    for w, world in enumerate(worlds):
        p_power[w] = world["motor_power"]
        p_can_drive[w] = world["can_drive"]
        p_steered[w] = world["steered"]
        for i, rec in enumerate(world["wheels"]):
            wp_arr[w, i] = np.array(rec[:3], dtype=np.float32) - place
            wa_arr[w, i] = rec[3:6]
            wr[w, i] = rec[6]
            wm[w, i] = rec[8]
            wiax[w, i] = rec[9]
            wiperp[w, i] = rec[10]
            wmotor[w, i] = rec[11]
            wsw[w, i] = 1 if (rec[12] and rec[1] < -0.9) else 0
            wsign[w, i] = 1.0 if rec[3] > 0 else -1.0
            p_active[w, i] = rec[12]
        for i, (cx, cy, cz, dx, dy, dz, rad, hl) in enumerate(world["beams"]):
            if rad < 1e-3 or i >= beam_c.shape[1]:
                continue
            owner_origin = np.array(world["steer_pivot"], dtype=np.float32) \
                if cy < -0.9 and i >= worker.MAX_BEAMS else place
            beam_c[w, i] = np.array((cx, cy, cz), dtype=np.float32) - owner_origin
            beam_dir[w, i] = (dx, dy, dz)
            beam_half[w, i] = hl
            beam_rad[w, i] = rad
            beam_body[w, i] = (worker.B_STEER if cy < -0.9 and i >= worker.MAX_BEAMS
                               else worker.B_FRAME)

    return dict(
        qpos=W(qpos0), qvel=wp.zeros((nworld, worker.NV_STATE), dtype=float),
        qfrc_applied=wp.zeros((nworld, 19), dtype=float),
        xpos=wp.zeros((nworld, 15), dtype=wp.vec3),
        xquat=wp.full((nworld, 15), wp.quat(1.0, 0.0, 0.0, 0.0), dtype=wp.quat),
        cvel=wp.zeros((nworld, 15), dtype=wp.spatial_vector),
        frame_mass=W(frame_mass), frame_com=W(frame_com),
        frame_inertia=W(frame_inertia), pivot_local=W(pivot_local),
        steer_mass=W(steer_mass), steer_inertia=W(steer_inertia),
        wheel_pos=W(wp_arr), wheel_axle=W(wa_arr), wheel_r=W(wr),
        wheel_m=W(wm), wheel_iax=W(wiax), wheel_iperp=W(wiperp),
        wheel_motor=W(wmotor, wp.int32), wheel_sw=W(wsw, wp.int32),
        wheel_drive_sign=W(wsign), p_active=W(p_active, wp.int32),
        p_power=W(p_power), p_can_drive=W(p_can_drive, wp.int32),
        p_steered=W(p_steered, wp.int32),
        p_beam_c=W(beam_c), p_beam_dir=W(beam_dir),
        p_beam_half=W(beam_half), p_beam_rad=W(beam_rad),
        p_beam_body=W(beam_body, wp.int32),
        route=W(route), nroute=len(route), seconds=seconds,
        throttle_arr=throttle_arr,
    )


def fused_inputs(f, grid, grid_meta, metrics, dt, nsub=1):
    return [
        f["qpos"], f["qvel"], f["qfrc_applied"], f["xpos"], f["xquat"],
        f["cvel"], f["frame_mass"], f["frame_com"], f["frame_inertia"],
        f["pivot_local"], f["steer_mass"], f["steer_inertia"],
        f["wheel_pos"], f["wheel_axle"], f["wheel_r"], f["wheel_m"],
        f["wheel_iax"], f["wheel_iperp"], f["wheel_motor"], f["wheel_sw"],
        f["wheel_drive_sign"], f["p_active"], f["p_power"], f["p_can_drive"],
        f["p_steered"], f["p_beam_c"], f["p_beam_dir"], f["p_beam_half"],
        f["p_beam_rad"], f["p_beam_body"], grid, grid_meta,
        f["route"], *metrics, f["throttle_arr"], f["nroute"],
        f["seconds"], dt, nsub,
    ]


def pose_inputs(f):
    return [f["qpos"], f["qvel"], f["xpos"], f["xquat"], f["cvel"],
            f["frame_mass"], f["frame_com"], f["pivot_local"],
            f["steer_mass"], f["wheel_m"], f["wheel_pos"], f["wheel_axle"],
            f["p_active"], f["wheel_sw"]]
