"""GPU-батч MuJoCo Warp для генетического отбора багги.

Вход/выход - бинарные файлы, формат описан в source/physics_world/mjwarp.d.
Режим --serve держит один CUDA-граф на все поколения: D пишет пакет,
посылает строку RUN и читает итоги, без перезапуска Python и JIT.

Контакты колеса с рельефом - пружинные, считаются в Warp-ядре на GPU:
CCD MuJoCo для hfield нестабилен на sm_61 (GTX 1050 Ti), а libmathdx
(cuSolverDx) даёт неверный Cholesky для блоков >6 DOF.
"""

import os
import struct
import sys
import time

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp
from mujoco_warp._src.math import rot_vec_quat

MAX_BEAMS = 64
MAX_STEER_BEAMS = 16
MAX_WHEELS = 6
DT = 1.0 / 120.0
POOL_WORLDS = int(os.environ.get("MJWARP_WORLDS", "100"))
FUSED = os.environ.get("MJWARP_FUSED", "1") == "1"

# Константы из source/physics_world/physics.d и car.d.
GRAVITY = 9.80665
BODY_DAMPING = 0.5
TIRE_ROLL_DAMPING = 0.2
STEER_DAMPING = 10.0
BASE_THROTTLE = 0.7
WHEEL_SPIN_GAIN = 100.0
THROTTLE_RAMP_SECONDS = 1.0
MAX_WHEEL_ANG_ACCEL = 3000.0
WHEEL_SPIN_MARGIN = 0.75
WHEEL_SLIP_RATIO = 0.15
WHEEL_LAUNCH_SURFACE_SPEED = 15.0 / 3.6
MAX_TILT_DEG = 90.0
STALL_SECONDS = 10.0
STALL_PROGRESS_EPS = 0.3
BEAM_GROUND_EPS = 0.05
WHEEL_BELOW = -0.1
PHYSICS_NOMINAL_SPEED = 4.0
PHYSICS_SPEED_CAP = 10.0
PHYSICS_TIME_TIEBREAK = 0.05
# Штраф за сход больше любого бонуса за ранний доезд (см. fitness.d).
PHYSICS_CRASH_MARGIN = 0.03
PHYSICS_CRASH_PENALTY = PHYSICS_TIME_TIEBREAK + PHYSICS_CRASH_MARGIN
ROUTE_MAX_LATERAL = 4.0
STEER_GAIN = 1.0
STEER_LIMIT_RAD = 0.25 * 3.14159265
LOOKAHEAD_BASE = 2.0
LOOKAHEAD_PER_SPEED = 0.15

# Параметры пружинного контакта колесо × грунт.
CONTACT_K = 40000.0
CONTACT_D = 800.0
FRICTION_MU = 0.7
FRICTION_K_LONG = 36.0
FRICTION_K_LAT = 5000.0
# Предел момента привод/антипробуксовки, рад/с² (совпадает с PGS-моделью).
MJ_MAX_WHEEL_ANG_ACCEL = 3000.0

# Индексы тел/суставов/геомов канонической модели (mujoco.mj_name2id).
B_FRAME = 1
B_STEER = 2
B_SW = 3
B_FW = 3 + MAX_WHEELS
J_ROOT = 0
J_STEER = 1
J_SW = 2
J_FW = 2 + MAX_WHEELS
D_STEER = 6
D_SW = 7
D_FW = 7 + MAX_WHEELS
G_FB = 1
G_SB = 1 + MAX_BEAMS
G_SW = 1 + MAX_BEAMS + MAX_STEER_BEAMS
G_FW = G_SW + MAX_WHEELS
Q_STEER = 7
Q_SW = 8
Q_FW = 8 + MAX_WHEELS

try:
    import fused
    import statebuf
except ImportError:
    from tools.mjwarp import fused, statebuf

# Hfield хранит нормализованные высоты; сдвиг вниз позволяетдержать z_min > 0.
HFIELD_Z_OFFSET = -25.0
HFIELD_Z_MIN = 0.01
HFIELD_Z_MAX = 50.0
HFIELD_Z_RANGE = HFIELD_Z_MAX - HFIELD_Z_MIN


def load_batch(path):
    with open(path, "rb") as f:
        b = f.read()
    off = 0

    def u32():
        nonlocal off
        v = struct.unpack_from("<I", b, off)[0]
        off += 4
        return v

    def f32():
        nonlocal off
        v = struct.unpack_from("<f", b, off)[0]
        off += 4
        return v

    def vec3():
        return (f32(), f32(), f32())

    magic = u32()
    assert magic == 0x42574A4D, "неверная сигнатура пакета MJWarp"
    nworld = u32()
    seconds = f32()
    max_beams = u32()
    max_wheels = u32()
    nrow = u32()
    ncol = u32()
    extent = f32()
    assert max_beams == MAX_BEAMS and max_wheels == MAX_WHEELS

    worlds = []
    for _ in range(nworld):
        place = vec3()
        com = vec3()
        mass = f32()
        inertia = vec3()
        motor_power = f32()
        can_drive = u32()
        steered = u32()
        steer_pivot = vec3()
        nbeams = u32()
        nwheels = u32()
        minp = vec3()
        maxp = vec3()
        beams = [vec3() + vec3() + (f32(), f32()) for _ in range(max_beams)]
        wheels = [vec3() + vec3() + (f32(), f32(), f32(), f32(), f32())
                  + (u32(), u32()) for _ in range(max_wheels)]
        worlds.append(dict(
            place=place, com=com, mass=mass, inertia=inertia,
            motor_power=motor_power, can_drive=can_drive, steered=steered,
            steer_pivot=steer_pivot,
            nbeams=nbeams, nwheels=nwheels, minp=minp, maxp=maxp,
            beams=beams, wheels=wheels,
        ))

    hfield = np.array(struct.unpack_from("<" + "f" * (nrow * ncol), b, off),
                      dtype=np.float32).reshape(nrow, ncol)
    off += 4 * nrow * ncol
    nroute = u32()
    route = np.array(struct.unpack_from("<" + "f" * (2 * nroute), b, off),
                     dtype=np.float32).reshape(nroute, 2)
    off += 8 * nroute
    grid_rows = u32()
    grid_cell = f32()
    grid_ox = f32()
    grid_oy = f32()
    grid = np.frombuffer(b, dtype="<f4", count=grid_rows * grid_rows,
                         offset=off).reshape(grid_rows, grid_rows)
    return (nworld, seconds, nrow, ncol, extent, worlds, hfield, route,
            grid, grid_cell, grid_ox, grid_oy)


def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw)


def quat_xyzw(q_wxyz):
    w, x, y, z = q_wxyz
    return (x, y, z, w)


def quat_from_z_to(axis):
    ax = np.array(axis, dtype=np.float64)
    n = np.linalg.norm(ax)
    if n < 1e-9:
        return (1.0, 0.0, 0.0, 0.0)
    ax /= n
    z = np.array([0.0, 0.0, 1.0])
    d = float(np.dot(z, ax))
    if d < -0.999999:
        return (0.0, 1.0, 0.0, 0.0)
    if d > 0.999999:
        return (1.0, 0.0, 0.0, 0.0)
    c = np.cross(z, ax)
    q = np.array([1.0 + d, c[0], c[1], c[2]])
    q /= np.linalg.norm(q)
    return tuple(q)


def build_model(nrow, ncol, extent, nworld):
    # Все геомы с contype=0: столкновения и пружинные контакты считает наше
    # GPU-ядро, это обходит переполнение параметров CCD-ядер на sm_61.
    xml = [f"""
<mujoco>
  <option timestep="{DT:.12f}" integrator="implicit" solver="CG"
          iterations="20" ls_iterations="20" gravity="0 0 {-GRAVITY}">
    <flag warmstart="enable"/>
  </option>
  <asset>
    <hfield name="terrain" nrow="{nrow}" ncol="{ncol}"
            size="{extent * 0.5} {extent * 0.5} {HFIELD_Z_MAX} {HFIELD_Z_MIN}"/>
  </asset>
  <worldbody>
    <geom name="ground" type="hfield" hfield="terrain" pos="0 0 {HFIELD_Z_OFFSET}"
          contype="0" conaffinity="0"/>
    <body name="frame">
      <freejoint name="root"/>
"""]
    for i in range(MAX_BEAMS):
        mass = ' mass="1"' if i == 0 else ''
        xml.append(f'      <geom name="fb{i}" type="capsule" size="0.0001 0.0001" contype="0" conaffinity="0"{mass}/>\n')
    xml.append('      <body name="steer">\n'
               '        <joint name="steer" type="hinge" axis="0 0 1" limited="true" '
               f'range="{-STEER_LIMIT_RAD:.6f} {STEER_LIMIT_RAD:.6f}"/>\n')
    for i in range(MAX_STEER_BEAMS):
        mass = ' mass="1"' if i == 0 else ''
        xml.append(f'        <geom name="sb{i}" type="capsule" size="0.0001 0.0001" contype="0" conaffinity="0"{mass}/>\n')
    for i in range(MAX_WHEELS):
        xml.append(f'        <body name="sw{i}">\n')
        xml.append(f'          <joint name="sw{i}" type="hinge" axis="1 0 0"/>\n')
        xml.append(f'          <geom name="swg{i}" type="cylinder" size="0.3 0.1" mass="1" contype="0" conaffinity="0"/>\n')
        xml.append('        </body>\n')
    xml.append('      </body>\n')
    for i in range(MAX_WHEELS):
        xml.append(f'      <body name="fw{i}">\n')
        xml.append(f'        <joint name="fw{i}" type="hinge" axis="1 0 0"/>\n')
        xml.append(f'        <geom name="fwg{i}" type="cylinder" size="0.3 0.1" mass="1" contype="0" conaffinity="0"/>\n')
        xml.append('      </body>\n')
    xml.append('    </body>\n  </worldbody>\n</mujoco>\n')

    mjm = mujoco.MjModel.from_xml_string("".join(xml))
    batch_sizes = {
        "qpos0": nworld,
        "body_pos": nworld,
        "body_quat": nworld,
        "body_ipos": nworld,
        "body_iquat": nworld,
        "body_mass": nworld,
        "body_inertia": nworld,
        "body_subtreemass": nworld,
        "body_invweight0": nworld,
        "jnt_pos": nworld,
        "jnt_axis": nworld,
        "jnt_range": nworld,
        "dof_damping": nworld,
        "dof_invweight0": nworld,
        "geom_pos": nworld,
        "geom_quat": nworld,
        "geom_size": nworld,
        "geom_aabb": nworld,
        "geom_rbound": nworld,
        "geom_friction": nworld,
        "geom_solref": nworld,
        "geom_solimp": nworld,
    }
    m = mjw.put_model(mjm, batch_sizes=batch_sizes)
    d = mjw.make_data(mjm, nworld=nworld)
    return mjm, m, d


def build_kernel():
    @wp.func
    def height_sample(x: float, y: float, grid: wp.array1d[float],
                      meta: wp.array1d[float]) -> float:
        ox = meta[0]
        oy = meta[1]
        inv = meta[2]
        n = meta[3]
        fx = (x - ox) * inv
        fy = (y - oy) * inv
        fx = wp.clamp(fx, 0.0, n - 1.001)
        fy = wp.clamp(fy, 0.0, n - 1.001)
        c0 = int(fx)
        r0 = int(fy)
        tx = fx - float(c0)
        ty = fy - float(r0)
        i0 = r0 * int(n) + c0
        i1 = i0 + int(n)
        h00 = grid[i0]
        h01 = grid[i0 + 1]
        h10 = grid[i1]
        h11 = grid[i1 + 1]
        return (h00 * (1.0 - tx) + h01 * tx) * (1.0 - ty) \
            + (h10 * (1.0 - tx) + h11 * tx) * ty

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
            px = ax + t * dx
            py = ay + t * dy
            d2 = (focus.x - px) * (focus.x - px) + (focus.y - py) * (focus.y - py)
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
        tx = route[j, 0] * (1.0 - u) + route[j + 1, 0] * u
        ty = route[j, 1] * (1.0 - u) + route[j + 1, 1] * u
        return wp.vec4(best_s, wp.sqrt(best_d2), tx, ty)

    @wp.func
    def beam_grounded(center: wp.vec3, s: wp.vec3, half: float, rad: float,
                      q: wp.quat, grid: wp.array1d[float],
                      meta: wp.array1d[float]) -> bool:
        e0 = rot_vec_quat(s * half, q) + center
        e1 = rot_vec_quat(s * -half, q) + center
        g0 = height_sample(e0.x, e0.y, grid, meta)
        g1 = height_sample(e1.x, e1.y, grid, meta)
        gc = height_sample(center.x, center.y, grid, meta)
        return ((e0.z - rad < g0 - BEAM_GROUND_EPS)
                or (e1.z - rad < g1 - BEAM_GROUND_EPS)
                or (center.z - rad < gc - BEAM_GROUND_EPS))

    @wp.func
    def wheel_contact(center: wp.vec3, ipos: wp.vec3, root: wp.vec3,
                      lin: wp.vec3, ang: wp.vec3, spin: float, r: float,
                      axle: wp.vec3, grid: wp.array1d[float],
                      meta: wp.array1d[float]) -> wp.spatial_vector:
        h = height_sample(center.x, center.y, grid, meta)
        eps = 0.05
        hx = (height_sample(center.x + eps, center.y, grid, meta)
              - height_sample(center.x - eps, center.y, grid, meta)) / (2.0 * eps)
        hy = (height_sample(center.x, center.y + eps, grid, meta)
              - height_sample(center.x, center.y - eps, grid, meta)) / (2.0 * eps)
        n = wp.normalize(wp.vec3(-hx, -hy, 1.0))
        pen = r - (center.z - h)
        if pen <= 0.0:
            return wp.spatial_vector(wp.vec3(0.0), wp.vec3(0.0))
        arm = wp.vec3(center.x, center.y, h) - ipos
        vel = lin + wp.cross(ang, center - root)
        vn = wp.dot(vel, n)
        fn = wp.max(0.0, CONTACT_K * pen - CONTACT_D * vn)
        t_roll = wp.normalize(wp.cross(n, axle))
        t_lat = wp.cross(n, t_roll)
        # Скорость пятна контакта: скорость ступицы плюс окружная от спина.
        vt = vel - n * vn + r * spin * t_roll
        cap = FRICTION_MU * fn
        f_roll = wp.clamp(-FRICTION_K_LONG * wp.dot(vt, t_roll), -cap, cap)
        f_lat = wp.clamp(-FRICTION_K_LAT * wp.dot(vt, t_lat), -cap, cap)
        force = n * fn + t_roll * f_roll + t_lat * f_lat
        return wp.spatial_vector(force, wp.cross(arm, force))

    @wp.kernel(module="unique", enable_backward=False)
    def control_and_metrics(
        qpos: wp.array2d[float],
        qvel: wp.array2d[float],
        qfrc_applied: wp.array2d[float],
        xfrc_applied: wp.array2d[wp.spatial_vector],
        xpos: wp.array2d[wp.vec3],
        xipos: wp.array2d[wp.vec3],
        xquat: wp.array2d[wp.quat],
        cvel: wp.array2d[wp.spatial_vector],
        grid: wp.array1d[float],
        grid_meta: wp.array1d[float],
        route: wp.array2d[float],
        p_axial: wp.array2d[float],
        p_radius: wp.array2d[float],
        p_drive_sign: wp.array2d[float],
        p_motor: wp.array2d[int],
        p_active: wp.array2d[int],
        p_power: wp.array1d[float],
        p_can_drive: wp.array1d[int],
        p_steered: wp.array1d[int],
        p_beam_c: wp.array2d[wp.vec3],
        p_beam_dir: wp.array2d[wp.vec3],
        p_beam_half: wp.array2d[float],
        p_beam_rad: wp.array2d[float],
        p_beam_body: wp.array2d[int],
        p_wheel_sw: wp.array2d[int],
        p_axle: wp.array2d[wp.vec3],
        m_farthest: wp.array1d[float],
        m_reach_time: wp.array1d[float],
        m_stall: wp.array1d[float],
        m_last_prog: wp.array1d[float],
        m_lateral: wp.array1d[float],
        m_done: wp.array1d[int],
        m_outcome: wp.array1d[int],
        m_step: wp.array1d[int],
        m_energy: wp.array1d[float],
        nroute: int,
        seconds: float,
        dt: float,
        live_throttle: wp.array1d[float],
    ):
        w = wp.tid()
        for dof in range(19):
            qfrc_applied[w, dof] = 0.0
        for bid in range(15):
            xfrc_applied[w, bid] = wp.spatial_vector(wp.vec3(0.0), wp.vec3(0.0))
        if m_done[w] != 0:
            # После схода машина моргает на месте: контакт с рельефом всё ещё
            # держит её, иначе она провалилась бы сквозь землю до отката.
            root_f = xpos[w, B_FRAME]
            lin = wp.vec3(qvel[w, 0], qvel[w, 1], qvel[w, 2])
            ang = wp.vec3(qvel[w, 3], qvel[w, 4], qvel[w, 5])
            for i in range(MAX_WHEELS):
                if p_active[w, i] == 0:
                    continue
                is_sw = p_wheel_sw[w, i] == 1
                bid = B_SW + i if p_wheel_sw[w, i] == 1 else B_FW + i
                dof = D_SW + i if is_sw else D_FW + i
                parent_q = xquat[w, B_STEER if is_sw else B_FRAME]
                axle = rot_vec_quat(p_axle[w, i], parent_q)
                xfrc_applied[w, bid] = wheel_contact(xpos[w, bid], xipos[w, bid],
                    root_f, lin, ang, qvel[w, dof], p_radius[w, i], axle,
                    grid, grid_meta)
            return

        step = m_step[w]
        t = float(step) * dt
        root = xpos[w, B_FRAME]
        fsum = wp.vec2(0.0)
        n_active = 0
        for i in range(MAX_WHEELS):
            if p_active[w, i] == 0:
                continue
            bid = B_SW + i if p_wheel_sw[w, i] == 1 else B_FW + i
            center = xpos[w, bid]
            fsum += wp.vec2(center.x, center.y)
            n_active += 1
        if n_active > 0:
            focus = fsum / float(n_active)
        else:
            focus = wp.vec2(root.x, root.y)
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

        up = rot_vec_quat(wp.vec3(0.0, 0.0, 1.0), xquat[w, B_FRAME])
        roll = wp.abs(wp.atan2(up.x, up.z)) * 57.2957795
        pitch = wp.abs(wp.atan2(up.y, up.z)) * 57.2957795
        if roll >= MAX_TILT_DEG or pitch >= MAX_TILT_DEG:
            m_done[w] = 1
            m_outcome[w] = 1
            return
        if m_stall[w] > STALL_SECONDS:
            m_done[w] = 1
            m_outcome[w] = 2
            return
        if lat > ROUTE_MAX_LATERAL:
            m_done[w] = 1
            m_outcome[w] = 3
            return

        for bi in range(MAX_BEAMS + MAX_STEER_BEAMS):
            if p_beam_rad[w, bi] <= 0.0:
                continue
            bid = p_beam_body[w, bi]
            center = rot_vec_quat(p_beam_c[w, bi], xquat[w, bid]) + xpos[w, bid]
            if beam_grounded(center, p_beam_dir[w, bi],
                             p_beam_half[w, bi], p_beam_rad[w, bi],
                             xquat[w, bid], grid, grid_meta):
                m_done[w] = 1
                m_outcome[w] = 4
                return

        energy = float(0.0)
        launch = wp.clamp(t / THROTTLE_RAMP_SECONDS, 0.0, 1.0)
        thr = live_throttle[0]
        throttle = thr * launch if thr > 0.0 else thr
        ground_speed = wp.abs(qvel[w, 1])
        allowed_surface = wp.max(ground_speed * (1.0 + WHEEL_SLIP_RATIO),
                                 WHEEL_LAUNCH_SURFACE_SPEED)
        for i in range(MAX_WHEELS):
            if p_active[w, i] == 0:
                continue
            is_sw = p_wheel_sw[w, i] == 1
            dof = D_SW + i if is_sw else D_FW + i
            bid = B_SW + i if is_sw else B_FW + i
            center = xpos[w, bid]
            if center.z < height_sample(center.x, center.y, grid, grid_meta) + WHEEL_BELOW:
                m_done[w] = 1
                m_outcome[w] = 5
                return
            spin = qvel[w, dof]
            r = p_radius[w, i]
            I = p_axial[w, i]
            t = 0.0
            if p_motor[w, i] == 1 and p_can_drive[w] != 0:
                drive = throttle * p_power[w] / BASE_THROTTLE * p_drive_sign[w, i]
                cap = I * MJ_MAX_WHEEL_ANG_ACCEL
                if wp.abs(drive) > cap:
                    drive = wp.sign(drive) * cap
                t += drive
                energy += wp.abs(drive * spin) * dt
            excess = wp.abs(spin) - allowed_surface / r
            if excess > 0.0:
                gain = wp.min(WHEEL_SPIN_GAIN,
                              WHEEL_SPIN_MARGIN * 2.0 * I / dt)
                brake = wp.min(excess * gain, I * MJ_MAX_WHEEL_ANG_ACCEL)
                t -= wp.sign(spin) * brake
            qfrc_applied[w, dof] = t

            # Пружинный контакт с рельефом в GPU-ядре: CCD MuJoCo нестабилен на sm_61.
            lin = wp.vec3(qvel[w, 0], qvel[w, 1], qvel[w, 2])
            ang = wp.vec3(qvel[w, 3], qvel[w, 4], qvel[w, 5])
            parent_q = xquat[w, B_STEER if is_sw else B_FRAME]
            axle = rot_vec_quat(p_axle[w, i], parent_q)
            xfrc_applied[w, bid] = wheel_contact(center, xipos[w, bid], root,
                lin, ang, spin, r, axle, grid, grid_meta)

        if p_steered[w] == 1 and n_active > 0:
            lookahead = LOOKAHEAD_BASE + ground_speed * LOOKAHEAD_PER_SPEED
            s = rs.x + lookahead
            j = int(s)
            if j < 0:
                j = 0
            if j > nroute - 2:
                j = nroute - 2
            u = wp.clamp(s - float(j), 0.0, 1.0)
            target = wp.vec2(route[j, 0] * (1.0 - u) + route[j + 1, 0] * u,
                             route[j, 1] * (1.0 - u) + route[j + 1, 1] * u)
            heading = rot_vec_quat(wp.vec3(0.0, -1.0, 0.0), xquat[w, B_FRAME])
            yaw_heading = wp.atan2(heading.x, -heading.y)
            yaw_target = wp.atan2(target.x - focus.x, -(target.y - focus.y))
            alpha = wp.atan2(wp.sin(yaw_target - yaw_heading),
                             wp.cos(yaw_target - yaw_heading))
            desired = wp.clamp(STEER_GAIN * alpha,
                               -STEER_LIMIT_RAD, STEER_LIMIT_RAD)
            yaw = qpos[w, Q_STEER]
            # Ограничение скорости по тормозному пути исключает перелёт
            # руля при насыщении момента привода.
            inertia = 19.3
            amax = 300.0 / inertia
            err = desired - yaw
            vmax = wp.sqrt(2.0 * amax * wp.abs(err))
            v_des = wp.sign(err) * wp.min(3.0, vmax)
            torque = inertia * (v_des - qvel[w, D_STEER]) / dt
            qfrc_applied[w, D_STEER] = wp.clamp(torque, -300.0, 300.0)

        m_step[w] = step + 1
        m_energy[w] += energy

    return control_and_metrics


PARAM_TYPES = {
    "p_axial": float, "p_radius": float, "p_drive_sign": float,
    "p_motor": wp.int32, "p_active": wp.int32, "p_power": float,
    "p_can_drive": wp.int32, "p_steered": wp.int32,
    "p_beam_c": wp.vec3, "p_beam_dir": wp.vec3, "p_beam_half": float,
    "p_beam_rad": float, "p_beam_body": wp.int32, "p_wheel_sw": wp.int32,
    "p_axle": wp.vec3,
}


def fill_model(mjm, m, d, nworld, worlds, hfield, nrow, ncol, extent,
               params=None):
    # D задаёт высоты в координатах (forward=-Y, right=+X); MuJoCo hfield:
    # строка -> +Y, столбец -> +X, поэтому переворачиваем строки.
    norm = np.clip((hfield[::-1, :] - HFIELD_Z_OFFSET - HFIELD_Z_MIN) / HFIELD_Z_RANGE,
                   0.0, 1.0).astype(np.float32)
    m.hfield_data.assign(norm.reshape(-1))
    nq, nv, nbody, njnt, ngeom = mjm.nq, mjm.nv, mjm.nbody, mjm.njnt, mjm.ngeom

    qpos0 = np.tile(mjm.qpos0, (nworld, 1)).astype(np.float32)
    body_pos = np.zeros((nworld, nbody, 3), dtype=np.float32)
    body_quat = np.zeros((nworld, nbody, 4), dtype=np.float32)
    body_ipos = np.zeros((nworld, nbody, 3), dtype=np.float32)
    body_iquat = np.zeros((nworld, nbody, 4), dtype=np.float32)
    body_mass = np.zeros((nworld, nbody), dtype=np.float32)
    body_inertia = np.zeros((nworld, nbody, 3), dtype=np.float32)
    jnt_pos = np.zeros((nworld, njnt, 3), dtype=np.float32)
    jnt_axis = np.tile(mjm.jnt_axis, (nworld, 1, 1)).astype(np.float32)
    jnt_range = np.tile(mjm.jnt_range, (nworld, 1, 1)).astype(np.float32)
    jnt_range[:, J_STEER] = (-STEER_LIMIT_RAD, STEER_LIMIT_RAD)
    dof_damping = np.zeros((nworld, nv), dtype=np.float32)
    geom_pos = np.zeros((nworld, ngeom, 3), dtype=np.float32)
    geom_quat = np.zeros((nworld, ngeom, 4), dtype=np.float32)
    geom_size = np.zeros((nworld, ngeom, 3), dtype=np.float32)
    geom_friction = np.tile(mjm.geom_friction, (nworld, 1, 1)).astype(np.float32)

    body_quat[:, :, 0] = 1.0
    body_iquat[:, :, 0] = 1.0
    geom_quat[:, :, 0] = 1.0

    p_axial = np.zeros((nworld, MAX_WHEELS), dtype=np.float32)
    p_radius = np.zeros((nworld, MAX_WHEELS), dtype=np.float32)
    p_drive_sign = np.zeros((nworld, MAX_WHEELS), dtype=np.float32)
    p_motor = np.zeros((nworld, MAX_WHEELS), dtype=np.int32)
    p_active = np.zeros((nworld, MAX_WHEELS), dtype=np.int32)
    p_power = np.zeros(nworld, dtype=np.float32)
    p_can_drive = np.zeros(nworld, dtype=np.int32)
    p_steered = np.zeros(nworld, dtype=np.int32)
    p_beam_c = np.zeros((nworld, MAX_BEAMS + MAX_STEER_BEAMS, 3), dtype=np.float32)
    p_beam_dir = np.zeros((nworld, MAX_BEAMS + MAX_STEER_BEAMS, 3), dtype=np.float32)
    p_beam_half = np.zeros((nworld, MAX_BEAMS + MAX_STEER_BEAMS), dtype=np.float32)
    p_beam_rad = np.zeros((nworld, MAX_BEAMS + MAX_STEER_BEAMS), dtype=np.float32)
    p_beam_body = np.zeros((nworld, MAX_BEAMS + MAX_STEER_BEAMS), dtype=np.int32)
    p_beam_body[:, :MAX_BEAMS] = B_FRAME
    p_beam_body[:, MAX_BEAMS:] = B_STEER
    p_wheel_sw = np.zeros((nworld, MAX_WHEELS), dtype=np.int32)
    p_axle = np.zeros((nworld, MAX_WHEELS, 3), dtype=np.float32)

    for w, world in enumerate(worlds):
        place = np.array(world["place"], dtype=np.float32)
        com = np.array(world["com"], dtype=np.float32)
        body_pos[w, B_FRAME] = place
        body_ipos[w, B_FRAME] = com
        body_mass[w, B_FRAME] = world["mass"]
        body_inertia[w, B_FRAME] = world["inertia"]
        dof_damping[w, 0:6] = BODY_DAMPING
        qpos0[w, 0:3] = place
        qpos0[w, 3:7] = (1, 0, 0, 0)

        steered = world["steered"]
        p_steered[w] = steered
        p_power[w] = world["motor_power"]
        p_can_drive[w] = world["can_drive"]

        pivot = np.array(world["steer_pivot"], dtype=np.float32)
        if steered:
            body_pos[w, B_STEER] = pivot - place
            body_mass[w, B_STEER] = 1.0
            body_inertia[w, B_STEER] = (0.5, 0.5, 0.5)
            jnt_pos[w, J_STEER] = (0, 0, 0)
            jnt_axis[w, J_STEER] = (0, 0, 1)
            dof_damping[w, D_STEER] = STEER_DAMPING
            qpos0[w, Q_STEER] = 0.0
        else:
            body_pos[w, B_STEER] = (0, 0, 0)
            body_mass[w, B_STEER] = 0.01
            body_inertia[w, B_STEER] = (0.001, 0.001, 0.001)
            jnt_pos[w, J_STEER] = (0, 0, 0)
            jnt_axis[w, J_STEER] = (0, 0, 1)
            dof_damping[w, D_STEER] = 100.0

        steer_slot = 0
        for bi, (cx, cy, cz, dx, dy, dz, rad, hl) in enumerate(world["beams"]):
            if rad < 1e-3:
                continue
            is_sw = bool(steered and cy < -0.9 and steer_slot < MAX_STEER_BEAMS)
            if is_sw:
                g = G_SB + steer_slot
                slot = MAX_BEAMS + steer_slot
                steer_slot += 1
                rel = np.array([cx, cy, cz], dtype=np.float32) - pivot
            else:
                if bi >= MAX_BEAMS:
                    continue
                g = G_FB + bi
                slot = bi
                rel = np.array([cx, cy, cz], dtype=np.float32) - place
            geom_pos[w, g] = rel
            geom_quat[w, g] = quat_from_z_to((dx, dy, dz))
            geom_size[w, g] = (rad, hl, rad)
            p_beam_c[w, slot] = rel
            p_beam_dir[w, slot] = (dx, dy, dz)
            p_beam_half[w, slot] = hl
            p_beam_rad[w, slot] = rad

        used_fw = set()
        used_sw = set()
        for i in range(MAX_WHEELS):
            rec = world["wheels"][i]
            pos, axle = rec[:3], rec[3:6]
            r, width, wm, axial, perp = rec[6:11]
            motor, active = rec[11], rec[12]
            p_active[w, i] = active
            if active == 0:
                continue
            p_axial[w, i] = axial
            p_radius[w, i] = r
            p_motor[w, i] = motor
            p_drive_sign[w, i] = 1.0 if axle[0] > 0.0 else -1.0
            is_sw = bool(steered and pos[1] < -0.9)
            p_wheel_sw[w, i] = 1 if is_sw else 0
            (used_sw if is_sw else used_fw).add(i)
            bid = B_SW + i if is_sw else B_FW + i
            jid = J_SW + i if is_sw else J_FW + i
            did = D_SW + i if is_sw else D_FW + i
            qid = Q_SW + i if is_sw else Q_FW + i
            parent = pivot if is_sw else place
            wpos = np.array(pos, dtype=np.float32)
            ax = np.array(axle, dtype=np.float32)
            ax /= max(np.linalg.norm(ax), 1e-9)
            p_axle[w, i] = ax
            q_axle = quat_from_z_to(ax)
            body_pos[w, bid] = wpos - parent
            body_quat[w, bid] = (1.0, 0.0, 0.0, 0.0)
            body_iquat[w, bid] = q_axle
            geom_quat[w, G_SW + i if is_sw else G_FW + i] = q_axle
            body_mass[w, bid] = wm
            body_inertia[w, bid] = (perp, perp, axial)
            jnt_pos[w, jid] = (0, 0, 0)
            jnt_axis[w, jid] = ax
            dof_damping[w, did] = TIRE_ROLL_DAMPING
            qpos0[w, qid] = 0.0
            geom_size[w, G_SW + i if is_sw else G_FW + i] = (r, width * 0.5, r)

        for i in range(MAX_WHEELS):
            for is_sw, used, bid, jid, did, g in (
                (False, i in used_fw, B_FW + i, J_FW + i, D_FW + i, G_FW + i),
                (True, i in used_sw, B_SW + i, J_SW + i, D_SW + i, G_SW + i),
            ):
                if used:
                    continue
                dof_damping[w, did] = 0.2
                body_pos[w, bid] = (0, 0, 0)
                body_mass[w, bid] = 0.1
                body_inertia[w, bid] = (0.01, 0.01, 0.01)
                jnt_pos[w, jid] = (0, 0, 0)
                jnt_axis[w, jid] = (1, 0, 0)
                geom_pos[w, g] = (i * 2.0 - 5.0 + (20.0 if is_sw else 0.0), 0, 100)
                geom_size[w, g] = (1e-4, 1e-4, 1e-4)

    def put(field, arr):
        field.assign(arr.reshape(-1) if field.shape[0] == nworld
                     else arr[0].reshape(-1))

    put(m.qpos0, qpos0)
    put(m.body_pos, body_pos)
    put(m.body_quat, body_quat)
    put(m.body_ipos, body_ipos)
    put(m.body_iquat, body_iquat)
    put(m.body_mass, body_mass)
    put(m.body_inertia, body_inertia)
    put(m.jnt_pos, jnt_pos)
    put(m.jnt_axis, jnt_axis)
    m.jnt_range.assign(jnt_range)
    put(m.dof_damping, dof_damping)
    put(m.geom_pos, geom_pos)
    put(m.geom_quat, geom_quat)
    put(m.geom_size, geom_size)
    put(m.geom_friction, geom_friction)
    mjw.set_const(m, d)
    wp.copy(d.qpos, m.qpos0)
    d.qvel.zero_()

    numpy_params = dict(
        p_axial=p_axial, p_radius=p_radius, p_drive_sign=p_drive_sign,
        p_motor=p_motor, p_active=p_active, p_power=p_power,
        p_can_drive=p_can_drive, p_steered=p_steered,
        p_beam_c=p_beam_c, p_beam_dir=p_beam_dir, p_beam_half=p_beam_half,
        p_beam_rad=p_beam_rad, p_beam_body=p_beam_body,
        p_wheel_sw=p_wheel_sw, p_axle=p_axle,
    )
    out = {}
    for key, arr in numpy_params.items():
        if params is None:
            out[key] = wp.array(arr, dtype=PARAM_TYPES[key])
        else:
            params[key].assign(arr)
            out[key] = params[key]
    return out


class Session:
    def __init__(self, nworld, seconds, nrow, ncol, extent, worlds, hfield,
                 route, grid, grid_cell, grid_ox, grid_oy):
        self.nworld = nworld
        self.seconds = seconds
        self.nsteps = int(round(seconds / DT))
        self.nrow, self.ncol, self.extent = nrow, ncol, extent
        self.nroute = route.shape[0]
        self.route = wp.array(route, dtype=float)
        self.grid = wp.array(grid.reshape(-1), dtype=float)
        self.grid_meta = wp.array([grid_ox, grid_oy, 1.0 / grid_cell,
                                   float(grid.shape[0])], dtype=float)
        self.state_buf = wp.zeros((statebuf.CAPACITY, nworld,
                                   statebuf.STATE_PER_WORLD), dtype=float)
        self.restore_slot = wp.zeros(1, dtype=wp.int32)
        self.index = []
        self.grid_sig = None
        self.throttle_arr = wp.array([1.0], dtype=float)
        self.mjm, self.m, self.d = build_model(nrow, ncol, extent, nworld)
        self.metrics = (
            wp.zeros(nworld, dtype=float),          # farthest
            wp.full(nworld, seconds, dtype=float),  # reach_time
            wp.zeros(nworld, dtype=float),          # stall
            wp.zeros(nworld, dtype=float),          # last_prog
            wp.zeros(nworld, dtype=float),          # lateral
            wp.zeros(nworld, dtype=wp.int32),       # done
            wp.zeros(nworld, dtype=wp.int32),       # outcome
            wp.zeros(nworld, dtype=wp.int32),       # step
            wp.zeros(nworld, dtype=float),          # energy
        )
        self.kernel = build_kernel()

        def control_cb(model, data):
            wp.launch(self.kernel, dim=(nworld,), inputs=[
                data.qpos, data.qvel, data.qfrc_applied, data.xfrc_applied,
                data.xpos, data.xipos, data.xquat, data.cvel,
                self.grid, self.grid_meta, self.route,
                *[self.params[k] for k in (
                    "p_axial", "p_radius", "p_drive_sign", "p_motor", "p_active",
                    "p_power", "p_can_drive", "p_steered", "p_beam_c",
                    "p_beam_dir", "p_beam_half", "p_beam_rad", "p_beam_body",
                    "p_wheel_sw", "p_axle")],
                *self.metrics,
                self.nroute, seconds, DT, self.throttle_arr,
            ])

        def reset_metrics():
            self.metrics[0].zero_()
            self.metrics[1].fill_(seconds)
            for a in self.metrics[2:]:
                a.zero_()

        t0 = time.perf_counter()
        if FUSED:
            self.fused = fused.make_state(nworld, worlds, self.route.numpy(),
                                          grid, grid_cell, grid_ox, grid_oy,
                                          seconds, self.throttle_arr, self.metrics)
            with wp.ScopedCapture() as cap:
                for _ in range(self.nsteps):
                    wp.launch(fused.fused_step, dim=(nworld,),
                              inputs=fused.fused_inputs(
                                  self.fused, self.grid, self.grid_meta,
                                  self.metrics, DT))
                    wp.launch(statebuf.save_state_kernel, dim=(nworld,),
                              inputs=self.save_inputs())
            self.graph = cap.graph
            with wp.ScopedCapture() as cap1:
                wp.launch(fused.fused_step, dim=(nworld,),
                          inputs=fused.fused_inputs(
                              self.fused, self.grid, self.grid_meta,
                              self.metrics, DT))
                wp.launch(statebuf.save_state_kernel, dim=(nworld,),
                          inputs=self.save_inputs())
            self.live_graph = cap1.graph
        else:
            self.m.callback.control = control_cb
            self.params = fill_model(self.mjm, self.m, self.d, nworld,
                                     worlds, hfield, nrow, ncol, extent)
            with wp.ScopedCapture() as cap:
                for _ in range(self.nsteps):
                    mjw.step(self.m, self.d)
                    wp.launch(statebuf.save_state_kernel, dim=(nworld,),
                              inputs=self.save_inputs())
            self.graph = cap.graph
            with wp.ScopedCapture() as cap1:
                mjw.step(self.m, self.d)
                wp.launch(statebuf.save_state_kernel, dim=(nworld,),
                          inputs=self.save_inputs())
            self.live_graph = cap1.graph
        self.capture_s = time.perf_counter() - t0
        self.reset_metrics = reset_metrics

    def save_inputs(self):
        qpos = self.fused["qpos"] if FUSED else self.d.qpos
        qvel = self.fused["qvel"] if FUSED else self.d.qvel
        return [self.state_buf, qpos, qvel, self.d.time, *self.metrics]

    def update_fused(self, worlds, grid, grid_cell, grid_ox, grid_oy, seconds):
        st = fused.make_state(self.nworld, worlds, self.route.numpy(),
                              grid, grid_cell, grid_ox, grid_oy,
                              seconds, self.throttle_arr, self.metrics)
        for k, arr in st.items():
            if hasattr(arr, "assign"):
                self.fused[k].assign(arr)
            else:
                self.fused[k] = arr

    def run(self, in_path, out_path):
        self.index.clear()
        n_req, seconds, nrow, ncol, extent, worlds, hfield, route, grid, grid_cell, grid_ox, grid_oy = load_batch(in_path)
        assert (nrow, ncol, extent) == (self.nrow, self.ncol, self.extent)
        assert int(round(seconds / DT)) == self.nsteps
        self.throttle_arr.fill_(1.0)
        if n_req < self.nworld:
            pad = dict(worlds[-1])
            pad["can_drive"] = 0
            worlds = worlds + [pad] * (self.nworld - n_req)
        if FUSED:
            self.update_fused(worlds, grid, grid_cell, grid_ox, grid_oy, seconds)
        else:
            self.params = fill_model(self.mjm, self.m, self.d, self.nworld,
                                     worlds, hfield, nrow, ncol, extent,
                                     params=self.params)
        sig = (grid.shape, float(grid_ox), float(grid_oy),
               float(grid_cell), float(grid[0, 0]), float(grid[-1, -1]))
        if sig != self.grid_sig:
            self.grid.assign(grid.reshape(-1))
            self.grid_meta.assign([grid_ox, grid_oy, 1.0 / grid_cell,
                                   float(grid.shape[0])])
            self.grid_sig = sig
        self.reset_metrics()
        t0 = time.perf_counter()
        wp.capture_launch(self.graph)
        wp.synchronize()
        launch_s = time.perf_counter() - t0

        far = self.metrics[0].numpy()
        reach = self.metrics[1].numpy()
        lat = self.metrics[4].numpy()
        done = self.metrics[5].numpy()
        outcome = self.metrics[6].numpy()
        out = bytearray(struct.pack("<I", n_req))
        scores = []
        for w in range(n_req):
            dist = float(far[w])
            rt = float(reach[w])
            score = 0.0
            out_code = int(outcome[w])
            # Ворота зачёта как в CPU-фитнесе: не проехал 2 тайла (16 м)
            # или развалился (балка/колесо под землёй) - счёт 0.
            if dist >= 16.0 and out_code not in (4, 5):
                corridor = 1.0 / (1.0 + max(0.0, float(lat[w]) - 2.0) * 0.1)
                early = 1.0 - min(rt / seconds, 1.0)
                crash = 1.0 if done[w] == 0 else (1.0 - PHYSICS_CRASH_PENALTY)
                score = min(PHYSICS_SPEED_CAP,
                            (dist / (PHYSICS_NOMINAL_SPEED * seconds)) * corridor
                            * (1.0 + PHYSICS_TIME_TIEBREAK * early) * crash)
            scores.append(score)
            out += struct.pack("<fddIIII", score, dist, rt,
                               worlds[w]["nwheels"], worlds[w]["nbeams"],
                               int(outcome[w]), int(done[w] == 0))
        with open(out_path, "wb") as f:
            f.write(out)
        print(f"MJWarp: {n_req}/{self.nworld} worlds x {self.nsteps} steps, "
              f"graph={launch_s:.3f}s, best={max(scores):.4f} "
              f"dist={far[:n_req].max():.2f}m done={int(done[:n_req].sum())}",
              file=sys.stderr, flush=True)

    def live_init(self, in_path):
        n_req, seconds, nrow, ncol, extent, worlds, hfield, route, grid, grid_cell, grid_ox, grid_oy = load_batch(in_path)
        assert (nrow, ncol, extent) == (self.nrow, self.ncol, self.extent)
        assert int(round(seconds / DT)) == self.nsteps
        if n_req < self.nworld:
            pad = dict(worlds[-1])
            pad["can_drive"] = 0
            worlds = worlds + [pad] * (self.nworld - n_req)
        if FUSED:
            self.update_fused(worlds, grid, grid_cell, grid_ox, grid_oy, seconds)
        else:
            self.params = fill_model(self.mjm, self.m, self.d, self.nworld,
                                     worlds, hfield, nrow, ncol, extent,
                                     params=self.params)
        sig = (grid.shape, float(grid_ox), float(grid_oy),
               float(grid_cell), float(grid[0, 0]), float(grid[-1, -1]))
        if sig != self.grid_sig:
            self.grid.assign(grid.reshape(-1))
            self.grid_meta.assign([grid_ox, grid_oy, 1.0 / grid_cell,
                                   float(grid.shape[0])])
            self.grid_sig = sig
        if FUSED:
            self.fused["qvel"].zero_()
            self.fused["qfrc_applied"].zero_()
        self.d.qvel.zero_()
        self.d.qacc.zero_()
        self.d.qfrc_applied.zero_()
        self.d.xfrc_applied.zero_()
        self.d.time.zero_()
        if hasattr(self.d, "qacc_warmstart"):
            self.d.qacc_warmstart.zero_()
        self.index.clear()
        self.throttle_arr.fill_(1.0)
        self.reset_metrics()

    def live_grid(self, cx, cy, grid_path):
        b = open(grid_path, "rb").read()
        n, cell, ox, oy = struct.unpack_from("<Ifff", b, 0)
        grid = np.frombuffer(b, dtype="<f4", count=n * n, offset=16)
        self.grid.assign(grid)
        self.grid_meta.assign([ox, oy, 1.0 / cell, float(n)])
        self.grid_sig = (grid.shape, float(ox), float(oy), float(cell),
                         float(grid[0]), float(grid[-1]))
        wp.synchronize()

    def live_save(self):
        step = int(self.metrics[7].numpy()[0])
        return step if self.index else -1

    def live_restore(self, step, out_path):
        keys = [s for s, _ in self.index if s <= step]
        if not keys:
            return -1
        key = max(keys)
        self.restore_slot.fill_((key // statebuf.SAVE_EVERY)
                                % statebuf.CAPACITY)
        qpos = self.fused["qpos"] if FUSED else self.d.qpos
        qvel = self.fused["qvel"] if FUSED else self.d.qvel
        wp.launch(statebuf.restore_state_kernel, dim=(self.nworld,),
                  inputs=[self.state_buf, self.restore_slot, qpos, qvel,
                          self.d.time, *self.metrics])
        if step > 1000000000:
            # Откат «на месте»: сбрасываем таймер застоя.
            self.metrics[2].zero_()
            self.metrics[3].assign(self.metrics[0])
        if FUSED:
            wp.launch(fused.fused_pose_kernel, dim=(self.nworld,),
                      inputs=fused.pose_inputs(self.fused))
        else:
            mjw.forward(self.m, self.d)
        wp.synchronize()
        self.index = [(s, p) for s, p in self.index if s <= key]
        self.live_step(0, out_path)
        return key

    def live_step(self, nsteps, out_path):
        for _ in range(nsteps):
            wp.capture_launch(self.live_graph)
        wp.synchronize()
        step = int(self.metrics[7].numpy()[0])
        last = self.index[-1][0] if self.index else 0
        if step - last >= statebuf.SAVE_EVERY:
            prog = float(self.metrics[0].numpy()[0])
            for s in range(last + statebuf.SAVE_EVERY,
                           step + 1, statebuf.SAVE_EVERY):
                self.index.append((s, prog))
            if len(self.index) > statebuf.CAPACITY:
                self.index = self.index[-statebuf.CAPACITY:]
        if FUSED:
            xpos = self.fused["xpos"].numpy()[0]
            xquat = self.fused["xquat"].numpy()[0]
            xvel = self.fused["cvel"].numpy()[0]
            p_active = self.fused["p_active"].numpy()[0]
            p_sw = self.fused["wheel_sw"].numpy()[0]
            wa = self.fused["wheel_axle"].numpy()[0]
            out = bytearray()
            out += struct.pack("<3f4f", *xpos[B_FRAME], *xquat[B_FRAME])
            out += struct.pack("<3f4f", *xpos[B_STEER], *xquat[B_STEER])
            out += struct.pack("<3f", *xvel[B_FRAME][3:6])
            out += struct.pack("<3f", *xvel[B_FRAME][:3])
            for i in range(MAX_WHEELS):
                is_sw = int(p_sw[i]) == 1
                bid = B_SW + i if is_sw else B_FW + i
                active = int(p_active[i])
                q_axle = quat_from_z_to(wa[i])
                gq = quat_mul(xquat[bid], q_axle)
                out += struct.pack("<I3f4f3f", active, *xpos[bid], *gq,
                                   *xvel[bid][3:6])
            out += struct.pack("<6f", *(float(self.metrics[k].numpy()[0])
                                        for k in (0, 1, 2, 4, 5, 6)))
            with open(out_path, "wb") as f:
                f.write(out)
            return
        d = self.d
        xpos = d.xpos.numpy()[0]
        xquat = d.xquat.numpy()[0]
        geom_xquat = d.geom_xquat.numpy()[0]
        xvel = d.cvel.numpy()[0]
        p_active = self.params["p_active"].numpy()[0]
        p_sw = self.params["p_wheel_sw"].numpy()[0]
        out = bytearray()
        out += struct.pack("<3f4f", *xpos[B_FRAME], *xquat[B_FRAME])
        out += struct.pack("<3f4f", *xpos[B_STEER], *xquat[B_STEER])
        out += struct.pack("<3f", *xvel[B_FRAME][3:6])
        out += struct.pack("<3f", *xvel[B_FRAME][:3])
        for i in range(MAX_WHEELS):
            is_sw = p_sw[i] == 1
            bid = B_SW + i if is_sw else B_FW + i
            g = G_SW + i if is_sw else G_FW + i
            active = int(p_active[i])
            out += struct.pack("<I3f4f3f", active, *xpos[bid], *geom_xquat[g],
                               *xvel[bid][3:6])
        out += struct.pack("<6f", float(self.metrics[0].numpy()[0]),
                           float(self.metrics[1].numpy()[0]),
                           float(self.metrics[2].numpy()[0]),
                           float(self.metrics[4].numpy()[0]),
                           float(self.metrics[5].numpy()[0]),
                           float(self.metrics[6].numpy()[0]))
        with open(out_path, "wb") as f:
            f.write(out)


def main():
    t0 = time.perf_counter()
    # cuSolverDx (libmathdx) не работает на sm_61: его Cholesky даёт мусор
    # для блоков >6 DOF. Встроенная реализация Warp корректна на GTX 1050 Ti.
    wp.config.enable_mathdx_solver = False
    wp.init()
    wp.set_device("cuda:0")
    serve = "--serve" in sys.argv
    if serve:
        args = [a for a in sys.argv[1:] if a != "--serve"]
        in_path, out_path = args[0], args[1]
    else:
        in_path, out_path = sys.argv[1:3]
    nw, sec, nrow, ncol, extent, worlds, hfield, route, grid, grid_cell, grid_ox, grid_oy = load_batch(in_path)
    if nw < POOL_WORLDS:
        pad = dict(worlds[-1])
        pad["can_drive"] = 0
        worlds = worlds + [pad] * (POOL_WORLDS - nw)
    session = Session(POOL_WORLDS, sec, nrow, ncol, extent, worlds, hfield,
                      route, grid, grid_cell, grid_ox, grid_oy)
    print(f"MJWarp session ready in {time.perf_counter()-t0:.3f}s "
          f"(capture={session.capture_s:.3f}s)", file=sys.stderr, flush=True)
    if not serve:
        session.run(in_path, out_path)
    if serve:
        for line in sys.stdin:
            cmd = line.strip()
            if cmd == "RUN":
                session.run(in_path, out_path)
            elif cmd == "LIVE_INIT":
                session.live_init(in_path)
            elif cmd.startswith("LIVE_STEP "):
                parts = cmd.split()
                if len(parts) > 2:
                    session.throttle_arr.fill_(float(parts[2]))
                session.live_step(int(parts[1]), out_path)
            elif cmd.startswith("LIVE_GRID "):
                parts = cmd.split()
                session.live_grid(float(parts[1]), float(parts[2]),
                    os.path.join(os.path.dirname(out_path), "mjwarp_grid.bin"))
            elif cmd == "LIVE_SAVE":
                print("MJWARP_OK", session.live_save(), flush=True)
                continue
            elif cmd.startswith("LIVE_RESTORE "):
                key = session.live_restore(int(cmd.split()[1]), out_path)
                print("MJWARP_OK", key, flush=True)
                continue
            elif cmd == "QUIT":
                break
            else:
                continue
            print("MJWARP_OK", flush=True)


if __name__ == "__main__":
    main()
