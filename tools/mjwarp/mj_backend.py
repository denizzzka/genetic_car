"""MuJoCo Warp бэкенд для кадров с шарнирами (гибрид с fused).

Каноническое дерево: рама (freejoint), рулевая вилка, задняя тележка на
ограниченном шарнире и до 6 колёс в каждой из трёх групп (вилка/рама/тележка).
Контакты колеса с рельефом пружинные: CCD MuJoCo нестабилен на sm_61.
"""
import numpy as np
import mujoco
import mujoco_warp as mjw
import warp as wp

import fused
import worker as W

MAX_BEAMS = W.MAX_BEAMS
MAX_STEER_BEAMS = W.MAX_STEER_BEAMS
MAX_WHEELS = W.MAX_WHEELS
DT = W.DT
GRAVITY = W.GRAVITY
BODY_DAMPING = W.BODY_DAMPING
AIR_DRAG = W.AIR_DRAG
BASE_THROTTLE = W.BASE_THROTTLE
HFIELD_Z_OFFSET = -25.0
HFIELD_Z_MIN = 0.01
HFIELD_Z_MAX = 50.0
HFIELD_Z_RANGE = HFIELD_Z_MAX - HFIELD_Z_MIN

# Индексы в MuJoCo идут в порядке DFS дерева XML: вилка и её колёса,
# затем тележка и её колёса, затем колёса рамы.
B_FRAME = 1
B_STEER = 2
B_SW = 3
B_BOGIE = B_SW + MAX_WHEELS
B_BW = B_BOGIE + 1
B_FW = B_BW + MAX_WHEELS
N_BODIES = B_FW + MAX_WHEELS + 1

J_ROOT = 0
J_STEER = 1
J_SW = 2
J_BOGIE = J_SW + MAX_WHEELS
J_BW = J_BOGIE + 1
J_FW = J_BW + MAX_WHEELS

D_STEER = 6
D_SW = 7
D_BOGIE = D_SW + MAX_WHEELS
D_BW = D_BOGIE + 1
D_FW = D_BW + MAX_WHEELS
NV = D_FW + MAX_WHEELS

Q_STEER = 7
Q_SW = 8
Q_BOGIE = Q_SW + MAX_WHEELS
Q_BW = Q_BOGIE + 1
Q_FW = Q_BW + MAX_WHEELS
NQ = Q_FW + MAX_WHEELS

G_FB = 1
G_SB = G_FB + MAX_BEAMS
G_SW = G_SB + MAX_STEER_BEAMS
G_BB = G_SW + MAX_WHEELS + 1  # + geom bgbasis
G_BW = G_BB + MAX_STEER_BEAMS
G_FW = G_BW + MAX_WHEELS

N_WHEELS = 3 * MAX_WHEELS
N_BEAMS = MAX_BEAMS + 2 * MAX_STEER_BEAMS

PARAM_TYPES = {
    "p_axial": wp.float32, "p_radius": wp.float32,
    "p_drive_sign": wp.float32, "p_motor": wp.int32,
    "p_active": wp.int32, "p_power": wp.float32,
    "p_can_drive": wp.int32, "p_steered": wp.int32,
    "p_beam_c": wp.vec3, "p_beam_dir": wp.vec3,
    "p_beam_half": wp.float32, "p_beam_rad": wp.float32,
    "p_beam_body": wp.int32, "p_wheel_group": wp.int32,
    "p_axle": wp.vec3,
}


@wp.func
def wheel_body(group: int, k: int) -> int:
    return B_SW + k if group == 0 else (B_FW + k if group == 1 else B_BW + k)


@wp.func
def wheel_dof(group: int, k: int) -> int:
    return D_SW + k if group == 0 else (D_FW + k if group == 1 else D_BW + k)


@wp.func
def wheel_qpos(group: int, k: int) -> int:
    return Q_SW + k if group == 0 else (Q_FW + k if group == 1 else Q_BW + k)


@wp.func
def wheel_parent(group: int) -> int:
    return B_STEER if group == 0 else (B_FRAME if group == 1 else B_BOGIE)


@wp.func
def wheel_contact(center: wp.vec3, ipos: wp.vec3, root: wp.vec3,
                  lin: wp.vec3, ang: wp.vec3, spin: float, r: float,
                  axle: wp.vec3, grid: wp.array1d[float],
                  meta: wp.array1d[float]) -> wp.spatial_vector:
    h = fused.height_sample(center.x, center.y, grid, meta)
    eps = 0.05
    hx = (fused.height_sample(center.x + eps, center.y, grid, meta)
          - fused.height_sample(center.x - eps, center.y, grid, meta)) / (2.0 * eps)
    hy = (fused.height_sample(center.x + eps, center.y + eps, grid, meta)
          - fused.height_sample(center.x + eps, center.y - eps, grid, meta)) / (2.0 * eps)
    n = wp.normalize(wp.vec3(-hx, -hy, 1.0))
    pen = r - (center.z - h)
    if pen <= 0.0:
        return wp.spatial_vector(wp.vec3(0.0), wp.vec3(0.0))
    arm = wp.vec3(center.x, center.y, h) - ipos
    vel = lin + wp.cross(ang, center - root)
    vn = wp.dot(vel, n)
    fn = wp.max(0.0, W.CONTACT_K * pen - W.CONTACT_D * vn)
    t_roll = wp.normalize(wp.cross(n, axle))
    t_lat = wp.cross(n, t_roll)
    vt = vel - n * vn + r * spin * t_roll
    cap = W.FRICTION_MU * fn
    f_roll = wp.clamp(-W.FRICTION_K_LONG * wp.dot(vt, t_roll), -cap, cap)
    f_lat = wp.clamp(-W.FRICTION_K_LAT * wp.dot(vt, t_lat), -cap, cap)
    force = n * fn + t_roll * f_roll + t_lat * f_lat
    return wp.spatial_vector(force, wp.cross(arm, force))


def build_model(nrow, ncol, extent, nworld):
    # Все геомы с contype=0: контакты и пружины считает наше GPU-ядро.
    bogie_lim = 20.0 * np.pi / 180.0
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
               f'range="{-W.STEER_LIMIT_RAD:.6f} {W.STEER_LIMIT_RAD:.6f}"/>\n')
    for i in range(MAX_STEER_BEAMS):
        mass = ' mass="1"' if i == 0 else ''
        xml.append(f'        <geom name="sb{i}" type="capsule" size="0.0001 0.0001" contype="0" conaffinity="0"{mass}/>\n')
    for i in range(MAX_WHEELS):
        xml.append(f'        <body name="sw{i}">\n'
                   f'          <joint name="sw{i}" type="hinge" axis="1 0 0"/>\n'
                   f'          <geom name="swg{i}" type="cylinder" size="0.3 0.1" mass="1" contype="0" conaffinity="0"/>\n'
                   '        </body>\n')
    xml.append('      </body>\n')
    xml.append('      <body name="bogie">\n'
               '        <joint name="bogie" type="hinge" axis="1 0 0" limited="true" '
               f'range="{-bogie_lim:.6f} {bogie_lim:.6f}"/>\n'
               '        <geom name="bgbasis" type="capsule" size="0.0001 0.0001" mass="0.001" contype="0" conaffinity="0"/>\n')
    for i in range(MAX_STEER_BEAMS):
        xml.append(f'        <geom name="bb{i}" type="capsule" size="0.0001 0.0001" contype="0" conaffinity="0"/>\n')
    for i in range(MAX_WHEELS):
        xml.append(f'        <body name="bw{i}">\n'
                   f'          <joint name="bw{i}" type="hinge" axis="1 0 0"/>\n'
                   f'          <geom name="bwg{i}" type="cylinder" size="0.3 0.1" mass="1" contype="0" conaffinity="0"/>\n'
                   '        </body>\n')
    xml.append('      </body>\n')
    for i in range(MAX_WHEELS):
        xml.append(f'      <body name="fw{i}">\n'
                   f'        <joint name="fw{i}" type="hinge" axis="1 0 0"/>\n'
                   f'        <geom name="fwg{i}" type="cylinder" size="0.3 0.1" mass="1" contype="0" conaffinity="0"/>\n'
                   '      </body>\n')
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
        "jnt_pos": nworld,
        "jnt_axis": nworld,
        "jnt_range": nworld,
        "dof_damping": nworld,
        "geom_pos": nworld,
        "geom_quat": nworld,
        "geom_size": nworld,
        "geom_friction": nworld,
    }
    m = mjw.put_model(mjm, batch_sizes=batch_sizes)
    d = mjw.make_data(mjm, nworld=nworld)
    return mjm, m, d


def build_kernel():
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
        p_wheel_group: wp.array2d[int],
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
        for dof in range(NV):
            qfrc_applied[w, dof] = 0.0
        for bid in range(N_BODIES):
            xfrc_applied[w, bid] = wp.spatial_vector(wp.vec3(0.0), wp.vec3(0.0))
        vcom = wp.vec3(qvel[w, 0], qvel[w, 1], qvel[w, 2])
        speed = wp.sqrt(wp.dot(vcom, vcom))
        if speed > 1e-5:
            qfrc_applied[w, 0] -= AIR_DRAG * speed * vcom.x
            qfrc_applied[w, 1] -= AIR_DRAG * speed * vcom.y
            qfrc_applied[w, 2] -= AIR_DRAG * speed * vcom.z

        root_f = xpos[w, B_FRAME]
        lin = wp.vec3(qvel[w, 0], qvel[w, 1], qvel[w, 2])
        ang = wp.vec3(qvel[w, 3], qvel[w, 4], qvel[w, 5])
        if m_done[w] != 0:
            for i in range(N_WHEELS):
                if p_active[w, i] == 0:
                    continue
                group = p_wheel_group[w, i]
                k = i % MAX_WHEELS
                bid = wheel_body(group, k)
                dof = wheel_dof(group, k)
                axle = W.rot_vec_quat(p_axle[w, i], xquat[w, wheel_parent(group)])
                xfrc_applied[w, bid] = wheel_contact(xpos[w, bid], xipos[w, bid],
                    root_f, lin, ang, qvel[w, dof], p_radius[w, i], axle,
                    grid, grid_meta)
            return

        step = m_step[w]
        t = float(step) * dt
        root = root_f
        fsum = wp.vec2(0.0)
        n_active = int(0)
        for i in range(N_WHEELS):
            if p_active[w, i] == 0:
                continue
            group = p_wheel_group[w, i]
            center = xpos[w, wheel_body(group, i % MAX_WHEELS)]
            fsum += wp.vec2(center.x, center.y)
            n_active += 1
        if n_active > 0:
            focus = fsum / float(n_active)
        else:
            focus = wp.vec2(root.x, root.y)
        rs = fused.route_sample(focus, route, nroute, 0.0)
        prog = rs.x
        lat = rs.y
        if prog > m_farthest[w]:
            m_farthest[w] = prog
            m_reach_time[w] = t
        if lat > m_lateral[w]:
            m_lateral[w] = lat
        if prog > m_last_prog[w] + W.STALL_PROGRESS_EPS:
            m_last_prog[w] = prog
            m_stall[w] = 0.0
        else:
            m_stall[w] += dt

        up = W.rot_vec_quat(wp.vec3(0.0, 0.0, 1.0), xquat[w, B_FRAME])
        roll = wp.abs(wp.atan2(up.x, up.z)) * 57.2957795
        pitch = wp.abs(wp.atan2(up.y, up.z)) * 57.2957795
        if roll >= W.MAX_TILT_DEG or pitch >= W.MAX_TILT_DEG:
            m_done[w] = 1
            m_outcome[w] = 1
            m_step[w] = step + 1
            return
        if m_stall[w] > W.STALL_SECONDS:
            m_done[w] = 1
            m_outcome[w] = 2
            m_step[w] = step + 1
            return
        if lat > W.ROUTE_MAX_LATERAL:
            m_done[w] = 1
            m_outcome[w] = 3
            m_step[w] = step + 1
            return

        for bi in range(N_BEAMS):
            if p_beam_rad[w, bi] <= 0.0:
                continue
            bid = p_beam_body[w, bi]
            center = W.rot_vec_quat(p_beam_c[w, bi], xquat[w, bid]) + xpos[w, bid]
            if fused.beam_grounded(center, p_beam_dir[w, bi],
                                   p_beam_half[w, bi], p_beam_rad[w, bi],
                                   xquat[w, bid], grid, grid_meta):
                m_done[w] = 1
                m_outcome[w] = 4
                m_step[w] = step + 1
                return

        energy = float(0.0)
        launch = wp.clamp(t / W.THROTTLE_RAMP_SECONDS, 0.0, 1.0)
        thr = live_throttle[w]
        throttle = thr * launch if thr > 0.0 else thr
        ground_speed = wp.abs(qvel[w, 1])
        allowed_surface = wp.max(ground_speed * (1.0 + W.WHEEL_SLIP_RATIO),
                                 W.WHEEL_LAUNCH_SURFACE_SPEED)
        for i in range(N_WHEELS):
            if p_active[w, i] == 0:
                continue
            group = p_wheel_group[w, i]
            k = i % MAX_WHEELS
            bid = wheel_body(group, k)
            dof = wheel_dof(group, k)
            center = xpos[w, bid]
            if center.z < fused.height_sample(center.x, center.y, grid, grid_meta) + W.WHEEL_BELOW:
                m_done[w] = 1
                m_outcome[w] = 5
                m_step[w] = step + 1
                return
            spin = qvel[w, dof]
            r = p_radius[w, i]
            I = p_axial[w, i]
            tq = float(0.0)
            if p_motor[w, i] == 1 and p_can_drive[w] != 0:
                drive = throttle * p_power[w] / BASE_THROTTLE * p_drive_sign[w, i]
                cap = I * W.MJ_MAX_WHEEL_ANG_ACCEL
                if wp.abs(drive) > cap:
                    drive = wp.sign(drive) * cap
                tq += drive
                energy += wp.abs(drive * spin) * dt
            excess = wp.abs(spin) - allowed_surface / r
            if excess > 0.0:
                gain = wp.min(W.WHEEL_SPIN_GAIN,
                              W.WHEEL_SPIN_MARGIN * 2.0 * I / dt)
                brake = wp.min(excess * gain, I * W.MJ_MAX_WHEEL_ANG_ACCEL)
                tq -= wp.sign(spin) * brake
            qfrc_applied[w, dof] = tq

            axle = W.rot_vec_quat(p_axle[w, i], xquat[w, wheel_parent(group)])
            xfrc_applied[w, bid] = wheel_contact(center, xipos[w, bid], root,
                lin, ang, spin, r, axle, grid, grid_meta)

        if p_steered[w] == 1 and n_active > 0:
            lookahead = W.LOOKAHEAD_BASE + ground_speed * W.LOOKAHEAD_PER_SPEED
            s = rs.x + lookahead
            j = int(s)
            if j < 0:
                j = 0
            if j > nroute - 2:
                j = nroute - 2
            u = wp.clamp(s - float(j), 0.0, 1.0)
            target = wp.vec2(route[j, 0] * (1.0 - u) + route[j + 1, 0] * u,
                             route[j, 1] * (1.0 - u) + route[j + 1, 1] * u)
            heading = W.rot_vec_quat(wp.vec3(0.0, -1.0, 0.0), xquat[w, B_FRAME])
            yaw_heading = wp.atan2(heading.x, -heading.y)
            yaw_target = wp.atan2(target.x - focus.x, -(target.y - focus.y))
            alpha = wp.atan2(wp.sin(yaw_target - yaw_heading),
                             wp.cos(yaw_target - yaw_heading))
            desired = wp.clamp(W.STEER_GAIN * alpha,
                               -W.STEER_LIMIT_RAD, W.STEER_LIMIT_RAD)
            yaw = qpos[w, Q_STEER]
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


def fill_model(mjm, m, d, nworld, worlds, hfield, nrow, ncol, extent,
               params=None):
    norm = np.clip((hfield[::-1, :] - HFIELD_Z_OFFSET - HFIELD_Z_MIN)
                   / HFIELD_Z_RANGE, 0.0, 1.0).astype(np.float32)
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
    jnt_range[:, J_STEER] = (-W.STEER_LIMIT_RAD, W.STEER_LIMIT_RAD)
    dof_damping = np.zeros((nworld, nv), dtype=np.float32)
    geom_pos = np.zeros((nworld, ngeom, 3), dtype=np.float32)
    geom_quat = np.zeros((nworld, ngeom, 4), dtype=np.float32)
    geom_size = np.zeros((nworld, ngeom, 3), dtype=np.float32)
    geom_friction = np.tile(mjm.geom_friction, (nworld, 1, 1)).astype(np.float32)

    body_quat[:, :, 0] = 1.0
    body_iquat[:, :, 0] = 1.0
    geom_quat[:, :, 0] = 1.0

    p_axial = np.zeros((nworld, N_WHEELS), dtype=np.float32)
    p_radius = np.zeros((nworld, N_WHEELS), dtype=np.float32)
    p_drive_sign = np.zeros((nworld, N_WHEELS), dtype=np.float32)
    p_motor = np.zeros((nworld, N_WHEELS), dtype=np.int32)
    p_active = np.zeros((nworld, N_WHEELS), dtype=np.int32)
    p_power = np.zeros(nworld, dtype=np.float32)
    p_can_drive = np.zeros(nworld, dtype=np.int32)
    p_steered = np.zeros(nworld, dtype=np.int32)
    p_beam_c = np.zeros((nworld, N_BEAMS, 3), dtype=np.float32)
    p_beam_dir = np.zeros((nworld, N_BEAMS, 3), dtype=np.float32)
    p_beam_half = np.zeros((nworld, N_BEAMS), dtype=np.float32)
    p_beam_rad = np.zeros((nworld, N_BEAMS), dtype=np.float32)
    p_beam_body = np.zeros((nworld, N_BEAMS), dtype=np.int32)
    p_beam_body[:, :MAX_BEAMS] = B_FRAME
    p_beam_body[:, MAX_BEAMS:2 * MAX_BEAMS] = B_STEER
    p_beam_body[:, MAX_BEAMS + MAX_STEER_BEAMS:] = B_BOGIE
    p_wheel_group = np.zeros((nworld, N_WHEELS), dtype=np.int32)
    p_axle = np.zeros((nworld, N_WHEELS, 3), dtype=np.float32)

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
            dof_damping[w, D_STEER] = W.STEER_DAMPING
            qpos0[w, Q_STEER] = 0.0
        else:
            body_pos[w, B_STEER] = (0, 0, 0)
            body_mass[w, B_STEER] = 0.01
            body_inertia[w, B_STEER] = (0.001, 0.001, 0.001)
            jnt_pos[w, J_STEER] = (0, 0, 0)
            jnt_axis[w, J_STEER] = (0, 0, 1)
            dof_damping[w, D_STEER] = 100.0

        joints = world.get("joints", [])
        child = set(joints[0]["child"]) if joints else set()
        bogie_pos = (np.array(joints[0]["pivot_pos"], dtype=np.float32)
                     if joints else place)
        jnt_range[w, J_BOGIE] = (joints[0]["min_angle"], joints[0]["max_angle"]) if joints else (0.0, 0.0)
        jnt_axis[w, J_BOGIE] = (1.0, 0.0, 0.0)
        body_pos[w, B_BOGIE] = bogie_pos - place
        if joints:
            body_mass[w, B_BOGIE] = 0.5
            body_inertia[w, B_BOGIE] = (0.2, 0.2, 0.2)
            dof_damping[w, D_BOGIE] = 0.5
        else:
            body_mass[w, B_BOGIE] = 0.001
            body_inertia[w, B_BOGIE] = (0.001, 0.001, 0.001)
            dof_damping[w, D_BOGIE] = 1e6

        sb = 0
        bb = 0
        for bi, (cx, cy, cz, dx, dy, dz, rad, hl) in enumerate(world["beams"]):
            if rad < 1e-3:
                continue
            a_idx = int(world["beam_nodes"][bi][0]) if "beam_nodes" in world else -1
            b_idx = int(world["beam_nodes"][bi][1]) if "beam_nodes" in world else -1
            if joints and (a_idx in child or b_idx in child) and bb < MAX_STEER_BEAMS:
                group, k = 2, bb
                bb += 1
                parent = bogie_pos
                g = G_BB + k
                slot = MAX_BEAMS + MAX_STEER_BEAMS + k
            elif steered and cy < -0.9 and sb < MAX_STEER_BEAMS:
                group, k = 0, sb
                sb += 1
                parent = pivot
                g = G_SB + k
                slot = MAX_BEAMS + k
            else:
                if bi >= MAX_BEAMS:
                    continue
                group, k = 1, bi
                parent = place
                g = G_FB + k
                slot = bi
            rel = np.array([cx, cy, cz], dtype=np.float32) - parent
            geom_pos[w, g] = rel
            geom_quat[w, g] = W.quat_from_z_to((dx, dy, dz))
            geom_size[w, g] = (rad, hl, rad)
            p_beam_c[w, slot] = rel
            p_beam_dir[w, slot] = (dx, dy, dz)
            p_beam_half[w, slot] = hl
            p_beam_rad[w, slot] = rad

        used = [set(), set(), set()]
        for i in range(MAX_WHEELS):
            rec = world["wheels"][i]
            pos, axle = rec[:3], rec[3:6]
            r, width, wm, axial, perp = rec[6:11]
            motor, active = rec[11], rec[12]
            if active == 0:
                continue
            node_idx = int(world["wheel_nodes"][i]) if "wheel_nodes" in world else -1
            if joints and node_idx in child:
                group = 2
            elif steered and pos[1] < -0.9:
                group = 0
            else:
                group = 1
            k = len(used[group])
            if k >= MAX_WHEELS:
                continue
            used[group].add(i)
            slot = group * MAX_WHEELS + k
            p_active[w, slot] = 1
            p_axial[w, slot] = axial
            p_radius[w, slot] = r
            p_motor[w, slot] = motor
            p_drive_sign[w, slot] = 1.0 if axle[0] > 0.0 else -1.0
            p_wheel_group[w, slot] = group
            bid = B_SW + k if group == 0 else (B_FW + k if group == 1 else B_BW + k)
            jid = J_SW + k if group == 0 else (J_FW + k if group == 1 else J_BW + k)
            did = D_SW + k if group == 0 else (D_FW + k if group == 1 else D_BW + k)
            qid = Q_SW + k if group == 0 else (Q_FW + k if group == 1 else Q_BW + k)
            g = G_SW + k if group == 0 else (G_FW + k if group == 1 else G_BW + k)
            parent = pivot if group == 0 else (place if group == 1 else bogie_pos)
            wpos = np.array(pos, dtype=np.float32)
            ax = np.array(axle, dtype=np.float32)
            ax /= max(np.linalg.norm(ax), 1e-9)
            p_axle[w, slot] = ax
            q_axle = W.quat_from_z_to(ax)
            body_pos[w, bid] = wpos - parent
            body_quat[w, bid] = (1.0, 0.0, 0.0, 0.0)
            body_iquat[w, bid] = q_axle
            geom_quat[w, g] = q_axle
            body_mass[w, bid] = wm
            body_inertia[w, bid] = (perp, perp, axial)
            jnt_pos[w, jid] = (0, 0, 0)
            jnt_axis[w, jid] = ax
            dof_damping[w, did] = W.TIRE_ROLL_DAMPING
            qpos0[w, qid] = 0.0
            geom_size[w, g] = (r, width * 0.5, r)

        for group, first, g0 in ((1, B_FW, G_FW), (0, B_SW, G_SW), (2, B_BW, G_BW)):
            for k in range(MAX_WHEELS):
                if k < len(used[group]):
                    continue
                bid = first + k
                jid = J_FW + k if group == 1 else (J_SW + k if group == 0 else J_BW + k)
                did = D_FW + k if group == 1 else (D_SW + k if group == 0 else D_BW + k)
                g = g0 + k
                dof_damping[w, did] = 0.2
                body_pos[w, bid] = (0, 0, 0)
                body_mass[w, bid] = 0.1
                body_inertia[w, bid] = (0.01, 0.01, 0.01)
                jnt_pos[w, jid] = (0, 0, 0)
                jnt_axis[w, jid] = (1, 0, 0)
                geom_pos[w, g] = (k * 2.0 - 5.0 + 20.0 * group, 0, 100)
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
        p_wheel_group=p_wheel_group, p_axle=p_axle,
    )
    out = {}
    for key, arr in numpy_params.items():
        if params is None:
            out[key] = wp.array(arr, dtype=PARAM_TYPES[key])
        else:
            params[key].assign(arr)
            out[key] = params[key]
    return out
