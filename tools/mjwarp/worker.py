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

import numpy as np
import warp as wp

MAX_BEAMS = 64
MAX_STEER_BEAMS = 6
MAX_WHEELS = 6
GROUP_WHEELS = 2
MAX_HINGE = 12
MAX_BALL = 0  # ВРЕМЕННО: шары отключены; TODO вернуть MAX_BALL > 0 и доделать
MAX_JOINTS = MAX_HINGE + MAX_BALL
NQ_STATE = 34
NV_STATE = 33
DT = 1.0 / 120.0
POOL_WORLDS = int(os.environ.get("MJWARP_WORLDS", "100"))

# Константы из source/physics_world/physics.d и car.d.
GRAVITY = 9.80665
BODY_DAMPING = 0.5
AIR_DRAG = 4.0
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

# Индексы тел и степеней свободы слитого ядра.
B_FRAME = 1
B_STEER = 2
B_SW = 3
B_FW = 3 + MAX_WHEELS
D_STEER = 6
D_SW = 7
D_FW = 7 + MAX_WHEELS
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
        joints = []
        for _ in range(u32()):
            jtype = u32()
            pivot = u32()
            pivot_pos = vec3()
            axis = vec3()
            min_angle = f32()
            max_angle = f32()
            stiffness = f32()
            damping = f32()
            child = [u32() for _ in range(u32())]
            joints.append(dict(type=jtype, pivot=pivot, pivot_pos=pivot_pos,
                               axis=axis, min_angle=min_angle,
                               max_angle=max_angle, stiffness=stiffness,
                               damping=damping, child=child))
        nodes = [vec3() for _ in range(u32())]
        beam_nodes = [(u32(), u32()) for _ in range(u32())]
        wheel_nodes = [u32() for _ in range(u32())]
        worlds.append(dict(
            place=place, com=com, mass=mass, inertia=inertia,
            motor_power=motor_power, can_drive=can_drive, steered=steered,
            steer_pivot=steer_pivot,
            nbeams=nbeams, nwheels=nwheels, minp=minp, maxp=maxp,
            beams=beams, wheels=wheels, joints=joints,
            nodes=nodes, beam_nodes=beam_nodes, wheel_nodes=wheel_nodes,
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


@wp.func
def rot_vec_quat(v: wp.vec3, q: wp.quat) -> wp.vec3:
    # Кватернион хранится как (w, x, y, z) в полях wp.quat.
    u = wp.vec3(q[1], q[2], q[3])
    t = 2.0 * wp.cross(u, v)
    return v + q[0] * t + wp.cross(u, t)


def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw)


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
        self.restore_steps = wp.zeros(nworld, dtype=wp.int32)
        self.restore_mask = wp.zeros(nworld, dtype=wp.int32)
        self.index = []
        self.grid_sig = None
        self.throttle_arr = wp.full(nworld, BASE_THROTTLE, dtype=float)
        self.dtime = wp.zeros(1, dtype=float)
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
        def reset_metrics():
            self.metrics[0].zero_()
            self.metrics[1].fill_(seconds)
            for a in self.metrics[2:]:
                a.zero_()

        self.use_mj = (os.environ.get("MJWARP_FORCE_FUSED", "0") != "1") and any(len(w["joints"]) > 0 for w in worlds)
        t0 = time.perf_counter()
        if self.use_mj:
            import mujoco_warp as mjw
            import mj_backend
            self.mjw = mjw
            self.mj = mj_backend
            self.mjm, self.m, self.d = mj_backend.build_model(
                nrow, ncol, extent, nworld)
            self.kernel = mj_backend.build_kernel()
            self.params = mj_backend.fill_model(
                self.mjm, self.m, self.d, nworld, worlds, hfield,
                nrow, ncol, extent)

            def control_cb(model, data):
                wp.launch(self.kernel, dim=(nworld,), inputs=[
                    data.qpos, data.qvel, data.qfrc_applied, data.xfrc_applied,
                    data.xpos, data.xipos, data.xquat, data.cvel,
                    self.grid, self.grid_meta, self.route,
                    *[self.params[k] for k in (
                        "p_axial", "p_radius", "p_drive_sign", "p_motor",
                        "p_active", "p_power", "p_can_drive", "p_steered",
                        "p_beam_c", "p_beam_dir", "p_beam_half", "p_beam_rad",
                        "p_beam_body", "p_wheel_group", "p_axle")],
                    *self.metrics,
                    self.nroute, seconds, DT, self.throttle_arr,
                ])
            self.m.callback.control = control_cb
        else:
            self.fused = fused.make_state(nworld, worlds, self.route.numpy(),
                                          grid, grid_cell, grid_ox, grid_oy,
                                          seconds, self.throttle_arr, self.metrics)
        with wp.ScopedCapture() as cap:
            for _ in range(self.nsteps):
                self.step_once()
        self.graph = cap.graph
        with wp.ScopedCapture() as cap1:
            self.step_once()
        self.live_graph = cap1.graph
        with wp.ScopedCapture() as capc:
            for _ in range(statebuf.SAVE_EVERY):
                self.step_once()
        self.chunk_graph = capc.graph
        self.capture_s = time.perf_counter() - t0
        self.reset_metrics = reset_metrics

    def step_once(self):
        if self.use_mj:
            self.mjw.step(self.m, self.d)
        else:
            wp.launch(fused.fused_step, dim=(self.nworld,),
                      inputs=fused.fused_inputs(
                          self.fused, self.grid, self.grid_meta,
                          self.metrics, DT))
        wp.launch(statebuf.save_state_kernel, dim=(self.nworld,),
                  inputs=self.save_inputs())

    def pose_state(self):
        if self.use_mj:
            self.mjw.forward(self.m, self.d)
        else:
            wp.launch(fused.fused_pose_kernel, dim=(self.nworld,),
                      inputs=fused.pose_inputs(self.fused))

    def state_arrays(self):
        if self.use_mj:
            return self.d.qpos, self.d.qvel
        return self.fused["qpos"], self.fused["qvel"]

    def save_inputs(self):
        qpos, qvel = self.state_arrays()
        return [self.state_buf, qpos, qvel,
                self.d.time if self.use_mj else self.dtime, *self.metrics]

    def update_state(self, worlds, grid, grid_cell, grid_ox, grid_oy, seconds,
                     hfield, nrow, ncol, extent):
        if self.use_mj:
            self.mj.fill_model(self.mjm, self.m, self.d, self.nworld, worlds,
                               hfield, nrow, ncol, extent, params=self.params)
        else:
            st = fused.make_state(self.nworld, worlds, self.route.numpy(),
                                  grid, grid_cell, grid_ox, grid_oy,
                                  seconds, self.throttle_arr, self.metrics)
            for k, arr in st.items():
                if hasattr(arr, "assign"):
                    self.fused[k].assign(arr)
                else:
                    self.fused[k] = arr
        sig = (grid.shape, float(grid_ox), float(grid_oy),
               float(grid_cell), float(grid[0, 0]), float(grid[-1, -1]))
        if sig != self.grid_sig:
            self.grid.assign(grid.reshape(-1))
            self.grid_meta.assign([grid_ox, grid_oy, 1.0 / grid_cell,
                                   float(grid.shape[0])])
            self.grid_sig = sig
        self.dtime.zero_()
        if self.use_mj:
            self.d.time.zero_()
        self.reset_metrics()

    def run(self, in_path, out_path):
        self.index.clear()
        n_req, seconds, nrow, ncol, extent, worlds, hfield, route, grid, grid_cell, grid_ox, grid_oy = load_batch(in_path)
        assert (nrow, ncol, extent) == (self.nrow, self.ncol, self.extent)
        assert int(round(seconds / DT)) == self.nsteps
        self.throttle_arr.fill_(BASE_THROTTLE)
        if n_req < self.nworld:
            pad = dict(worlds[-1])
            pad["can_drive"] = 0
            worlds = worlds + [pad] * (self.nworld - n_req)
        self.update_fused(worlds, grid, grid_cell, grid_ox, grid_oy, seconds)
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
            # Ворота зачёта как в CPU-фитнесе: не проехал 2 тайла (16 м) - счёт 0.
            if dist >= 16.0:
                corridor = 1.0 / (1.0 + max(0.0, float(lat[w]) - 2.0) * 0.1)
                early = 1.0 - min(rt / seconds, 1.0)
                score = min(PHYSICS_SPEED_CAP,
                            (dist / (PHYSICS_NOMINAL_SPEED * seconds)) * corridor
                            * (1.0 + PHYSICS_TIME_TIEBREAK * early))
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
        self.update_state(worlds, grid, grid_cell, grid_ox, grid_oy, seconds,
                          hfield, nrow, ncol, extent)
        qpos, qvel = self.state_arrays()
        qvel.zero_()
        self.index.clear()
        self.throttle_arr.fill_(BASE_THROTTLE)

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
        self.restore_steps.fill_(key)
        qpos, qvel = self.state_arrays()
        wp.launch(statebuf.restore_state_kernel, dim=(self.nworld,),
                  inputs=[self.state_buf, self.restore_steps,
                          qpos, qvel,
                          self.d.time if self.use_mj else self.dtime,
                          *self.metrics])
        if step > 1000000000:
            self.metrics[2].zero_()
            self.metrics[3].assign(self.metrics[0])
        self.pose_state()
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
        if self.use_mj:
            mj = self.mj
            xpos = self.d.xpos.numpy()[0]
            xquat = self.d.xquat.numpy()[0]
            xvel = self.d.cvel.numpy()[0]
            active = self.params["p_active"].numpy()[0]
            groups = self.params["p_wheel_group"].numpy()[0]
            axle = self.params["p_axle"].numpy()[0]
            out = bytearray()
            out += struct.pack("<3f4f", *xpos[mj.B_FRAME], *xquat[mj.B_FRAME])
            out += struct.pack("<3f4f", *xpos[mj.B_STEER], *xquat[mj.B_STEER])
            out += struct.pack("<3f", *xvel[mj.B_FRAME][3:6])
            out += struct.pack("<3f", *xvel[mj.B_FRAME][:3])
            slots = self.params["p_anchor_slot"].numpy()[0]
            for i in range(MAX_WHEELS):
                slot = int(slots[i])
                if slot < 0 or active[slot] == 0:
                    out += struct.pack("<I3f4f3f", 0, *([0.0] * 10))
                    continue
                group = int(groups[slot])
                k = slot % GROUP_WHEELS
                jbody = self.params["p_joint_body"].numpy()[0]
                bid = (mj.B_SW + k if group == 0 else
                       mj.B_FW + k if group == 1 else
                       int(jbody[group - 2]) + 1 + k)
                gq = quat_mul(xquat[bid], quat_from_z_to(axle[slot]))
                out += struct.pack("<I3f4f3f", 1, *xpos[bid], *gq,
                                   *xvel[bid][3:6])
            out += struct.pack("<6f", *(float(self.metrics[k].numpy()[0])
                                        for k in (0, 1, 2, 4, 5, 6)))
            jactive = self.params["p_joint_active"].numpy()[0]
            jbody = self.params["p_joint_body"].numpy()[0]
            out += struct.pack("<%dI" % MAX_JOINTS,
                               *[int(jactive[side]) for side in range(MAX_JOINTS)])
            for side in range(MAX_JOINTS):
                if jactive[side] == 0:
                    out += struct.pack("<13f", *([0.0] * 13))
                    continue
                bb = int(jbody[side])
                out += struct.pack("<3f4f3f3f", *xpos[bb],
                                   *xquat[bb], *xvel[bb][3:6], *xvel[bb][:3])

        else:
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
            out += struct.pack("<3f4f3f3f", *([0.0] * 13)) * 2
        with open(out_path, "wb") as f:
            f.write(out)
        st = self.metrics[7].numpy()

    def update_grid(self, grid, grid_cell, grid_ox, grid_oy):
        sig = (grid.shape, float(grid_ox), float(grid_oy),
               float(grid_cell), float(grid[0, 0]), float(grid[-1, -1]))
        if sig != self.grid_sig:
            self.grid.assign(grid.reshape(-1))
            self.grid_meta.assign([grid_ox, grid_oy, 1.0 / grid_cell,
                                   float(grid.shape[0])])
            self.grid_sig = sig

    def run_init(self, in_path):
        self.n_req, seconds, nrow, ncol, extent, worlds, hfield, route, grid, grid_cell, grid_ox, grid_oy = load_batch(in_path)
        assert (nrow, ncol, extent) == (self.nrow, self.ncol, self.extent)
        if self.n_req < self.nworld:
            pad = dict(worlds[-1])
            pad["can_drive"] = 0
            worlds = worlds + [pad] * (self.nworld - self.n_req)
        self.update_state(worlds, grid, grid_cell, grid_ox, grid_oy, seconds,
                          hfield, nrow, ncol, extent)
        self.throttle_arr.fill_(BASE_THROTTLE)
        self.index.clear()

    def run_chunk(self, nsteps, throttles, out_path):
        self.throttle_arr.assign(np.array(throttles, dtype=np.float32))
        for _ in range(nsteps):
            self.step_once()
        wp.synchronize()
        step = self.metrics[7].numpy()
        far = self.metrics[0].numpy()
        reach = self.metrics[1].numpy()
        stall = self.metrics[2].numpy()
        lat = self.metrics[4].numpy()
        done = self.metrics[5].numpy()
        outcome = self.metrics[6].numpy()
        out = bytearray(struct.pack("<I", self.n_req))
        for w in range(self.n_req):
            out += struct.pack("<iffffii", int(step[w]), float(far[w]),
                               float(reach[w]), float(stall[w]), float(lat[w]),
                               int(done[w]), int(outcome[w]))
        with open(out_path, "wb") as f:
            f.write(out)

    def restore_worlds(self):
        qpos, qvel = self.state_arrays()
        wp.launch(statebuf.restore_world_kernel, dim=(self.nworld,),
                  inputs=[self.state_buf, self.restore_steps, self.restore_mask,
                          qpos, qvel,
                          self.d.time if self.use_mj else self.dtime,
                          *self.metrics])
        self.pose_state()
        wp.synchronize()


def main():
    t0 = time.perf_counter()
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
            elif cmd == "RUN_INIT":
                session.run_init(in_path)
            elif cmd.startswith("RUN_CHUNK "):
                parts = cmd.split()
                session.run_chunk(int(parts[1]),
                                  [float(x) for x in parts[2:]], out_path)
            elif cmd.startswith("RESTORE "):
                parts = cmd.split()
                mask = bytes.fromhex(parts[1])
                steps = np.array([int(x) for x in parts[2:]], dtype=np.int32)
                session.restore_mask.assign(
                    np.frombuffer(mask, dtype=np.int8).astype(np.int32))
                session.restore_steps.assign(steps)
                session.restore_worlds()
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
