"""MuJoCo environment for the X2 pick and place task.

Timing: physics 600 Hz, commands 50 Hz (linear interpolation of the 30 Hz policy actions + safety filter), policy 30 Hz.

Action (26): 14 arm joint targets [rad] (left 7, right 7), 10 OmniHand positions [rad], OmniPicker position (1 = open),
OmniPicker effort (0..1). Observation (79, deployable signals only): see OBS.
"""
from pathlib import Path

import mujoco
import numpy as np
import yaml

from x2pp.names import ARMS, HAND, JAW, JAW_OPEN
from x2pp.safety.filter import SafetyFilter

ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / "assets/robot/scene.xml"
OBS = [("arm_q", 14), ("arm_dq", 14), ("hand_q", 10), ("gripper", 1), ("object_pose", 9), ("object_id", 2),
       ("tray_pos", 3), ("prev_action", 26)]
OBS_DIM, ACT_DIM = sum(n for _, n in OBS), 26
OBJECTS = ("bottle", "box")
PHYS, CMD_EVERY, POLICY_EVERY = 1 / 600, 12, 20
HAND_OPEN = np.array([0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
# rest pose of the arms (left, right): hands beside the work area, above the desk
HOME = np.array([0.71, 0.42, 0.62, -2.05, 0.76, 0.23, -0.6, 0.71, -0.77, -0.87, -1.76, -0.99, 0.33, 0.89])


def load_cfg(name):
    return yaml.safe_load((ROOT / f"configs/{name}.yaml").read_text())


def rotvec(v):
    q, R = np.zeros(4), np.zeros(9)
    a = np.linalg.norm(v)
    mujoco.mju_axisAngle2Quat(q, v / a if a > 1e-12 else np.array([1.0, 0, 0]), a)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def canonical(R, obj):
    """Remove the object symmetry: any yaw for the bottle, 90 degrees for the box."""
    yaw = np.arctan2(R[1, 0] - R[0, 1], R[0, 0] + R[1, 1])
    k = yaw if obj == "bottle" else np.round(yaw / (np.pi / 2)) * np.pi / 2
    return R @ rotvec(np.array([0, 0, -k]))


class PickPlaceEnv:
    def __init__(self, randomise=True, rand_cfg=None, max_time=12.0):
        self.cfg, self.rc, self.safety_cfg = load_cfg("env"), dict(rand_cfg or load_cfg("randomisation")), load_cfg("safety")
        self.randomise, self.max_time = randomise, max_time
        m = self.m = mujoco.MjModel.from_xml_path(str(SCENE))
        self.d, self.kin = mujoco.MjData(m), mujoco.MjData(m)
        sc = self.cfg["scene"]
        self.base = np.array([0, 0, sc["pelvis_height"]])       # origin of the robot frame
        self.desk_z = sc["desk_height"]
        y = np.deg2rad(sc["tray_yaw_deg"])
        self.tray_R = np.array([[np.cos(y), -np.sin(y)], [np.sin(y), np.cos(y)]])     # columns: tray axes
        self.arm_q = np.array([m.joint(n).qposadr[0] for n in ARMS])
        self.arm_v = np.array([m.joint(n).dofadr[0] for n in ARMS])
        self.hand_q = np.array([m.joint(n).qposadr[0] for n in HAND])
        self.jaw_q = m.joint(JAW).qposadr[0]
        r = m.actuator_ctrlrange
        self.act_lo, self.act_hi = np.r_[r[:24, 0], 0, 0], np.r_[r[:24, 1], 1, 1]
        self.jaw_act, self.max_force = m.actuator(JAW).id, self.cfg["gripper"]["max_torque"]
        self.nom = dict(gain=m.actuator_gainprm.copy(), bias=m.actuator_biasprm.copy(), gc=m.body_gravcomp.copy(),
                        fr=m.geom_friction.copy())
        self.grip_q, self.grip_open = self._open_gripper()
        self.sites = [m.site("palm_site").id, m.site("grip_site").id]
        self.cam = m.camera("head_rgbd").id
        self.robot_geoms = np.array([m.geom_contype[g] == 1 for g in range(m.ngeom)])
        self.obj_body = {o: m.body(o).id for o in OBJECTS}
        self.tag_h = {"bottle": sc["bottle_height"], "box": sc["box_size"]}
        self.safety = SafetyFilter(self.safety_cfg, self.act_lo, self.act_hi, self.hand_fk, HAND_OPEN)
        self.on_physics = None      # optional callback(env), e.g. video

    def _open_gripper(self):
        """Joint positions of the opened OmniPicker linkage (closed loops: found once by opening it in simulation)."""
        m, d = self.m, mujoco.MjData(self.m)
        q = np.array([m.jnt_qposadr[j] for j in range(m.njnt) if m.joint(j).name == JAW or m.joint(j).name.startswith("R_hand_")])
        d.qpos[self.arm_q] = d.ctrl[:14] = HOME
        d.ctrl[self.jaw_act] = JAW_OPEN
        for _ in range(900):
            mujoco.mj_step(m, d)
        return q, d.qpos[q].copy()

    # ---- kinematics ------------------------------------------------------------------------------------------------
    def hand_fk(self, q14):
        self.kin.qpos[self.arm_q] = q14
        mujoco.mj_kinematics(self.m, self.kin)
        return self.kin.site_xpos[self.sites[0]].copy(), self.kin.site_xpos[self.sites[1]].copy()

    def obj_pose(self):
        """Privileged pose (origin at the bottom centre of the object)."""
        b = self.obj_body[self.obj]
        return self.d.xpos[b].copy(), self.d.xmat[b].reshape(3, 3).copy()

    # ---- episode ---------------------------------------------------------------------------------------------------
    def reset(self, seed, obj=None):
        rng = self.rng = np.random.default_rng(seed)
        m, d, c, sc, on = self.m, self.d, self.rc, self.cfg["scene"], float(self.randomise)
        U = lambda lo, hi, nominal: rng.uniform(lo, hi) if on else nominal
        S = lambda half, n=None: on * rng.uniform(-half, half, n)
        self.obj = obj or OBJECTS[rng.integers(2)]
        bottle = self.obj == "bottle"
        mr = c["bottle_mass"] if bottle else c["box_mass"]
        p = self.params = dict(
            obj=self.obj, yaw=S(np.pi) if bottle else np.deg2rad(sc["box_yaw_deg"]) + S(np.deg2rad(c["box_yaw_deg"])),
            mass=U(*mr, 0.25 if bottle else 0.15), friction=U(*c["friction"], 0.8),
            gain=np.array([U(*c["actuator_gain"], 1.0) for _ in range(m.nu)]), gc=U(*c["gravity_comp"], 1.0),
            latency=U(*c["action_latency_s"], 0.0), pose_period=1 / U(*c["pose_rate_hz"], 30.0),
            pose_age=U(*c["pose_age_s"], 0.0), cam_pos=S(c["camera_pos"], 3), cam_rot=S(np.deg2rad(c["camera_rot_deg"]), 3))
        while True:         # rejection: the object may not start on the tray
            p["xy"] = np.array(sc["bottle_zone" if bottle else "box_zone"]) + S(c["object_xy"], 2)
            p["tray"] = np.array(sc["tray"]) + S(c["tray_xy"], 2)
            if self._clear_of_tray(p):
                break
        # model parameters
        m.actuator_gainprm[:] = self.nom["gain"]
        m.actuator_biasprm[:] = self.nom["bias"]
        m.actuator_gainprm[:, 0] *= p["gain"]
        m.actuator_biasprm[:, 1:3] *= p["gain"][:, None]
        m.body_gravcomp[:] = self.nom["gc"] * p["gc"]
        for g in ("bottle_col", "bottle_neck", "box_col"):
            m.geom_friction[m.geom(g).id, 0] = p["friction"]
        self._set_inertia(self.obj, p["mass"])
        # state
        mujoco.mj_resetData(m, d)
        q = HOME + on * rng.normal(0, c["home_joint_std"], 14)
        q = np.clip(q, self.act_lo[:14] + .02, self.act_hi[:14] - .02)
        d.qpos[self.arm_q], d.qpos[self.hand_q] = q, HAND_OPEN
        d.qpos[self.grip_q] = self.grip_open
        for o in OBJECTS:
            j = d.joint(o + "_free")
            if o == self.obj:
                j.qpos[:3] = [*p["xy"], self.desk_z + 5e-4]
                j.qpos[3:] = [np.cos(p["yaw"] / 2), 0, 0, np.sin(p["yaw"] / 2)]
            else:
                j.qpos[:3] = [-1.0, 0.3 if o == "bottle" else -0.3, 5e-4]
        d.mocap_pos[0] = [*p["tray"], self.desk_z]
        self.home = q.copy()
        self.action = np.r_[q, HAND_OPEN, 1.0, 0.5]     # last policy action
        self.prev = self.action.copy()
        self.safety.reset(self.action)
        self.n = 0
        self.queue = [(0, self.action.copy())]
        self._apply(self.action)
        mujoco.mj_forward(m, d)
        # perception state
        self.cam_err_R = rotvec(p["cam_rot"])
        self.pose_log, self.next_pose = [], 0.0
        self.pose_meas = self._measure(force=True)
        self.tray_meas = self._cam_error(np.array([*p["tray"], self.desk_z])) + on * rng.normal(0, c["pose_pos_std"] / 2, 3)
        self.stats = dict(peak_torque=np.zeros(14), ok_steps=0, max_reach=0.0, tag_seen=0, tag_total=0, max_obj_z=0.0)
        return self.observe()

    def _clear_of_tray(self, p):
        sc, a = self.cfg["scene"], self.cfg["scene"]["box_size"] / 2
        if p["obj"] == "bottle":
            t = np.linspace(0, 2 * np.pi, 24)
            pts = (sc["bottle_radius"] + 0.005) * np.c_[np.cos(t), np.sin(t)]
        else:
            u = np.linspace(-a, a, 9)
            pts = np.r_[np.c_[u, u * 0 + a], np.c_[u, u * 0 - a], np.c_[u * 0 + a, u], np.c_[u * 0 - a, u]] * 1.1
            c, s = np.cos(p["yaw"]), np.sin(p["yaw"])
            pts = pts @ np.array([[c, s], [-s, c]])
        rel = (pts + p["xy"] - p["tray"]) @ self.tray_R
        return bool(np.all(np.any(np.abs(rel) > np.array(sc["tray_inner"]) / 2 + 0.006, axis=1)))

    def _set_inertia(self, obj, mass):
        """Bottle: thin shell (30 g) plus water column up to the fill level. Box: uniform cuboid."""
        sc, b = self.cfg["scene"], self.obj_body[obj]
        if obj == "bottle":
            r, H, shell = sc["bottle_radius"], sc["bottle_height"], 0.03
            w = max(mass - shell, 0.0)
            h = min(w / (1000 * np.pi * (r - .001) ** 2), .85 * H)
            zc = (shell * H / 2 + w * h / 2) / mass
            Ixx = shell * (r * r / 2 + H * H / 12) + shell * (H / 2 - zc) ** 2 + w * (r * r / 4 + h * h / 12) + w * (h / 2 - zc) ** 2
            I = [Ixx, Ixx, shell * r * r + w * r * r / 2]
        else:
            a = sc["box_size"]
            zc, I = a / 2, [mass * a * a / 6] * 3
        self.m.body_mass[b], self.m.body_inertia[b], self.m.body_ipos[b] = mass, I, [0, 0, zc]
        self.m.body_iquat[b] = [1, 0, 0, 0]
        mujoco.mj_setConst(self.m, self.kin)

    def _apply(self, cmd):
        self.d.ctrl[:24] = cmd[:24]
        self.d.ctrl[self.jaw_act] = cmd[24] * JAW_OPEN
        f = max(cmd[25], 0.03) * self.max_force
        self.m.actuator_forcerange[self.jaw_act] = [-f, f]

    def step(self, action):
        """Run one policy period (1/30 s)."""
        self.prev, self.action = self.action, np.array(action, float)
        lat = int(round(self.params["latency"] / PHYS))
        st = self.stats
        for i in range(POLICY_EVERY):
            if self.n % CMD_EVERY == 0:
                f = min((i + CMD_EVERY) / POLICY_EVERY, 1.0)
                cmd = self.safety.step(self.prev + f * (self.action - self.prev), CMD_EVERY * PHYS)
                self.queue.append((self.n + lat, cmd))
            while self.queue and self.queue[0][0] <= self.n:
                self._apply(self.queue.pop(0)[1])
            mujoco.mj_step(self.m, self.d)
            self.n += 1
            np.maximum(st["peak_torque"], np.abs(self.d.actuator_force[:14]), out=st["peak_torque"])
            if self.on_physics:
                self.on_physics(self)
        self._update_pose()
        st["ok_steps"] = st["ok_steps"] + 1 if self.placed_now() else 0
        st["max_obj_z"] = max(st["max_obj_z"], self.obj_pose()[0][2] - self.desk_z)
        i = 0 if self.obj == "bottle" else 1
        shoulder = self.d.body(("left", "right")[i] + "_shoulder_pitch_link").xpos
        st["max_reach"] = max(st["max_reach"], float(np.linalg.norm(self.d.site_xpos[self.sites[i]] - shoulder)))
        return self.observe()

    @property
    def t(self):
        return self.n * PHYS

    # ---- success ---------------------------------------------------------------------------------------------------
    def footprint_margin(self):
        """Smallest distance between the object footprint and the inner tray edge (negative = outside)."""
        p, R = self.obj_pose()
        sc = self.cfg["scene"]
        half = np.array(sc["tray_inner"]) / 2
        e = np.array([sc["bottle_radius"]] * 2) if self.obj == "bottle" else sc["box_size"] / 2 * np.abs(self.tray_R.T @ R[:2, :2]).sum(1)
        return float((half - np.abs(self.tray_R.T @ (p[:2] - self.d.mocap_pos[0][:2])) - e).min())

    def touching_robot(self):
        b = self.obj_body[self.obj]
        for c in self.d.contact[:self.d.ncon]:
            g1, g2 = c.geom
            if (self.m.geom_bodyid[g1] == b and self.robot_geoms[g2]) or (self.m.geom_bodyid[g2] == b and self.robot_geoms[g1]):
                return True
        return False

    def placed_now(self):
        p, R = self.obj_pose()
        v = self.d.joint(self.obj + "_free").qvel
        return bool(self.footprint_margin() > -0.001 and abs(p[2] - self.desk_z - 0.003) < 0.004 and R[2, 2] > np.cos(np.deg2rad(10))
                    and np.linalg.norm(v[:3]) < 0.02 and np.linalg.norm(v[3:]) < 0.2 and not self.touching_robot())

    def success(self):
        return self.stats["ok_steps"] >= 15       # placed, still and released for 0.5 s

    def fell(self):
        return self.obj_pose()[0][2] < self.desk_z - 0.05

    def done(self):
        return self.success() or self.fell() or self.t > self.max_time

    # ---- observation -----------------------------------------------------------------------------------------------
    def _cam_error(self, p):
        c = self.d.cam_xpos[self.cam]
        return c + self.cam_err_R @ (p - c) + self.params["cam_pos"]

    def tag_visible(self):
        """Tag centre inside the image, seen under less than 70 degrees and not covered by the robot."""
        p, R = self.obj_pose()
        tag = p + R[:, 2] * (self.tag_h[self.obj] + 0.002)
        c, C = self.d.cam_xpos[self.cam], self.d.cam_xmat[self.cam].reshape(3, 3)
        v = C.T @ (tag - c)
        dist = np.linalg.norm(v)
        t = np.tan(np.deg2rad(self.m.cam_fovy[self.cam]) / 2) * 0.95
        if v[2] >= 0 or abs(v[1] / v[2]) > t or abs(v[0] / v[2]) > t * 4 / 3 or R[:, 2] @ (c - tag) / dist < np.cos(np.deg2rad(70)):
            return False
        gid = np.zeros(1, np.int32)
        hit = mujoco.mj_ray(self.m, self.d, c, (tag - c) / dist, np.array([0, 0, 0, 1, 0, 0], np.uint8), 1,
                            self.m.cam_bodyid[self.cam], gid)
        return hit < 0 or hit > dist - 0.004

    def _measure(self, force=False):
        vis = self.tag_visible()
        if not (vis or force):
            return None
        p, R = self.obj_pose()
        on = float(self.randomise)
        p = self._cam_error(p) + on * self.rng.normal(0, self.rc["pose_pos_std"], 3)
        R = rotvec(on * self.rng.normal(0, np.deg2rad(self.rc["pose_rot_std_deg"]), 3)) @ self.cam_err_R @ R
        R = canonical(R, self.obj)
        return np.r_[p - self.base, R[:, 0], R[:, 1]]

    def _update_pose(self):
        t = self.t
        if t >= self.next_pose:
            self.next_pose = t + self.params["pose_period"]
            z = self._measure()
            self.stats["tag_total"] += 1
            if z is not None:
                self.stats["tag_seen"] += 1
                self.pose_log.append((t + self.params["pose_age"], z))
        while self.pose_log and self.pose_log[0][0] <= t + 1e-9:
            self.pose_meas = self.pose_log.pop(0)[1]

    def observe(self):
        on, c, rng, d = float(self.randomise), self.rc, self.rng, self.d
        q = d.qpos[self.arm_q] + on * rng.normal(0, c["joint_pos_std"], 14)
        dq = d.qvel[self.arm_v] + on * rng.normal(0, c["joint_vel_std"], 14)
        h = d.qpos[self.hand_q] + on * rng.normal(0, c["joint_pos_std"], 10)
        g = d.qpos[self.jaw_q] / JAW_OPEN + on * rng.normal(0, 0.005)
        oid = [1.0, 0.0] if self.obj == "bottle" else [0.0, 1.0]
        return np.r_[q, dq, h, g, self.pose_meas, oid, self.tray_meas - self.base, self.action].astype(np.float32)
