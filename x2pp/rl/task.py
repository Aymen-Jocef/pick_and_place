"""Box and bottle tasks for PPO: action mapping, staged reward, privileged critic state and curriculum.

The simulator, the 26 actions, the 79 deployable observations and the success test are those of PickPlaceEnv, unchanged.
Only the reward, the critic and the training-time terminations read the true state. No demonstrations and no expert.
"""
import mujoco
import numpy as np

from x2pp.env.sim import ACT_DIM, HAND_OPEN, HOME, OBS_DIM, POLICY_EVERY, PHYS, PickPlaceEnv, load_cfg
from x2pp.names import JAW_OPEN

STAGES = ["none", "reach", "grasp", "lift", "move", "place", "release"]
PRIV_DIM = OBS_DIM + 30
ARM_STEP = 0.06            # largest change of an arm target per policy step [rad]; the safety filter allows 0.067


def normaliser(env):
    """Fixed scaling from limits and scene geometry, so no data statistics are needed."""
    lo, hi, sc = env.act_lo, env.act_hi, env.cfg["scene"]
    mid, half = (lo + hi) / 2, np.maximum((hi - lo) / 2, 0.02)
    tray = np.array([*sc["tray"], sc["desk_height"]]) - env.base
    mean = np.r_[mid[:14], np.zeros(14), mid[14:24], 0.5, tray, np.zeros(6), np.zeros(2), tray, mid]
    std = np.r_[half[:14], np.ones(14), half[14:24], 0.5, [.15] * 3, np.ones(6), np.ones(2), [.05] * 3, half]
    return mean.astype(np.float32), std.astype(np.float32)


def to_action(u, prev, lo, hi, arm_step=ARM_STEP):
    """Network output (26, nominally -1..1) -> action. Arms: change of the previous target. Hands: absolute position."""
    u = np.clip(u, -1, 1)
    a = np.empty(ACT_DIM)
    a[:14] = prev[:14] + arm_step * u[:14]
    a[14:] = (lo[14:] + hi[14:]) / 2 + (hi[14:] - lo[14:]) / 2 * u[14:]
    return np.clip(a, lo, hi)


def scaled_randomisation(level):
    """Randomisation ranges shrunk towards the nominal values; level 1 = the ranges used for imitation."""
    full = load_cfg("randomisation")
    nominal = dict(bottle_mass=.25, box_mass=.15, friction=.8, actuator_gain=1.0, gravity_comp=1.0, pose_rate_hz=30.0,
                   pose_age_s=0.0, action_latency_s=0.0)
    return {k: [nominal[k] + level * (x - nominal[k]) for x in v] if isinstance(v, list) else v * level for k, v in full.items()}


def approach(rel, jaw):
    """Value 0..1 of the grip pose relative to the box, and whether the box is between the pads.

    rel: grip centre from the box centre (grip centre: where the box centre sits when the pads close flat on it), jaw: closing direction, both in the box frame. Half of the value is alignment, half is
    height: hover above the box while misaligned, go down once aligned. The best pose at any height is the aligned one.
    """
    ang = np.arccos(min(np.abs(jaw[:2]).max(), 1.0))
    across, along = np.abs(rel[:2]) if abs(jaw[0]) > abs(jaw[1]) else np.abs(rel[1::-1])       # across: along the closing direction
    c = np.hypot(across, along) + 0.15 * ang
    align = 0.5 * (1 - np.tanh(4 * c)) + 0.5 * (1 - np.tanh(25 * c))      # coarse and fine
    free = np.clip(1.5 - across / 0.015 - max(along - 0.02, 0) / 0.02 - ang / 0.17, 0, 1)         # 1 = can go down without a collision
    down, hover = 1 - np.tanh(6 * abs(rel[2] - 0.015)), 1 - np.tanh(6 * abs(rel[2] - 0.095))
    between = across < 0.03 and along < 0.025 and -0.03 < rel[2] < 0.04 and ang < 0.3
    return 0.5 * align + 0.5 * (free * down + (1 - free) * 0.4 * hover), bool(between)


class BoxTask:
    obj, idle = "box", slice(0, 7)          # idle: the arm that is not needed

    def __init__(self, cfg):
        self.w, self.arm_step = cfg["reward"], cfg.get("arm_step", ARM_STEP)
        self.env = PickPlaceEnv(rand_cfg=scaled_randomisation(cfg["curriculum"]["start"]))
        m = self.env.m
        self.env.safety.obs_mean, self.env.safety.obs_std = normaliser(self.env)      # same supervision as in the evaluation
        self.half, self.body = self.env.cfg["scene"]["box_size"] / 2, self.env.obj_body[self.obj]
        self.part = self.parts(m)                                  # which part of the robot every geom belongs to, -1 = not the robot
        self.motion, self.force, self.level = cfg["motion"], 0.0, 0.0
        self.env.on_physics = self.watch

    def parts(self, m):
        """0 narrow finger, 1 wide finger, 6 rest of the robot."""
        side = lambda n: 0 if n.endswith("_narrow") else 1 if n.endswith("_wide") else 6
        return np.array([side(m.geom(g).name) if self.env.robot_geoms[g] else -1 for g in range(m.ngeom)])

    # ---- contact and motion --------------------------------------------------------------------------------------------
    def contacts(self):
        """Index and robot part of every contact between the robot and the object."""
        d = self.env.d
        if not d.ncon:
            return []
        g = d.contact.geom
        b = self.env.m.geom_bodyid[g] == self.body
        return [(i, self.part[g[i, 0] if b[i, 1] else g[i, 1]]) for i in np.flatnonzero(b.any(1)) if self.part[g[i]].max() >= 0]

    def watch(self, e):
        """Largest contact force of the policy step; every second physics step is enough for the 6 ms contacts."""
        if e.n % 2 == 0:
            f = np.zeros(6)
            for i, _ in self.contacts():
                mujoco.mj_contactForce(e.m, e.d, i, f)
                self.force = max(self.force, float(np.linalg.norm(f[:3])))

    def hand(self):
        return self.env.d.site_xpos[self.env.sites[self.obj == "box"]].copy()

    def motion_cost(self):
        e, c = self.env, self.motion
        palm = self.hand()
        self.speed = float(np.linalg.norm(palm - self.palm)) / POLICY_DT
        used = e.safety.counts["workspace"] > self.clamps
        cost = c["force"] * min(max(self.force - c["force_free"], 0) / 20, 5) + c["speed"] * max(self.speed - c["speed_free"], 0) / 0.5 + c["workspace"] * used
        self.palm, self.clamps, self.force = palm, e.safety.counts["workspace"], 0.0
        return cost * (0.3 + 0.7 * self.level)                     # weaker while the task itself is still being learned

    def reset(self, seed, level):
        self.env.rc = scaled_randomisation(level)
        self.obs = self.env.reset(seed, self.obj)
        self.u, self.stage = np.zeros(ACT_DIM), 0
        self.phi, _ = self.potential()
        self.level, self.force, self.palm, self.clamps = level, 0.0, self.hand(), 0
        return self.obs

    # ---- staged potential ----------------------------------------------------------------------------------------------
    def geometry(self):
        e = self.env
        p, R = e.obj_pose()
        X = e.d.site_xmat[e.sites[1]].reshape(3, 3)
        rel = R.T @ (e.d.site_xpos[e.sites[1]] + 0.008 * X[:, 2] - p) - [0, 0, self.half]         # grip centre in the box frame, from the box centre
        jaw = R.T @ X[:, 1]                                               # closing direction in the box frame
        touched = {k for _, k in self.contacts()}
        return p, R, rel, jaw, [0 in touched, 1 in touched]

    def potential(self):
        """Phi(s) and the highest stage currently satisfied."""
        e, w = self.env, self.w
        p, R, rel, jaw, touch = self.geometry()
        h, margin = p[2] - e.desk_z, e.footprint_margin()
        before_release = w["reach"] + w["grasp"] + w["lift"] + w["move"] + w["place"]
        if margin > -0.001 and h < 0.008 and R[2, 2] > 0.985:
            # the gripper needs about 20 steps to open, so opening it is rewarded before the pads leave the box
            free = not e.touching_robot()
            return before_release + w["release"] * (0.25 * e.safety.cmd[24] + 0.35 * free + 0.4 * min(e.stats["ok_steps"] / 15, 1)), 6 if free else 5
        value, between = approach(rel, jaw)
        opening = np.clip(e.d.qpos[e.jaw_q] / JAW_OPEN / 0.8, 0, 1)        # 0.8: wide enough to pass over the box
        if not between:
            return w["reach"] * value * (0.5 + 0.5 * opening), 0           # arrive with an open gripper
        phi = w["reach"] * value
        if not all(touch):
            # closing pays from the first step: the gripper needs about 15 steps to reach the box
            closed = np.clip((1 - e.d.qpos[e.jaw_q] / JAW_OPEN) / 0.4, 0, 1)      # 1 = the fingers have reached an 8 cm box
            return phi + w["grasp"] * (0.4 * closed + 0.2 * any(touch)), 1
        over, up = margin > 0, np.clip((h - 0.003) / 0.05, 0, 1)
        phi += w["grasp"] + w["lift"] * (1.0 if over else up)
        yaw = np.arctan2(*(e.tray_R.T @ R[:2, 0])[::-1])
        yaw = abs((yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4)
        d = np.linalg.norm(p[:2] - e.params["tray"]) + 0.05 * yaw
        phi += w["move"] * (1.0 if over else np.clip((h - 0.005) / 0.02, 0, 1) * max(0.0, 1 - np.tanh(4 * d) / np.tanh(1.2)))
        if over:
            return phi + w["place"] * (1 - up), 4 if h > 0.008 else 5
        return phi, 3 if h > 0.03 else 2

    # ---- critic --------------------------------------------------------------------------------------------------------
    def privileged(self, obs_n):
        e = self.env
        p, R, rel, jaw, touch = self.geometry()
        q, v = e.params, e.d.joint("box_free").qvel
        x = np.r_[rel * 5, jaw, (p - [*q["tray"], e.desk_z]) * 5, R[:, 0], R[2, 2], v[:3] * 2, v[3:] / 5, touch, e.d.qpos[e.jaw_q] / JAW_OPEN,
                  e.footprint_margin() * 5, e.stats["ok_steps"] / 15, e.t / e.max_time, e.touching_robot(), self.phi / 10,
                  q["mass"] * 5 - 1, q["friction"] - 0.8, q["latency"] * 20]
        return np.r_[obs_n, np.clip(x, -8, 8)].astype(np.float32)

    # ---- step ----------------------------------------------------------------------------------------------------------
    def step(self, u):
        """-> observation, reward, terminated, truncated"""
        e, w = self.env, self.w
        u = np.clip(u, -1, 1)
        a = to_action(u, e.action, e.act_lo, e.act_hi, self.arm_step)
        e.safety.check_policy(a, self.obs)
        self.obs = e.step(a)
        phi, s = self.potential()
        self.stage = max(self.stage, s)
        r = w["action_rate"] * float(np.sum((u - self.u) ** 2)) + w["idle_arm"] * float(np.sum((e.action[self.idle] - HOME[self.idle]) ** 2)) + self.motion_cost()
        self.u = u
        ok = e.success()
        bad = not ok and (e.fell() or e.safety.stopped or e.obj_pose()[1][2, 2] < 0.85)
        # the potential of a failed end state is 0; a success keeps what it has earned
        r += (0.0 if bad else phi) - self.phi + (w["success"] if ok else 0.0) + (w["failure"] if bad else 0.0)
        self.phi = phi
        return self.obs, r, ok or bad, not (ok or bad) and e.t > e.max_time



def approach_bottle(r, ang):
    """Value 0..1 of the palm pose, and whether the bottle is inside the open hand.

    r: bottle point 105 mm above its base, in palm axes (x: out of the palm, z: along the fingers). ang: angle between bottle and palm edge.
    Same idea as for the box: wait beside the bottle while misaligned, move the palm to it once aligned.
    """
    tilt = max(ang - 0.2, 0.0)                                     # the small wrist range needs some tilt
    side, height = abs(r[2] - 0.018), abs(r[1])
    c = np.hypot(side, height) + 0.15 * tilt
    align = 0.5 * (1 - np.tanh(4 * c)) + 0.5 * (1 - np.tanh(20 * c))
    free = np.clip(1.5 - side / 0.015 - max(height - 0.02, 0) / 0.03 - tilt / 0.2, 0, 1)
    near, wait = 1 - np.tanh(6 * abs(r[0] - 0.053)), 1 - np.tanh(6 * abs(r[0] - 0.115))
    inside = 0.03 < r[0] < 0.070 and side < 0.022 and height < 0.045 and ang < 0.5
    return 0.5 * align + 0.5 * (free * near + (1 - free) * 0.4 * wait), bool(inside)


class BottleTask(BoxTask):
    """Bottle with the left arm and the OmniHand: wrap grasp from the side."""
    obj, idle = "bottle", slice(7, 14)
    CLOSED = np.array([-0.35, 0.8, 0.8, 0.8, 0.75])                # thumb, index, middle, ring, little finger around the bottle [rad]

    def __init__(self, cfg):
        super().__init__(cfg)
        self.fingers = self.env.hand_q[[2, 4, 5, 7, 9]]

    def parts(self, m):
        """0 thumb, 1..4 fingers, 5 palm, 6 rest of the robot."""
        part = np.full(m.ngeom, -1)
        for g in range(m.ngeom):
            n = m.geom(g).name
            if self.env.robot_geoms[g]:
                part[g] = next((i for i, k in enumerate(("L_thumb", "L_index", "L_middle", "L_ring", "L_pinky", "L_palm")) if n.startswith(k)), 6)
        return part

    def geometry(self):
        e = self.env
        p, R = e.obj_pose()
        X = e.d.site_xmat[e.sites[0]].reshape(3, 3)
        r, axis = X.T @ (p + 0.105 * R[:, 2] - e.d.site_xpos[e.sites[0]]), X.T @ R[:, 2]
        touch = np.zeros(7, bool)
        for _, k in self.contacts():
            touch[k] = True
        closed = float(np.clip(e.d.qpos[self.fingers] / self.CLOSED, 0, 1).mean())
        return p, R, r, axis, touch, closed

    def potential(self):
        e, w = self.env, self.w
        p, R, r, axis, touch, closed = self.geometry()
        h, margin, tilt = p[2] - e.desk_z, e.footprint_margin(), np.arccos(min(R[2, 2], 1.0))
        if margin > -0.001 and h < 0.008 and R[2, 2] > 0.985:
            free = not e.touching_robot()
            away = np.clip((np.hypot(r[0], r[2] - 0.018) - 0.053) / 0.03, 0, 1)
            return (w["reach"] + w["grasp"] + w["lift"] + w["move"] + w["place"] + w["release"]
                    * (0.2 * (1 - closed) + 0.15 * (1 - closed) * away + 0.25 * free + 0.4 * min(e.stats["ok_steps"] / 15, 1))), 6 if free else 5
        value, inside = approach_bottle(r, np.arccos(np.clip(-axis[1], -1, 1)))
        fingers = int(touch[1:5].sum())
        if not inside:
            return w["reach"] * value * (1 - 0.5 * closed), 0      # arrive with an open hand
        phi = w["reach"] * value
        if not (touch[0] and fingers >= 2):
            return phi + w["grasp"] * (0.4 * closed + 0.2 * touch[0] + 0.1 * min(fingers, 2)), 1
        over, up = margin > 0, np.clip((h - 0.004) / 0.05, 0, 1)
        phi += w["grasp"] + w["lift"] * (1.0 if over else up)
        d = np.linalg.norm(p[:2] - e.params["tray"])
        phi += w["move"] * (1.0 if over else np.clip((h - 0.008) / 0.02, 0, 1) * max(0.0, 1 - np.tanh(4 * d) / np.tanh(1.2)))
        if over:
            return phi + w["place"] * (1 - up) * max(0.0, 1 - tilt / 0.35), 4 if h > 0.008 else 5
        return phi, 3 if h > 0.03 else 2

    def privileged(self, obs_n):
        e = self.env
        p, R, r, axis, touch, closed = self.geometry()
        q, v = e.params, e.d.joint("bottle_free").qvel
        x = np.r_[r * 5, axis, (p - [*q["tray"], e.desk_z]) * 5, R[:, 2], v[:3] * 2, v[3:] / 5, touch[0], touch[1:5].sum() / 4, touch[5], closed,
                  e.footprint_margin() * 5, e.stats["ok_steps"] / 15, e.t / e.max_time, e.touching_robot(), self.phi / 10,
                  q["mass"] * 4 - 1, q["friction"] - 0.8, q["latency"] * 20]
        return np.r_[obs_n, np.clip(x, -8, 8)].astype(np.float32)


TASKS = {"box": BoxTask, "bottle": BottleTask}


def rest_output(env):
    """Network output that keeps both arms still and both hands open."""
    mid, half = (env.act_lo + env.act_hi) / 2, (env.act_hi - env.act_lo) / 2
    return np.r_[np.zeros(14), (np.r_[HAND_OPEN, 1.0, 0.5] - mid[14:]) / half[14:]].astype(np.float32)


POLICY_DT = POLICY_EVERY * PHYS
