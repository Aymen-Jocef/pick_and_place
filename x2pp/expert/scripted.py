"""Scripted expert (privileged): state machine over Cartesian waypoints + IK. Used only to make demonstrations.

It is written as a function of the *current* state, so it can also take over from a policy (DAgger):
the reference pose is always re-derived from the last joint command.
"""
import numpy as np

from x2pp.env.sim import ACT_DIM, HAND_OPEN, canonical, rotvec
from x2pp.expert.grasps import BOTTLE_IN_PALM, BOX_IN_GRIP, left_rot, right_rot, site_pos
from x2pp.expert.ik import ArmIK, rot_err

HAND_CLOSED = np.array([0.0, 0.1, -0.80, 0.0, 1.45, 1.45, 0.0, 1.45, 0.0, 1.45])
PHASES = ["pregrasp", "approach", "close", "lift", "transfer", "lower", "open", "retreat", "end"]
DT = 1 / 30
TILT = {"bottle": 0.20, "box": 0.25}       # nose-down angle of the hand [rad]
FLIP = -1                                 # roll of the gripper, see results/reachability


class Expert:
    def __init__(self, env, speed=1.0):
        self.env, self.speed = env, speed
        self.iks = {"bottle": ArmIK(env.m, "left"), "box": ArmIK(env.m, "right")}
        self.reset()

    def reset(self, speed=None):
        self.speed = speed or self.speed
        self.phase, self.count, self.v, self.w = 0, 0, 0.0, 0.0
        self.rel = self.grasp_psi = self.q_goal = None
        self.grip = 0.0             # closing amount 0..1

    # --- waypoints --------------------------------------------------------------------------------------------------
    def grasp_pose(self):
        """Site pose at the grasp, and unit vector along which the hand approaches."""
        p, R = self.env.obj_pose()
        if self.env.obj == "bottle":
            # turn the fingers inwards when the bottle is close to the body midline
            psi = np.clip(-0.35 - 2.0 * (0.20 - p[1]), -0.7, -0.15)
            Rs = left_rot(psi, TILT["bottle"])
            return site_pos(p + R[:, 2] * 0.105, Rs, BOTTLE_IN_PALM), Rs, Rs[:, 0]
        yaw = np.arctan2(canonical(R, "box")[1, 0], canonical(R, "box")[0, 0])
        if self.grasp_psi is None:      # the face reachable by the right hand
            self.grasp_psi = 0.44
        psi = self.grasp_psi + (yaw - self.grasp_psi + np.pi / 4) % (np.pi / 2) - np.pi / 4
        Rs = right_rot(psi, TILT["box"], FLIP)
        return site_pos(p + np.array([0, 0, 0.052]), Rs, BOX_IN_GRIP), Rs, np.array([0, 0, -1.0])     # from above

    def place_pose(self, dz):
        """Site pose that puts the grasped object at its place in the tray, dz above the tray floor."""
        env = self.env
        Rrel, prel = self.rel
        tray = env.params["tray"]
        if env.obj == "bottle":
            psi, goal = -0.7, np.array([tray[0] - 0.012, tray[1] + 0.006, env.desk_z + 0.004 + dz])
            Rsite = left_rot(psi, TILT["bottle"])
        else:
            psi, goal = 0.45, np.array([*(tray + 0.012 * env.tray_R[:, 0]), env.desk_z + 0.004 + dz])
            Rsite = right_rot(psi, TILT["box"], FLIP)
        Robj = Rsite @ Rrel.T
        # keep the object vertical, whatever its orientation in the hand
        axis = np.cross(Robj[:, 2], [0, 0, 1])
        n = np.linalg.norm(axis)
        if n > 1e-6:
            Robj = rotvec(axis / n * np.arcsin(min(n, 1.0))) @ Robj
        return goal + Robj @ prel, Robj @ Rrel

    # --- one step ---------------------------------------------------------------------------------------------------
    def shadow(self):
        """Update the phase while another controller drives the robot."""
        self._advance(*self._site())

    def _site(self):
        i = 0 if self.env.obj == "bottle" else 1
        return self.env.d.site_xpos[self.env.sites[i]].copy(), self.env.d.site_xmat[self.env.sites[i]].reshape(3, 3).copy()

    def _held(self):
        p, _ = self.env.obj_pose()
        return p[2] > self.env.desk_z + 0.02 and self.env.touching_robot()

    def _goal(self):
        ph = PHASES[self.phase]
        if ph in ("pregrasp", "approach", "close"):
            p, R, a = self.grasp_pose()
            return (p - a * (0.075 if self.env.obj == "bottle" else 0.09) if ph == "pregrasp" else p), R
        if ph == "lift":
            p, R = self.lift_from
            return p + np.array([0, 0, 0.07]), R
        if ph == "transfer":
            return self.place_pose(0.055)
        if ph in ("lower", "open"):
            return self.place_pose(0.0) if ph == "lower" else self.open_at
        p, R = self.open_at
        if self.env.obj == "bottle":
            return p - R[:, 0] * 0.10 + np.array([0, 0, 0.01]), R
        return p + np.array([-0.03, -0.02, 0.10]), R         # up: straight back would push the wrist into the torso

    def _next(self):
        self.phase, self.count = self.phase + 1, 0
        ph = PHASES[self.phase]
        x, X = self._site()
        if ph == "lift":
            p, R = self.env.obj_pose()
            self.rel = (R.T @ X, R.T @ (x - p))
            self.lift_from = (x, X)
        if ph == "open":
            self.open_at = (x, X)

    def _advance(self, x, X):
        ph, env = PHASES[self.phase], self.env
        p, _ = env.obj_pose()
        if ph in ("lift", "transfer", "lower") and self.count > 10 and not env.touching_robot() and not env.placed_now():
            if p[2] < env.desk_z + 0.02 and env.obj_pose()[1][2, 2] > 0.98:     # lost, but still standing: retry
                self.reset()
                return
        self.count += 1
        if ph == "end":
            return
        g, G = self._goal()
        ep, er = np.linalg.norm(g - x), np.linalg.norm(rot_err(G, X))
        if ph == "pregrasp" and ep < 0.018 and er < 0.12:
            self._next()
        elif ph == "approach" and ((ep < 0.008 and er < 0.08) or self.count > 60):
            self._next()
        elif ph == "close":
            closed = (env.d.qpos[env.hand_q][[4, 5, 7]].min() > 0.35) if env.obj == "bottle" else (env.d.qpos[env.jaw_q] > -0.8)
            if self.count > 22 and closed:
                self._next()
        elif ph == "lift" and x[2] - self.lift_from[0][2] > 0.055:
            self._next()
        elif ph == "transfer" and ep < 0.015 and er < 0.12:
            self._next()
        elif ph == "lower" and ((ep < 0.006) or (self.count > 25 and p[2] < env.desk_z + 0.0045)):
            self._next()
        elif ph == "open" and self.count > (14 if env.obj == "bottle" else 24):
            self._next()
        elif ph == "retreat" and ep < 0.02:
            self._next()

    def act(self, last_action):
        """Clean expert action for the current state; last_action is the previous 26-dim command."""
        env = self.env
        self._advance(*self._site())
        ph, side = PHASES[self.phase], 0 if env.obj == "bottle" else 1
        ik = self.iks[env.obj]
        q = last_action[7 * side:7 * side + 7]
        ref, Ref = ik.fk(q)
        if ph in ("close", "open", "end"):
            q_new, self.v, self.w = q, 0.0, 0.0
        elif ph == "pregrasp":          # joint space: large motion in free space, no local minima
            g, G = self._goal()
            if self.q_goal is None:
                self.q_goal = ik.rest
            self.q_goal, *_ = ik.solve(g, G, self.q_goal, iters=25)
            dq = self.q_goal - q
            n = np.abs(dq).max()
            self.w = min(self.w + 4.0 * DT, 1.3 * self.speed, 5.0 * n + 0.02)
            q_new, self.v = q + dq * min(self.w * DT / max(n, 1e-9), 1.0), 0.05
        else:
            g, G = self._goal()
            vmax = self.speed * {"pregrasp": .40, "approach": .20, "lift": .22, "transfer": .30, "lower": .12, "retreat": .30}[ph]
            dp, dr = g - ref, rot_err(G, Ref)
            n, a = np.linalg.norm(dp), np.linalg.norm(dr)
            self.v = min(self.v + 1.2 * DT, vmax, 5.0 * n + 0.01)
            self.w = min(self.w + 6.0 * DT, 2.0 * self.speed, 5.0 * a + 0.03)
            f, h = min(self.v * DT / max(n, 1e-9), 1.0), min(self.w * DT / max(a, 1e-9), 1.0)
            q_new, *_ = ik.solve(ref + f * dp, rotvec(h * dr) @ Ref, q, iters=4, tol=(3e-4, 3e-3), step=0.06)
        holding = ph in ("close", "lift", "transfer", "lower")
        out = np.empty(ACT_DIM)
        out[:14] = env.home
        out[7 * side:7 * side + 7] = q_new
        out[14:24], out[24], out[25] = HAND_OPEN, 1.0, 0.5
        up, down = (0.08, 0.15) if env.obj == "bottle" else (0.05, 0.05)       # OmniPicker: 0.7 s to open or close
        self.grip = np.clip(self.grip + (up if holding else -down), 0, 1)
        if env.obj == "bottle":
            out[14:24] = HAND_OPEN + self.grip * (HAND_CLOSED - HAND_OPEN)
        else:
            out[24], out[25] = 1 - self.grip, 0.7 if holding else 0.5
        return out
