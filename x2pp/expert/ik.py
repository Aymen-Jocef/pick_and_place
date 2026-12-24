"""Damped least squares IK for one 7-DoF arm, with joint limits and a null-space posture task.

Each iteration solves  dq = J^T (J J^T + l^2 I)^-1 e  +  N k (q_rest - q), then clips to the joint limits.
Joints that sit on a limit and want to go further are removed from the Jacobian and the step is recomputed.
"""
import mujoco
import numpy as np

from x2pp.names import LEFT_ARM, RIGHT_ARM

# posture branches found by scripts/find_posture.py
REST = {"left": np.array([-0.40, 0.30, -0.24, -1.27, 0.40, 0.16, -0.46]),
        "right": np.array([-0.30, -0.40, 0.40, -1.70, -0.90, 0.0, 0.0])}


def rot_err(R_target, R):
    """World-frame rotation vector that brings R to R_target."""
    q, v = np.zeros(4), np.zeros(3)
    mujoco.mju_mat2Quat(q, (R_target @ R.T).flatten())
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


class ArmIK:
    def __init__(self, model, side, margin=0.03):
        self.m, self.d, self.side = model, mujoco.MjData(model), side
        names = LEFT_ARM if side == "left" else RIGHT_ARM
        self.site = model.site("palm_site" if side == "left" else "grip_site").id
        self.qadr = np.array([model.joint(n).qposadr[0] for n in names])
        self.dadr = np.array([model.joint(n).dofadr[0] for n in names])
        r = np.array([model.joint(n).range for n in names])
        self.lo, self.hi = r[:, 0] + margin, r[:, 1] - margin
        self.rest = REST[side]
        self.Jp, self.Jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))

    def fk(self, q):
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def solve(self, p, R, q0, iters=60, tol=(1e-3, 1e-2), w_rot=0.3, k_null=0.05, step=0.3):
        """Returns q, position error [m], rotation error [rad]."""
        q = np.clip(q0, self.lo, self.hi)
        for _ in range(iters):
            x, X = self.fk(q)
            ep, er = p - x, rot_err(R, X)
            if np.linalg.norm(ep) < tol[0] and np.linalg.norm(er) < tol[1]:
                break
            mujoco.mj_comPos(self.m, self.d)
            mujoco.mj_jacSite(self.m, self.d, self.Jp, self.Jr, self.site)
            J = np.vstack([self.Jp[:, self.dadr], w_rot * self.Jr[:, self.dadr]])
            e = np.concatenate([ep, w_rot * er])
            free = np.ones(7, bool)
            for _ in range(3):
                Jf = J * free
                inv = Jf.T @ np.linalg.inv(Jf @ Jf.T + 1e-4 * np.eye(6))
                dq = inv @ e + (np.eye(7) - inv @ Jf) @ (k_null * (self.rest - q) * free)
                bad = free & (((q <= self.lo + 1e-9) & (dq < 0)) | ((q >= self.hi - 1e-9) & (dq > 0)))
                if not bad.any():
                    break
                free &= ~bad
            q = np.clip(q + np.clip(dq * free, -step, step), self.lo, self.hi)
        x, X = self.fk(q)
        return q, np.linalg.norm(p - x), np.linalg.norm(rot_err(R, X))
