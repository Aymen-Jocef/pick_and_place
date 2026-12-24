"""Safety layer between policy and actuators. It has no simulator dependency except the kinematics callback.

Per 50 Hz command: joint limits, velocity clamp, hand workspace box. Supervision: if the policy output is not finite,
jumps repeatedly, or the observation is far outside the training range, the filter latches a stop:
the arms hold their last command and the gripper and hand open.
"""
import numpy as np


class SafetyFilter:
    def __init__(self, cfg, lo, hi, hand_fk, hand_open, obs_mean=None, obs_std=None):
        """lo, hi: limits of the 26 actions. hand_fk(q14) -> (left palm xyz, right grip xyz)."""
        self.c, self.lo, self.hi, self.fk = cfg, np.asarray(lo, float), np.asarray(hi, float), hand_fk
        self.hand_open = np.asarray(hand_open, float)
        self.vmax = np.r_[np.full(14, cfg["arm_velocity"]), np.full(10, cfg["hand_velocity"]),
                          cfg["gripper_velocity"], 1e6]
        self.obs_mean, self.obs_std = obs_mean, obs_std
        w = cfg["workspace"]
        self.box = [(np.array(w[s]["low"]), np.array(w[s]["high"])) for s in ("left", "right")]
        self.reset(None)

    def reset(self, cmd):
        self.cmd = None if cmd is None else np.array(cmd, float)
        self.stopped, self.reason, self.bad = False, "", 0
        self.counts = dict(velocity=0, limit=0, workspace=0)

    def stop(self, reason):
        if not self.stopped:
            self.stopped, self.reason = True, reason

    def check_policy(self, raw_action, obs=None):
        """Called once per policy step (30 Hz) with the raw output."""
        if not np.all(np.isfinite(raw_action)) or (obs is not None and not np.all(np.isfinite(obs))):
            return self.stop("non-finite value")
        far = np.abs(raw_action[:14] - self.cmd[:14]).max() > self.c["jump_arm"]
        if obs is not None and self.obs_mean is not None:
            far |= np.abs((obs - self.obs_mean) / self.obs_std).max() > self.c["obs_sigma"]
        self.bad = self.bad + 1 if far else 0
        if self.bad >= self.c["jump_count"]:
            self.stop("policy out of range")

    def step(self, target, dt):
        """Called for each command (50 Hz). Returns the command that may be sent."""
        if self.stopped or not np.all(np.isfinite(target)):
            self.stop("non-finite value")
            target = np.r_[self.cmd[:14], self.hand_open, 1.0, 0.5]
        t = np.clip(target, self.lo, self.hi)
        self.counts["limit"] += int(np.any(np.abs(t - target) > 1e-3))
        d = np.clip(t - self.cmd, -self.vmax * dt, self.vmax * dt)
        self.counts["velocity"] += int(np.any(np.abs(t - self.cmd - d)[:14] > 1e-6))
        new = self.cmd + d
        for i, (pos_new, pos_old) in enumerate(zip(self.fk(new[:14]), self.fk(self.cmd[:14]))):
            lo, hi = self.box[i]
            out_new, out_old = (np.maximum(np.maximum(lo - p, p - hi), 0).sum() for p in (pos_new, pos_old))
            if out_new > 1e-9 and out_new >= out_old:       # leaving the box: this arm keeps its last command
                new[7 * i:7 * i + 7] = self.cmd[7 * i:7 * i + 7]
                self.counts["workspace"] += 1
        self.cmd = new
        return new.copy()
