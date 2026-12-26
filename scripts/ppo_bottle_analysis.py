"""How does the bottle get into the tray? 100 development seeds, plus 2 s of waiting after the success.
The imitation numbers of the same seeds come from results/imitation_reference.json. Writes results/ppo_bottle_analysis.json"""
import json
import sys
from multiprocessing import get_context
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from x2pp.env.sim import PickPlaceEnv
from x2pp.policy.runner import PolicyRunner

POLICIES = {"ppo": "checkpoints/ppo_bottle.onnx"}


def episode(a):
    name, seed = a
    env, pol = PickPlaceEnv(), PolicyRunner.load(ROOT / POLICIES[name])
    env.safety.obs_mean, env.safety.obs_std = pol.n["obs_mean"], pol.n["obs_std"]
    obs = env.reset(seed, "bottle")
    body, f, log, home = env.obj_body["bottle"], np.zeros(6), [], env.d.qpos[env.arm_q[7:]].copy()
    right = [0.0]

    def watch(e):
        force, depth, palm_side = 0.0, 0.0, False
        for i, c in enumerate(e.d.contact[:e.d.ncon]):
            b = e.m.geom_bodyid[c.geom]
            if body in b and (e.robot_geoms[c.geom1] or e.robot_geoms[c.geom2]):
                mujoco.mj_contactForce(e.m, e.d, i, f)
                force, depth, palm_side = max(force, float(np.linalg.norm(f[:3]))), max(depth, -c.dist), True
        p, R = e.obj_pose()
        v = e.d.joint("bottle_free").qvel
        log.append((e.t, force, depth, palm_side, p[2] - e.desk_z, np.degrees(np.arccos(min(1, R[2, 2]))), np.linalg.norm(v[:3]), v[2], e.footprint_margin()))
        right[0] = max(right[0], float(np.abs(e.d.qpos[e.arm_q[7:]] - home).max()))

    env.on_physics = watch
    while not env.done():
        act = pol.act(obs)
        env.safety.check_policy(act, obs)
        if env.safety.stopped:
            act = np.r_[env.safety.cmd[:14], env.safety.hand_open, 1.0, 0.5]
        obs = env.step(act)
    ok, n = env.success(), len(log)
    for _ in range(60):                     # the policy keeps running for 2 s: does the bottle stay where it is?
        act = pol.act(obs)
        obs = env.step(act)
    t, force, depth, touch, h, tilt, speed, vz, margin = np.array(log)[:n].T
    first, last = np.argmax(touch > 0), n - 1 - np.argmax(touch[::-1] > 0)
    air = h > 0.008
    lift, land = np.argmax(air), n - 1 - np.argmax(air[::-1])
    peak = np.argmax(force)
    return name, dict(ok=bool(ok), stays=bool(env.placed_now()), stands=bool(env.obj_pose()[1][2, 2] > .985 and env.footprint_margin() > -0.001),
                      first_touch=t[first], lift=t[lift], land=t[land], last_touch=t[last],
                      height_mm=1000 * h.max(), free_flight=float(np.mean(touch[lift:land + 1] == 0)), drop_height_mm=float(1000 * h[last]),
                      landing_speed=float(-vz[max(0, land - 12):land + 24].min()), touch_speed=float(speed[first:lift + 1].max()),
                      peak_force=float(force[peak]), peak_when="before lift" if peak < lift else "carrying" if peak <= land else "in tray",
                      peak_tilt_when="before lift" if np.argmax(tilt) < lift else "carrying" if np.argmax(tilt) <= land else "in tray",
                      penetration_mm=float(1000 * depth.max()), right_arm_rad=right[0])


if __name__ == "__main__":
    with get_context("spawn").Pool(7) as pool:
        rows = pool.map(episode, [(n, 600000 + i) for n in POLICIES for i in range(100)], chunksize=2)
    out = {}
    for n in POLICIES:
        r = [x for k, x in rows if k == n]
        out[n] = {k: {w: sum(x[k] == w for x in r) for w in ("before lift", "carrying", "in tray")} if "when" in k else
                  sum(x[k] for x in r) if isinstance(r[0][k], bool) else [round(float(q), 3) for q in np.percentile([x[k] for x in r], (50, 95, 100))] for k in r[0]}
    out["imitation"] = json.loads((ROOT / "results/imitation_reference.json").read_text())["bottle_analysis"]
    (ROOT / "results/ppo_bottle_analysis.json").write_text(json.dumps(out, indent=1))
    for k in out["ppo"]:
        print(f"{k:18s} {out['ppo'][k]}   |   {out['imitation'][k]}")
