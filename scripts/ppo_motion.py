"""How gently does PPO move? 100 development seeds; the imitation numbers of the same seeds come from results/imitation_reference.json. ppo_motion.py [box|bottle] writes results/ppo_[bottle_]motion.json"""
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

OBJ = sys.argv[1] if len(sys.argv) > 1 else "box"
POLICIES = {"ppo": f"checkpoints/ppo_{OBJ}.onnx"}
START = {"box": 700000, "bottle": 600000}[OBJ]


def episode(a):
    name, seed, obj = a
    env, pol = PickPlaceEnv(), PolicyRunner.load(ROOT / POLICIES[name])
    env.safety.obs_mean, env.safety.obs_std = pol.n["obs_mean"], pol.n["obs_std"]
    obs = env.reset(seed, obj)
    body, grip, f = env.obj_body[obj], env.sites[obj == "box"], np.zeros(6)
    s = dict(force=0.0, tilt=0.0, speed=0.0, clamp_left=0, clamp_right=0)
    last = [env.d.site_xpos[grip].copy()]

    def watch(e):
        total = 0.0
        for i, c in enumerate(e.d.contact[:e.d.ncon]):
            b = e.m.geom_bodyid[c.geom]
            if body in b and (e.robot_geoms[c.geom1] or e.robot_geoms[c.geom2]):
                mujoco.mj_contactForce(e.m, e.d, i, f)
                total = max(total, np.linalg.norm(f[:3]))
        s["force"] = max(s["force"], float(total))
        s["tilt"] = max(s["tilt"], float(np.degrees(np.arccos(min(1, e.obj_pose()[1][2, 2])))))
        p = e.d.site_xpos[grip]
        s["speed"] = max(s["speed"], float(np.linalg.norm(p - last[0]) * 600))
        last[0] = p.copy()

    env.on_physics = watch
    step = env.safety.step

    def counted(target, dt):
        old = env.safety.cmd.copy()
        n = env.safety.counts["workspace"]
        new = step(target, dt)
        if env.safety.counts["workspace"] > n:
            for side, k in (("left", 0), ("right", 7)):
                s["clamp_" + side] += int(np.array_equal(new[k:k + 7], old[k:k + 7]))
        return new

    env.safety.step = counted
    arm = slice(7, 14) if obj == "box" else slice(0, 7)
    prev, jerk = env.action[arm].copy(), []
    while not env.done():
        act = pol.act(obs)
        env.safety.check_policy(act, obs)
        if env.safety.stopped:
            act = np.r_[env.safety.cmd[:14], env.safety.hand_open, 1.0, 0.5]
        jerk.append(np.abs(act[arm] - prev).mean())
        prev = act[arm].copy()
        obs = env.step(act)
    return name, dict(s, ok=bool(env.success()), change=float(np.mean(jerk)))


if __name__ == "__main__":
    with get_context("spawn").Pool(7) as pool:
        rows = pool.map(episode, [(n, START + i, OBJ) for n in POLICIES for i in range(100)], chunksize=2)
    out = {}
    for n in POLICIES:
        r = [x for k, x in rows if k == n]
        ok = [x for x in r if x["ok"]]
        q = lambda k, rr: [round(float(np.percentile([x[k] for x in rr], p)), 4) for p in (50, 95, 100)] if rr else None
        out[n] = dict(success=len(ok), n=len(r), **{k + "_successes_p50_p95_max": q(k, ok) for k in ("force", "tilt", "speed", "change")},
                      clamp_left_mean=float(np.mean([x["clamp_left"] for x in r])), clamp_right_mean=float(np.mean([x["clamp_right"] for x in r])))
    out["imitation"] = json.loads((ROOT / "results/imitation_reference.json").read_text())["motion"][OBJ]
    (ROOT / f"results/ppo_{'' if OBJ == 'box' else OBJ + '_'}motion.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
