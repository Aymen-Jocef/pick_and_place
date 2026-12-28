"""How does the object get into the tray? 100 development seeds, plus 2 s of waiting after the success. ppo_analysis.py [box|bottle]
The imitation numbers of the same seeds come from results/imitation_reference.json. Writes results/ppo_[bottle|box]_analysis.json"""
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

OBJ = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ("box", "bottle") else "bottle"
POLICIES = {"ppo": f"checkpoints/ppo_{OBJ}.onnx"}
STARTS = {"box": 700000, "bottle": 600000}


def episode(a):
    name, seed, obj = a
    env, pol = PickPlaceEnv(), PolicyRunner.load(ROOT / POLICIES.get(name, name))
    env.safety.obs_mean, env.safety.obs_std = pol.n["obs_mean"], pol.n["obs_std"]
    obs = env.reset(seed, obj)
    unused = env.arm_q[7:] if obj == "bottle" else env.arm_q[:7]
    body, f, log, home = env.obj_body[obj], np.zeros(6), [], env.d.qpos[unused].copy()
    idle, grip = [0.0], []
    finger = np.array([1 if env.m.geom(g).name.endswith("_narrow") else 2 if env.m.geom(g).name.endswith("_wide") else 0 for g in range(env.m.ngeom)])

    def watch(e):
        force, depth, palm_side, fingers = 0.0, 0.0, False, 0
        for i, c in enumerate(e.d.contact[:e.d.ncon]):
            b = e.m.geom_bodyid[c.geom]
            if body in b and (e.robot_geoms[c.geom1] or e.robot_geoms[c.geom2]):
                mujoco.mj_contactForce(e.m, e.d, i, f)
                force, depth, palm_side = max(force, float(np.linalg.norm(f[:3]))), max(depth, -c.dist), True
                fingers |= int(finger[c.geom1] | finger[c.geom2])
        p, R = e.obj_pose()
        v = e.d.joint(obj + "_free").qvel
        log.append((e.t, force, depth, palm_side, p[2] - e.desk_z, np.degrees(np.arccos(min(1, R[2, 2]))), np.linalg.norm(v[:3]), v[2], e.footprint_margin()))
        jaw = R.T @ e.d.site_xmat[e.sites[1]].reshape(3, 3)[:, 1]          # closing direction of the gripper, seen from the box
        grip.append((fingers == 3, np.degrees(np.arccos(min(np.abs(jaw[:2]).max(), 1.0)))))
        idle[0] = max(idle[0], float(np.abs(e.d.qpos[unused] - home).max()))

    env.on_physics = watch
    while not env.done():
        act = pol.act(obs)
        env.safety.check_policy(act, obs)
        if env.safety.stopped:
            act = np.r_[env.safety.cmd[:14], env.safety.hand_open, 1.0, 0.5]
        obs = env.step(act)
    ok, n = env.success(), len(log)
    again = False
    for _ in range(60):                     # the policy keeps running for 2 s: does the object stay where it is?
        obs = env.step(pol.act(obs))
        again |= bool(env.touching_robot())
    t, force, depth, touch, h, tilt, speed, vz, margin = np.array(log)[:n].T
    first, last = np.argmax(touch > 0), n - 1 - np.argmax(touch[::-1] > 0)
    air = h > 0.008
    lift, land = np.argmax(air), n - 1 - np.argmax(air[::-1])
    peak = np.argmax(force)
    held = np.array(grip, float)[:n][lift:land + 1]
    box_only = dict(both_fingers=float(held[:, 0].mean()), grip_angle_deg=float(np.median(held[:, 1]))) if obj == "box" else {}
    return name, dict(ok=bool(ok), stays=bool(env.placed_now()), stands=bool(env.obj_pose()[1][2, 2] > .985 and env.footprint_margin() > -0.001), touched_again=bool(ok and again),
                      first_touch=t[first], lift=t[lift], land=t[land], last_touch=t[last],
                      height_mm=1000 * h.max(), free_flight=float(np.mean(touch[lift:land + 1] == 0)), drop_height_mm=float(1000 * h[last]),
                      landing_speed=float(-vz[max(0, land - 12):land + 24].min()), touch_speed=float(speed[first:lift + 1].max()),
                      peak_force=float(force[peak]), peak_when="before lift" if peak < lift else "carrying" if peak <= land else "in tray",
                      peak_tilt_when="before lift" if np.argmax(tilt) < lift else "carrying" if np.argmax(tilt) <= land else "in tray",
                      penetration_mm=float(1000 * depth.max()), unused_arm_rad=idle[0], **box_only)


def summarise(r):
    return {k: {w: sum(x[k] == w for x in r) for w in ("before lift", "carrying", "in tray")} if "when" in k else
            sum(x[k] for x in r) if isinstance(r[0][k], bool) else [round(float(q), 3) for q in np.percentile([x[k] for x in r], (50, 95, 100))] for k in r[0]}


if __name__ == "__main__":
    with get_context("spawn").Pool(7) as pool:
        out = dict(ppo=summarise([r for _, r in pool.map(episode, [("ppo", STARTS[OBJ] + i, OBJ) for i in range(100)], chunksize=2)]))
    out["imitation"] = json.loads((ROOT / "results/imitation_reference.json").read_text())[OBJ + "_analysis"]
    (ROOT / f"results/ppo_{OBJ}_analysis.json").write_text(json.dumps(out, indent=1))
    for k in out["ppo"]:
        print(f"{k:18s} {out['ppo'][k]}   |   {out['imitation'][k]}")
