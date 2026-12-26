"""Watch the policy in the MuJoCo window, in real time. Close the window to stop.

    python scripts/view.py                              # endless new episodes, bottle and box in turn
    python scripts/view.py --object box --seed 2100059  # replay one evaluation episode, here a failure
"""
import argparse
import sys
import time
from pathlib import Path

import mujoco.viewer
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from x2pp.env.sim import OBJECTS, PickPlaceEnv
from x2pp.eval.evaluate import classify
from x2pp.policy.runner import PolicyRunner

ap = argparse.ArgumentParser()
ap.add_argument("--policy", default=str(ROOT / "checkpoints/ppo_both.onnx"))
ap.add_argument("--object", choices=OBJECTS)
ap.add_argument("--seed", type=int, help="replay this seed (evaluation: bottle 2000000+, box 2100000+)")
ap.add_argument("--episodes", type=int, default=0, help="0 = until the window is closed")
ap.add_argument("--speed", type=float, default=1.0, help="0.5 = slow motion")
a = ap.parse_args()

env, pol = PickPlaceEnv(), PolicyRunner.load(a.policy)
env.safety.obs_mean, env.safety.obs_std = pol.n["obs_mean"], pol.n["obs_std"]
rng = np.random.default_rng()
with mujoco.viewer.launch_passive(env.m, env.d, show_left_ui=False, show_right_ui=False) as v:
    v.cam.lookat[:], v.cam.distance, v.cam.azimuth, v.cam.elevation = [0.35, 0, env.desk_z + .1], 1.7, 215, -22

    def draw(e):
        if e.n % 20 == 0:       # 30 frames per second; skip frames when late, to stay in real time
            wait = t0 + e.t / a.speed - time.monotonic()
            if wait > -0.03 or e.n % 120 == 0:
                v.sync()
                time.sleep(max(0.0, t0 + e.t / a.speed - time.monotonic()))

    env.on_physics = draw
    k = 0
    while v.is_running() and (a.episodes == 0 or k < a.episodes):
        obj = a.object or OBJECTS[k % 2]
        seed = a.seed if a.seed is not None else int(rng.integers(10_000_000, 20_000_000))
        with v.lock():
            obs = env.reset(seed, obj)
        pol.reset()
        lifted, t0 = False, time.monotonic()
        while v.is_running() and not env.done():
            act = pol.act(obs)
            env.safety.check_policy(act, obs)
            if env.safety.stopped:
                act = np.r_[env.safety.cmd[:14], env.safety.hand_open, 1.0, 0.5]
            obs = env.step(act)
            lifted |= env.obj_pose()[0][2] > env.desk_z + 0.03
        if env.done():
            print(f"{obj} seed {seed}: {classify(env, lifted, env.obj_pose()[1][2, 2] < 0.85)} after {env.t:.1f} s ({time.monotonic() - t0:.1f} s real)", flush=True)
            time.sleep(1.5)
        k += 1
time.sleep(1.5)     # let the window thread finish; leaving earlier crashes in glfw
