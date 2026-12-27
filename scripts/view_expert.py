"""Watch the scripted expert (the teacher of the imitation policy) in the MuJoCo window: python scripts/view_expert.py [episodes] [box|bottle]"""
import sys
import time
from pathlib import Path

import mujoco.viewer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from x2pp.env.sim import PickPlaceEnv
from x2pp.expert.scripted import Expert

n, only = int(sys.argv[1]) if len(sys.argv) > 1 else 4, sys.argv[2:]
env = PickPlaceEnv()
with mujoco.viewer.launch_passive(env.m, env.d, show_left_ui=False, show_right_ui=False) as v:
    v.cam.lookat[:], v.cam.distance, v.cam.azimuth, v.cam.elevation = [0.38, -0.08, env.desk_z + .08], 1.1, 215, -28

    def draw(e):
        if e.n % 20 == 0:
            v.sync()
            time.sleep(max(0.0, t0 + e.t - time.monotonic()))

    for k in range(n):
        obj = only[0] if only else ("box", "bottle")[k % 2]
        with v.lock():
            env.on_physics = None
            env.reset(20_000_000 + k, obj)
        env.on_physics, ex, act, t0 = draw, Expert(env), env.action, time.monotonic()
        while v.is_running() and not env.done():
            act = ex.act(act)
            env.step(act)
        print(obj, "success" if env.success() else "failure", f"after {env.t:.1f} s", flush=True)
        time.sleep(1)
time.sleep(1.5)
