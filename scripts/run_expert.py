"""Expert success rate. python scripts/run_expert.py [--rand] [-n 20] [--start 0]"""
import argparse
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def run(a):
    seed, obj, rand = a
    from x2pp.env.sim import PickPlaceEnv
    from x2pp.expert.scripted import PHASES, Expert
    env = PickPlaceEnv(randomise=rand)
    env.reset(seed, obj)
    ex = Expert(env)
    act = env.action
    while not env.done():
        act = ex.act(act)
        env.step(act)
    p, R = env.obj_pose()
    pr = env.params
    return dict(obj=obj, seed=seed, ok=env.success(), phase=PHASES[ex.phase], t=env.t, maxz=env.stats["max_obj_z"], up=R[2, 2],
                margin=env.footprint_margin(), sat=env.safety.counts, tag=env.stats["tag_seen"] / max(env.stats["tag_total"], 1),
                xy=pr["xy"].round(3).tolist(), yaw=round(float(np.rad2deg(pr["yaw"]))), mass=round(pr["mass"], 2), mu=round(pr["friction"], 2),
                peak=env.stats["peak_torque"].max())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rand", action="store_true")
    ap.add_argument("-n", type=int, default=20)
    ap.add_argument("--start", type=int, default=0)
    a = ap.parse_args()
    with Pool(7) as pool:
        res = pool.map(run, [(a.start + i, o, a.rand) for o in ("bottle", "box") for i in range(a.n)], chunksize=1)
    for o in ("bottle", "box"):
        r = [x for x in res if x["obj"] == o]
        print(f"{o}: {sum(x['ok'] for x in r)}/{len(r)}  mean time {np.mean([x['t'] for x in r]):.1f} s  "
              f"tag visible {np.mean([x['tag'] for x in r]):.2f}  failures by phase {dict(Counter(x['phase'] for x in r if not x['ok']))}")
        for x in [x for x in r if not x["ok"]][:8]:
            print("   ", {k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v) for k, v in x.items() if k not in ("obj", "ok")})
