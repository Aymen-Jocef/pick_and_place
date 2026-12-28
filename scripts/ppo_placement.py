"""How far from the trained area does the policy still work? Objects start up to 12 cm from the centre (trained: 6), the box is turned by up to
60 degrees (trained: 30); everything else stays randomised as usual. Writes results/ppo_placement.json"""
import json
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
POLICY, OUT = ROOT / "checkpoints/ppo_both.onnx", ROOT / "results/ppo_placement.json"
CASES = {"position": dict(object_xy=.12), "rotation": dict(box_yaw_deg=60)}


def run(a):
    case, seed, obj = a
    from x2pp.env.sim import PickPlaceEnv, load_cfg
    from x2pp.eval import evaluate as E
    from x2pp.policy.runner import PolicyRunner
    if "pol" not in E._W:
        E._W["pol"] = PolicyRunner.load(POLICY)
    if case not in E._W:
        E._W[case] = PickPlaceEnv(rand_cfg={**load_cfg("randomisation"), **CASES[case]})
    env, n = E._W[case], E._W["pol"].n
    E._W["env"], env.safety.obs_mean, env.safety.obs_std = env, n["obs_mean"], n["obs_std"]
    r, sc = E.episode((seed, obj)), env.cfg["scene"]
    away = np.abs(np.array(r["xy"]) - sc[obj + "_zone"]).max() * 100 if case == "position" else abs(np.degrees(r["yaw"]) - sc["box_yaw_deg"])
    return case, obj, bool(r["ok"]), float(away)


if __name__ == "__main__":
    jobs = [("position", 8_000_000 + i, o) for o in ("bottle", "box") for i in range(240)] + [("rotation", 8_100_000 + i, "box") for i in range(120)]
    with get_context("spawn").Pool(7) as p:
        res = p.map(run, jobs, chunksize=4)
    out = {}
    for case, obj, edges, unit in (("position", "bottle", (0, 6, 8, 10, 12), "cm"), ("position", "box", (0, 6, 8, 10, 12), "cm"), ("rotation", "box", (0, 30, 40, 50, 60), "deg")):
        r = [x for x in res if x[:2] == (case, obj)]
        bins = {f"{a} to {b} {unit}": [x[2] for x in r if a <= x[3] < b] for a, b in zip(edges, edges[1:])}
        out[f"{obj} {case}"] = {k: f"{sum(v)}/{len(v)}" for k, v in bins.items()}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
