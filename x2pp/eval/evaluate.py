"""Closed-loop evaluation of a policy (deployable observations only) with failure analysis.

    python -m x2pp.eval.evaluate --policy checkpoints/final.onnx -n 100 --out results/final.json
"""
import argparse
import json
import time
from collections import Counter
from multiprocessing import get_context

import numpy as np

_W = {}


def init(policy, randomise, kw):
    import os
    os.environ["OMP_NUM_THREADS"] = "1"
    from x2pp.env.sim import PickPlaceEnv
    from x2pp.policy.runner import PolicyRunner
    if not policy.endswith(".onnx"):
        import torch
        torch.set_num_threads(1)
    _W["env"], _W["pol"] = PickPlaceEnv(randomise=randomise), PolicyRunner.load(policy, **kw)
    n = _W["pol"].n
    _W["env"].safety.obs_mean, _W["env"].safety.obs_std = n["obs_mean"], n["obs_std"]


def classify(env, lifted, tipped):
    if env.success():
        return "success"
    if env.fell():
        return "fell off desk"
    if env.safety.stopped:
        return "safety stop"
    if tipped:
        return "knocked over"
    p, _ = env.obj_pose()
    if not lifted:
        return "missed grasp"
    if env.touching_robot():
        return "timeout (still in hand)"
    return "slip / dropped" if env.footprint_margin() < -0.06 else "outside tray"


def episode(a):
    seed, obj = a
    env, pol = _W["env"], _W["pol"]
    obs = env.reset(seed, obj)
    pol.reset()
    inf, lifted = [], False
    while not env.done():
        t = time.perf_counter()
        act = pol.act(obs)
        inf.append(time.perf_counter() - t)
        env.safety.check_policy(act, obs)
        if env.safety.stopped:
            act = np.r_[env.safety.cmd[:14], env.safety.hand_open, 1.0, 0.5]
        obs = env.step(act)
        lifted |= env.obj_pose()[0][2] > env.desk_z + 0.03
    p, R = env.obj_pose()
    s, q = env.stats, env.params
    kind = classify(env, lifted, R[2, 2] < 0.85)
    return dict(obj=obj, seed=seed, ok=env.success(), kind=kind, time=env.t, margin=env.footprint_margin(),
                place_err=float(np.linalg.norm(p[:2] - q["tray"])), peak_torque=s["peak_torque"].tolist(), reach=s["max_reach"],
                tag=s["tag_seen"] / max(s["tag_total"], 1), inf_ms=1e3 * float(np.median(inf)), safety=dict(env.safety.counts),
                stop=env.safety.reason, mass=float(q["mass"]), friction=float(q["friction"]), xy=q["xy"].tolist(), yaw=float(q["yaw"]))


def evaluate(policy, n=100, start=2_000_000, randomise=True, workers=7, objects=("bottle", "box"), **kw):
    with get_context("spawn").Pool(workers, init, (policy, randomise, kw)) as pool:
        return pool.map(episode, [(start + k * 100_000 + i, o) for k, o in enumerate(objects) for i in range(n)], chunksize=2)


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def report(res):
    out = {}
    for o in sorted({r["obj"] for r in res}):
        r = [x for x in res if x["obj"] == o]
        good = [x for x in r if x["ok"]]
        k, n = len(good), len(r)
        lo, hi = wilson(k, n)
        pt = np.array([x["peak_torque"] for x in r]).max(0).round(1)
        out[o] = dict(success=k, n=n, ci95=[round(lo, 3), round(hi, 3)], outcomes=dict(Counter(x["kind"] for x in r)),
                      mean_time_s=round(float(np.mean([x["time"] for x in good])), 2) if good else None,
                      place_error_mm=round(1e3 * float(np.mean([x["place_err"] for x in good])), 1) if good else None,
                      tray_margin_mm=round(1e3 * float(np.mean([x["margin"] for x in good])), 1) if good else None,
                      peak_torque_active_Nm=pt[:7].tolist() if o == "bottle" else pt[7:].tolist(),
                      max_payload_kg=round(max([x["mass"] for x in good], default=0), 3), max_reach_m=round(max(x["reach"] for x in r), 3),
                      safety_stops=sum(bool(x["stop"]) for x in r), velocity_clamps_per_episode=round(np.mean([x["safety"]["velocity"] for x in r]), 1),
                      workspace_clamps=sum(x["safety"]["workspace"] > 0 for x in r), tag_visible=round(float(np.mean([x["tag"] for x in r])), 3),
                      inference_ms=round(float(np.median([x["inf_ms"] for x in r])), 3))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("-n", type=int, default=100)
    ap.add_argument("--start", type=int, default=2_000_000)
    ap.add_argument("--out")
    ap.add_argument("--no-rand", action="store_true")
    ap.add_argument("--no-ensemble", action="store_true")
    a = ap.parse_args()
    res = evaluate(a.policy, a.n, a.start, not a.no_rand, ensemble=not a.no_ensemble)
    rep = report(res)
    print(json.dumps(rep, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(dict(policy=a.policy, start=a.start, summary=rep, episodes=res), f, indent=1)
