"""Two checks on the final policy: (1) contact audit (penetration, normal force), (2) conditions outside the training ranges."""
import json
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CASES = {"nominal ranges": {}, "camera error x2 (10 mm, 2 deg)": dict(camera_pos=.01, camera_rot_deg=2), "camera error x4 (20 mm, 4 deg)": dict(camera_pos=.02, camera_rot_deg=4),
         "latency 100 to 150 ms": dict(action_latency_s=[.10, .15]), "friction 0.25 to 0.4": dict(friction=[.25, .4]),
         "pose noise x3 (9 mm, 4.5 deg)": dict(pose_pos_std=.009, pose_rot_std_deg=4.5), "arm weight compensation 60 to 80 %": dict(gravity_comp=[.6, .8]),
         "actuator gains x0.5 to 0.7": dict(actuator_gain=[.5, .7])}


def run(a):
    case, obj, seed = a
    import mujoco
    from x2pp.env.sim import PickPlaceEnv, load_cfg
    from x2pp.eval import evaluate as E
    if case not in E._W:
        E._W[case] = PickPlaceEnv(rand_cfg={**load_cfg("randomisation"), **CASES[case]})
    if "pol" not in E._W:
        from x2pp.policy.runner import PolicyRunner
        E._W["pol"] = PolicyRunner.load(ROOT / "checkpoints/final.onnx")
    env = E._W["env"] = E._W[case]
    env.safety.obs_mean, env.safety.obs_std = E._W["pol"].n["obs_mean"], E._W["pol"].n["obs_std"]
    st, f6 = dict(pen=0.0, force=0.0), np.zeros(6)

    def audit(e):
        if e.n % 6:
            return
        b = e.obj_body[e.obj]
        for i in range(e.d.ncon):
            c = e.d.contact[i]
            g = c.geom
            if b in e.m.geom_bodyid[g] and e.robot_geoms[g].any():
                mujoco.mj_contactForce(e.m, e.d, i, f6)
                st["pen"], st["force"] = max(st["pen"], -c.dist), max(st["force"], f6[0])
    env.on_physics = audit if case == "nominal ranges" else None
    r = E.episode((seed, obj))
    return dict(case=case, obj=obj, ok=r["ok"], kind=r["kind"], **st)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    with get_context("spawn").Pool(7) as p:
        res = p.map(run, [(c, o, 7_000_000 + i) for c in CASES for o in ("bottle", "box") for i in range(n)], chunksize=4)
    out = {}
    for c in CASES:
        out[c] = {}
        for o in ("bottle", "box"):
            r = [x for x in res if x["case"] == c and x["obj"] == o]
            out[c][o] = f"{sum(x['ok'] for x in r)}/{len(r)}"
            if c == "nominal ranges":
                out[c][o + "_contact"] = dict(max_penetration_mm=round(1e3 * max(x["pen"] for x in r), 2), median_of_max_penetration_mm=round(1e3 * float(np.median([x["pen"] for x in r])), 2),
                                              max_normal_force_N=round(max(x["force"] for x in r), 1), median_of_max_force_N=round(float(np.median([x["force"] for x in r])), 1))
        print(c, out[c], flush=True)
    (ROOT / "results/stress.json").write_text(json.dumps(out, indent=1))
