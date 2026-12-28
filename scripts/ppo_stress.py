"""A policy outside its training ranges, 40 episodes per condition. ppo_stress.py [box|bottle] The imitation numbers of the same conditions and seeds
come from results/imitation_reference.json. Writes results/ppo_[bottle|box]_stress.json"""
import json
import sys
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OBJ = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ("box", "bottle") else "bottle"
CASES = {"nominal ranges": {}, "camera error x2 (10 mm, 2 deg)": dict(camera_pos=.01, camera_rot_deg=2), "camera error x4 (20 mm, 4 deg)": dict(camera_pos=.02, camera_rot_deg=4),
         "latency 100 to 150 ms": dict(action_latency_s=[.10, .15]), "friction 0.25 to 0.4": dict(friction=[.25, .4]),
         "pose noise x3 (9 mm, 4.5 deg)": dict(pose_pos_std=.009, pose_rot_std_deg=4.5), "arm weight compensation 60 to 80 %": dict(gravity_comp=[.6, .8]),
         "actuator gains x0.5 to 0.7": dict(actuator_gain=[.5, .7])}


def run(a):
    case, obj, seed = a
    from x2pp.env.sim import PickPlaceEnv, load_cfg
    from x2pp.eval import evaluate as E
    from x2pp.policy.runner import PolicyRunner
    if "pol" not in E._W:
        E._W["pol"] = PolicyRunner.load(ROOT / f"checkpoints/ppo_{obj}.onnx")
    if case not in E._W:
        E._W[case] = PickPlaceEnv(rand_cfg={**load_cfg("randomisation"), **CASES[case]})
        E._W[case].safety.obs_mean, E._W[case].safety.obs_std = E._W["pol"].n["obs_mean"], E._W["pol"].n["obs_std"]
    E._W["env"] = E._W[case]
    r = E.episode((seed, obj))
    return case, r["ok"], r["kind"]


if __name__ == "__main__":
    with get_context("spawn").Pool(7) as p:
        res = p.map(run, [(c, OBJ, 7_000_000 + i) for c in CASES for i in range(40)], chunksize=4)
    ref, out = json.loads((ROOT / "results/imitation_reference.json").read_text())[OBJ + "_stress"], {}
    for c in CASES:
        r = [x for x in res if x[0] == c]
        out[c] = dict(ppo=f"{sum(x[1] for x in r)}/{len(r)}", imitation=ref[c], failures=[x[2] for x in r if not x[1]])
        print(c, out[c])
    (ROOT / f"results/ppo_{OBJ}_stress.json").write_text(json.dumps(out, indent=1))
