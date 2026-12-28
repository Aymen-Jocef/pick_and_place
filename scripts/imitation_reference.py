"""Refresh results/imitation_reference.json from a copy of the imitation project: python scripts/imitation_reference.py ../x2-pick-place
Its numbers are read from its results; motion and carrying are measured here with its policy, in the same simulator."""
import json
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import ppo_analysis as A
import ppo_motion as M

if __name__ == "__main__":
    src = Path(sys.argv[1]).resolve()
    J = lambda f: json.loads((src / "results" / f).read_text())
    final, policy = J("final.json"), str(src / "checkpoints/final.onnx")
    out = dict(note="Numbers of the imitation policy (separate project), kept only for comparison with PPO. Same simulator, same episodes.",
               final_start={o: min(e["seed"] for e in final["episodes"] if e["obj"] == o) for o in ("bottle", "box")},
               final=final["summary"], development=J("dev_mlp_dagger2.json")["summary"], motion={},
               **{o + "_stress": {k: v[o] for k, v in J("stress.json").items()} for o in ("bottle", "box")})
    with get_context("spawn").Pool(7) as pool:
        for o in ("box", "bottle"):
            out["motion"][o] = M.summarise([r for _, r in pool.map(M.episode, [(policy, M.STARTS[o] + i, o) for i in range(100)], chunksize=2)])
            out[o + "_analysis"] = A.summarise([r for _, r in pool.map(A.episode, [(policy, A.STARTS[o] + i, o) for i in range(100)], chunksize=2)])
    (Path(__file__).resolve().parents[1] / "results/imitation_reference.json").write_text(json.dumps(out, indent=1))
    print({o: out["final"][o]["success"] for o in out["final"]}, out["motion"])
