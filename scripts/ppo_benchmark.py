"""Environment steps per second of the PPO task with random actions, for several worker counts. Writes results/ppo_benchmark.json"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from x2pp.env.sim import load_cfg
from x2pp.rl.ppo import Workers, make_actor, numpy_layers

if __name__ == "__main__":
    out, cfg = {}, load_cfg("ppo")
    layers, ls = numpy_layers(make_actor(cfg)), np.full(26, np.log(cfg["init_std"]))
    for n in (1, 4, 6, 8):
        c = {**cfg, "workers": n, "horizon": 128}
        w = Workers(c, 0)
        w.rollout(layers, ls, 0.1)          # start-up and first reset not timed
        t, k = time.time(), 0
        while time.time() - t < 10:
            w.rollout(layers, ls, 0.1)
            k += n * 128
        out[n] = round(k / (time.time() - t))
        w.close()
        print(f"{n} workers: {out[n]} policy steps/s ({20 * out[n]} physics steps/s)", flush=True)
    (ROOT / "results/ppo_benchmark.json").write_text(json.dumps(dict(policy_steps_per_s=out, cpu="i5-8300H, 4 cores, 8 threads"), indent=1))
