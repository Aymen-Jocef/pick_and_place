"""Export a checkpoint to ONNX, compare the outputs and time it on one CPU thread.

    python -m x2pp.policy.export checkpoints/mlp.pt checkpoints/final.onnx
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from x2pp.env.sim import OBS_DIM
from x2pp.policy.models import make
from x2pp.policy.runner import PolicyRunner


def main():
    src, dst = sys.argv[1], sys.argv[2]
    ck = torch.load(src, weights_only=False)
    net = make(ck["kind"], ck["chunk"], ck["cfg"]).eval()
    net.load_state_dict(ck["model"])
    torch.onnx.export(net, (torch.zeros(1, OBS_DIM),), dst, input_names=["obs"], output_names=["actions"], dynamo=False, opset_version=17)
    np.savez(dst.replace(".onnx", "_norm.npz"), chunk=ck["chunk"], **ck["norm"])
    a, b = PolicyRunner.load(src), PolicyRunner.load(dst)
    x = np.random.default_rng(0).normal(size=(200, OBS_DIM)) * ck["norm"]["obs_std"] + ck["norm"]["obs_mean"]
    err = max(np.abs(a.act(o) - b.act(o)).max() for o in x)
    t = []
    for o in np.tile(x, (5, 1)):
        s = time.perf_counter()
        b.act(o)
        t.append(1e3 * (time.perf_counter() - s))
    out = dict(source=src, kind=ck["kind"], parameters=sum(p.numel() for p in net.parameters()), max_action_difference=float(err),
               cpu_ms_median=round(float(np.median(t)), 3), cpu_ms_p99=round(float(np.percentile(t, 99)), 3),
               note="one thread of the development laptop; not measured on Orin NX")
    print(json.dumps(out, indent=1))
    Path("results/export.json").write_text(json.dumps(out, indent=1))
    assert err < 1e-3


main()
