"""Behaviour cloning of action chunks (L1 loss), with closed-loop validation.

    python -m x2pp.policy.train --kind mlp --data data/demos.npz [data/dagger1.npz ...] --out checkpoints/mlp.pt --minutes 20
The kept checkpoint is the one with the best closed-loop success on fixed validation seeds, not the lowest loss.
"""
import argparse
import copy
import json
import time

import numpy as np
import torch

from x2pp.env.sim import ACT_DIM, OBS, ROOT, load_cfg
from x2pp.policy.models import make


def load(files, chunk, val_fraction):
    O, A, E, off = [], [], [], 0
    for f in files:
        z = np.load(ROOT / f)
        O.append(z["obs"]); A.append(z["act"])
        E += [(off + s, n) for s, n in zip(np.r_[0, np.cumsum(z["length"])[:-1]], z["length"])]
        off += len(z["obs"])
    O, A = np.concatenate(O), np.concatenate(A)
    rng = np.random.default_rng(0)
    val = set(rng.choice(len(E), max(1, int(val_fraction * len(E))), replace=False).tolist())   # split by episode
    end = np.empty(len(O), np.int64)
    isval = np.zeros(len(O), bool)
    for i, (s, n) in enumerate(E):
        end[s:s + n] = s + n - 1
        isval[s:s + n] = i in val
    return O, A, end, np.flatnonzero(~isval), np.flatnonzero(isval), len(E)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["mlp", "act"], required=True)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init")
    ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--evals", type=int, default=4)
    ap.add_argument("--eval-n", type=int, default=30)
    ap.add_argument("--chunk", type=int)
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    from x2pp.eval.evaluate import evaluate
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    cfg = load_cfg("train")
    k = a.chunk or cfg["chunk"]
    O, A, end, tr, va, ne = load(a.data, k, cfg["val_fraction"])
    norm = dict(obs_mean=O[tr].mean(0), obs_std=np.maximum(O[tr].std(0), 0.02), act_mean=A[tr].mean(0), act_std=np.maximum(A[tr].std(0), 0.02))
    X = torch.from_numpy(((O - norm["obs_mean"]) / norm["obs_std"]).astype(np.float32))
    Y = torch.from_numpy(((A - norm["act_mean"]) / norm["act_std"]).astype(np.float32))
    end = torch.from_numpy(end)
    net = make(a.kind, k, cfg)
    if a.init:
        ck = torch.load(a.init, weights_only=False)
        net.load_state_dict(ck["model"])
        norm = ck["norm"]
        X = torch.from_numpy(((O - norm["obs_mean"]) / norm["obs_std"]).astype(np.float32))
        Y = torch.from_numpy(((A - norm["act_mean"]) / norm["act_std"]).astype(np.float32))
    X = X.clamp(-8, 8)
    np_ = sum(p.numel() for p in net.parameters())
    print(f"{a.kind}: {np_ / 1e6:.2f} M parameters, {ne} episodes, {len(tr)} training steps", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    ema = copy.deepcopy(net)
    rng = torch.Generator().manual_seed(0)
    tr, va, steps = torch.from_numpy(tr), torch.from_numpy(va), torch.arange(k)
    # one weight per action so that a joint with a tiny range does not dominate the loss
    w = torch.ones(ACT_DIM)

    def batch(idx, train):
        x, y = X[idx], Y[torch.minimum(idx[:, None] + steps, end[idx][:, None])]
        if train:
            x = x + cfg["obs_noise"] * torch.randn_like(x)
            drop = torch.rand(len(idx)) < cfg["prev_action_drop"]
            x[drop, -ACT_DIM:] = 0.0
        return x, y

    def save(path):
        torch.save(dict(kind=a.kind, chunk=k, cfg=cfg, norm=norm, model=ema.state_dict()), path)

    out = ROOT / a.out
    best, hist, budget, spent, it, nexteval, run = -1, [], 60 * a.minutes, 0.0, 0, 1, []
    warm = 300
    while spent < budget:
        t0 = time.time()
        frac = spent / budget
        for g in opt.param_groups:
            g["lr"] = cfg["lr"] * min((it + 1) / warm, 1.0) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * frac)))
        x, y = batch(tr[torch.randint(len(tr), (cfg["batch"],), generator=rng)], True)
        loss = ((net(x) - y).abs() * w).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            d = min(0.999, (it + 1) / (it + 20))
            for p, q in zip(ema.parameters(), net.parameters()):
                p.lerp_(q, 1 - d)
        run.append(loss.item())
        it += 1
        spent += time.time() - t0
        if spent >= budget * nexteval / a.evals or spent >= budget:
            nexteval += 1
            with torch.no_grad():
                vl = float(np.mean([(ema(x) - y).abs().mean().item() for x, y in (batch(i, False) for i in va[torch.randperm(len(va))[:8192]].split(1024))]))
            tmp = out.with_suffix(".tmp.pt")
            save(tmp)
            r = evaluate(str(tmp), a.eval_n, start=500_000)
            sr = {o: float(np.mean([e["ok"] for e in r if e["obj"] == o])) for o in ("bottle", "box")}
            hist.append(dict(step=it, minutes=round(spent / 60, 1), train=float(np.mean(run[-200:])), val=vl, **sr))
            print(json.dumps(hist[-1]), flush=True)
            if sum(sr.values()) >= best:
                best = sum(sr.values())
                save(out)
            tmp.unlink()
    out.with_suffix(".json").write_text(json.dumps(dict(kind=a.kind, parameters=np_, chunk=k, data=a.data, episodes=ne, history=hist), indent=1))


if __name__ == "__main__":
    main()
