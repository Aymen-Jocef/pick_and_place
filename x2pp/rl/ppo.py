"""PPO with an asymmetric critic for the box or the bottle, from scratch (no demonstrations). CPU, resumable.

    python -m x2pp.rl.ppo train --run runs/ppo_box          starts, or continues from runs/ppo_box/ckpt.pt
    python -m x2pp.rl.ppo export runs/ppo_box/best.pt checkpoints/ppo_box.onnx

Every worker runs its own copy of the actor (numpy) for `horizon` steps, so there is no communication per step.
"""
import argparse
import json
import os
import signal
import sys
import time
from collections import deque
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from x2pp.env.sim import ACT_DIM, OBS_DIM, PickPlaceEnv, load_cfg
from x2pp.rl.task import ARM_STEP, PRIV_DIM, STAGES, TASKS, normaliser, rest_output

OBJECT_ID = 48              # observation "object_id": 1 = bottle, 0 = box
SEEDS = 1_000_000_000       # training seeds start here, far from every evaluation seed


def np_actor(x, layers):
    for W, b in layers[:-1]:
        x = np.tanh(x @ W.T + b)
    return x @ layers[-1][0].T + layers[-1][1]


def worker(pipe, k, cfg, seed0):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    task = TASKS[cfg.get("object", "box")](cfg)
    mean, std = normaliser(task.env)
    norm = lambda o: np.clip((o - mean) / std, -8, 8).astype(np.float32)
    rng = np.random.default_rng([seed0, k])
    fresh = lambda level: task.reset(SEEDS + int(rng.integers(1_000_000_000)), level)
    T, obs = cfg["horizon"], None
    while True:
        msg = pipe.recv()
        if msg is None:
            return
        layers, log_std, level = msg
        sig = np.exp(log_std)
        if obs is None:
            obs, ep_level, ret = fresh(level), level, 0.0
        O, P = np.empty((T + 1, OBS_DIM), np.float32), np.empty((T + 1, PRIV_DIM), np.float32)
        U, L = np.empty((T, ACT_DIM), np.float32), np.empty(T, np.float32)
        r, end, cut, eps = np.zeros(T, np.float32), np.zeros(T, bool), [], []
        for t in range(T):
            O[t] = norm(obs)
            P[t] = task.privileged(O[t])
            z = rng.normal(size=ACT_DIM)
            U[t] = np_actor(O[t], layers) + sig * z
            L[t] = -0.5 * np.sum(z * z) - log_std.sum()
            obs, r[t], term, trunc = task.step(U[t])
            ret += r[t]
            if term or trunc:
                end[t] = True
                if trunc:
                    cut.append((t, task.privileged(norm(obs))))
                eps.append((ep_level, bool(task.env.success()), task.stage, ret, task.env.t, task.env.safety.reason))
                obs, ep_level, ret = fresh(level), level, 0.0
        O[T] = norm(obs)
        P[T] = task.privileged(O[T])
        pipe.send((O, P, U, L, r, end, cut, eps))


class Workers:
    def __init__(self, cfg, seed0):
        ctx, self.p, self.c = get_context("spawn"), [], []
        for k in range(cfg["workers"]):
            a, b = ctx.Pipe()
            p = ctx.Process(target=worker, args=(b, k, cfg, seed0), daemon=True)
            p.start()
            b.close()               # a dead worker then raises EOFError here instead of blocking
            self.p.append(p); self.c.append(a)

    def rollout(self, *msg):
        for c in self.c:
            c.send(msg)
        return [c.recv() for c in self.c]

    def close(self):
        for c in self.c:
            c.send(None)
        for p in self.p:
            p.join(5)


def build(sizes, last_gain):
    import torch.nn as nn
    layers = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        lin = nn.Linear(a, b)
        final = i == len(sizes) - 2
        nn.init.orthogonal_(lin.weight, last_gain if final else 2 ** 0.5)
        nn.init.zeros_(lin.bias)
        layers += [lin] if final else [lin, nn.Tanh()]
    return nn.Sequential(*layers)


def make_actor(cfg):
    return build([OBS_DIM, *cfg["actor"], ACT_DIM], 0.01)


def numpy_layers(net):
    import torch.nn as nn
    return [(m.weight.detach().numpy().copy(), m.bias.detach().numpy().copy()) for m in net if isinstance(m, nn.Linear)]


def atomic(path, write):
    tmp = Path(str(path) + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def deploy_module(src):
    """Normalised observation -> 1 x 26 actions, the interface of the imitation policies, so the same evaluator runs it."""
    import torch
    import torch.nn as nn
    ck = torch.load(src, weights_only=False)
    actor = make_actor(ck["cfg"])
    actor.load_state_dict(ck["actor"])
    env, arm_step = PickPlaceEnv(), ck["cfg"].get("arm_step", ARM_STEP)
    mean, std = normaliser(env)
    lo, hi = (torch.tensor(v, dtype=torch.float32) for v in (env.act_lo, env.act_hi))

    class Deploy(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = actor
            for n, v in dict(m=torch.tensor(mean[-ACT_DIM:]), s=torch.tensor(std[-ACT_DIM:]), lo=lo, hi=hi).items():
                self.register_buffer(n, v)

        def forward(self, x):
            u, prev = self.net(x).clamp(-1, 1), x[:, -ACT_DIM:] * self.s + self.m
            arm = prev[:, :14] + arm_step * u[:, :14]
            hand = (self.lo + self.hi)[14:] / 2 + (self.hi - self.lo)[14:] / 2 * u[:, 14:]
            return torch.minimum(torch.maximum(torch.cat([arm, hand], 1), self.lo), self.hi)[:, None]

    return Deploy().eval(), mean, std


def export(src, dst, bottle=None):
    """One policy, or with `bottle` a file that holds both: the object identity from the tag selects which one acts."""
    import torch
    net, mean, std = deploy_module(src)
    if bottle:
        class Both(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.box, self.bottle = net, deploy_module(bottle)[0]

            def forward(self, x):
                return torch.where(x[:, OBJECT_ID, None, None] > 0.5, self.bottle(x), self.box(x))

        net = Both().eval()
    torch.onnx.export(net, (torch.zeros(1, OBS_DIM),), str(dst), input_names=["obs"], output_names=["actions"], dynamo=False,
                      opset_version=17)
    np.savez(str(dst).replace(".onnx", "_norm.npz"), chunk=1, obs_mean=mean, obs_std=std, act_mean=np.zeros(ACT_DIM, np.float32),
             act_std=np.ones(ACT_DIM, np.float32))


def train(a):
    import torch
    from x2pp.eval.evaluate import evaluate
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    ckpt, log = run / "ckpt.pt", run / "metrics.jsonl"
    cfg = load_cfg(a.config)
    ck = torch.load(ckpt, weights_only=False) if ckpt.exists() else None
    if ck:
        limits = {k: cfg[k] for k in ("max_steps", "max_hours")}       # only the budget may change on resume
        cfg = {**ck["cfg"], **limits}
    for kv in a.set:
        k, v = kv.split("=")
        cfg[k] = type(cfg[k])(float(v))
    torch.set_num_threads(4)
    torch.manual_seed(a.seed)
    actor, critic = make_actor(cfg), build([PRIV_DIM, *cfg["critic"], 1], 1.0)
    if cfg.get("start_at_rest"):          # first actions: arms still, hands open
        actor[-1].bias.data.copy_(torch.from_numpy(rest_output(PickPlaceEnv())))
    log_std = torch.nn.Parameter(torch.full((ACT_DIM,), float(np.log(cfg["init_std"]))))
    params = [*actor.parameters(), *critic.parameters(), log_std]
    opt = torch.optim.Adam(params, lr=cfg["lr"], eps=1e-5)
    s = dict(it=0, steps=0, seconds=0.0, level=cfg["curriculum"]["start"], lr=cfg["lr"], next_eval=cfg["eval_every"], best=-1.0, episodes=0,
             successes=0, restarts=0)
    recent = deque(maxlen=cfg["curriculum"]["window"])
    if ck:
        actor.load_state_dict(ck["actor"]); critic.load_state_dict(ck["critic"]); opt.load_state_dict(ck["opt"])
        log_std.data.copy_(ck["log_std"])
        s, recent = ck["state"], deque(ck["recent"], maxlen=recent.maxlen)
        s["restarts"] += 1
        torch.set_rng_state(ck["rng"])
        if log.exists():             # drop rows written after the checkpoint
            rows = [x for x in log.read_text().splitlines() if x.endswith("}") and json.loads(x)["it"] <= s["it"]]
            atomic(log, lambda p: p.write_text("".join(x + "\n" for x in rows)))
        print(f"resumed at iteration {s['it']}, {s['steps']:,} steps, {s['seconds'] / 3600:.2f} h", flush=True)

    def save(path):
        d = dict(cfg=cfg, actor=actor.state_dict(), critic=critic.state_dict(), log_std=log_std.data.clone(), opt=opt.state_dict(),
                 state=dict(s), recent=list(recent), rng=torch.get_rng_state())
        atomic(path, lambda p: torch.save(d, p))

    def on_term(*_):
        raise SystemExit(143)       # the pipeline sees a failed step; work since the last checkpoint is repeated

    signal.signal(signal.SIGTERM, on_term)
    W = Workers(cfg, a.seed + 1000 * s["restarts"])
    g, lam, T = cfg["gamma"], cfg["lam"], cfg["horizon"]
    while s["steps"] < cfg["max_steps"] and s["seconds"] < 3600 * cfg["max_hours"]:
        t0 = time.time()
        data = W.rollout(numpy_layers(actor), log_std.detach().numpy().astype(float), s["level"])
        t_roll = time.time() - t0
        # advantages
        obs, priv, act, logp, adv, target, episodes, rew = [], [], [], [], [], [], [], []
        with torch.no_grad():
            for O, P, U, L, r, end, cut, eps in data:
                v = critic(torch.from_numpy(P)).squeeze(-1).numpy()
                r = r.copy()
                if cut:
                    vc = critic(torch.from_numpy(np.stack([p for _, p in cut]))).squeeze(-1).numpy()
                    for (t, _), x in zip(cut, vc):
                        r[t] += g * x           # time limit: not a real end of the task
                A, last = np.empty(T, np.float32), 0.0
                for t in range(T - 1, -1, -1):
                    c = 0.0 if end[t] else 1.0
                    last = r[t] + g * c * v[t + 1] - v[t] + g * lam * c * last
                    A[t] = last
                obs.append(O[:-1]); priv.append(P[:-1]); act.append(U); logp.append(L); adv.append(A); target.append(A + v[:-1])
                episodes += eps; rew.append(r)
        obs, priv, act, logp, adv, target = (torch.from_numpy(np.concatenate(x)) for x in (obs, priv, act, logp, adv, target))
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        # update
        n, kls, vls, stop = len(obs), [], [], False
        for _ in range(cfg["epochs"]):
            ek = []
            for i in torch.randperm(n).split(cfg["minibatch"]):
                z = (act[i] - actor(obs[i])) * torch.exp(-log_std)
                lp = -0.5 * (z * z).sum(-1) - log_std.sum()
                d = lp - logp[i]
                ratio = d.exp()
                pl = -torch.min(ratio * adv[i], ratio.clamp(1 - cfg["clip"], 1 + cfg["clip"]) * adv[i]).mean()
                vl = (critic(priv[i]).squeeze(-1) - target[i]).pow(2).mean()
                loss = pl + 0.5 * vl - cfg["entropy"] * log_std.sum()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                with torch.no_grad():
                    log_std.clamp_(np.log(0.05), np.log(1.0))
                ek.append((ratio - 1 - d).mean().item()); vls.append(vl.item())
            kls.append(float(np.mean(ek)))
            if kls[-1] > 2 * cfg["target_kl"]:
                break
        if not np.isfinite(kls[-1]) or not np.isfinite(vls[-1]):
            raise RuntimeError("non-finite loss; the last checkpoint is still valid")
        s["lr"] = float(np.clip(s["lr"] * (1 / 1.5 if kls[-1] > 1.5 * cfg["target_kl"] else 1.5 if kls[-1] < cfg["target_kl"] / 1.5 else 1), 1e-5, 1e-3))
        for p in opt.param_groups:
            p["lr"] = s["lr"]
        # curriculum: harder when the success rate at the current level is high enough
        s["it"] += 1; s["steps"] += n; s["episodes"] += len(episodes); s["successes"] += sum(e[1] for e in episodes)
        level = s["level"]
        recent.extend((e[1], e[2]) for e in episodes if abs(e[0] - level) < 1e-9)
        ok = float(np.mean([e[0] for e in recent])) if recent else 0.0
        stages = [round(float(np.mean([e[1] >= k for e in recent])), 3) if recent else 0.0 for k in range(1, 7)]
        if len(recent) == recent.maxlen and ok >= cfg["curriculum"]["threshold"] and level < 1:
            s["level"] = min(round(level + cfg["curriculum"]["step"], 6), 1.0)
            recent.clear()
        s["seconds"] += time.time() - t0
        row = dict(it=s["it"], steps=s["steps"], hours=round(s["seconds"] / 3600, 4), level=level, train_success=round(ok, 3),
                   stages=dict(zip(STAGES[1:], stages)), ep_return=round(float(np.mean([e[3] for e in episodes])), 2) if episodes else None,
                   ep_time=round(float(np.mean([e[4] for e in episodes])), 2) if episodes else None, safety_stops=sum(bool(e[5]) for e in episodes),
                   ended=len(episodes), kl=round(kls[-1], 4), value_loss=round(float(np.mean(vls)), 3), lr=s["lr"],
                   std=round(float(log_std.detach().exp().mean()), 3), std_right=round(float(log_std.detach()[7:14].exp().mean()), 3),
                   sps=round(n / (time.time() - t0)), rollout_s=round(t_roll, 2))
        done = s["steps"] >= cfg["max_steps"] or s["seconds"] >= 3600 * cfg["max_hours"]
        if s["steps"] >= s["next_eval"] or done:
            t1 = time.time()
            s["next_eval"] = s["steps"] + cfg["eval_every"]
            save(run / "eval.pt")
            export(run / "eval.pt", run / "eval.onnx")
            r = evaluate(str(run / "eval.onnx"), cfg["eval_n"], start=cfg["eval_start"], objects=(cfg.get("object", "box"),))
            row["val_success"] = float(np.mean([e["ok"] for e in r]))
            row["val_kinds"] = {k: sum(e["kind"] == k for e in r) for k in {e["kind"] for e in r}}
            if row["val_success"] >= s["best"]:        # ties: the later policy
                s["best"] = row["val_success"]
                save(run / "best.pt")
            s["seconds"] += time.time() - t1
        with open(log, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        if s["it"] % cfg["checkpoint_every"] == 0 or done or "val_success" in row:
            save(ckpt)
    W.close()
    print(f"finished: {s['steps']:,} steps, {s['seconds'] / 3600:.2f} h, best validation success {s['best']:.2f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--run", required=True)
    t.add_argument("--config", default="ppo", help="configs/NAME.yaml, used for a new run")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--set", nargs="*", default=[], help="overrides, e.g. max_steps=1e5")
    e = sub.add_parser("export")
    e.add_argument("src"); e.add_argument("dst")
    e.add_argument("--bottle", help="checkpoint of the bottle policy: src is then the box, and dst holds both")
    a = ap.parse_args()
    train(a) if a.cmd == "train" else export(a.src, a.dst, a.bottle)


if __name__ == "__main__":
    sys.exit(main())
