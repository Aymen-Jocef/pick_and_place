"""Score an exported PPO policy, and compare it with the stored numbers of the imitation policy.

    python -m x2pp.rl.compare eval --policy checkpoints/ppo_box.onnx --start 2100000 --out results/ppo_final_box.json
    python -m x2pp.rl.compare summary --run runs/ppo_box
"""
import argparse
import json
from pathlib import Path

from x2pp.env.sim import ROOT
from x2pp.eval.evaluate import evaluate, report


def score(policy, start, n, out, objects=("box",)):
    r = evaluate(policy, n, start, objects=objects)
    d = dict(policy=policy, start=start, summary=report(r), episodes=r)
    tmp = Path(out + ".tmp")
    tmp.write_text(json.dumps(d, indent=1))
    tmp.replace(out)
    print(json.dumps(d["summary"], indent=1))


def summary(run, obj="box"):
    tag = "" if obj == "box" else obj + "_"
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [json.loads(x) for x in (Path(run) / "metrics.jsonl").read_text().splitlines()]
    J = lambda f: json.loads((ROOT / "results" / f).read_text())
    ppo, il = J(f"ppo_final_{obj}.json"), J("imitation_reference.json")
    seeds = [e["seed"] for e in ppo["episodes"] if e["obj"] == obj]
    assert seeds == [il["final_start"][obj] + i for i in range(100)], "PPO and imitation must use the same evaluation seeds"
    val = [r for r in rows if "val_success" in r]
    out = dict(ppo=ppo["summary"][obj], imitation=il["final"][obj], ppo_steps=rows[-1]["steps"], ppo_hours=rows[-1]["hours"],
               curriculum_level=rows[-1]["level"], last_stages=rows[-1]["stages"], best_validation=max(r["val_success"] for r in val))
    (ROOT / f"results/ppo_{tag}summary.json").write_text(json.dumps(out, indent=1))
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    for a, k, name in ((ax[0], "steps", "environment steps (millions)"), (ax[1], "hours", "wall-clock time (h)")):
        f = 1e-6 if k == "steps" else 1
        a.plot([r[k] * f for r in rows], [100 * r["train_success"] for r in rows], color="#999", lw=1, label="training, current level")
        a.plot([r[k] * f for r in rows], [100 * r["level"] for r in rows], color="#d9822b", lw=1, ls="--", label="randomisation level")
        a.plot([r[k] * f for r in val], [100 * r["val_success"] for r in val], color="#2a6fb0", marker=".", label="validation, full randomisation")
        a.set(xlabel=name, ylabel="%", ylim=(-2, 102))
    ax[0].legend(fontsize=7)
    for s in rows[-1]["stages"]:
        ax[2].plot([r["steps"] / 1e6 for r in rows], [100 * r["stages"][s] for r in rows], lw=1, label=s)
    ax[2].set(xlabel="environment steps (millions)", ylabel="stage reached (% of episodes)", ylim=(-2, 102))
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / f"results/ppo_{tag}curves.png", dpi=150)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--policy", required=True); e.add_argument("--out", required=True)
    e.add_argument("--start", type=int, required=True); e.add_argument("-n", type=int, default=100)
    s = sub.add_parser("summary")
    s.add_argument("--run", required=True)
    e.add_argument("--objects", nargs="+", default=["box"]); s.add_argument("--object", default="box")
    a = ap.parse_args()
    score(a.policy, a.start, a.n, a.out, tuple(a.objects)) if a.cmd == "eval" else summary(a.run, a.object)
