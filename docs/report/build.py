"""Figures and numbers of the report, read from results/. Then: pdflatex report.tex"""
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from x2pp.eval.evaluate import wilson

J = lambda f: json.loads((ROOT / "results" / f).read_text())
RUNS = [("bc", "mlp_bc_reference", "MLP, demos only"), ("done", "mlp_dagger1", "MLP + 1 DAgger round"), ("dtwo", "mlp_dagger2", "MLP + 2 DAgger\nrounds (final)"),
        ("act", "act_long", "Transformer, 75 min"), ("norand", "mlp_norand", "MLP, geometry-only\nrandomisation"), ("one", "mlp_chunk1", "MLP, no chunking")]
mac, vals = [], []
for key, f, label in RUNS:
    s = J(f"dev_{f}.json")["summary"]
    b, x = s["bottle"]["success"], s["box"]["success"]
    vals.append((label, b, x))
    mac += [f"\\newcommand{{\\{key}B}}{{{b}}}", f"\\newcommand{{\\{key}X}}{{{x}}}"]
(HERE / "numbers.tex").write_text("\n".join(mac) + "\n")

B, X = "#2a6fb0", "#d9822b"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


def bars(ax, rows, n, title):
    y = np.arange(len(rows))[::-1]
    for k, (c, name) in enumerate(((B, "bottle"), (X, "box"))):
        v = np.array([r[1 + k] for r in rows])
        ci = np.array([wilson(i, n) for i in v]) * 100
        p = 100 * v / n
        ax.barh(y + .2 - .4 * k, p, .36, color=c, label=name, xerr=[np.maximum(p - ci[:, 0], 0), np.maximum(ci[:, 1] - p, 0)], error_kw=dict(lw=.8, ecolor="#333"))
        for yy, i in zip(y + .2 - .4 * k, v):
            ax.text(2, yy, f"{i}/{n}", va="center", color="white", fontsize=6.5) if i > .12 * n else ax.text(100 * wilson(i, n)[1] + 2, yy, f"{i}/{n}", va="center", fontsize=6.5)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 100)
    ax.set_xlabel("success (%), 95 % interval")
    ax.set_title(title, fontsize=8.5, loc="left")


fig, ax = plt.subplots(1, 2, figsize=(7.3, 3.7))
bars(ax[0], vals, 100, "Training variants (development seeds)")
st = J("stress.json")
bars(ax[1], [(c.replace(" (", "\n(").replace("arm weight compensation", "weight comp."), *(int(v[o].split("/")[0]) for o in ("bottle", "box"))) for c, v in st.items()], 40, "Final policy, harder conditions")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False)
fig.tight_layout(rect=(0, .06, 1, 1))
fig.savefig(HERE / "results.pdf")

import mujoco
from x2pp.env.sim import PickPlaceEnv
from x2pp.expert.scripted import Expert
env = PickPlaceEnv()
r = mujoco.Renderer(env.m, 480, 560)
ims = []
for obj, cam, t in (("bottle", "side", 3.4), ("box", "overview", 3.0), ("box", "head_rgbd", 0.0)):
    env.reset(3, obj)
    ex, a = Expert(env), env.action
    while env.t < t:
        a = ex.act(a)
        env.step(a)
    c = cam
    if cam != "head_rgbd":
        c = mujoco.MjvCamera()
        c.lookat, c.distance, c.azimuth, c.elevation = env.obj_pose()[0] + [0, 0, .08], .95, 215 if obj == "box" else 250, -18
    r.update_scene(env.d, c)
    ims.append(r.render().copy())
r.close()
plt.imsave(HERE / "scene.png", np.hstack(ims))
for _ in range(2):
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "report.tex"], cwd=HERE, check=True, stdout=subprocess.DEVNULL)
for e in ("aux", "log", "out"):
    (HERE / f"report.{e}").unlink(missing_ok=True)
