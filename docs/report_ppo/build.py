"""Figures of the PPO report, read from runs/ and results/, then pdflatex. Run from anywhere: python docs/report_ppo/build.py"""
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from x2pp.env.sim import PickPlaceEnv
from x2pp.eval.evaluate import wilson
from x2pp.policy.runner import PolicyRunner

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREY = "#2a6fb0", "#d9822b", "#aaaaaa"

# ---- learning curves
rows = [json.loads(x) for x in (ROOT / "runs/ppo_box/metrics.jsonl").read_text().splitlines()]
val = [r for r in rows if "val_success" in r]
S, H = np.array([r["steps"] / 1e6 for r in rows]), np.array([r["hours"] for r in rows])
fig, ax = plt.subplots(1, 2, figsize=(7.3, 2.75))
a = ax[0]
a.plot(S, [100 * r["level"] for r in rows], color=ORANGE, lw=1.1, ls="--", label="randomisation level")
a.plot(S, [100 * r["train_success"] for r in rows], color=GREY, lw=.6, label="training success, current level")
v, x = np.array([r["val_success"] for r in val]), [r["steps"] / 1e6 for r in val]
ci = np.array([wilson(round(50 * k), 50) for k in v]) * 100
a.fill_between(x, ci[:, 0], ci[:, 1], color=BLUE, alpha=.18, lw=0)
a.plot(x, 100 * v, color=BLUE, marker=".", ms=4, lw=1.2, label="validation success, full randomisation")
a.set(ylabel="%", title="Success")
a.legend(fontsize=6.5, loc="lower right", frameon=False)
a = ax[1]
names = ["reach", "grasp", "lift", "move", "place", "release"]
k = 25
for n, c in zip(names, plt.cm.viridis(np.linspace(0, .9, 6))):
    y = 100 * np.array([r["stages"][n] for r in rows])
    a.plot(S[k - 1:], np.convolve(y, np.ones(k) / k, "valid"), color=c, lw=1.2, label=n)
a.set(ylabel="% of training episodes", title="Stage reached (moving average)")
a.legend(fontsize=6.5, loc="lower right", frameon=False)
for a in ax:
    a.set(xlabel="environment steps (millions)", ylim=(-2, 103), xlim=(0, S[-1]))
    a.title.set_fontsize(8.5)
    a.axvline(6.72, color="#555", lw=.7, ls=":")
    t = a.secondary_xaxis("top", functions=(lambda s: np.interp(s, S, H), lambda h: np.interp(h, H, S)))
    t.set_xticks([0, 2, 4, 6, 8, 10])
    t.set_xlabel("training time (hours)", fontsize=7)
fig.tight_layout()
fig.savefig(HERE / "curves.pdf")

# ---- one successful episode, as pictures
env, pol = PickPlaceEnv(), PolicyRunner.load(ROOT / "checkpoints/ppo_box.onnx")
env.safety.obs_mean, env.safety.obs_std = pol.n["obs_mean"], pol.n["obs_std"]
r = mujoco.Renderer(env.m, 400, 400)
cam = mujoco.MjvCamera()
cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = [.38, -.10, env.desk_z + .08], .95, 215, -20
obs, ims = env.reset(2100000, "box"), []
while not env.done():
    r.update_scene(env.d, cam)
    ims.append((env.t, r.render().copy()))
    obs = env.step(pol.act(obs))
assert env.success()
r.close()
fig, ax = plt.subplots(1, 5, figsize=(7.3, 1.65))
for a, t in zip(ax, (0.0, .5, .8, 1.2, ims[-1][0])):
    tt, im = min(ims, key=lambda q: abs(q[0] - t))
    a.imshow(im); a.axis("off"); a.set_title(f"{tt:.1f} s", fontsize=8)
fig.subplots_adjust(0, 0, 1, .88, .03)
fig.savefig(HERE / "episode.png", dpi=250)

for _ in range(2):
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "ppo_report.tex"], cwd=HERE, check=True, stdout=subprocess.DEVNULL)
print([x for x in (HERE / "ppo_report.log").read_text(errors="ignore").splitlines() if "Overfull" in x or "Output written" in x])
for e in ("aux", "log", "out"):
    (HERE / f"ppo_report.{e}").unlink(missing_ok=True)
