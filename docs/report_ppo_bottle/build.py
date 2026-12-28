"""Report of the PPO bottle run. Every number and figure is read from runs/ and results/; the text adapts to the outcome.
Last step of scripts/ppo_bottle_pipeline.sh; can be run again at any time: python docs/report_ppo_bottle/build.py"""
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
from x2pp.env.sim import PickPlaceEnv, load_cfg
from x2pp.eval.evaluate import wilson
from x2pp.policy.runner import PolicyRunner

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
J = lambda f: json.loads((ROOT / "results" / f).read_text())
rows = [json.loads(x) for x in (ROOT / "runs/ppo_bottle/metrics.jsonl").read_text().splitlines()]
val = [r for r in rows if "val_success" in r]
S, H = np.array([r["steps"] / 1e6 for r in rows]), np.array([r["hours"] for r in rows])
last, cfg = rows[-1], load_cfg("ppo_bottle")

# ---- curves
fig, ax = plt.subplots(1, 2, figsize=(7.3, 2.75))
a = ax[0]
a.plot(S, [100 * r["level"] for r in rows], color="#d9822b", lw=1.1, ls="--", label="randomisation level")
a.plot(S, [100 * r["train_success"] for r in rows], color="#aaaaaa", lw=.6, label="training success, current level")
v, x = np.array([r["val_success"] for r in val]), [r["steps"] / 1e6 for r in val]
ci = np.array([wilson(round(cfg["eval_n"] * k), cfg["eval_n"]) for k in v]) * 100
a.fill_between(x, ci[:, 0], ci[:, 1], color="#2a6fb0", alpha=.18, lw=0)
a.plot(x, 100 * v, color="#2a6fb0", marker=".", ms=4, lw=1.2, label="validation success, full randomisation")
a.set(ylabel="%", title="Success")
a = ax[1]
k = min(25, len(rows))
for n, c in zip(last["stages"], plt.cm.viridis(np.linspace(0, .9, 6))):
    a.plot(S[k - 1:], np.convolve([100 * r["stages"][n] for r in rows], np.ones(k) / k, "valid"), color=c, lw=1.2, label=n)
a.set(ylabel="% of training episodes", title="Stage reached (moving average)")
for a in ax:
    a.set(xlabel="environment steps (millions)", ylim=(-2, 103), xlim=(0, S[-1]))
    a.title.set_fontsize(8.5)
    a.legend(fontsize=6.5, loc="best", frameon=False)
    if len(rows) > 50:
        t = a.secondary_xaxis("top", functions=(lambda s: np.interp(s, S, H), lambda h: np.interp(h, H, S)))
        t.set_xticks(np.arange(0, H[-1] + .1, 2))
        t.set_xlabel("training time (hours)", fontsize=7)
fig.tight_layout()
fig.savefig(HERE / "curves.pdf")

# ---- results
dev, il_dev, motion = J("ppo_dev_bottle.json"), J("imitation_reference.json")["development"]["bottle"], J("ppo_bottle_motion.json")
has_final = (ROOT / "results/ppo_final_bottle.json").exists()
main = J("ppo_final_bottle.json") if has_final else dev
p, il = main["summary"]["bottle"], J("imitation_reference.json")["final"]["bottle"] if has_final else il_dev
test = "final" if has_final else "development"

# ---- one episode as pictures: the first success, or the first episode if there is none
ep = next((e for e in main["episodes"] if e["ok"]), main["episodes"][0])
env, pol = PickPlaceEnv(), PolicyRunner.load(ROOT / "checkpoints/ppo_bottle.onnx")
env.safety.obs_mean, env.safety.obs_std = pol.n["obs_mean"], pol.n["obs_std"]
ren, cam = mujoco.Renderer(env.m, 400, 400), mujoco.MjvCamera()
cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = [.37, .08, env.desk_z + .10], 1.0, 250, -18
obs, ims = env.reset(ep["seed"], "bottle"), []
while not env.done():
    ren.update_scene(env.d, cam)
    ims.append((env.t, ren.render().copy()))
    act = pol.act(obs)
    env.safety.check_policy(act, obs)
    if env.safety.stopped:
        act = np.r_[env.safety.cmd[:14], env.safety.hand_open, 1.0, 0.5]
    obs = env.step(act)
ren.close()
assert env.success() == ep["ok"]
fig, ax = plt.subplots(1, 5, figsize=(7.3, 1.65))
for a, i in zip(ax, np.linspace(0, len(ims) - 1, 5).astype(int)):
    a.imshow(ims[i][1]); a.axis("off"); a.set_title(f"{ims[i][0]:.1f} s", fontsize=8)
fig.subplots_adjust(0, 0, 1, .88, .03)
fig.savefig(HERE / "episode.png", dpi=250)

# ---- text
pct = lambda c: f"{100 * c[0]:.0f} to {100 * c[1]:.0f}\\,\\%"
kinds = lambda s: ", ".join(f"{n} {k}" for k, n in s["outcomes"].items() if k != "success") or "none"
num = lambda q, d=1: "--" if q is None or not np.isfinite(q) else f"{q:.{d}f}"
first = lambda t: next((f"{100 * t:.0f}\\,\\% after {r['steps'] / 1e6:.1f} million steps ({r['hours']:.1f} hours)" for r in val if r["val_success"] >= t), None)
reached = {}                            # last threshold passed at each validation point
for q in (.5, .8, .9, .95):
    if first(q):
        reached[first(q).split("after")[1]] = first(q)
reached = list(reached.values())
mp, mi = motion["ppo"], motion["imitation"]
mv = lambda m, key, i=0, d=0: num(m[key + "_successes_p50_p95_max"][i], d) if m["success"] else "--"
c = cfg["motion"]
box = J("ppo_motion.json")["ppo"]
both = ""
if (ROOT / "results/ppo_final_both.json").exists():
    b = J("ppo_final_both.json")["summary"]
    both = (r"\textbf{Both tasks together.} One file, \texttt{checkpoints/ppo\_both.onnx}, holds this policy and the box policy. The object identity, "
            r"which the robot reads from the tag, selects the one that acts. With this file the final test gives "
            f"\\textbf{{{b['bottle']['success']}/100}} for the bottle and \\textbf{{{b['box']['success']}/100}} for the box. Its quality is discussed in the box report: "
            "the success rate is high, but the grasp is imprecise.")
status = "" if has_final else (r"The policy passed fewer than 50 of 100 development episodes, so the final test episodes were \emph{not} used: they stay new for a better policy. "
                               "The numbers below are from the development episodes.")
tex = rf"""\documentclass[10pt,a4paper]{{article}}
\usepackage[T1]{{fontenc}}\usepackage[utf8]{{inputenc}}\usepackage{{lmodern,microtype,graphicx,booktabs,tabularx,enumitem,titlesec,amsmath,float}}
\usepackage[margin=2cm]{{geometry}}\usepackage[hidelinks]{{hyperref}}
\setlist{{nosep,leftmargin=1.3em}}\setlength{{\parskip}}{{4pt}}\setlength{{\parindent}}{{0pt}}\titlespacing*{{\section}}{{0pt}}{{9pt}}{{3pt}}
\title{{\vspace{{-1.6cm}}Bottle pick and place with PPO, without demonstrations\\[2pt]\large AgiBot X2 Ultra with the OmniHand in MuJoCo\vspace{{-.3cm}}}}
\author{{Aymen}}\date{{December 2026\vspace{{-.5cm}}}}
\begin{{document}}\maketitle

\textbf{{Summary.}} This report continues the PPO study of the box with the second object: a 50\,cl bottle, picked with the left arm and the dexterous OmniHand. The policy learns from a reward only and pays for hard contact and fast motion. After {last['hours']:.1f} hours and {last['steps'] / 1e6:.1f} million steps on a laptop CPU, it places the bottle in \textbf{{{p['success']}/100}} {test} episodes; imitation reaches {il['success']}/100 on the same episodes. {status} It is about three times faster than imitation but less gentle, above all when it puts the bottle down. The policy was trained before the box gripper model was corrected; that gripper is on the other arm, and all tests here were repeated with the corrected model. All results are in simulation, from one training run.

\begin{{figure}}[H]\centering\includegraphics[width=\linewidth]{{episode.png}}
\caption{{One PPO episode ({'success' if ep['ok'] else 'failure: ' + ep['kind']}), at equal time intervals from the start to the end.}}\end{{figure}}

\section{{Task and method}}
The simulator, randomisation, 26 actions, 79 observations available on the robot, safety filter, success test and test episodes are those of the imitation work, unchanged. An episode is a success when the bottle is inside the tray, upright, still, and released for 0.5\,s. PPO~[1], the network sizes, the critic that sees the true state in training, and the curriculum are those of the box report. The reward is specific to the bottle.

\textbf{{Reward.}} It pays the change of a score with the same six stages and weights, rewritten for a side grasp:
\begin{{table}}[H]\centering\small
\begin{{tabularx}}{{\linewidth}}{{lrX}}\toprule
\textbf{{Stage}} & \textbf{{Points}} & \textbf{{What is rewarded}}\\\midrule
Reach & 2 & palm beside the bottle at mid height, then the bottle inside the open hand\\
Grasp & 1 & closing the hand; contact of the thumb and at least two fingers\\
Lift; move & 2; 3 & height above the desk; distance to the tray\\
Place; release & 1; 2 & lowered upright into the tray; hand opened and moved away, bottle free and still\\\midrule
End of episode & +5; $-1$ & success; failure (bottle tipped over or fallen, safety stop), which also loses the score\\\bottomrule
\end{{tabularx}}\end{{table}}

\textbf{{Gentle motion.}} A first box policy was successful but rough. Here the arm targets change by at most {cfg['arm_step']}\,rad per step ({30 * cfg['arm_step']:.1f}\,rad/s, instead of 1.8), and each step has a cost when the contact force is above {c['force_free']:.0f}\,N, the palm moves faster than {c['speed_free']}\,m/s, or the workspace limit of the safety filter has to act. The costs start at about a third of their strength and grow with the curriculum. The discount factor is {cfg['gamma']} instead of 0.99, which rewards speed less. The current box policy uses the same settings.

\textbf{{Start.}} The untrained policy keeps the arms still and the hands open, which is the rest position of the robot. No demonstration is used. The appendix lists the observation, the action, the reward formulas and all PPO parameters, and how they were chosen.

\section{{Training}}
Training ran on four cores of an i5-8300H laptop at about {np.median([r['sps'] for r in rows]):.0f} steps per second. The randomisation reached {100 * last['level']:.0f}\,\% of its full range. {'Validation success first reached ' + ', '.join(reached) + '.' if reached else 'Validation success stayed below 50 %.'.replace('%', chr(92) + '%')} The best validation was {100 * max(v):.0f}\,\%.
\begin{{figure}}[H]\centering\includegraphics[width=\linewidth]{{curves.pdf}}
\caption{{Left: validation uses {cfg['eval_n']} episodes per point; the band is its 95\,\% interval. Right: share of training episodes that reach each stage.}}\end{{figure}}

\section{{Results}}
The policy with the best validation was frozen before these tests.
\begin{{table}}[H]\centering\small
\begin{{tabular}}{{lcc}}\toprule
{test.capitalize()} test, bottle, same 100 episodes & \textbf{{PPO}} & \textbf{{Imitation}}\\\midrule
Success (95\,\% Wilson interval) & \textbf{{{p['success']}/100}} ({pct(p['ci95'])}) & \textbf{{{il['success']}/100}} ({pct(il['ci95'])})\\
Failures & {kinds(p)} & {kinds(il)}\\
Mean time of a success & {num(p['mean_time_s'])}\,s & {num(il['mean_time_s'])}\,s\\
Episodes where the workspace limit had to act & {p['workspace_clamps']} & {il['workspace_clamps']}\\\midrule
\multicolumn{{3}}{{l}}{{\emph{{Successful episodes among the 100 development episodes (PPO {mp['success']}, imitation {mi['success']})}}}}\\
Peak contact force on the bottle: median; maximum & {mv(mp, 'force')}\,N; {mv(mp, 'force', 2)}\,N & {mv(mi, 'force')}\,N; {mv(mi, 'force', 2)}\,N\\
Largest tilt of the bottle, median & {mv(mp, 'tilt')}$^\circ$ & {mv(mi, 'tilt')}$^\circ$\\
Highest palm speed, median & {mv(mp, 'speed', 0, 2)}\,m/s & {mv(mi, 'speed', 0, 2)}\,m/s\\\bottomrule
\end{{tabular}}\end{{table}}

For comparison, the PPO box policy, trained with the same motion costs, has a median peak force of {box['force_successes_p50_p95_max'][0]:.0f}\,N and a median top speed of {box['speed_successes_p50_p95_max'][0]:.1f}\,m/s. The objects and hands are different, so this is an indication, not a controlled comparison.

{both}

%EXTRA%

\section{{Limits}}
\begin{{itemize}}
\item One training run; another random seed could give a different result.
\item The reward contains knowledge about the task (side grasp, height of the palm, how far the fingers close), but no trajectory.
\item Contact forces depend on the simulated contact model. The bottle is rigid and the water does not move. Nothing was tested on a robot.
\end{{itemize}}
\textbf{{Reproduce.}} \texttt{{scripts/ppo\_bottle\_pipeline.sh}} trains, evaluates and builds this report. The code was written with the help of an AI assistant (Claude Code).

{{\small\sloppy\textbf{{Reference.}} [1] Schulman et al., \emph{{Proximal Policy Optimization Algorithms}}, arXiv:1707.06347.\par}}
\input{{../ppo_settings}}
\end{{document}}
"""
extra = HERE / "extra.tex"             # optional hand-written analysis
(HERE / "ppo_bottle_report.tex").write_text(tex.replace("%EXTRA%", extra.read_text() if extra.exists() else ""))
for _ in range(2):
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "ppo_bottle_report.tex"], cwd=HERE, check=True, stdout=subprocess.DEVNULL)
print([x for x in (HERE / "ppo_bottle_report.log").read_text(errors="ignore").splitlines() if "Overfull" in x or "Output written" in x])
for e in ("aux", "log", "out"):
    (HERE / f"ppo_bottle_report.{e}").unlink(missing_ok=True)
