# PPO without demonstrations: box, then bottle

Question: what does the same task cost without the scripted expert? The imitation solution is a separate
project; only its numbers are kept here, for comparison (`results/imitation_reference.json`).

## Same as imitation
Simulator, randomisation ranges, 26 actions, 79 deployable observations, safety filter, success test, evaluator (`x2pp/eval/evaluate.py`),
validation seeds (600000+), development seeds (700000+) and final seeds (2100000+) of the box.

## Different, and why
| Item | PPO | Reason |
|---|---|---|
| Network output | Arms: change of the previous target, at most 0.06 rad per step. Hands: absolute position | Random absolute targets would jump and trigger the safety stop. The action sent to the simulator is still the same 26 values |
| Action chunking | None, one action per step | Exploration noise and credit are per step |
| Critic | Also sees the true state (30 extra values); not exported | Allowed in training only |
| Left arm | Controlled by the policy, small penalty for leaving its rest pose | Imitation learned from the demonstrations to keep it still |
| Training time limits | A knocked-over box ends a training episode | Saves simulation. The evaluation is unchanged |

## Reward
Reward per step: `r = Phi(s') - Phi(s)`. Progress pays once, waiting earns nothing, going back costs. Phi adds up over the stages:
reach 2 (grip centre above the box, jaws parallel to two faces, then down), grasp 1 (both pads touch), lift 2, move 3, place 1, release 2.
Success gives +5, failure loses Phi and 1 more. The reward contains knowledge about the task (which side to grasp, go in from above), but no
trajectory, no inverse kinematics and no expert action.

First version, 1.9 M steps, stopped: `r = 0.99 * Phi(s') - Phi(s)`. This form does not change which policy is optimal, so without a first success
it gives no lasting reason to approach the box. The policy moved away from it and closed the jaws. Kept in `runs/ppo_box_v1_discounted_shaping`.

Second version, 4 M steps, stopped: the target height rose with the misalignment, so resting one pad on top of the box, turned by 15 degrees,
was a local optimum (about 1.7 of 2 points). "Reach" and "grasp" also counted that pose. Now alignment and descent are separate terms, contact
counts only when the box is between the pads, and a test searches the approach reward for false optima. Kept in `runs/ppo_box_v2_resting_on_top`.

Third version (the reported run): after 6.7 M steps the policy placed the box in the tray in 92 % of the training episodes but never released it, because
nothing was paid until a pad left the box. Since then, a quarter of the release points is paid for opening the gripper in the tray. Training
continued from the same checkpoint (the policy's own experience, no demonstration), so the steps before the change count in the total.

Exact formulas, observation and action tables, and all PPO parameters with the reason for each: appendix of both reports (`docs/ppo_settings.tex`).

## Curriculum
Starts with 10 % of every randomisation range. +10 % each time 70 % of the last 200 training episodes succeed at the current level.
Validation always uses 100 %.

## Speed
Random policy: 375 policy steps/s with 1 process, 1366 with 4, 1408 with 8 (4 physical cores). 4 are used, at low priority.

## Results
Box, 100 final seeds (2100000 to 2100099), the same for both methods, run once. Source: `results/ppo_summary.json`.

| | PPO | Imitation (final) |
|---|---|---|
| Success (95 % interval) | 95/100 (88.8 to 97.8) | 98/100 (93.0 to 99.4) |
| Failures | 2 safety stops, 2 knocked over, 1 not released | 1 safety stop, 1 missed grasp |
| Mean time | 2.0 s | 5.5 s |
| Mean placement error | 20 mm | 12 mm |
| Median over episodes of the peak torque, first shoulder joint / elbow (limits 60 / 36 Nm) | 23.4 / 7.8 Nm | 7.0 / 5.9 Nm |
| Episodes with a joint at its torque limit | up to 7 per joint | 0 |
| Velocity clamps per episode | 83 | 17 |
| Episodes where the workspace limit of the safety filter acted | 100 | 0 |

- **Success: no clear difference.** No seed failed for both (5 against 2 failures, exact McNemar test p = 0.45). On the development seeds PPO also had 95/100.
- **PPO moves faster but much more roughly.** Nothing in its reward asks for smooth or gentle motion, and it leans on the safety filter in every
  episode. Imitation copies the calm speed of the expert. On a real robot the imitation policy is the safer choice of the two.
- **Contact is about 9 times harder.** Successful episodes on the development seeds: median peak contact force 92 N (imitation 10 N), median largest
  box tilt 15 degrees (2), median top gripper speed 1.1 m/s (0.3). Source: `scripts/ppo_motion.py`, `results/ppo_motion.json`.
- **The grip is real but loose:** median lift 117 mm in the successful final episodes, carry about 0.5 s, and no contact with the box for a median
  5 % of the carry (at most 20 %).
- **All five failures start the same way:** the gripper arrives fast, touches the box before it is aligned and tips it, within about a second.
- **Cost of this run:** 37.7 M steps, 10 h on 4 cores. Validation first reached 50 % at 11.3 M steps (3.0 h), 90 % at 16.6 M (4.4 h), 95 % at
  30.1 M (8.0 h). The kept policy is from 36.9 M steps (9.8 h). Not counted: about 6 M steps of the two stopped versions, and the time to design the reward.
- Curves: `results/ppo_curves.png`. The drop of the stage curves at 7 M steps is the curriculum making the task harder.

Limits: one training seed; reward corrected three times by looking at the behaviour; simulation only.

## Reading the results
`runs/ppo_box/metrics.jsonl` has one row per 8192 steps: environment steps, hours, level, success, stages, validation.
The kept policy is the one with the best validation success. One training seed only, so this is one sample of what PPO can do.

## Bottle (second policy)
Same method, left arm and OmniHand, with costs for hard contact and fast motion (`configs/ppo_bottle.yaml`, `BottleTask`). 29.8 M steps, 10 h.
Report: `docs/report_ppo_bottle/ppo_bottle_report.pdf`. Bottle, 100 final seeds (2000000 to 2000099), run once by the pipeline.

| | PPO | Imitation |
|---|---|---|
| Success (95 % interval) | 100/100 (96.3 to 100) | 100/100 (96.3 to 100) |
| Mean time | 1.9 s | 6.2 s |
| Median peak contact force, development seeds | 31 N | 21 N |
| Median downward speed when the bottle reaches the tray | 0.55 m/s | 0.08 m/s |
| Median largest movement of a right arm joint (unused) | 0.48 rad | 0.03 rad |

- Validation reached 50 % at 5.3 M steps (1.8 h) and 95 % at 6.8 M (2.3 h). The reward was not changed during the run.
- It holds the bottle during the carry and the bottle still stands 2 s after the success in 100/100 (`scripts/ppo_bottle_analysis.py`).
- Weak points: hard landing (no cost for the impact between bottle and tray) and useless motion of the right arm.
- Stress test, same seeds as imitation: 40/40 in every condition except camera error x4, 37/40 (imitation 35/40) (`scripts/ppo_bottle_stress.py`).
- `checkpoints/ppo_both.onnx` holds both policies, chosen by the object identity of the tag: bottle 100/100, box 95/100 on the final seeds.
