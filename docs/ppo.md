# PPO without demonstrations: box, then bottle

Question: what does the same task cost without the scripted expert? The imitation solution is a separate
project; only its numbers are kept here, for comparison (`results/imitation_reference.json`).

## Same as imitation
Simulator, randomisation ranges, 26 actions, 79 deployable observations, safety filter, success test, evaluator (`x2pp/eval/evaluate.py`),
validation seeds (600000+), development seeds (700000+) and final seeds (2100000+) of the box.

## Different, and why
| Item | PPO | Reason |
|---|---|---|
| Network output | Arms: change of the previous target, at most 0.04 rad per step. Hands: absolute position | Random absolute targets would jump and trigger the safety stop. The action sent to the simulator is still the same 26 values |
| Action chunking | None, one action per step | Exploration noise and credit are per step |
| Critic | Also sees the true state (30 extra values); not exported | Allowed in training only |
| Left arm | Controlled by the policy, small penalty for leaving its rest pose | Imitation learned from the demonstrations to keep it still |
| Training time limits | A knocked-over box ends a training episode | Saves simulation. The evaluation is unchanged |

## Reward
Reward per step: `r = Phi(s') - Phi(s)`. Progress pays once, waiting earns nothing, going back costs. Phi adds up over the stages:
reach 2 (grip centre above the box, fingers parallel to two faces, then down), grasp 1 (closing around the box, then both fingers touch), lift 2, move 3, place 1, release 2.
Success gives +5, failure loses Phi and 1 more. The reward contains knowledge about the task (which side to grasp, go in from above), but no
trajectory, no inverse kinematics and no expert action.

First version, 1.9 M steps, stopped: `r = 0.99 * Phi(s') - Phi(s)`. This form does not change which policy is optimal, so without a first success
it gives no lasting reason to approach the box. The policy moved away from it and closed the jaws. Kept in `runs/ppo_box_v1_discounted_shaping`.

Second version, 4 M steps, stopped: the target height rose with the misalignment, so resting one pad on top of the box, turned by 15 degrees,
was a local optimum (about 1.7 of 2 points). "Reach" and "grasp" also counted that pose. Now alignment and descent are separate terms, contact
counts only when the box is between the pads, and a test searches the approach reward for false optima. Kept in `runs/ppo_box_v2_resting_on_top`.

Third version (still with the old gripper model, two sliding jaws; kept in `runs/ppo_box_v3_sliding_jaws`): after 6.7 M steps the policy placed the box in the tray in 92 % of the training episodes but never released it, because
nothing was paid until a pad left the box. Since then, a quarter of the release points is paid for opening the gripper in the tray. Training
continued from the same checkpoint (the policy's own experience, no demonstration), so the steps before the change count in its total (37.7 M).

Fourth version, 19.7 M steps, stopped: first run with the corrected gripper (revolute, as in the URDF), an 8 cm box and the gentle-motion costs of the
bottle. The policy put the open gripper around the box and never closed it, because closing lowered the reward until both fingers touched. Kept in
`runs/ppo_box_v4_never_closes`.

Fifth version (the reported run): closing around the box pays from the first step. Trained from zero, 10 h.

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
| Success (95 % interval) | 98/100 (93.0 to 99.4) | 98/100 (93.0 to 99.4) |
| Failures | 1 knocked over, 1 safety stop | 2 not released |
| Mean time | 2.2 s | 5.9 s |
| Mean placement error | 22 mm | 12 mm |
| Successes less than 5 mm from the tray edge | 34 | 0 |
| Episodes where the workspace limit of the safety filter acted | 46 | 0 |
| Median (maximum) peak contact force, development seeds | 58 N (130) | 22 N (41) |
| Median angle between gripper and box faces while carrying, development seeds | 18 degrees | 1 degree |
| Low friction 0.25 to 0.4 | 9/40 | 33/40 |

- **Same success, worse grasp.** The box is lifted about 50 mm between the fingers, but the gripper is turned and presses near the edges. For about 10 % of
  the carry nothing touches the box. Likely reason: a box in the tray earns all earlier points, however it got there.
- **After the success** the policy goes back to the box (97 of 97 successes); in 10 the box no longer stands flat 2 s later. Episodes end at the success
  in training, so this was never learned.
- **All 5 failures** (2 final, 3 development) have a friction above 1.1: 5 of 37 such episodes, 0 of the other 163. The cause was not tested.
- **Other stress conditions** are close to imitation (`results/ppo_box_stress.json`).
- **Unused left arm:** moves by up to 0.94 rad (median over episodes) without need.
- **Cost of this run:** 30.5 M steps, 10 h on 4 cores. Validation first reached 50 % at 10.6 M steps (3.7 h), 90 % at 14.3 M (4.9 h), 95 % at 19.6 M (6.6 h).
  The kept policy is from 29.4 M steps (9.7 h). Not counted: about 63 M steps of the four earlier versions, and the time to design the reward.
- With `ppo_both.onnx` the same two seeds fail. One of them ends as "knocked over" instead of "safety stop": tiny rounding differences grow after the first contact.
- Sources: `scripts/ppo_motion.py`, `ppo_analysis.py`, `ppo_stress.py` with the argument `box`. Curves: `results/ppo_curves.png`; the drop at about 9 M steps is
  the curriculum making the task harder.

Limits: one training seed; reward corrected four times by looking at the behaviour; simulation only.

## Reading the results
`runs/ppo_box/metrics.jsonl` has one row per 8192 steps: environment steps, hours, level, success, stages, validation.
The kept policy is the one with the best validation success. One training seed only, so this is one sample of what PPO can do.

## Bottle (second policy)
Same method, left arm and OmniHand, with costs for hard contact and fast motion (`configs/ppo_bottle.yaml`, `BottleTask`). 29.8 M steps, 10 h.
Report: `docs/report_ppo_bottle/ppo_bottle_report.pdf`. Bottle, 100 final seeds (2000000 to 2000099), run once by the pipeline.

| | PPO | Imitation |
|---|---|---|
| Success (95 % interval) | 100/100 (96.3 to 100) | 99/100 (94.6 to 99.8) |
| Mean time | 1.9 s | 6.2 s |
| Median peak contact force, development seeds | 32 N | 21 N |
| Median downward speed when the bottle reaches the tray | 0.55 m/s | 0.07 m/s |
| Median largest movement of a right arm joint (unused) | 0.48 rad | 0.03 rad |

- Validation reached 50 % at 5.3 M steps (1.8 h) and 95 % at 6.8 M (2.3 h). The reward was not changed during the run.
- It holds the bottle during the carry and the bottle still stands 2 s after the success in 100/100 (`scripts/ppo_analysis.py bottle`).
- Weak points: hard landing (no cost for the impact between bottle and tray) and useless motion of the right arm.
- Stress test, same seeds as imitation: 40/40 in every condition except camera error x4, 37/40 (imitation 35/40) (`scripts/ppo_stress.py bottle`).
- `checkpoints/ppo_both.onnx` holds both policies, chosen by the object identity of the tag: bottle 100/100, box 98/100 on the final seeds.
- Trained before the box gripper was corrected (that gripper is on the other arm). All numbers above were measured again with the corrected model.
