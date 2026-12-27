# Journal (problem, cause, fix)

All entries 24 December 2026 unless noted.

| # | Problem | Cause | Fix |
|---|---|---|---|
| 1 | No CUDA | The laptop runs the open `nouveau` driver; the NVIDIA driver is not installed, and installing it changes the system | Training on CPU (small policies) |
| 2 | `python3 -m venv` unavailable | `python3-venv` is not installed and needs sudo | venv made with the standalone `virtualenv.pyz` |
| 3 | `right_shoulder_pitch_link` could not be attached: repeated name `agibot` | Both URDFs carry the same mesh assets | Remove unused assets from each side before attaching |
| 4 | Saved XML did not load: `empty class name` | MjSpec keeps an empty nested default class after an attach with an empty prefix | Removed when saving; the builder reloads the file as a check |
| 5 | OmniPicker fingertips turn by 57 degrees when opening | In the URDF the outer links of the four-bar linkage are `fixed`, and mimic covers only the cranks | Two coupled slides with the URDF pads, 120 mm stroke, 30 N. **Wrong, replaced in #21** |
| 6 | Thumb blocked in the hand test | At the test pose the thumb touched the desk | Test with raised forearms |
| 7 | Reachability 0 % everywhere | The robot-only model had the pelvis at z = 0 | Pelvis height set in the robot builder |
| 8 | Box pushed over at the start and at the retreat | Rest pose too close to the box; straight-back retreat pushes the wrist into the torso | New rest pose; vertical insertion and retreat |
| 9 | Arms stuck during the pre-grasp | Differential IK in a local minimum at joint limits (wrist pitch is only +-30 degrees) | One posture branch per arm used as null-space target; pre-grasp in joint space |
| 10 | Box could not be placed parallel to the tray | Gripper direction below 0.4 rad is not reachable near the body midline | Tray turned by 17 degrees, box placed at 0.45 rad |
| 11 | Box yaw of +-45 degrees not reachable | Same limit, checked over the whole zone | Range +-30 degrees around 25 degrees |
| 12 | Tag never visible | The torso collision box contained the head camera | Lower torso box |
| 13 | Expert dropped from 98 % to 45 % with action noise | The expert used its own noisy command as reference, so the noise became a random walk | Reference = clean command; labels lead back to the nominal path |
| 14 | pytest crashed on ROS plugins | ROS 2 adds itself to `PYTHONPATH` | `PYTHONPATH` cleared in the Makefile |
| 15 | Box resting on the tray rim (6 of 10 box failures of the first policy) | The expert's goal was 11 mm off centre across the narrow side | Goal centred; box data collected again (80 % to 90 %) |
| 16 | Safety stops on the box | Five of six re-run episodes also failed without the stop: the box was tilted by a pad, or the jaws closed on nothing. The stop was right | Thresholds unchanged; two DAgger rounds on the insertion (90 % to 95 % on development seeds) |
| 17 | The transformer was worse than the MLP on the box (64 %) | Only 1724 updates in 25 minutes on CPU, against 6000 in 8 minutes for the MLP | Longer run (75 min, 5162 updates): 99 bottle, 85 box. Still below the MLP after 8 min (99, 90), so the MLP is kept |
| 18 | The two failures of the final evaluation | The camera calibration error moves the measured box by 5 to 12 mm; one pad lands on the top edge of the box, 10 mm of margin per side is not enough | Not fixed. Next step: better calibration, or a second look from close |
| 19 | Ablations, 100 development episodes per object (bottle / box) | Reference MLP 99 / 90. Geometry-only randomisation 96 / 77. No chunking 77 / 0 | Both kept in the method. One training run each, so small differences mean little |
| 20 | A fresh clone missed `pupil-apriltags` (only used by the tag calibration script) | It was installed by hand and not listed | Added to `requirements.txt`. In a fresh clone and a new venv, `make setup`, `make test`, `make eval` and `make video` work, and all 200 episodes have the same outcome as `results/final.json` |

Entries 15 to 19 were measured with the first gripper model (sliding jaws, 10 cm box). From here on, 26 and 27 December:

| # | Problem | Cause | Fix |
|---|---|---|---|
| 21 | The OmniPicker does not slide: it opens with a revolute joint | My shortcut in #5. The URDF fixes the outer links only because it cannot describe closed loops | Linkage rebuilt: URDF crank and mimic joint, hinges on the outer links, two closing constraints. 128 mm opening (vendor 120), 30 N |
| 22 | A 10 cm box is not held reliably by the real linkage | The fingertips turn when they open, and close flat only up to about 88 mm | 8 cm box with a 64 mm tag. Demonstrations, training and every evaluation done again |
| 23 | Final evaluation with the real linkage | | Bottle 99/100, box 98/100, run once |
| 24 | The three failures of the final evaluation | Box (2): it tilts by 10 to 13 degrees in the gripper (typically 2) and the policy never opens. Bottle (1): the open hand's thumb keeps touching the bottle in the tray | Not fixed. More DAgger data from tilted grasps would be the next step |
| 25 | Box 33/40 with friction 0.25 to 0.4 | Below the training range of 0.5 to 1.2; the bottle is not affected | Reported as a limit |
| 26 | The first training stage got 2329 updates in 8 minutes instead of about 6000 | Other programs were using the CPU | Trained again with the machine free (`scripts/bc_reference.sh`, 6425 updates): 99 / 98 on the development seeds, against 97 / 93 for the short run and 99 / 97 after DAgger. So DAgger brought no measurable gain. The final policy is unchanged: its evaluation was already done |
