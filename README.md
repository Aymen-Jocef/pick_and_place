# X2 Ultra pick and place with PPO, without demonstrations (MuJoCo)

Two policies for the AgiBot X2 Ultra, learned from a reward only, on a laptop CPU. The left **OmniHand** picks a 50 cl bottle, the right
**OmniPicker** picks an 8 cm box, and each is placed in a 20 x 15 cm tray. One file, `checkpoints/ppo_both.onnx`, holds both; the object
identity read from the tag selects the one that acts.

| 100 unseen randomised episodes per object | PPO | 95 % interval | Imitation (separate project) |
|---|---|---|---|
| Bottle, OmniHand | 100 / 100 | 96 to 100 % | 99 / 100 |
| Box, OmniPicker | 98 / 100 | 93 to 99 % | 98 / 100 |

Simulation only, one training run per object: nothing was tested on a real robot. PPO is about three times faster than imitation but rougher:
the bottle lands fast, and the box is held with a turned gripper that fails when the box is slippery (9 / 40, imitation 33 / 40). Reports: [box](docs/report_ppo/ppo_report.pdf), [bottle](docs/report_ppo_bottle/ppo_bottle_report.pdf).
Method, reward corrections and results in detail: [docs/ppo.md](docs/ppo.md).
Video with successes and failures from different start poses, at half speed: [results/ppo_video_poses.mp4](results/ppo_video_poses.mp4) (`make video-poses`).

## Run it on your machine

You need Ubuntu 22.04 (the only system tested), Python 3.10, `git`, `make` and `curl`, and about 2 GB of disk space. No GPU, no ROS and no robot
are needed: the trained policy is in the repository and runs in the MuJoCo simulator.

**1. Get the code**
```bash
git clone -b ppo-training --single-branch https://github.com/aymen-jocef/pick_and_place.git pick_and_place_ppo
cd pick_and_place_ppo
```

**2. Install** (once). It creates a Python environment in `~/venvs/x2pp`, without `sudo`, and ends with a rendering check.
```bash
make setup
```

**3. Watch the robot.** A window opens; the robot gets new random scenes, bottle and box in turn, until you close it.
```bash
make view
make view ARGS="--object bottle"               # one object only: bottle or box
make view ARGS="--object box --speed 0.5"      # slow motion
make view ARGS="--object box --seed 2100000"   # one episode of the final test, repeated
make view ARGS="--object box --pos 5 -4 --turn 20"   # choose where the object starts
```
`--pos X Y` is in cm from the usual place: X away from the robot, Y to the robot's left. `--turn` is in degrees, for the box. Trained range: 6 cm and
30 degrees. Without these options the start is random in every episode. Up to about 8 cm usually works; farther away the robot fails more often
(`results/ppo_placement.json`).

**4. Check the results**
```bash
make test         # unit tests, less than a minute
make eval         # 100 episodes per object, about a minute on 8 threads; writes `results/eval.json`
```
Expected: bottle 100/100, box 98/100. Small differences between machines are possible because of floating point.

| Problem | Solution |
|---|---|
| `make setup` fails at the rendering check (EGL) | `sudo apt install libegl1 libgl1` |
| `make view` opens no window | it needs a screen; over SSH use `make eval` instead |
| Another place for the environment | add `VENV=/your/path` to every `make` command |

The imitation solution is on the [`main`](https://github.com/aymen-jocef/pick_and_place) branch. Both can use the same environment: if you
already ran `make setup` there, you can skip step 2.

### Train it again
```bash
make train-box      # 10 h in the background: train, evaluate
make train-bottle   # 10 h in the background, after the box: train, evaluate, join both policies, report (needs LaTeX)
scripts/status.sh   # progress
```
Do not run both at once: they share the CPU cores. After an interruption, the same command continues from the last checkpoint. Training again
replaces the files in `checkpoints/` and `results/`.

## How it works
1. `x2pp/env/sim.py`: simulator with randomised objects, masses, friction, delays and camera errors. The policy sees only signals that exist on the robot.
2. `x2pp/rl/task.py`: staged reward (reach, grasp, lift, move, place, release), termination, and the true state that only the critic sees.
3. `x2pp/rl/ppo.py`: PPO, a curriculum that widens the randomisation, resumable checkpoints, ONNX export.
4. `x2pp/safety/filter.py`: limits speed, joints and hand workspace, and stops the robot when the policy leaves its normal range.

| Path | Content |
|---|---|
| `configs/` | scene, randomisation, safety limits, PPO settings per object |
| `checkpoints/` | exported policies: box, bottle, both |
| `results/` | evaluations with every episode, motion, stress test; `imitation_reference.json` holds the imitation numbers used for comparison |
| `docs/` | reports, method, assumptions of the robot model |

## Reused work
| Source | Use | Licence |
|---|---|---|
| [AgibotTech/agibot_x2_urdf](https://github.com/AgibotTech/agibot_x2_urdf) | URDF values and meshes (simplified) in `assets/robot`; commit in `third_party/COMMITS.txt` | Mulan PSL v2, copy in `assets/robot/LICENSE_agibot` |
| [MuJoCo](https://github.com/google-deepmind/mujoco) | Physics and rendering | Apache 2.0 |
| Schulman et al., [PPO](https://arxiv.org/abs/1707.06347) | Algorithm; own implementation | paper |

The simulator, safety filter and evaluator are shared with the imitation project. The code was written with the help of Claude Code.
