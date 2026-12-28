# X2 Ultra pick and place (MuJoCo, imitation learning)

A learned policy for the AgiBot X2 Ultra with an **OmniHand on the left** and an **OmniPicker on the right**. It picks a 50 cl bottle (left hand,
wrap grasp) or an 8 cm box (right gripper) from a desk and places it in a 20 x 15 cm tray.

| Final evaluation, 100 unseen randomised episodes per object | Success | 95 % interval |
|---|---|---|
| Bottle, OmniHand | 99 / 100 | 95 to 100 % |
| Box, OmniPicker | 98 / 100 | 93 to 99 % |

Simulation only: nothing was tested on a real robot. Report: `docs/report/report.pdf`. Videos: `results/video.mp4`, and
[`results/video_poses.mp4`](results/video_poses.mp4) with successes and failures from different start poses.

## Run it on your machine

You need Ubuntu 22.04 (the only system tested), Python 3.10, `git`, `make` and `curl`, and about 2 GB of disk space. No GPU, no ROS and no robot
are needed: the trained policy is in the repository and runs in the MuJoCo simulator.

**1. Get the code**
```bash
git clone https://github.com/aymen-jocef/pick_and_place.git
cd pick_and_place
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
(`results/placement.json`).

**4. Check the results**
```bash
make test         # unit tests, less than a minute
make eval         # 100 episodes per object, about a minute on 8 threads; writes `results/final.json`
```
Expected: bottle 99/100, box 98/100. Small differences between machines are possible because of floating point.

| Problem | Solution |
|---|---|
| `make setup` fails at the rendering check (EGL) | `sudo apt install libegl1 libgl1` |
| `make view` opens no window | it needs a screen; over SSH use `make eval` instead |
| Another place for the environment | add `VENV=/your/path` to every `make` command |

A second solution, trained with PPO and without demonstrations, is on the
[`ppo-training`](https://github.com/aymen-jocef/pick_and_place/tree/ppo-training) branch, with its own README.

### More commands
```bash
make video-poses  # results/video_poses.mp4: successes and failures from different start poses
make video        # results/video.mp4 (about 1 minute long), from the seeds of the evaluation
make ros          # policy node and simulated robot over ROS 2 Humble (needs /opt/ros/humble)
```
From scratch: `make model` (clones the official URDF and rebuilds `assets/robot`), `make demos` (about 20 min), `make train` (about 3 h, CPU).
ROS needs `rclpy`, `sensor_msgs` and `geometry_msgs`. Off-screen rendering uses EGL (OSMesa did not work on the development machine).

## How it works

1. `x2pp/model/build_hybrid.py` joins the left side of the OmniHand URDF and the right side of the OmniPicker URDF with `MjSpec`.
   The OmniPicker keeps its revolute motor joint, and its two finger linkages are closed again (`scripts/check_gripper.py` checks them).
2. `x2pp/expert` holds a scripted expert (IK and waypoints) that uses the true state of the simulation. It only makes demonstrations.
3. `x2pp/data/collect.py` runs it in randomised scenes and stores the noisy, deployable observations of the successful episodes.
4. `x2pp/policy` trains a network that predicts the next 20 actions (30 Hz). At run time overlapping predictions are averaged.
5. Two DAgger rounds: the policy drives, the expert takes over and shows the correction.
6. `x2pp/safety/filter.py` limits velocity, joints and hand workspace, and stops the robot when the policy leaves its normal range.

**Learned:** approach, grasp, transport, placement, release. **Not learned:** object identity and arm choice (one-hot input), tag detection, safety filter.

| Path | Content |
|---|---|
| `configs/` | scene, randomisation, training, safety limits |
| `checkpoints/` | `final.onnx` and the checkpoints of every run in the report |
| `results/` | evaluation files with every episode, stress test, placement test, tag calibration, reachability |
| `docs/` | journal, assumptions and randomisation ranges, deployment notes, report |
| `ros2_ws/src/x2_policy_node` | ROS 2 node and simulation bridge |

## Reused work

| Source | Use | Licence |
|---|---|---|
| [AgibotTech/agibot_x2_urdf](https://github.com/AgibotTech/agibot_x2_urdf) | URDF values and meshes (simplified) in `assets/robot`; commit in `third_party/COMMITS.txt` | Mulan PSL v2, copy in `assets/robot/LICENSE_agibot` |
| [MuJoCo](https://github.com/google-deepmind/mujoco) | Physics and rendering | Apache 2.0 |
| [pupil-apriltags](https://github.com/pupil-labs/apriltags) | Tag detection in the calibration script | MIT |
| Zhao et al., [ACT](https://arxiv.org/abs/2304.13705) | Idea of action chunking and temporal ensembling; no code copied | paper |
| Ross et al., [DAgger](https://arxiv.org/abs/1011.0686) | Idea; no code copied | paper |

The code in this repository was written with the help of Claude Code.
