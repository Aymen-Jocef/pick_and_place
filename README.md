# X2 Ultra pick and place (MuJoCo, imitation learning)

A learned policy for the AgiBot X2 Ultra with an **OmniHand on the left** and an **OmniPicker on the right**. It picks a 50 cl bottle (left hand,
wrap grasp) or a 10 cm box (right gripper) from a desk and places it in a 20 x 15 cm tray.

| Final evaluation, 100 unseen randomised episodes per object | Success | 95 % interval |
|---|---|---|
| Bottle, OmniHand | 100 / 100 | 96 to 100 % |
| Box, OmniPicker | 98 / 100 | 93 to 99 % |

Simulation only: nothing was tested on a real robot. Report: `docs/report/report.pdf`. Video: `results/video.mp4`.

## Reproduce

Ubuntu 22.04, Python 3.10, no GPU needed.

```bash
make setup        # venv in ~/venvs/x2pp, packages, MuJoCo and rendering checks
make test         # unit tests (safety filter, observations, IK, replay)
make eval         # 100 episodes per object with checkpoints/final.onnx, under a minute on 8 threads
make view         # watch the policy live in the MuJoCo window
make video        # results/video.mp4 (about 3 minutes), from the seeds of the evaluation
make ros          # policy node and simulated robot over ROS 2 Humble (needs /opt/ros/humble)
```
`make eval` uses fixed seeds; small differences between machines are possible because of floating point.

From scratch: `make model` (clones the official URDF and rebuilds `assets/robot`), `make demos` (about 8 min), `make train` (about 3 h, CPU).
`make setup` needs `curl`; ROS needs `rclpy`, `sensor_msgs` and `geometry_msgs`. Off-screen rendering uses EGL (OSMesa did not work on the development machine).

## How it works

1. `x2pp/model/build_hybrid.py` joins the left side of the OmniHand URDF and the right side of the OmniPicker URDF with `MjSpec`.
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
| `results/` | evaluation files with every episode, stress test, tag calibration, reachability |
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
