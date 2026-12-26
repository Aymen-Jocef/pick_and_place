# X2 Ultra pick and place with PPO, without demonstrations (MuJoCo)

Two policies for the AgiBot X2 Ultra, learned from a reward only, on a laptop CPU. The left **OmniHand** picks a 50 cl bottle, the right
**OmniPicker** picks a 10 cm box, and each is placed in a 20 x 15 cm tray. One file, `checkpoints/ppo_both.onnx`, holds both; the object
identity read from the tag selects the one that acts.

| 100 unseen randomised episodes per object | PPO | 95 % interval | Imitation (separate project) |
|---|---|---|---|
| Bottle, OmniHand | 100 / 100 | 96 to 100 % | 100 / 100 |
| Box, OmniPicker | 95 / 100 | 89 to 98 % | 98 / 100 |

Simulation only, one training run per object: nothing was tested on a real robot. PPO is about three times faster than imitation but rougher:
the box is squeezed hard and the bottle lands fast. Reports: [box](docs/report_ppo/ppo_report.pdf), [bottle](docs/report_ppo_bottle/ppo_bottle_report.pdf).
Method, reward corrections and results in detail: [docs/ppo.md](docs/ppo.md).

## Reproduce
Ubuntu 22.04, Python 3.10, no GPU needed. `make setup` needs `curl`.

```bash
make setup          # venv in ~/venvs/x2pp, packages, MuJoCo and rendering checks
make test           # simulator, safety filter, reward and export tests
make eval           # 100 episodes per object with checkpoints/ppo_both.onnx
make view           # watch both tasks in the MuJoCo window
make train-bottle   # 10 h in the background: train, evaluate, join, report (make train-box first)
make train-box      # 10 h in the background
scripts/status.sh   # progress of the training
```
Do not run two trainings at once: they share the CPU cores. The report scripts read the training log in `runs/`, which is not in the repository.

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
