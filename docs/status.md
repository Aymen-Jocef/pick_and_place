# Status

**Why everything is being redone (27 December 2026):** the OmniPicker was modelled with two sliding jaws. In AgiBot's URDF it opens with a
**revolute** joint, and each finger is a closed linkage. Branch `revolute-gripper` (in this project and in `../x2-pick-place`) has the real linkage and
an 8 cm box, because the real pads close flat only up to about 88 mm. The old state is on `ppo-release` here and on `main` there.

## Jobs, one after the other
| Job | Folder | What | Time |
|---|---|---|---|
| `imitation` | `../x2-pick-place` | demonstrations, training, DAgger, evaluation, video, ablations | about 3.5 h, started 26 December 23:58 |
| `ppo_box` | here | waits for `imitation`, then trains the box with gentle-motion costs, evaluates, joins it with the bottle policy | about 10.5 h |

The bottle policy of PPO is not retrained: it uses the other hand and still reaches 100/100 development episodes with the new model.

## Check
```bash
~/stage_ws/x2-pick-place-ppo/scripts/status.sh
tail -3 ~/stage_ws/x2-pick-place/runs/jobs/imitation.log
```

## Continue after an interruption (reboot, sleep)
```bash
cd ~/stage_ws/x2-pick-place && scripts/launch.sh imitation bash scripts/pipeline.sh
cd ~/stage_ws/x2-pick-place-ppo && WAIT_FOR=../x2-pick-place/runs/jobs/imitation.exit IMITATION=../x2-pick-place scripts/launch.sh ppo_box bash scripts/ppo_pipeline.sh
```
The jobs need no network. They do not survive a reboot, and pause if the laptop sleeps.

## Next
1. Imitation finished: new numbers and figures in the main report, README, assumptions and journal; ROS 2 check.
2. PPO finished: look at how the box is held, update both PPO reports, README and `ppo.md`.
3. If the results are good: merge `revolute-gripper` into `main` / `ppo-release` and push (deadline 30 December, 12:00).
