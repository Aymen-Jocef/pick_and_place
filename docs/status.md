# Status

**Why everything is being redone (27 December 2026):** the OmniPicker was modelled with two sliding jaws. In AgiBot's URDF it opens with a
**revolute** joint, and each finger is a closed linkage. Branch `revolute-gripper` (in this project and in `../x2-pick-place`) has the real linkage and
an 8 cm box, because the real pads close flat only up to about 88 mm. The old state is on `ppo-release` here and on `main` there.

## Jobs, one after the other
| Job | Folder | What | Time |
|---|---|---|---|
| `imitation` | `../x2-pick-place` | demonstrations, training, DAgger, evaluation, video, ablations | **finished** 27 December 02:55: bottle 99/100, box 98/100 |
| `ppo_box` | here | second try, started 27 December: waits for `bc_reference`, then trains the box, evaluates, joins it with the bottle policy | about 10.5 h |
| `bc_reference` | `../x2-pick-place` | first imitation stage again with the machine free (reference of the report's variants) | about 10 min, runs first |

The bottle policy of PPO is not retrained: it uses the other hand and still reaches 100/100 development episodes with the new model.

**First try stopped after 5.7 h** (`runs/ppo_box_v4_never_closes`): the policy put the open gripper around the box and never closed it, because closing lowered
the reward until both fingers touched, and the real gripper needs about 15 steps for that. Closing around the box now pays from the first step, as for the bottle.

## Check
```bash
~/stage_ws/x2-pick-place-ppo/scripts/status.sh
tail -3 ~/stage_ws/x2-pick-place/runs/jobs/imitation.log
```

## Continue after an interruption (reboot, sleep)
```bash
cd ~/stage_ws/x2-pick-place-ppo && IMITATION=../x2-pick-place scripts/launch.sh ppo_box bash scripts/ppo_pipeline.sh
cd ~/stage_ws/x2-pick-place && scripts/launch.sh bc_reference bash scripts/bc_reference.sh
```
The jobs need no network. They do not survive a reboot, and pause if the laptop sleeps.

## Next
1. Imitation: texts updated, ROS 2 checked. Left: `docs/report/build.py` after `bc_reference`, and the PPO sentence of the main report (still the old box score).
2. PPO finished: look at how the box is held, update both PPO reports, README and `ppo.md`.
3. If the results are good: merge `revolute-gripper` into `main` / `ppo-release` and push (deadline 30 December, 12:00).
