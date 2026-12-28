# Status

**28 December 2026: all training is finished.** Nothing is running.

| Final test, 100 episodes each | PPO | Imitation (`../x2-pick-place`) |
|---|---|---|
| Bottle | 100/100 | 99/100 |
| Box, 8 cm, revolute gripper | 98/100 | 98/100 |

PPO holds the box badly (turned gripper, 9/40 with a slippery box): see `docs/report_ppo/ppo_report.pdf`.

## Next
1. Merge `revolute-gripper` into `ppo-release` and push it to the GitHub branch `ppo-training`.
2. Optional, one more night: pay for the tray only if the box was held straight, add low friction, continue episodes after the success.

`scripts/status.sh` shows the last training.
