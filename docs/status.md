# Status

**Nothing is running.** Both PPO jobs ended with exit code 0.

| Job | Ended | Final seeds | Imitation | Report |
|---|---|---|---|---|
| `ppo` (box) | 25 December 2026, 11:15 | 95/100 | 98/100 | `docs/report_ppo/ppo_report.pdf` |
| `ppo_bottle` | 26 December 2026, 09:51 | 100/100 | 100/100 | `docs/report_ppo_bottle/ppo_bottle_report.pdf` |

Both tasks in one file: `checkpoints/ppo_both.onnx` (bottle 100/100, box 95/100). Details: `docs/ppo.md`.

This is the PPO project only. The imitation project is `../x2-pick-place`; just its numbers are kept here (`results/imitation_reference.json`).

## Look at it
```bash
cd ~/stage_ws/x2-pick-place-ppo
scripts/watch_ppo.sh both        # both tasks in the MuJoCo window
scripts/status.sh                # state of the jobs
```

## Next (to decide)
1. Push this project to its own GitHub repository (branch `ppo-release`, without the imitation history), and decide if the reports are sent with
   the main report (deadline 30 December, 12:00). The sentence about PPO in the main report is corrected.
2. Optional: train the box again with the gentle-motion costs (10 h), and add a cost on the landing speed for both objects.

Long jobs: `scripts/launch.sh NAME COMMAND...` (log, PID and exit code in `runs/jobs/`; the same command continues after an interruption). They need no
network and survive closing VS Code, but not a reboot. Do not run two at once: they share 4 cores, and training budgets are in hours.
