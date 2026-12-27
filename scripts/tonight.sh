#!/bin/bash
# Start, or continue, the two remaining jobs: the imitation reference (10 min), then PPO for the box (about 10.5 h). Both are detached.
set -eu
cd "$(dirname "$0")/.."
IM=$(cd ../x2-pick-place && pwd)
if [ "$(cat "$IM/runs/jobs/bc_reference.exit" 2>/dev/null)" != 0 ]; then "$IM/scripts/launch.sh" bc_reference bash scripts/bc_reference.sh || true; fi
WAIT_FOR=$IM/runs/jobs/bc_reference.exit IMITATION=$IM scripts/launch.sh ppo_box bash scripts/ppo_pipeline.sh
