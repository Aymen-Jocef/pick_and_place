#!/bin/bash
# PPO baseline: train -> export -> evaluate -> save results. Stops at the first failed step.
# Run it again after an interruption: training continues from its checkpoint, finished steps are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
unset PYTHONPATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
PY=${VENV:-$HOME/venvs/x2pp}/bin/python
RUN=runs/ppo_box
trap 'echo "$(date "+%F %T") PIPELINE STOPPED: step \"$STEP\" failed"' ERR
step() { STEP=$1; echo "$(date '+%F %T') step: $STEP"; }

step train;            $PY -W ignore -m x2pp.rl.ppo train --run $RUN "$@"
step export
[ checkpoints/ppo_box.onnx -nt $RUN/best.pt ] || $PY -W ignore -m x2pp.rl.ppo export $RUN/best.pt checkpoints/ppo_box.onnx
step "evaluate, development seeds"
[ results/ppo_dev_box.json -nt checkpoints/ppo_box.onnx ] || $PY -m x2pp.rl.compare eval --policy checkpoints/ppo_box.onnx --start 700000 --out results/ppo_dev_box.json
step "evaluate, final seeds"
[ results/ppo_final_box.json -nt checkpoints/ppo_box.onnx ] || $PY -m x2pp.rl.compare eval --policy checkpoints/ppo_box.onnx --start 2100000 --out results/ppo_final_box.json
step "save summary";   $PY -m x2pp.rl.compare summary --run $RUN
echo "$(date '+%F %T') PIPELINE FINISHED"
