#!/bin/bash
# Imitation, from the demonstrations to the video: every number of the report. About 3.5 h on an i5-8300H.
#   scripts/launch.sh imitation bash scripts/pipeline.sh      detached; the same command continues after an interruption
# Finished steps are recorded in runs/steps and skipped. Stops at the first step that fails.
set -euo pipefail
cd "$(dirname "$0")/.."
unset PYTHONPATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
PY=${VENV:-$HOME/venvs/x2pp}/bin/python
mkdir -p runs/steps data
trap 'echo "$(date "+%F %T") PIPELINE STOPPED: step \"$STEP\" failed"' ERR
step() {
  STEP=$1; shift
  [ -f "runs/steps/$STEP" ] && return 0
  echo "$(date '+%F %T') step: $STEP"
  "$@"
  touch "runs/steps/$STEP"
}
dev() { for p in "$@"; do $PY -m x2pp.eval.evaluate --policy checkpoints/$p.pt -n 100 --start 600000 --out results/dev_$p.json; done; }

step demos            $PY -m x2pp.data.collect --out data/demos.npz --episodes 1500
step train_bc         bash scripts/train_all.sh bc
step train_dagger     bash scripts/train_all.sh dagger
step dev_main         dev mlp_bc mlp_dagger1 mlp_dagger2
step export           $PY -W ignore -m x2pp.policy.export checkpoints/mlp_dagger2.pt checkpoints/final.onnx
step final            $PY -m x2pp.eval.evaluate --policy checkpoints/final.onnx -n 100 --out results/final.json
step stress           $PY scripts/stress_test.py
step video            $PY scripts/make_video.py
step train_ablation   bash scripts/train_all.sh ablation
step dev_ablation     dev mlp_norand mlp_chunk1
step train_act        bash scripts/train_all.sh act
step dev_act          dev act_long
echo "$(date '+%F %T') PIPELINE FINISHED"
