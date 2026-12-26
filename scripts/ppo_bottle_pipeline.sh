#!/bin/bash
# PPO for the bottle: train -> export -> evaluate -> join with the box policy -> report. Stops at the first failed step.
# Run it again after an interruption: training continues from its checkpoint, finished steps are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
unset PYTHONPATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
PY=${VENV:-$HOME/venvs/x2pp}/bin/python
RUN=runs/ppo_bottle; C=checkpoints; R=results
trap 'echo "$(date "+%F %T") PIPELINE STOPPED: step \"$STEP\" failed"' ERR
step() { STEP=$1; echo "$(date '+%F %T') step: $STEP"; }

step train;   $PY -W ignore -m x2pp.rl.ppo train --config ppo_bottle --run $RUN "$@"
step export
[ $C/ppo_bottle.onnx -nt $RUN/best.pt ] || $PY -W ignore -m x2pp.rl.ppo export $RUN/best.pt $C/ppo_bottle.onnx
step "evaluate, development seeds"
[ $R/ppo_dev_bottle.json -nt $C/ppo_bottle.onnx ] || $PY -m x2pp.rl.compare eval --objects bottle --policy $C/ppo_bottle.onnx --start 600000 --out $R/ppo_dev_bottle.json
step "motion, development seeds"
[ $R/ppo_bottle_motion.json -nt $C/ppo_bottle.onnx ] || $PY -W ignore scripts/ppo_motion.py bottle
OK=$($PY -c "import json; print(json.load(open('$R/ppo_dev_bottle.json'))['summary']['bottle']['success'])")
if [ "$OK" -ge "${MIN_DEV:-50}" ]; then
  step "evaluate, final seeds"
  [ $R/ppo_final_bottle.json -nt $C/ppo_bottle.onnx ] || $PY -m x2pp.rl.compare eval --objects bottle --policy $C/ppo_bottle.onnx --start 2000000 --out $R/ppo_final_bottle.json
  step "save summary"; $PY -m x2pp.rl.compare summary --run $RUN --object bottle
  step "one file with both policies"
  [ $C/ppo_both.onnx -nt $C/ppo_bottle.onnx ] || $PY -W ignore -m x2pp.rl.ppo export runs/ppo_box/best.pt $C/ppo_both.onnx --bottle $RUN/best.pt
  [ $R/ppo_final_both.json -nt $C/ppo_both.onnx ] || $PY -m x2pp.rl.compare eval --objects bottle box --policy $C/ppo_both.onnx --start 2000000 --out $R/ppo_final_both.json
else
  echo "Only $OK/100 on the development seeds: the final seeds are kept unused for a better policy."
fi
step report;  $PY -W ignore docs/report_ppo_bottle/build.py
echo "$(date '+%F %T') PIPELINE FINISHED"
