#!/bin/bash
# PPO for the box: train -> export -> evaluate -> join with the bottle policy -> refresh the bottle numbers. Stops at the first failed step.
# Run it again after an interruption: training continues from its checkpoint, finished steps are skipped.
# WAIT_FOR=file: start when this file exists. IMITATION=folder: refresh the comparison numbers from the imitation project.
set -euo pipefail
cd "$(dirname "$0")/.."
unset PYTHONPATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
PY=${VENV:-$HOME/venvs/x2pp}/bin/python
RUN=${RUN:-runs/ppo_box}; C=checkpoints; R=results
trap 'echo "$(date "+%F %T") PIPELINE STOPPED: step \"$STEP\" failed"' ERR
step() { STEP=$1; echo "$(date '+%F %T') step: $STEP"; }

if [ -n "${WAIT_FOR:-}" ]; then step "wait for $WAIT_FOR"; until [ -f "$WAIT_FOR" ]; do sleep 20; done; fi
step train;   $PY -W ignore -m x2pp.rl.ppo train --config ppo --run $RUN "$@"
step export
[ $C/ppo_box.onnx -nt $RUN/best.pt ] || $PY -W ignore -m x2pp.rl.ppo export $RUN/best.pt $C/ppo_box.onnx
step "evaluate, development seeds"
[ $R/ppo_dev_box.json -nt $C/ppo_box.onnx ] || $PY -m x2pp.rl.compare eval --policy $C/ppo_box.onnx --start 700000 --out $R/ppo_dev_box.json
OK=$($PY -c "import json; print(json.load(open('$R/ppo_dev_box.json'))['summary']['box']['success'])")
if [ "$OK" -lt "${MIN_DEV:-50}" ]; then echo "Only $OK/100 on the development seeds: the final seeds are kept unused for a better policy."; exit 3; fi
step "evaluate, final seeds"
[ $R/ppo_final_box.json -nt $C/ppo_box.onnx ] || $PY -m x2pp.rl.compare eval --policy $C/ppo_box.onnx --start 2100000 --out $R/ppo_final_box.json
if [ -n "${IMITATION:-}" ]; then step "comparison numbers"; $PY -W ignore scripts/imitation_reference.py "$IMITATION"; fi
step motion;  $PY -W ignore scripts/ppo_motion.py box
$PY -W ignore scripts/ppo_analysis.py box
$PY -W ignore scripts/ppo_stress.py box
step summary; $PY -m x2pp.rl.compare summary --run $RUN
step "one file with both policies"
[ $C/ppo_both.onnx -nt $C/ppo_box.onnx ] || $PY -W ignore -m x2pp.rl.ppo export $RUN/best.pt $C/ppo_both.onnx --bottle runs/ppo_bottle/best.pt
$PY -m x2pp.rl.compare eval --objects bottle box --policy $C/ppo_both.onnx --start 2000000 --out $R/ppo_final_both.json
step "bottle numbers with the current model"
$PY -m x2pp.rl.compare eval --objects bottle --policy $C/ppo_bottle.onnx --start 600000 --out $R/ppo_dev_bottle.json
$PY -m x2pp.rl.compare eval --objects bottle --policy $C/ppo_bottle.onnx --start 2000000 --out $R/ppo_final_bottle.json
$PY -W ignore scripts/ppo_motion.py bottle
$PY -W ignore scripts/ppo_analysis.py bottle
$PY -W ignore scripts/ppo_stress.py bottle
$PY -m x2pp.rl.compare summary --run runs/ppo_bottle --object bottle
echo "$(date '+%F %T') PIPELINE FINISHED"
