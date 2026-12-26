#!/usr/bin/env bash
# Watch a PPO policy in the MuJoCo window. Works on a copy of the checkpoint, so a running training is not touched (only slowed down).
#   scripts/watch_ppo.sh bottle            newest policy of the bottle training
#   scripts/watch_ppo.sh box best          best validated policy of the box
#   scripts/watch_ppo.sh both              both tasks in turn, one policy file (exists once the bottle pipeline has finished)
#   scripts/watch_ppo.sh bottle --speed 0.5
set -euo pipefail
cd "$(dirname "$0")/.."
unset PYTHONPATH MUJOCO_GL
export OMP_NUM_THREADS=1
PY=${PY:-$HOME/venvs/x2pp/bin/python}
OBJ=box;    case "${1:-}" in box|bottle|both) OBJ=$1; shift;; esac
WHICH=ckpt; case "${1:-}" in ckpt|best) WHICH=$1; shift;; esac
[ $OBJ = both ] && exec "$PY" scripts/view.py --policy checkpoints/ppo_both.onnx "$@"
# without the training files (fresh clone): the exported policy
[ -f runs/ppo_$OBJ/$WHICH.pt ] || exec "$PY" scripts/view.py --policy checkpoints/ppo_$OBJ.onnx --object $OBJ "$@"
OUT=runs/watch; mkdir -p $OUT
cp runs/ppo_$OBJ/$WHICH.pt $OUT/$WHICH.pt
nice -n 19 "$PY" -W ignore -m x2pp.rl.ppo export $OUT/$WHICH.pt $OUT/$WHICH.onnx
exec nice -n 19 "$PY" scripts/view.py --policy $OUT/$WHICH.onnx --object $OBJ "$@"
