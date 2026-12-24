#!/bin/bash
# All training runs of the report. Usage: train_all.sh [bc] [dagger] [ablation] [act]   (default: all, about 3 h on an i5-8300H)
set -e
cd "$(dirname "$0")/.."
unset PYTHONPATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=${VENV:-$HOME/venvs/x2pp}/bin/python
collect() { $PY -m x2pp.data.collect "$@"; }
train() { $PY -m x2pp.policy.train --threads 6 --eval-n 50 "$@"; }
for stage in ${@:-bc dagger ablation act}; do
  case $stage in
    bc) train --kind mlp --data data/demos.npz --out checkpoints/mlp_bc.pt --minutes 8 --evals 2 ;;
    dagger)
      collect --policy checkpoints/mlp_bc.pt --out data/dagger1_box.npz --objects box --episodes 1200 --seed 3000000
      collect --policy checkpoints/mlp_bc.pt --out data/dagger1_bottle.npz --objects bottle --episodes 400 --seed 3500000
      train --kind mlp --init checkpoints/mlp_bc.pt --data data/demos.npz data/dagger1_*.npz --out checkpoints/mlp_dagger1.pt --minutes 12 --evals 2
      collect --policy checkpoints/mlp_dagger1.pt --out data/dagger2_box.npz --objects box --episodes 1200 --seed 4000000
      train --kind mlp --init checkpoints/mlp_dagger1.pt --data data/demos.npz data/dagger1_*.npz data/dagger2_box.npz --out checkpoints/mlp_dagger2.pt --minutes 15 --evals 2 ;;
    ablation)   # same training time and number of episodes as "bc"
      collect --no-rand --out data/demos_norand.npz --episodes 1500 --seed 5000000
      train --kind mlp --data data/demos_norand.npz --out checkpoints/mlp_norand.pt --minutes 8 --evals 2
      train --kind mlp --chunk 1 --data data/demos.npz --out checkpoints/mlp_chunk1.pt --minutes 8 --evals 2 ;;
    act) train --kind act --data data/demos.npz --out checkpoints/act_long.pt --minutes 75 --evals 3 ;;
  esac
done
