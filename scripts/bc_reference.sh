#!/bin/bash
# Reference for the training variants: "bc" trained again with the machine free. The run in the pipeline shared the CPU with
# other programs and got 2329 updates in its 8 minutes instead of about 6000. DAgger started from that shorter run.
#   [WAIT_FOR=file] scripts/launch.sh bc_reference bash scripts/bc_reference.sh
set -euo pipefail
cd "$(dirname "$0")/.."
unset PYTHONPATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=${VENV:-$HOME/venvs/x2pp}/bin/python
if [ -n "${WAIT_FOR:-}" ]; then
  echo "$(date '+%F %T') waiting for $WAIT_FOR"
  until [ -f "$WAIT_FOR" ]; do sleep 30; done
fi
$PY -m x2pp.policy.train --threads 6 --eval-n 50 --kind mlp --data data/demos.npz --out checkpoints/mlp_bc_reference.pt --minutes 8 --evals 2
$PY -m x2pp.eval.evaluate --policy checkpoints/mlp_bc_reference.pt -n 100 --start 600000 --out results/dev_mlp_bc_reference.json
echo "$(date '+%F %T') FINISHED"
