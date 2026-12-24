#!/bin/bash
# Policy node and simulated robot in two processes over ROS 2 (this machine only). Usage: run_ros_test.sh [episodes per object]
cd "$(dirname "$0")/.."
source /opt/ros/humble/setup.bash
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=87 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/ros2_ws/src/x2_policy_node:$PYTHONPATH"
PY=${VENV:-$HOME/venvs/x2pp}/bin/python
for obj in bottle box; do
  for seed in $(seq 1 "${1:-2}"); do
    $PY -m x2_policy_node.policy_node & P=$!
    $PY -m x2_policy_node.sim_bridge --ros-args -p object:=$obj -p seed:=$seed
    kill -INT $P; wait $P
  done
done
