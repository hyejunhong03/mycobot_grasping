#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
source /opt/ros/humble/setup.bash
source install/local_setup.bash
export ROS_DOMAIN_ID=121 ROS_LOCALHOST_ONLY=1 GAZEBO_MASTER_URI=http://127.0.0.1:11355
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
base=experiments/vla/artifacts/w1_series_20261118
exec 9>"$base/runner.lock"
flock -n 9 || { echo 'Another W1 operation is active'; exit 1; }
run_id=$(date +%Y%m%d_%H%M%S)
python3 -u experiments/vla/b_sim_session.py --log "$base/gazebo_$run_id.log" python3 -u experiments/vla/w1_evaluate.py 2>&1 | tee "$base/evaluation_$run_id.log"
