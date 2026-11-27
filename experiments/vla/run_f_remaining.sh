#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
source /opt/ros/humble/setup.bash
source install/local_setup.bash
export ROS_DOMAIN_ID=121 ROS_LOCALHOST_ONLY=1
export GAZEBO_MASTER_URI=http://127.0.0.1:11355
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
base=experiments/vla/artifacts/f_series_20261118
exec 9>"$base/local_runner.lock"
flock -n 9 || { echo 'F-series runner is already active'; exit 1; }
if pgrep -f '^(/usr/bin/)?python3 experiments/vla/f_(pipeline|evaluate|offline).py' >/dev/null; then
  echo 'An F-series process is already running. Do not start a duplicate.'; exit 1
fi
run_id=$(date +%Y%m%d_%H%M%S)
python3 -u experiments/vla/f_offline.py 2>&1 | tee "$base/offline_$run_id.log"
python3 -u experiments/vla/b_sim_session.py --log "$base/gazebo_$run_id.log" python3 -u experiments/vla/f_evaluate.py 2>&1 | tee "$base/evaluation_$run_id.log"
python3 -u experiments/vla/f_analyze.py 2>&1 | tee "$base/analysis_$run_id.log"
printf '\nF-series evaluation finished. Results: %s\n' "$base"
