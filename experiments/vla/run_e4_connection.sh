#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
source /opt/ros/humble/setup.bash
source install/local_setup.bash
export ROS_DOMAIN_ID=121 ROS_LOCALHOST_ONLY=1 GAZEBO_MASTER_URI=http://127.0.0.1:11355
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
base=experiments/vla/artifacts/e4_connection_20261125
mkdir -p "$base/logs" experiments/vla/artifacts/p3_bundle_20261119
exec 9>"$base/runner.lock"
flock -n 9 || { echo 'Connection experiment already active'; exit 1; }
case "${1:-pilot}" in
  offline) python3 experiments/vla/e4_connection_offline.py; exit ;;
  report) python3 experiments/vla/e4_connection_report.py report; exit ;;
  pilot) ;;
  *) echo 'Usage: bash experiments/vla/run_e4_connection.sh [pilot|offline|report]'; exit 2 ;;
esac
exec 8>experiments/vla/artifacts/p3_bundle_20261119/runner.lock
flock -n 8 || { echo 'Another simulation is active'; exit 1; }
python3 experiments/vla/e4_connection_report.py preflight
for mode in C1 C2; do
  python3 -u experiments/vla/b_sim_session.py --log "$base/logs/${mode}_gazebo.log" \
    python3 -u experiments/vla/e4_connection_live.py "$mode" 2>&1 | tee -a "$base/logs/${mode}_evaluation.log"
done
python3 experiments/vla/e4_connection_report.py report
