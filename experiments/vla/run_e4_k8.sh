#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
source /opt/ros/humble/setup.bash
source install/local_setup.bash
export ROS_DOMAIN_ID=121 ROS_LOCALHOST_ONLY=1 GAZEBO_MASTER_URI=http://127.0.0.1:11355
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
base=experiments/vla/artifacts/e4_k8_20261125
mkdir -p "$base/logs" experiments/vla/artifacts/p3_bundle_20261119
exec 9>"$base/runner.lock"
flock -n 9 || { echo 'E4 K8 already running'; exit 1; }
case "${1:-evaluate}" in
  report) python3 experiments/vla/e4_k8_compare.py report; exit ;;
  evaluate) ;;
  *) echo 'Usage: bash experiments/vla/run_e4_k8.sh [evaluate|report]'; exit 2 ;;
esac
exec 8>experiments/vla/artifacts/p3_bundle_20261119/runner.lock
flock -n 8 || { echo 'Another simulation is active'; exit 1; }
python3 experiments/vla/e4_k8_compare.py preflight
ck=experiments/vla/artifacts/e4_combined_20261124/models/E4_s43/step_24000.pt
python3 -u experiments/vla/b_sim_session.py --log "$base/logs/E4_s43_gazebo.log" \
  python3 -u experiments/vla/gen_eval.py --root "$base/evaluation" --variant k8 --k 8 --tolerance 0.005 \
  --models "E4_s43=$ck" --set base scenes unseen perturb 2>&1 | tee -a "$base/logs/E4_s43_evaluation.log"
python3 experiments/vla/e4_k8_compare.py report
