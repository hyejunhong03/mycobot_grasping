#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
source /opt/ros/humble/setup.bash
source install/local_setup.bash
export ROS_DOMAIN_ID=121 ROS_LOCALHOST_ONLY=1 GAZEBO_MASTER_URI=http://127.0.0.1:11355
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
base=experiments/vla/artifacts/e_series_20261123
mkdir -p "$base/logs"
exec 9>"$base/runner.lock"
flock -n 9 || { echo 'E-series already running'; exit 1; }
mode=${1:-train}; shift || true
case "$mode" in
  train)
    python3 -u experiments/vla/e_prepare.py 2>&1 | tee -a "$base/logs/prepare.log"
    if [ "$#" -eq 0 ]; then set -- E1 E2 E3_dropout E3_noise; fi
    for name in "$@"; do
      python3 -u experiments/vla/e_train.py "$name" 2>&1 | tee -a "$base/logs/${name}_train.log"
      python3 experiments/vla/e_report.py
    done
    ;;
  evaluate)
    # Shared simulator port lock with P3 bundles. Each model owns a fresh simulator.
    exec 8>experiments/vla/artifacts/p3_bundle_20261119/runner.lock
    flock -n 8 || { echo 'Another simulation is active'; exit 1; }
    if [ "$#" -eq 0 ]; then set -- E1 E2 E3_dropout E3_noise; fi
    for name in "$@"; do
      ck="$base/models/$name/step_24000.pt"
      test -f "$base/models/$name/complete.json" || { echo "Train $name first"; exit 1; }
      python3 -u experiments/vla/b_sim_session.py --log "$base/logs/${name}_gazebo.log" \
        python3 -u experiments/vla/gen_eval.py --root "$base/evaluation" --variant k16 --k 16 --tolerance 0.005 \
        --models "$name=$ck" --set base scenes unseen perturb 2>&1 | tee -a "$base/logs/${name}_evaluation.log"
      python3 experiments/vla/e_report.py
    done
    ;;
  report) python3 experiments/vla/e_report.py ;;
  *) echo 'Usage: bash experiments/vla/run_e_series.sh train|evaluate|report [E1 E2 E3_dropout E3_noise]'; exit 2 ;;
esac
