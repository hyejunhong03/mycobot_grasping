#!/usr/bin/env bash
# E2 and E3_dropout: matched training seeds 43/44, unchanged E-series protocol.
#   bash experiments/vla/run_e_matched_seeds.sh [train|evaluate|all|report] [E2_s43 ...]
set -eo pipefail
cd "$(dirname "$0")/../.."
source /opt/ros/humble/setup.bash
source install/local_setup.bash
export E_CONFIG=configs/vla/e_matched_seeds.yaml
export ROS_DOMAIN_ID=121 ROS_LOCALHOST_ONLY=1 GAZEBO_MASTER_URI=http://127.0.0.1:11355
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
base=experiments/vla/artifacts/e_matched_seeds_20261124
mkdir -p "$base/logs"
exec 9>"$base/runner.lock"
flock -n 9 || { echo 'Matched-seed experiment already running'; exit 1; }
mode=${1:-all}; shift || true
if [ "$#" -eq 0 ]; then set -- E2_s43 E2_s44 E3_dropout_s43 E3_dropout_s44; fi
check_space() {
  python3 - <<'PYSPACE'
import shutil
free=shutil.disk_usage('.').free / 1024**3
if free < 12:
    raise SystemExit(f'Only {free:.1f} GiB free. Four training runs and 84 evaluations need about 10 GiB; free at least 12 GiB before running. No files were deleted.')
PYSPACE
}
train() {
  python3 -u experiments/vla/e_prepare.py 2>&1 | tee -a "$base/logs/prepare.log"
  for name in "$@"; do
    python3 -u experiments/vla/e_train.py "$name" 2>&1 | tee -a "$base/logs/${name}_train.log"
    python3 experiments/vla/e_report.py > /dev/null
  done
}
evaluate() {
  mkdir -p experiments/vla/artifacts/p3_bundle_20261119
  exec 8>experiments/vla/artifacts/p3_bundle_20261119/runner.lock
  flock -n 8 || { echo 'Another simulation is active'; exit 1; }
  for name in "$@"; do
    ck="$base/models/$name/step_24000.pt"
    test -f "$base/models/$name/complete.json" || { echo "Train $name first"; exit 1; }
    python3 -u experiments/vla/b_sim_session.py --log "$base/logs/${name}_gazebo.log" \
      python3 -u experiments/vla/gen_eval.py --root "$base/evaluation" --variant k16 --k 16 --tolerance 0.005 \
      --models "$name=$ck" --set base scenes unseen perturb 2>&1 | tee -a "$base/logs/${name}_evaluation.log"
    python3 experiments/vla/e_report.py > /dev/null
  done
  python3 experiments/vla/e_bias_analysis.py > "$base/logs/bias_analysis.log"
  python3 experiments/vla/e_matched_compare.py
}
case "$mode" in
  train) check_space; train "$@" ;;
  evaluate) check_space; evaluate "$@" ;;
  all) check_space; train "$@"; evaluate "$@" ;;
  report) python3 experiments/vla/e_report.py; python3 experiments/vla/e_matched_compare.py ;;
  *) echo 'Usage: bash experiments/vla/run_e_matched_seeds.sh train|evaluate|all|report [names]'; exit 2 ;;
esac
