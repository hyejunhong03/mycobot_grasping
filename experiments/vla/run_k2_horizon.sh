#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
source /opt/ros/humble/setup.bash
source install/local_setup.bash
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
base=experiments/vla/artifacts/f_series_20261118/k2_horizon_diagnosis
mkdir -p "$base"
exec 9>"$base/runner.lock"
flock -n 9 || { echo 'Stage 1 is already running'; exit 1; }
if test -f "$base/complete.json"; then
  echo "Stage 1 already completed: $base/REPORT.md"; exit 0
fi
python3 -u experiments/vla/k2_horizon_diagnose.py 2>&1 | tee "$base/run_$(date +%Y%m%d_%H%M%S).log"
