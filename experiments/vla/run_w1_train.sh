#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
source /opt/ros/humble/setup.bash
source install/local_setup.bash
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
base=experiments/vla/artifacts/w1_series_20261118
mkdir -p "$base"
exec 9>"$base/runner.lock"
flock -n 9 || { echo 'W1 training already running'; exit 1; }
if test -e "$base/model"; then echo 'Existing W1 output found; refusing overwrite.'; exit 1; fi
python3 -u experiments/vla/w1_train.py --cache experiments/vla/artifacts/b_series_20261118/cache/B1 --output "$base/model" --visual-mode patch 2>&1 | tee "$base/training.log"
python3 -u experiments/vla/w1_compare.py 2>&1 | tee "$base/comparison.log"
