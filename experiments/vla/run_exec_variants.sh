#!/usr/bin/env bash
# Priority 2-3 of the approach plan: temporal ensembling (K2), then K=4 and K=8, each in its
# own Gazebo session; tol_reeval_20261119 is the K2/no-ensembling baseline.
set -eo pipefail
cd "$(dirname "$0")/../.."
source /opt/ros/humble/setup.bash
source install/local_setup.bash
export ROS_DOMAIN_ID=121 ROS_LOCALHOST_ONLY=1 GAZEBO_MASTER_URI=http://127.0.0.1:11355
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
base=experiments/vla/artifacts/exec_variants_20261119; mkdir -p "$base"
run() { name=$1; shift
  [ -f "$base/$name/F0/integrity.json" ] && { echo "SKIP $name"; return; }
  echo "VARIANT $name start"
  python3 -u experiments/vla/b_sim_session.py --log "$base/${name}_gazebo.log" \
    python3 -u experiments/vla/exec_variants.py --name "$name" "$@" > "$base/${name}_evaluation.log" 2>&1
  echo "VARIANT $name done"; }
run te_k2 --te
run k4 --k 4
run k8 --k 8
python3 experiments/vla/approach_metrics.py experiments/vla/artifacts/tol_reeval_20261119 \
  "$base/te_k2" "$base/k4" "$base/k8" --json "$base/approach_metrics.json"
