#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
source /opt/ros/humble/setup.bash
source install/local_setup.bash
export ROS_DOMAIN_ID=121 ROS_LOCALHOST_ONLY=1 GAZEBO_MASTER_URI=http://127.0.0.1:11355
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
base=experiments/vla/artifacts/p3_bundle_20261119
mkdir -p "$base"
exec 9>"$base/runner.lock"
flock -n 9 || { echo 'Bundle already running'; exit 1; }
python3 -u experiments/vla/p3_bundle.py 2>&1 | tee -a "$base/runner.log"
