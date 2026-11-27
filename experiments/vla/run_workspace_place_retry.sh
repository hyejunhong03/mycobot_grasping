#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
source /opt/ros/humble/setup.bash
source install/local_setup.bash
export ROS_DOMAIN_ID=121 ROS_LOCALHOST_ONLY=1 GAZEBO_MASTER_URI=http://127.0.0.1:11355
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
base=experiments/vla/artifacts/workspace_place_retry_20261124
mkdir -p "$base/logs" "$base/points" experiments/vla/artifacts/p3_bundle_20261119
exec 9>"$base/runner.lock"
flock -n 9 || { echo 'Workspace validation already running'; exit 1; }
exec 8>experiments/vla/artifacts/p3_bundle_20261119/runner.lock
flock -n 8 || { echo 'Another simulation is active'; exit 1; }
python3 -u experiments/vla/workspace_place_retry.py run "$@"
