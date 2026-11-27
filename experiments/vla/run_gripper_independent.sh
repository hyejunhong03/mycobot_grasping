#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
source /opt/ros/humble/setup.bash
source install/local_setup.bash
export ROS_DOMAIN_ID=121 ROS_LOCALHOST_ONLY=1 GAZEBO_MASTER_URI=http://127.0.0.1:11355
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
base=experiments/vla/artifacts/gripper_independent_20261118
mkdir -p "$base"
exec 9>"$base/runner.lock"
flock -n 9 || { echo 'Already running'; exit 1; }
if test -e "$base/protocol.json"; then echo 'Existing diagnostic output; refusing overwrite'; exit 1; fi
python3 -u experiments/vla/b_sim_session.py --log "$base/gazebo.log" python3 -u experiments/vla/gripper_independent.py 2>&1 | tee "$base/run.log"
python3 -u experiments/vla/gripper_independent_analyze.py 2>&1 | tee "$base/analysis.log"
