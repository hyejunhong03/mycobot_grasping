#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
source /opt/ros/humble/setup.bash
source install/local_setup.bash
export ROS_DOMAIN_ID=121 ROS_LOCALHOST_ONLY=1 GAZEBO_MASTER_URI=http://127.0.0.1:11355
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
base=experiments/vla/artifacts/gripper_physics_20261119
mkdir -p "$base"
exec 9>"$base/runner.lock"
flock -n 9 || { echo 'Already running'; exit 1; }
for mode in true false; do
  if test -f "$base/P3A_$mode/complete.json"; then continue; fi
  if test -d "$base/P3A_$mode"; then echo 'Partial output exists; preserve and inspect first'; exit 1; fi
  export P3_OPEN_LOOP="$mode"
  python3 -u experiments/vla/p3_sim_session.py --log "$base/gazebo_$mode.log" python3 -u experiments/vla/gripper_p3a.py 2>&1 | tee "$base/run_$mode.log"
done
