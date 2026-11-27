#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
source /opt/ros/humble/setup.bash
source install/local_setup.bash
export ROS_DOMAIN_ID=121 ROS_LOCALHOST_ONLY=1 GAZEBO_MASTER_URI=http://127.0.0.1:11355
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
base=experiments/vla/artifacts/m3_expand_20261123; mkdir -p "$base/logs"
for attempt in 1 2 3; do
  python3 -u experiments/vla/b_sim_session.py --log "$base/logs/gazebo_$attempt.log" \
    python3 -u experiments/vla/m3_collect.py >> "$base/logs/collect.log" 2>&1 && break
  echo "attempt $attempt exited; resuming" >> "$base/logs/collect.log"
done
grep -q '"completed": true' "$base/progress.json" && echo COLLECT_DONE
