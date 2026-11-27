#!/usr/bin/env bash
# P1 Teacher data collection (resumable). Default target 200 accepted episodes.
#   bash experiments/vla/run_d_collect.sh            # target 200
#   bash experiments/vla/run_d_collect.sh --target 400
set -eo pipefail
cd "$(dirname "$0")/../.."
source /opt/ros/humble/setup.bash
source install/local_setup.bash
export ROS_DOMAIN_ID=121 ROS_LOCALHOST_ONLY=1 GAZEBO_MASTER_URI=http://127.0.0.1:11355
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
base=experiments/vla/artifacts/d_collect_20261125; mkdir -p "$base/logs"
exec 9>"$base/runner.lock"; flock -n 9 || { echo 'Collection already running'; exit 1; }
exec 8>experiments/vla/artifacts/p3_bundle_20261119/runner.lock; flock -n 8 || { echo 'Another simulation is active'; exit 1; }
python3 experiments/vla/d_collect.py plan > /dev/null
for attempt in $(seq 1 30); do   # a fresh Gazebo after any crash or clock reset; progress is kept
  if python3 -u experiments/vla/b_sim_session.py --log "$base/logs/gazebo_$attempt.log" \
       python3 -u experiments/vla/d_collect.py collect "$@" 2>&1 | tee -a "$base/logs/collect.log" | grep --line-buffered -E 'TEACHER|REJECT|map:|Error'; then
    grep -q '"completed": true' "$base/progress.json" && { echo COLLECT_DONE; break; }
  fi
  echo "session $attempt ended; resuming in a fresh Gazebo" | tee -a "$base/logs/collect.log"
done
python3 experiments/vla/d_collect.py map
