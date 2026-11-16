#!/usr/bin/env bash
# Simulator must be started separately on this domain/port. Does not touch hardware.
set -eo pipefail
cd "$(dirname "$0")/../.."
source /opt/ros/humble/setup.bash
source install/local_setup.bash
export ROS_DOMAIN_ID=121 ROS_LOCALHOST_ONLY=1
export GAZEBO_MASTER_URI=http://127.0.0.1:11355
exec python3 experiments/vla/m0_audit.py "$@"
