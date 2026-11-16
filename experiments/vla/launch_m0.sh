#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
source /opt/ros/humble/setup.bash
source install/local_setup.bash
export ROS_DOMAIN_ID=121 ROS_LOCALHOST_ONLY=1
export GAZEBO_MASTER_URI=http://127.0.0.1:11355
exec ros2 launch mycobot_280_gazebo gazebo.launch.py gui:=false rqt:=false detect:=false depth:=false demo:=false arm_control:=position gripper_control:=position "gazebo_params_file:=$PWD/configs/vla/gazebo_clock.yaml"
