// Read-only interpolation probe against the INSTALLED ROS controller library.
#include <iomanip>
#include <iostream>
#include "joint_trajectory_controller/trajectory.hpp"
int main() {
  joint_trajectory_controller::Trajectory trajectory;
  double h,q0,v0,q1,v1,t;
  std::cout << std::setprecision(17);
  while (std::cin >> h >> q0 >> v0 >> q1 >> v1 >> t) {
    trajectory_msgs::msg::JointTrajectoryPoint a,b,out;
    a.positions={q0};a.velocities={v0};b.positions={q1};b.velocities={v1};
    trajectory.interpolate_between_points(
      rclcpp::Time(0,0,RCL_ROS_TIME),a,
      rclcpp::Time(static_cast<int64_t>(std::llround(h*1e9)),RCL_ROS_TIME),b,
      rclcpp::Time(static_cast<int64_t>(std::llround(t*1e9)),RCL_ROS_TIME),out);
    std::cout << out.positions.at(0) << ' ' << out.velocities.at(0) << ' ' << out.accelerations.at(0) << '\n';
  }
}
