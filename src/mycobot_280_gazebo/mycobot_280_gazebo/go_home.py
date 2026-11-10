"""Send the arm and gripper to the home pose, then exit.

Run at the end of gazebo.launch.py so the robot always starts from a known pose. The
joints are spawned at home via `initial_value` in the xacro, but Gazebo runs physics for
a second or two before the controllers activate and the arm sags in that window; this
puts it back.

    ros2 run mycobot_280_gazebo go_home
    ros2 run mycobot_280_gazebo go_home --ros-args -p seconds:=4.0
"""

import sys

import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from mycobot_280_gazebo.gripper import OPEN, make_client, send_gripper

ARM_JOINTS = [
    "joint2_to_joint1",
    "joint3_to_joint2",
    "joint4_to_joint3",
    "joint5_to_joint4",
    "joint6_to_joint5",
    "joint6output_to_joint6",
]
HOME_ARM = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


class GoHome(Node):
    def __init__(self):
        super().__init__("go_home")
        # A ROS parameter rather than argv, so that launch can append --ros-args freely.
        self.declare_parameter("seconds", 2.0)
        self.seconds = self.get_parameter("seconds").value
        self.arm = ActionClient(
            self, FollowJointTrajectory, "/arm_controller/follow_joint_trajectory"
        )
        self.gripper = make_client(self)

    def send(self, client, joints, positions, label):
        if not client.wait_for_server(timeout_sec=30.0):
            self.get_logger().error(f"{label} action server never showed up")
            return False
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = JointTrajectory(joint_names=joints)
        point = JointTrajectoryPoint()
        point.positions = [float(p) for p in positions]
        point.velocities = [0.0] * len(joints)
        point.time_from_start = Duration(
            sec=int(self.seconds), nanosec=int((self.seconds % 1.0) * 1e9)
        )
        goal.trajectory.points = [point]

        send = client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send)
        handle = send.result()
        if handle is None or not handle.accepted:
            self.get_logger().error(f"{label} rejected the home goal")
            return False
        result = handle.get_result_async()
        rclpy.spin_until_future_complete(self, result)
        return True

    def run(self):
        ok = send_gripper(self, self.gripper, OPEN, self.seconds)
        ok = self.send(self.arm, ARM_JOINTS, HOME_ARM, "arm") and ok
        self.get_logger().info("at home pose" if ok else "failed to reach home pose")
        return ok


def main():
    rclpy.init(args=sys.argv)
    node = GoHome()
    try:
        ok = node.run()
    except KeyboardInterrupt:
        ok = False
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
