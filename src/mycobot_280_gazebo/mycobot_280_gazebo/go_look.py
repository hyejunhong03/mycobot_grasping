"""Point an arm-mounted camera at the table, then exit, the way go_home puts the arm at
its mechanical home pose.

demo_motion's own _go_look() does the same IK solve and the same trajectory goal, but
inline in a process that starts consuming camera frames in the same breath -- fine for a
pick-and-place run, where whatever the detector sees before the arm settles is just a
frame it discards, but wrong for a capture script that wants grounded_detect's save_crops
to fire once, on a scene the arm has actually finished moving into. Racing that look
against a frame grab makes exactly the failure this file exists to rule out: a crop taken
mid-trajectory, pointed somewhere between home and the table, that then reads as a
badly-placed or truncated candidate with nothing in any log to say the arm was still
moving when it was captured.

    ros2 run mycobot_280_gazebo go_look                       # default look_point
    ros2 run mycobot_280_gazebo go_look --ros-args -p x:=0.14 -p y:=0.06
"""
import sys

import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from .demo_motion import LOOK_POINT
from .gripper_gap import angle_for_width, pad_vertices
from .kinematics import solve

ARM_JOINTS = [
    "joint2_to_joint1", "joint3_to_joint2", "joint4_to_joint3",
    "joint5_to_joint4", "joint6_to_joint5", "joint6output_to_joint6",
]


class GoLook(Node):
    def __init__(self):
        super().__init__("go_look")
        self.declare_parameter("x", LOOK_POINT[0])
        self.declare_parameter("y", LOOK_POINT[1])
        self.declare_parameter("z", LOOK_POINT[2])
        self.declare_parameter("object_size", 0.025)
        self.declare_parameter("seconds", 4.0)
        self.seconds = self.get_parameter("seconds").value
        self.arm = ActionClient(
            self, FollowJointTrajectory, "/arm_controller/follow_joint_trajectory"
        )
        point = (self.get_parameter("x").value, self.get_parameter("y").value,
                 self.get_parameter("z").value)
        grip = angle_for_width(pad_vertices(), self.get_parameter("object_size").value,
                               clearance=0.002)
        tool = grip[2] if grip else (0.0, 0.0, 0.0)
        joints, reached, error = solve(point, tool=tool)
        self.get_logger().info(f"IK for {point}: reached {tuple(reached)}, "
                               f"error {error * 1000:.2f} mm")
        if error > 0.002:
            raise SystemExit(
                f"cannot reach the look pose at {point}: off by {error * 1000:.1f} mm")
        self.joints = joints

    def run(self):
        if not self.arm.wait_for_server(timeout_sec=30.0):
            self.get_logger().error("arm_controller never showed up")
            return False
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = JointTrajectory(joint_names=ARM_JOINTS)
        point = JointTrajectoryPoint()
        point.positions = [float(v) for v in self.joints]
        point.velocities = [0.0] * len(ARM_JOINTS)
        point.time_from_start = Duration(
            sec=int(self.seconds), nanosec=int((self.seconds % 1.0) * 1e9))
        goal.trajectory.points = [point]
        send = self.arm.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send)
        handle = send.result()
        if handle is None or not handle.accepted:
            self.get_logger().error("look goal rejected")
            return False
        rclpy.spin_until_future_complete(self, handle.get_result_async())
        self.get_logger().info("at look pose")
        return True


def main(argv=None):
    rclpy.init(args=argv)
    node = GoLook()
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
