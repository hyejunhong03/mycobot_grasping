"""Hold an object in the gripper by attaching it, instead of by friction.

The real 280 needs nothing like this. Its adaptive gripper takes one number --
`set_gripper_value(0..100)` in mycobot_280/slider_control_adaptive_gripper.py -- and the
gripper's own firmware closes onto the object, stops, and keeps holding. Nothing in the
ROS layer senses contact or maintains grip force.

This node models the gripper at that same level of abstraction. When the fingers close far
enough to be gripping something that is between the pads, the object is pinned to the
gripper; when they open, it is let go and gravity takes over again.

Holding by contact friction does also work -- `attach_grasp:=false gripper_control:=effort
arm_control:=velocity`, see "Grasping" in the README. This node stays the default because
it places to within a millimetre where friction manages 11-28 mm, and because it has no
payload limit. Pick the friction path when the grasp itself is what you are studying.

What stays real: the arm's kinematics and trajectories, the gripper's own joint motion,
the object falling, and its collisions with anything else. What is not modelled: grip
force, slip, and any dependence on the object's mass -- a 20 g cube and a 2 kg one are
held identically. Do not use this to study grasp quality.

    ros2 run mycobot_280_gazebo grasp_attach
    ros2 run mycobot_280_gazebo grasp_attach --ros-args -p object:=cube
"""

import math
import json
import sys

import rclpy
from gazebo_msgs.msg import LinkStates, ModelStates
from gazebo_msgs.srv import SetEntityState
from geometry_msgs.msg import Pose
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from rosgraph_msgs.msg import Clock

from mycobot_280_gazebo.gripper import GRIPPER_JOINTS
from mycobot_280_gazebo.gripper_gap import gap_at, pad_vertices

# Gazebo merges links joined by a fixed joint into their parent, so gripper_base does
# not appear in /gazebo/link_states -- it lives inside joint6_flange. This is that link,
# plus the fixed joint that takes it to the gripper_base frame the pad geometry is
# expressed in (origin xyz="0 0 0.034" rpy="1.579 0 0" in the xacro).
GRIPPER_LINK = "mycobot_280::joint6_flange"
FLANGE_TO_GRIPPER_XYZ = (0.0, 0.0, 0.034)
FLANGE_TO_GRIPPER_QUAT = (math.sin(1.579 / 2), 0.0, 0.0, math.cos(1.579 / 2))

# Grip when the pad gap is inside [size - GRIP_UNDER, size + GRIP_OVER]. The upper bound
# is tight on purpose: for a large object the closing angle is close to fully open, so a
# generous band makes the gripper look like it is grasping while it is merely on its way
# open. Keeping GRIP_OVER below RELEASE_MARGIN leaves clean hysteresis between the two.
GRIP_UNDER = 0.006
# Must sit strictly between the clearance demo_motion closes to (1.0 mm) and
# RELEASE_MARGIN (2.0 mm). At exactly 1.0 mm the comparison is 31.0 <= 31.0 in floating
# point and the grasp is detected or missed depending on rounding.
GRIP_OVER = 0.0015
# Let go as soon as the pads have opened this far past the object, rather than waiting
# for the gripper to finish opening: physically the object falls the moment the jaws are
# wider than it is. The margin is what keeps it from chattering against GRIP_TOLERANCE.
RELEASE_MARGIN = 0.002
# ...but only once the fingers have stopped moving, judged by the gap itself holding
# steady (within STILL_GAP over STILL_TIME). Gripping mid-close pins the object and then
# keeps squeezing into it -- the pads reached 26 mm on a 25 mm cube after a grasp
# detected at 31 mm, so physics shoved the object out and the pin put it back, over and
# over, which is the flicker. Joint velocity is no use for this: under the default
# kinematic position control Gazebo sets the angle outright and reports ~0 velocity
# throughout, so the fingers always look stationary.
STILL_GAP = 0.0003
STILL_TIME = 0.25
# How far the object may be from the grip centre and still count as between the pads.
# The pads are 26 mm long, so this is already generous.
REACH = 0.020


def quat_multiply(a, b):
    return (
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    )


def quat_conjugate(q):
    return (-q[0], -q[1], -q[2], q[3])


def quat_rotate(q, v):
    t = quat_multiply(quat_multiply(q, (v[0], v[1], v[2], 0.0)), quat_conjugate(q))
    return (t[0], t[1], t[2])


class GraspAttach(Node):
    def __init__(self):
        super().__init__("grasp_attach")
        self.declare_parameter("object", "cube")
        self.declare_parameter("size", 0.025)
        # A scene may hold several graspable objects, and which of them ends up between the
        # pads is decided at run time by whatever chose the target -- not here. Naming them
        # all lets this node hold whichever actually arrives; `object`/`size` stay as the
        # single-object spelling of the same thing.
        self.declare_parameter("objects", [""])
        self.declare_parameter("sizes", [0.0])
        self.declare_parameter("rate", 200.0)
        names = [x for x in self.get_parameter("objects").value if x]
        sizes = [x for x in self.get_parameter("sizes").value if x > 0]
        if names and len(names) == len(sizes):
            self.sizes = dict(zip(names, sizes))
        else:
            self.sizes = {self.get_parameter("object").value:
                          float(self.get_parameter("size").value)}
        self.held = None  # which object is pinned, once one is
        # Evaluator/recorder only: never a policy input or an execution signal.
        self.events = self.create_publisher(String, '/grasp_attach/events', 20)
        self.event_sim_s = 0.0
        self.create_subscription(Clock, '/clock', self._on_clock, qos_profile_sensor_data)

        # Pad geometry straight from the meshes, so the gap and the grip centre here are
        # the same numbers `gripper_gap` reports rather than an approximation of them.
        self.pads = pad_vertices()
        self.angle = None
        self.settled_gap = None   # (gap, time) the gap was last seen to change
        self.held_offset = None  # object pose in the gripper frame while held

        self.create_subscription(JointState, "/joint_states", self._on_joints, 10)
        # The object's pose arrives on a topic rather than through
        # /gazebo/get_entity_state: the service would have to be waited on, and waiting
        # inside this node's own timer callback deadlocks the single-threaded executor.
        # Both poses come from Gazebo's own state topics rather than one from TF: they
        # are then sampled at the same instant. Mixing TF for the gripper with Gazebo
        # for the object leaves them ~0.3 s out of step during a fast base rotation,
        # which drags the held object about 25 mm behind and reads as flicker.
        self.poses = {}
        self.gripper_pose = None
        self.create_subscription(
            ModelStates, "/gazebo/model_states", self._on_model_states, 10
        )
        self.create_subscription(
            LinkStates, "/gazebo/link_states", self._on_link_states, 10
        )
        self._warned = set()
        self.set_state = self.create_client(SetEntityState, "/gazebo/set_entity_state")
        self.create_timer(1.0 / self.get_parameter("rate").value, self._tick)
        self.get_logger().info(
            "holding " + ", ".join(f"'{k}' ({v * 1000:.0f} mm)"
                                   for k, v in self.sizes.items())
            + " when the gripper closes on it"
        )

    def _on_clock(self, msg):
        self.event_sim_s = msg.clock.sec + msg.clock.nanosec * 1e-9

    def _on_joints(self, msg):
        if GRIPPER_JOINTS[0] in msg.name:
            self.angle = msg.position[msg.name.index(GRIPPER_JOINTS[0])]

    def _warn_once(self, key, message):
        if key not in self._warned:
            self._warned.add(key)
            self.get_logger().warn(message)

    def _on_model_states(self, msg):
        for name in self.sizes:
            if name in msg.name:
                self.poses[name] = msg.pose[msg.name.index(name)]

    def _on_link_states(self, msg):
        if GRIPPER_LINK in msg.name:
            self.gripper_pose = msg.pose[msg.name.index(GRIPPER_LINK)]

    def _gripper_in_world(self):
        """(translation, quaternion) of the gripper link, as Gazebo currently has it."""
        p = self.gripper_pose
        if p is None:
            self._warn_once("gripper", f"no pose for '{GRIPPER_LINK}' yet")
            return None
        flange_t = (p.position.x, p.position.y, p.position.z)
        flange_q = (p.orientation.x, p.orientation.y,
                    p.orientation.z, p.orientation.w)
        offset = quat_rotate(flange_q, FLANGE_TO_GRIPPER_XYZ)
        return (
            (flange_t[0] + offset[0], flange_t[1] + offset[1], flange_t[2] + offset[2]),
            quat_multiply(flange_q, FLANGE_TO_GRIPPER_QUAT),
        )

    def _relative(self, pose, frame):
        """Express a world pose in the gripper frame."""
        (tx, ty, tz), q = frame
        d = (pose.position.x - tx, pose.position.y - ty, pose.position.z - tz)
        local = quat_rotate(quat_conjugate(q), d)
        orientation = quat_multiply(
            quat_conjugate(q),
            (pose.orientation.x, pose.orientation.y,
             pose.orientation.z, pose.orientation.w),
        )
        return local, orientation

    def _pin(self, frame):
        """Put the object back where the grasp says it should be, in world terms.

        The twist is deliberately left at zero. Handing Gazebo a velocity was tried, on
        the theory that the object would otherwise sag between updates; it made things
        worse, oscillating the object by a full 25 mm, because the velocity is worked
        out from wall-clock intervals and then integrated against sim time. At this
        rate the sag it was meant to fix is 0.12 mm.
        """
        (tx, ty, tz), q = frame
        local, orientation = self.held_offset
        world = quat_rotate(q, local)
        combined = quat_multiply(q, orientation)
        target = (tx + world[0], ty + world[1], tz + world[2])

        request = SetEntityState.Request()
        request.state.name = self.held
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = target
        (pose.orientation.x, pose.orientation.y,
         pose.orientation.z, pose.orientation.w) = combined
        request.state.pose = pose

        request.state.reference_frame = "world"
        self.set_state.call_async(request)

    def _tick(self):
        if self.angle is None or not self.set_state.service_is_ready():
            return

        gap, centre = gap_at(self.pads, self.angle)

        # Wider than the object means it is no longer held -- and since the jaws are at
        # their widest when fully open, a grasp can never get stuck on.
        # While something is held, that object's own size says when it is let go. While
        # the gripper is empty, the widest object in the scene says when the gap is still
        # worth looking at -- using one object's size for both would ignore the others.
        limit = self.sizes[self.held] if self.held else max(self.sizes.values())
        if gap > limit + RELEASE_MARGIN:
            if self.held_offset is not None:
                self.events.publish(String(data=json.dumps(dict(
                    event='detach', object_id=self.held,
                    sim_s=self.event_sim_s))))
                self.get_logger().info(f"released (pads {gap * 1000:.1f} mm)")
                self.held_offset = None
                self.held = None
            self.settled_gap = None
            return

        frame = self._gripper_in_world()
        if frame is None:
            return

        if self.held_offset is not None:
            self._pin(frame)
            return

        # Not holding yet: grip once the pads have closed onto something between them.
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.settled_gap is None or abs(gap - self.settled_gap[0]) > STILL_GAP:
            self.settled_gap = (gap, now)
            return
        if now - self.settled_gap[1] < STILL_TIME:
            return

        # Whichever object the gap fits and the pads actually reach; nearest to the grip
        # centre wins, so an identical object elsewhere on the table cannot be pinned
        # instead of the one being held.
        best = None
        for name, size in self.sizes.items():
            if not (size - GRIP_UNDER <= gap <= size + GRIP_OVER):
                continue
            pose = self.poses.get(name)
            if pose is None:
                self._warn_once(name, f"no pose for '{name}' on /gazebo/model_states")
                continue
            local, orientation = self._relative(pose, frame)
            offset = math.dist(local, tuple(centre))
            if offset > REACH:
                continue
            if best is None or offset < best[0]:
                best = (offset, name, local, orientation)
        if best is None:
            return

        offset, self.held, local, orientation = best
        self.held_offset = (local, orientation)
        self.events.publish(String(data=json.dumps(dict(
            event='attach', object_id=self.held,
            sim_s=self.event_sim_s))))
        self.get_logger().info(
            f"holding {self.held} (pads {gap * 1000:.1f} mm, "
            f"{offset * 1000:.1f} mm off centre)"
        )


def main():
    rclpy.init(args=sys.argv)
    node = GraspAttach()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
