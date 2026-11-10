"""Commanding the adaptive gripper as six joints instead of one.

Mechanically the gripper is one motor: five of its six joints just follow the driving
one. The upstream URDF says so with <mimic>, but that does not survive into simulation
-- Gazebo drops <mimic> in SDF conversion, and gazebo_ros2_control 0.4.10 only re-applies
it on the kinematic position path. Under position_pid or effort the mimicked joints end
up driven by nobody and hang free. This package's model therefore carries no <mimic>
tags at all; all six joints are declared and commanded individually.

So the coupling lives here instead: one number in, six joint commands out.

    ros2 run mycobot_280_gazebo gripper open
    ros2 run mycobot_280_gazebo gripper close
    ros2 run mycobot_280_gazebo gripper -0.371

Under effort control the coupling has to be maintained continuously, so it lives in the
separate gripper_coupler node that the launch file keeps running; see GripCoupler.
"""

import sys
import time

import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

# The driving joint first, then the five that follow it, with their multipliers.
GRIPPER_JOINTS = [
    "gripper_controller",
    "gripper_base_to_gripper_left2",
    "gripper_left3_to_gripper_left1",
    "gripper_base_to_gripper_right3",
    "gripper_base_to_gripper_right2",
    "gripper_right3_to_gripper_right1",
]
GRIPPER_MULTIPLIERS = [1.0, 1.0, -1.0, -1.0, -1.0, 1.0]

# The joint at the base of each finger. Only the first is driven by default; the other
# four joints are servoed onto it. Mechanically one motor drives both fingers through the
# four-bar, so driving both (drive_both_chains) is arguably the truer model, and it does
# halve the 140-190 ms head start the driven finger has. It is off because that head start
# turned out not to be what tilts the object -- the object goes over as it leaves the
# ground, well after the fingers have stopped closing -- and slip got worse with it
# (3-10 mm against 0-1 mm, three runs each). Every validated result here was measured
# with it off.
CHAIN_ROOTS = ["gripper_controller", "gripper_base_to_gripper_right3"]

GRIPPER_ACTION = "/gripper_trajectory_controller/follow_joint_trajectory"
GRIPPER_EFFORT_TOPIC = "/gripper_effort_controller/commands"
# Under effort control the six torques are published by the long-running gripper_coupler
# node, and everything else asks for a grip by publishing a driving-joint value here.
# See GripCoupler for why the servo cannot live in the calling node.
GRIPPER_GRIP_TOPIC = "/gripper_grip"
# The driving joint squeezes; the other five are servoed onto it to hold the linkage's
# shape. They cannot simply be position controlled -- see EffortGripper._couple.
#
# This loop runs in Python, so its rate is the binding constraint on FOLLOW_KP, not the
# controller manager's. At FOLLOW_RATE the loop stays stable up to roughly a quarter of
# it, which with the fingers' floored 1e-4 kg m^2 inertia allows about 10.
#
# FOLLOW_TORQUE has to stay ahead of GRIP_TORQUE or the followers cannot hold the linkage
# against the driving joint. At 0.05 against a 0.1 grip the servo saturated and the right
# finger folded in by 25 deg -- the linkage error went from 16 to 233 mrad, and the object
# was then wedged by a deformed gripper rather than gripped by it.
FOLLOW_RATE = 200.0
FOLLOW_KP = 5.0
# Damping on the follower servo, applied per joint (see GripCoupler's damped_joint
# parameter). It acts on the *velocity error* rather than the joint's own velocity: while
# the gripper is opening or closing every joint moves together, so the error is near zero
# and the damping does not fight the transit -- which matters because lag during transit
# is already the larger of the two tracking errors.
#
# 0.02 against 0 and 0.035, three runs each, measuring the 15-20 Hz share of the linkage
# error on the damped joint: 47-69% undamped, 16-23% at 0.02, 6-15% at 0.035. The ranges
# do not overlap, so the damping works. 0.035 is left on the table because it was the only
# setting that made anything worse -- one run slipped 5 mm where every other run of every
# setting slipped 0-1 mm -- and the vibration it removes is cosmetic: placement accuracy is
# indistinguishable across all three (medians 16, 24, 15 mm against a spread of 11-37).
FOLLOW_KD = 0.02
FOLLOW_TORQUE = 0.25
# The damping term gets its own budget rather than sharing the P term's. Sharing one clamp
# was tried and is worse than no damping at all: the D term ate the whole allowance, the P
# term had nothing left to correct position with, and the 17 Hz oscillation was simply
# traded for a low-frequency error four times larger (35 -> 249 mrad at kd=2), which loses
# the object outright. TOTAL is the sum of the two so that a saturated P term cannot clip
# the damping away at exactly the moment it is needed; the joint's own effort limit is
# 0.5 N m, so there is room for it.
KD_LIMIT = 0.05
FOLLOW_TORQUE_TOTAL = FOLLOW_TORQUE + KD_LIMIT

# Closing torque on the driving joint under effort control. The joint's own effort limit
# is 0.5 N m (grip_effort in the xacro), so this has room to go further.
#
# Measured, not estimated: at 0.02 N m the pads press on a 25 mm cube with 2.7 N each,
# averaged over a carry. An earlier comment here put it at 0.4 N from a moment-arm
# estimate, which was wrong by about seven times -- the contact sensors on the pads
# (/contact/gripper_left1, /contact/gripper_right1) are what to believe.
#
# This is what makes a friction grasp hold, and it was isolated by measurement rather
# than reasoned about. Three runs each, scored on where the cube comes to rest against
# where it was asked to go:
#
#   GRIP_TORQUE  FOLLOW_TORQUE   linkage error   miss by      outcome
#      0.02          0.05           16 mrad      107-230 mm   dropped mid-carry
#      0.10          0.05          233 mrad      --           gripper deformed, wedged
#      0.02          0.25           18 mrad      217-230 mm   dropped mid-carry
#      0.10          0.25           26 mrad       15-39 mm    carried and placed
#
# The third row is the one that settles it: with the linkage held perfectly the object
# still slides out, so the follower servo is not what grips. FOLLOW_TORQUE only has to
# stay ahead of this value so the linkage keeps its shape while this presses.
GRIP_TORQUE = 0.1
# Holding the driving joint at a part-open angle is a different job from squeezing, and
# needs its own gain. Reusing FOLLOW_KP (5.0) for it put the whole thing in saturation:
# 20 mrad of error already demands the full GRIP_TORQUE, so the torque sat at +-0.1 with
# almost no values in between, and the joint hunted +-25 mrad around the target for the
# four seconds it was meant to be still. HOLD_KP keeps that linear out to ~100 mrad, and
# HOLD_KD damps it -- here the joint's own velocity is the right thing to damp, because
# the target is a standstill rather than something to track.
HOLD_KP = 1.0
HOLD_KD = 0.05
OPEN = 0.15    # driving-joint limit, 43.4 mm between the pads
CLOSED = -0.74  # driving-joint limit, 3.6 mm
# Closes on the 25 mm cube in mycobot_pick.world to a 26 mm gap -- 1 mm of clearance,
# not interference. With grasp_attach doing the holding there is nothing to gain by
# squeezing, and squeezing actively hurts: the pads press into the pinned object, ODE
# shoves it out, the pin puts it back, and the object visibly flickers. From
# `ros2 run mycobot_280_gazebo gripper_gap --width 0.025 --clearance -0.001`.
GRIP_CUBE = -0.3298

NAMED = {"open": OPEN, "close": CLOSED, "closed": CLOSED, "grip": GRIP_CUBE}


def joint_command(driving_value):
    """Expand one driving-joint value into the six joint positions."""
    return [driving_value * m for m in GRIPPER_MULTIPLIERS]


def gripper_goal(driving_value, seconds=1.5):
    goal = FollowJointTrajectory.Goal()
    goal.trajectory = JointTrajectory(joint_names=GRIPPER_JOINTS)
    point = JointTrajectoryPoint()
    point.positions = joint_command(float(driving_value))
    point.velocities = [0.0] * len(GRIPPER_JOINTS)
    point.time_from_start = Duration(
        sec=int(seconds), nanosec=int((seconds % 1.0) * 1e9)
    )
    goal.trajectory.points = [point]
    return goal


def effort_command(driving_value):
    """Torques that drive the gripper toward `driving_value`, as a 6-vector.

    Effort control has no position target: the sign of the driving value picks the
    direction and a constant torque is applied until something stops the fingers --
    the joint limit when there is nothing there, the object when there is.
    """
    direction = -1.0 if driving_value < 0 else 1.0
    return [direction * GRIP_TORQUE * m for m in GRIPPER_MULTIPLIERS]


class GripCoupler(Node):
    """Holds the gripper's six joints together, for as long as the simulator is up.

    Mechanically the gripper is a four-bar linkage, but URDF has no loops, so the model
    splits it into branches off gripper_base that only line up while their angles keep
    the 1:1 ratio. Under position control Gazebo enforces that itself; under effort
    control nothing does, so five of the six joints have to be servoed onto the driving
    one continuously.

    "Continuously" is the whole point of this node. The servo used to run inside whichever
    node was commanding the gripper, which meant it stopped the moment that node exited --
    and a JointGroupEffortController does not zero its command when its publisher goes
    away, it latches the last one. The frozen torques do not balance, so within about ten
    seconds three of the follower joints ran to their limits and the fingers splayed open
    by 38 degrees. Zeroing the torques on the way out is worse, not better: with nothing
    holding it the linkage collapses under gravity, the driving joint falling from +0.15
    to -0.74. Measured both ways; the only thing that holds is to keep servoing.

    The driving joint is held at constant torque rather than servoed to an angle: at an
    angle target the error goes to zero and so does the torque, so the fingers would touch
    an object and hold it with nothing. Constant torque is what grips. Only the sign of
    the requested value is used -- the fingers close until something stops them, which is
    the joint limit when there is nothing there and the object when there is.
    """

    def __init__(self):
        super().__init__("gripper_coupler")
        from sensor_msgs.msg import JointState
        from std_msgs.msg import Float64

        self.declare_parameter("follow_kd", FOLLOW_KD)
        # The 17 Hz limit cycle starts in the right chain: the driving joint sits in the
        # left one, so the right finger is servoed with no directly driven reference, and
        # base_to_right3 measured 93.8% of its oscillation energy in the 15-20 Hz band
        # against 1.6% on the left. Damping is aimed there rather than at all six.
        self.declare_parameter("damped_joint", "gripper_base_to_gripper_right3")
        self.declare_parameter("drive_both_chains", False)
        self.kd = self.get_parameter("follow_kd").value
        self.damped = self.get_parameter("damped_joint").value
        self.roots = (CHAIN_ROOTS if self.get_parameter("drive_both_chains").value
                      else CHAIN_ROOTS[:1])

        self.positions = {}
        self.velocities = {}
        # Open until told otherwise, which is where the home pose wants it.
        self._direction = 1.0
        self._target = OPEN
        self.pub = self.create_publisher(Float64MultiArray, GRIPPER_EFFORT_TOPIC, 10)
        self.create_subscription(JointState, "/joint_states", self._on_joint_states, 10)
        self.create_subscription(Float64, GRIPPER_GRIP_TOPIC, self._on_grip, 10)
        self.create_timer(1.0 / FOLLOW_RATE, self._couple)
        self.get_logger().info(
            f"holding the gripper linkage at {FOLLOW_RATE:.0f} Hz; "
            f"grip requests on {GRIPPER_GRIP_TOPIC}"
            + (f"; kd={self.kd} on {self.damped}" if self.kd else "")
        )

    def _on_joint_states(self, msg):
        for name in GRIPPER_JOINTS:
            if name in msg.name:
                i = msg.name.index(name)
                self.positions[name] = msg.position[i]
                if i < len(msg.velocity):
                    self.velocities[name] = msg.velocity[i]

    def _on_grip(self, msg):
        # Against the previous target, not the live position. A grip request is repeated
        # for as long as the caller waits on it, and the fingers close past the angle they
        # were asked for -- so comparing with the position would read the next repeat as
        # "you are past it, go back", flip the direction to opening, and drop the object.
        if abs(msg.data - self._target) < 1e-6:
            return
        direction = 1.0 if msg.data > self._target else -1.0
        self.get_logger().info(
            f"{'opening' if direction > 0 else 'closing'} to {msg.data:+.4f}"
        )
        self._direction = direction
        self._target = float(msg.data)

    def _couple(self):
        """Squeeze with the driving joint; hold the other five in step with it.

        The followers are servoed rather than position controlled: Gazebo teleports a
        position-interface joint every step, which breaks the contact impulse through the
        pads, and the gripper then cannot hold anything at all. The gain is high enough to
        keep the linkage together and does make the fingers visibly buzz -- that is the
        trade this gripper currently forces.
        """
        driving = self.positions.get(GRIPPER_JOINTS[0])
        if driving is None:
            return
        # Opening stops at the requested angle; closing does not. Closing has to keep a
        # constant torque on whatever it has reached, because that torque is the grip --
        # servo it to an angle and the error goes to zero along with the force, and the
        # fingers would hold the object with nothing. Opening has no such requirement, and
        # being able to stop part way is what lets an object be released without the pads
        # then sweeping across it as they travel to the full-open angle.
        if self._direction > 0 and driving >= self._target:
            rate = self.velocities.get(GRIPPER_JOINTS[0], 0.0)
            drive = max(-GRIP_TORQUE,
                        min(GRIP_TORQUE, HOLD_KP * (self._target - driving)
                            - HOLD_KD * rate))
        else:
            drive = self._direction * GRIP_TORQUE
        torques = [drive]
        for name, multiplier in zip(GRIPPER_JOINTS[1:], GRIPPER_MULTIPLIERS[1:]):
            actual = self.positions.get(name)
            if actual is None:
                torques.append(0.0)
                continue
            if name in self.roots:
                # A second driven finger, closing under the same torque as the first.
                torques.append(self._direction * GRIP_TORQUE * multiplier)
                continue
            error = driving * multiplier - actual
            p_term = FOLLOW_KP * error
            d_term = 0.0
            if self.kd and name == self.damped:
                rate = (self.velocities.get(GRIPPER_JOINTS[0], 0.0) * multiplier
                        - self.velocities.get(name, 0.0))
                d_term = max(-KD_LIMIT, min(KD_LIMIT, self.kd * rate))
            torque = max(-FOLLOW_TORQUE, min(FOLLOW_TORQUE, p_term)) + d_term
            torques.append(
                max(-FOLLOW_TORQUE_TOTAL, min(FOLLOW_TORQUE_TOTAL, torque))
            )
        msg = Float64MultiArray()
        msg.data = torques
        self.pub.publish(msg)


def coupler_main(argv=None):
    rclpy.init(args=argv)
    node = GripCoupler()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


class EffortGripper:
    """Effort-control counterpart of the trajectory action client.

    Only asks for a grip: the torques themselves come from gripper_coupler, which has to
    keep publishing them long after this client is gone.
    """

    def __init__(self, node):
        from std_msgs.msg import Float64  # local: only needed in this mode

        self._msg_type = Float64
        self.pub = node.create_publisher(Float64, GRIPPER_GRIP_TOPIC, 10)

    def wait_for_server(self, timeout_sec=30.0):
        return True

    def hold(self, node, driving_value, seconds):
        """Ask the coupler to squeeze, and wait while the fingers get there.

        Republished every iteration rather than sent once: the request only sets a
        direction, so repeating it costs nothing, and it removes any chance of the first
        one being dropped before the coupler's subscription has matched -- which would
        silently leave the gripper open with no error anywhere.
        """
        msg = self._msg_type()
        msg.data = float(driving_value)
        end = time.time() + max(seconds, 0.5)
        while time.time() < end:
            self.pub.publish(msg)
            rclpy.spin_once(node, timeout_sec=0.02)
        return True


def send_gripper(node, client, driving_value, seconds=1.5):
    """Blocking gripper move. Returns True once the controller reports it finished."""
    if isinstance(client, EffortGripper):
        return client.hold(node, driving_value, seconds)
    if not client.wait_for_server(timeout_sec=30.0):
        node.get_logger().error("gripper_trajectory_controller never showed up")
        return False
    send = client.send_goal_async(gripper_goal(driving_value, seconds))
    rclpy.spin_until_future_complete(node, send, timeout_sec=30.0)
    handle = send.result()
    if handle is None or not handle.accepted:
        node.get_logger().error("gripper_trajectory_controller rejected the goal")
        return False
    result = handle.get_result_async()
    rclpy.spin_until_future_complete(node, result, timeout_sec=30.0)
    return True


def make_client(node, timeout_sec=20.0):
    """Return whichever gripper client matches the controller that is actually running.

    Lets the CLI, go_home and demo_motion work unchanged whether the sim was started
    with gripper_control:=position or :=effort.
    """
    from control_msgs.action import FollowJointTrajectory
    from rclpy.action import ActionClient

    end = time.time() + timeout_sec
    while time.time() < end:
        topics = dict(node.get_topic_names_and_types())
        if GRIPPER_EFFORT_TOPIC in topics:
            node.get_logger().info("gripper: effort control")
            return EffortGripper(node)
        # Actions expose their topics under an /_action/ namespace.
        if f"{GRIPPER_ACTION}/_action/feedback" in topics:
            node.get_logger().info("gripper: trajectory control")
            return ActionClient(node, FollowJointTrajectory, GRIPPER_ACTION)
        rclpy.spin_once(node, timeout_sec=0.2)
    node.get_logger().warn("no gripper controller found; assuming trajectory control")
    return ActionClient(node, FollowJointTrajectory, GRIPPER_ACTION)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        print(__doc__)
        print(f"named positions: {', '.join(NAMED)}")
        return 1
    key = args[0].lower()
    if key in NAMED:
        value = NAMED[key]
    else:
        try:
            value = float(key)
        except ValueError:
            print(f"'{args[0]}' is not a number or one of: {', '.join(NAMED)}")
            return 1
    if not CLOSED <= value <= OPEN:
        print(f"{value} is outside the gripper's travel ({CLOSED} .. {OPEN})")
        return 1

    rclpy.init(args=sys.argv)
    node = Node("gripper_command")
    client = make_client(node)
    ok = send_gripper(node, client, value, seconds=2.0)
    node.get_logger().info(f"gripper at {value:+.3f}" if ok else "gripper move failed")
    node.destroy_node()
    rclpy.shutdown()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
