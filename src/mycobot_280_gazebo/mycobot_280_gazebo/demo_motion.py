"""Pick and place demo for the myCobot 280 Gazebo simulation.

Picks the object up from one place and puts it down in another. Both places, and the
object's size, are parameters -- the arm poses are solved when the node starts rather
than being fixed constants, so moving the object does not mean re-deriving joint angles
by hand.

    ros2 run mycobot_280_gazebo demo_motion
    ros2 run mycobot_280_gazebo demo_motion --ros-args \\
        -p pick:="[0.18, 0.0]" -p place:="[0.05, 0.17]" -p object_size:=0.040

The object's size matters to the arm as well as to the gripper: the pads meet further
out along the fingers the more the gripper has to close, moving the tool point by about
13 mm across the usable size range.
"""

import math
import time

import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from mycobot_280_gazebo.trajectory_result import send_and_wait
from rclpy.action import ActionClient
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from mycobot_280_gazebo.gripper import OPEN, make_client, send_gripper
from mycobot_280_gazebo.gripper_gap import (
    angle_for_width, pad_reach_below, pad_vertices)
from mycobot_280_gazebo.kinematics import JOINT_NAMES, solve

APPROACH_HEIGHT = 0.09   # hover this high before descending, metres
CARRY_HEIGHT = 0.14      # how high the object is carried
# Back up off the object once it is down. This only has to clear the object, and clear2
# has already lifted the tool point to about 77 mm, so anything above that does the job.
# It used to be 190 mm, which cost more than it looked: the place position could then only
# be 190 mm out from the base, while every other stage of the sequence reaches 275 mm. At
# (0.15, 0.12) the whole run failed by 4.4 mm on this pose alone, after the object had
# already been set down correctly. 120 mm buys back 70 mm of workspace radius.
RETREAT_HEIGHT = 0.12
CLEARANCE = -0.001       # close to 1 mm wider than the object; attach does the holding
# How much wider than the object to open at the first stage of the release. Opening all
# the way in one go sweeps the pads across the object it has just set down: the pads move
# apart, but the grip centre also travels along the fingers as the angle changes, and the
# right pad caught the cube at 18.8 N and shoved it 5 mm off the target. Letting go with a
# small opening, retreating clear, and only then opening fully avoids the sweep.
RELEASE_GAP = 0.004      # metres wider than the object
# Heights above the grip point to stop at on the way up, before opening fully. The
# controller interpolates in joint space, so the tool point bows sideways between two
# poses rather than travelling the straight line between them: measured, a single 60 mm
# rise carried the flange 5.2 mm off to one side and back, and the right pad clipped the
# object it had just set down at ~7 N for half a second. The bow grows with how far the
# joints move in one go, so breaking the rise up flattens it -- the first hop is the one
# that matters, since that is the only one taken while the pads are still beside the
# object. Start and end are unchanged; only the path between them is.
CLEAR_LIFTS = (0.02, 0.06)
# Keep the pads this far off the surface the object stands on. It has to cover the arm's
# tracking error, not just the geometry: at the 2 mm this started as -- a figure set when
# the arm ran on the position interface, which tracks to 0.1 mrad -- the pads' contact
# sensors caught the right pad striking the ground for 0.8 s at up to 13.6 N during every
# close, because arm_control:=velocity tracks to 12 mrad, or 3-4 mm at the tool point.
# At 6 mm that is gone: 0 ground contacts in 5 runs against 5 of 5 before, with the slip
# in the jaws and the placement median both unchanged. 4 mm is the setting in use, close
# enough to the tracking error that it is worth re-checking with the pads' contact sensors
# if the arm's tuning changes.
GROUND_CLEARANCE = 0.004

# Where to put the tool point so a camera carried on the arm can see the table. Only used
# when the camera moves with the arm: at the home pose the arm stands vertical, so a
# flange-mounted camera looks at the sky and detection returns nothing at all. From this
# pose the fingers point down, so the camera does too.
#
# 200 mm is the ceiling on the height: the IK misses by 36 mm at 250. From here the camera
# sits 263 mm up and takes in a circle of about 180 mm radius on the table, centred near
# (140, 117) rather than on the tool point, because the camera is mounted off to one side
# of the flange. Anything outside that circle will not be found, so this is the value to
# change when the workspace moves.
LOOK_POINT = [0.115, 0.085, 0.20]


# Sources that work the object's position out from the camera rather than being handed
# it. Written once because the same list is needed in two places here, and the equivalent
# pair in the launch file drifted apart the first time a source was added -- with no error
# anywhere, just a camera path that never ran.
DETECTING = ("camera", "tabletop", "grounded")
# ... and of those, the ones that also measure how wide the object is, so that object_size
# stops being an input.
MEASURES_WIDTH = ("tabletop", "grounded")
# What appears on /gazebo/model_states that is not something to pick up.
NOT_OBJECTS = {"ground_plane", "mycobot_280"}


class DemoMotion(Node):
    def __init__(self):
        super().__init__("demo_motion")
        # An empty pick means "wherever the object actually is" -- see _find_object.
        # The type has to be spelled out: rclpy cannot infer it from an empty list.
        self.declare_parameter(
            "pick", rclpy.Parameter.Type.DOUBLE_ARRAY
        )
        self.declare_parameter("place", [0.05, 0.17])
        self.declare_parameter("object_size", 0.025)
        # Measured with contact sensors on the pads: at the 2 mm this started as, the
        # right pad struck the ground for 0.8 s at up to 13.6 N during the close. The
        # margin has to cover the arm's tracking error, which on arm_control:=velocity is
        # about 3-4 mm at the tool point rather than the 0.1 mm the position path manages.
        self.declare_parameter("ground_clearance", GROUND_CLEARANCE)
        self.declare_parameter("release_gap", RELEASE_GAP)
        self.declare_parameter("approach_height", APPROACH_HEIGHT)
        self.declare_parameter("carry_height", CARRY_HEIGHT)
        self.declare_parameter("retreat_height", RETREAT_HEIGHT)
        # Where the pick position comes from. "gazebo" reads the object's true pose out
        # of the simulator, which is exact but is knowledge no real robot has. "camera"
        # takes it from object_detect instead, which is the same information a real one
        # would work from. Default is gazebo so the grasp numbers measured against it stay
        # comparable; camera adds the detector's error on top of everything else.
        self.declare_parameter("pick_source", "gazebo")
        self.declare_parameter("detect_timeout", 15.0)
        self.declare_parameter("detect_frames", 7)
        # Whether the arm has to be posed before the camera can see anything. True for a
        # camera carried on the arm, false for one on the base, which is already looking
        # at the table while the arm is still at home.
        self.declare_parameter("look_first", False)
        self.declare_parameter("look_point", LOOK_POINT)
        # Recovery demonstrations (VLA P2; off by default). perturb_offset = [dx, dy] in metres:
        # the arm first goes to a deliberately wrong point (pick + offset), stops there, then
        # corrects back onto the normal path. perturb_stage "approach": the wrong point is at
        # approach height and the correction ends at the normal approach pose. "descend": the
        # normal approach is flown, then the arm drops to perturb_height over the wrong point
        # and corrects sideways to the same height over the object before the normal descend.
        # The first arm request keeps the phase name "approach" (episode onset detection).
        self.declare_parameter("perturb_offset", rclpy.Parameter.Type.DOUBLE_ARRAY)
        self.declare_parameter("perturb_stage", "approach")
        self.declare_parameter("perturb_height", 0.055)
        self.declare_parameter("perturb_seconds", 2.5)
        self.declare_parameter("correct_seconds", 1.5)

        place = self.get_parameter("place").value
        size = self.get_parameter("object_size").value

        # Created up here rather than after planning: with an arm-mounted camera the arm
        # has to be posed before anything can be detected, and that happens while the pick
        # is still unknown.
        self.arm = ActionClient(
            self, FollowJointTrajectory, "/arm_controller/follow_joint_trajectory"
        )

        self.objects = {}
        found = self._find_object()
        pick = list(self.get_parameter_or(
            "pick", rclpy.parameter.Parameter("pick", value=[])).value or [])
        source = self.get_parameter("pick_source").value
        seen_width = None
        if not pick and source in DETECTING:
            if self.get_parameter("look_first").value:
                self._go_look()
            seen, seen_width = self._wait_for_detection(
                want_width=source in MEASURES_WIDTH)
            if seen is None:
                raise SystemExit(
                    f"pick_source is {source} but nothing arrived on /detected_object. Is "
                    f"the detector running, and can the camera actually see the object?"
                )
            pick = [seen.pose.position.x, seen.pose.position.y]
            msg = f"camera says the object is at ({pick[0]:.3f}, {pick[1]:.3f})"
            if seen_width is not None:
                msg += f", {seen_width * 1000:.1f} mm across"
            if self.objects:
                # Against the object the camera actually reported, not the first one
                # spawned. With several objects on the table the first-spawned one is
                # usually not the one being picked up, and comparing to it printed a
                # 203 mm "error" on a run whose detection was good to 2.8 mm.
                near = min(self.objects.values(),
                           key=lambda q: math.dist(pick, (q.position.x, q.position.y)))
                err = math.dist(pick, (near.position.x, near.position.y))
                msg += f", {err * 1000:.1f} mm from the nearest object in the simulator"
            self.get_logger().info(msg)

        # A measured width replaces the object_size parameter outright: it is what decides
        # the closing angle, the grip point and the height the pads have to clear, so
        # measuring it is what lets an object of unknown size be picked up at all.
        if seen_width is not None:
            if abs(seen_width - size) > 0.004:
                self.get_logger().info(
                    f"using the measured {seen_width * 1000:.1f} mm rather than the "
                    f"object_size parameter's {size * 1000:.0f} mm"
                )
            size = seen_width
        if not pick:
            if found is None:
                raise SystemExit(
                    "no object in the simulator and no 'pick' given -- launch with "
                    "object_at:=[x, y] or pass -p pick:=\"[x, y]\""
                )
            pick = [found.position.x, found.position.y]
            self.get_logger().info(
                f"picking up from the object's own position "
                f"({pick[0]:.3f}, {pick[1]:.3f})"
            )
        if self.objects:
            # Whichever object is actually being reached for, rather than the first one
            # spawned: with a scene the warnings are worthless if they compare the plan
            # against some other object across the table.
            self._check_object(
                min(self.objects.values(),
                    key=lambda p: math.dist((p.position.x, p.position.y),
                                            tuple(pick[:2]))),
                size, pick)

        grip = angle_for_width(pad_vertices(), size, clearance=CLEARANCE)
        if grip is None:
            raise SystemExit(f"{size * 1000:.0f} mm does not fit in the gripper")
        self.closed, gap, tool = grip
        # Just enough to let the object go, and no more.
        gap_open = self.get_parameter("release_gap").value
        loose = angle_for_width(pad_vertices(), size, clearance=-gap_open)
        self.loose = loose[0] if loose else OPEN
        self.get_logger().info(
            f"object {size * 1000:.0f} mm: close to {self.closed:+.4f} rad "
            f"({gap * 1000:.1f} mm gap), tool point {tool[1] * 1000:.1f} mm out"
        )

        self.waypoints = self._plan(pick, place, size, tool, pad_vertices())
        self.gripper = make_client(self)

    def _find_object(self):
        """The object's pose from the simulator, or None if there is not one yet.

        A scene may hold several objects, in which case there is no single "the object".
        They are all kept in self.objects for _check_object to compare against whichever
        is actually being reached for; what comes back here is the one the gazebo pick
        source should aim at, which is the original single cube when there is one.
        """
        from gazebo_msgs.msg import ModelStates

        seen = {}
        self.create_subscription(
            ModelStates, "/gazebo/model_states",
            lambda m: seen.update(zip(m.name, m.pose)), 10)
        end = time.time() + 3.0
        while time.time() < end and not (set(seen) - NOT_OBJECTS):
            rclpy.spin_once(self, timeout_sec=0.05)
        self.objects = {n: p for n, p in seen.items() if n not in NOT_OBJECTS}
        if not self.objects:
            return None
        return self.objects.get("cube", next(iter(self.objects.values())))

    def _check_object(self, pose, size, pick):
        """Warn when the plan and the actual object disagree.

        Both mismatches otherwise just look like a grasp that failed, which is a
        miserable thing to debug.
        """
        actual = pose.position.z * 2  # a cube on the ground sits at half its height
        if abs(actual - size) > 0.003:
            self.get_logger().warn(
                f"the object looks like {actual * 1000:.0f} mm but object_size is "
                f"{size * 1000:.0f} mm -- the arm will aim at the wrong height"
            )
        away = math.dist((pose.position.x, pose.position.y), tuple(pick[:2]))
        if away > 0.01:
            self.get_logger().warn(
                f"picking at ({pick[0]:.3f}, {pick[1]:.3f}) but the object is "
                f"{away * 1000:.0f} mm away at "
                f"({pose.position.x:.3f}, {pose.position.y:.3f})"
            )

    def _go_look(self, tool_for_look=None):
        """Pose the arm so an arm-mounted camera is pointed at the table."""
        from mycobot_280_gazebo.gripper_gap import angle_for_width, pad_vertices

        grip = angle_for_width(pad_vertices(),
                               self.get_parameter("object_size").value,
                               clearance=CLEARANCE)
        tool = grip[2] if grip else (0.0, 0.0, 0.0)
        point = list(self.get_parameter("look_point").value)
        joints, _, error = solve(tuple(point), tool=tool)
        if error > 0.002:
            raise SystemExit(
                f"cannot reach the look pose at {point}: off by {error * 1000:.1f} mm. "
                f"The height is the usual reason -- above about 200 mm the IK cannot "
                f"place the tool point with the fingers pointing down."
            )
        self.get_logger().info("-> look")
        if not self.arm.wait_for_server(timeout_sec=30.0):
            raise SystemExit("arm_controller never showed up")
        if not self.move_arm(joints, 4.0):
            raise SystemExit("could not reach the look pose")

    def _wait_for_detection(self, want_width=False):
        """Block until a detector reports something, or give up. Returns (pose, width)."""
        from geometry_msgs.msg import PoseStamped
        from std_msgs.msg import Float64

        poses, widths = [], []
        subs = [self.create_subscription(
            PoseStamped, "/detected_object", lambda m: poses.append(m), 10)]
        if want_width:
            subs.append(self.create_subscription(
                Float64, "/detected_width", lambda m: widths.append(m.data), 10))
        deadline = time.time() + self.get_parameter("detect_timeout").value
        wanted = int(self.get_parameter("detect_frames").value)
        self.get_logger().info("waiting for the camera to find the object...")
        # Several frames, not the first one. The first arrives while the arm is still
        # settling out of the look move, and a single bad frame is enough to send the
        # grasp somewhere else: over one sweep the readings ranged from 1.1 mm to 19.8 mm
        # of error, and one reported a 25 mm cube as 9.2 mm across because it caught only
        # part of it. The median of a handful throws those out.
        while time.time() < deadline and (
                len(poses) < wanted or (want_width and len(widths) < wanted)):
            rclpy.spin_once(self, timeout_sec=0.1)
        for sub in subs:
            self.destroy_subscription(sub)
        if not poses:
            return None, None
        best = PoseStamped()
        best.header = poses[-1].header
        for axis in ("x", "y", "z"):
            vals = sorted(getattr(p.pose.position, axis) for p in poses)
            setattr(best.pose.position, axis, vals[len(vals) // 2])
        best.pose.orientation.w = 1.0
        width = sorted(widths)[len(widths) // 2] if widths else None
        if len(poses) > 1:
            spread = max(math.dist((p.pose.position.x, p.pose.position.y),
                                   (best.pose.position.x, best.pose.position.y))
                         for p in poses)
            if spread > 0.005:
                self.get_logger().warn(
                    f"detections disagree by up to {spread * 1000:.1f} mm across "
                    f"{len(poses)} frames; taking the median"
                )
        return best, width

    def _grasp_height(self, size, pads):
        """How high to put the grip point when picking the object off the ground.

        Mid-height of the object is the obvious answer and it is wrong: the pads hang
        about 13 mm below the grip point, so on anything short they hit the ground
        first. The reaction stalls the fingers well before they close.
        """
        clearance = self.get_parameter("ground_clearance").value
        floor = pad_reach_below(pads, self.closed) + clearance
        if floor <= size / 2:
            return size / 2
        if floor > size - clearance:
            self.get_logger().warn(
                f"a {size * 1000:.0f} mm object is too short for this gripper to pick "
                f"off a flat surface: the pads reach {floor * 1000:.0f} mm down, past "
                f"the top of it"
            )
        self.get_logger().info(
            f"gripping at {floor * 1000:.1f} mm rather than mid-height "
            f"({size / 2 * 1000:.1f} mm) to keep the pads off the ground"
        )
        return floor

    def _plan(self, pick, place, size, tool, pads):
        """Solve the arm poses, seeding each solve with the previous answer."""
        # The same height the object was picked from: setting it down means putting the
        # grip point back where it started, not opening the fingers in mid-air. Releasing
        # at carry height drops a 25 mm cube through more than 100 mm, which lands it
        # wherever it bounces rather than where it was asked to go.
        approach = self.get_parameter("approach_height").value
        carry = self.get_parameter("carry_height").value
        retreat = self.get_parameter("retreat_height").value
        hold = self._grasp_height(size, pads)
        targets = [
            ("approach", (pick[0], pick[1], approach)),
            ("grasp", (pick[0], pick[1], hold)),
            ("lift", (pick[0], pick[1], carry)),
            ("place", (place[0], place[1], carry)),
            ("lower", (place[0], place[1], hold)),
            *((f"clear{i}", (place[0], place[1], hold + up))
              for i, up in enumerate(CLEAR_LIFTS, 1)),
            # Straight up from where the object was set down, rather than back over the
            # pick point: nothing is being carried any more, so there is no reason to
            # cross the workspace again.
            ("retreat", (place[0], place[1], retreat)),
        ]
        offset = self._perturb_offset()
        if offset is not None:
            wrong = (pick[0] + offset[0], pick[1] + offset[1])
            if self.get_parameter("perturb_stage").value == "approach":
                targets.insert(0, ("detour", (wrong[0], wrong[1], approach)))
            else:
                h = self.get_parameter("perturb_height").value
                targets[1:1] = [("detour", (wrong[0], wrong[1], h)), ("corrected", (pick[0], pick[1], h))]
        poses, seed = {}, None
        for name, target in targets:
            joints, _, error = solve(target, tool=tool, seed=seed)
            if error > 0.002:
                raise SystemExit(
                    f"cannot reach the {name} pose at {target}: off by "
                    f"{error * 1000:.1f} mm -- outside the arm's reach?"
                )
            poses[name] = joints
            seed = joints
        self.get_logger().info(f"{len(poses)} arm poses solved")
        return poses

    def _perturb_offset(self):
        try:
            value = list(self.get_parameter("perturb_offset").value or [])
        except Exception:
            return None
        if not value:
            return None
        if len(value) != 2 or self.get_parameter("perturb_stage").value not in ("approach", "descend"):
            raise SystemExit("perturb_offset needs [dx, dy] and perturb_stage approach|descend")
        return value

    def _start(self, p):
        """Arm moves up to the normal descend; a recovery detour is inserted when requested."""
        if self._perturb_offset() is None:
            return [("approach", p["approach"], 4.0, OPEN), ("descend", p["grasp"], 3.0, None)]
        out, back = self.get_parameter("perturb_seconds").value, self.get_parameter("correct_seconds").value
        if self.get_parameter("perturb_stage").value == "approach":
            return [("approach", p["detour"], out, OPEN), ("approach_correct", p["approach"], back, None),
                    ("descend", p["grasp"], 3.0, None)]
        return [("approach", p["approach"], 4.0, OPEN), ("detour", p["detour"], out, None),
                ("descend_correct", p["corrected"], back, None), ("descend", p["grasp"], 2.0, None)]

    def _sequence(self):
        p = self.waypoints
        # (label, arm pose or None, seconds, gripper command or None)
        return [
            *self._start(p),
            ("close", None, 2.0, self.closed),
            ("lift", p["lift"], 3.0, None),
            ("move", p["place"], 4.0, None),
            # Down to the surface before letting go, so the object is set down rather
            # than dropped. Slower than the other moves: it ends in contact.
            ("lower", p["lower"], 3.5, None),
            # Two-stage release: let go, get the pads clear of the object, then open.
            ("release", None, 1.5, self.loose),
            # Time split by distance, so the rise happens at one speed throughout.
            *((f"clear{i}", p[f"clear{i}"],
               2.5 * (up - (CLEAR_LIFTS[i - 2] if i > 1 else 0.0)) / CLEAR_LIFTS[-1], None)
              for i, up in enumerate(CLEAR_LIFTS, 1)),
            ("open", None, 1.5, OPEN),
            ("retreat", p["retreat"], 3.0, None),
        ]

    def move_arm(self, positions, seconds):
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = JointTrajectory(joint_names=JOINT_NAMES)
        point = JointTrajectoryPoint()
        point.positions = [float(p) for p in positions]
        point.velocities = [0.0] * len(JOINT_NAMES)
        point.time_from_start = Duration(
            sec=int(seconds), nanosec=int((seconds % 1.0) * 1e9)
        )
        goal.trajectory.points = [point]

        return send_and_wait(self, self.arm, goal, 'arm')

    def run(self):
        self.get_logger().info("waiting for controllers...")
        if not self.arm.wait_for_server(timeout_sec=30.0):
            self.get_logger().error("arm_controller never showed up")
            return False

        for name, positions, seconds, grip in self._sequence():
            self.trace_phase = name
            self.get_logger().info(f"-> {name}")
            # A gripper-only step gets the whole segment time; otherwise the gripper
            # move is short and the arm move carries the timing.
            if grip is not None and not send_gripper(
                self, self.gripper, grip, seconds if positions is None else 1.5
            ):
                return False
            if positions is not None and not self.move_arm(positions, seconds):
                return False
        self.get_logger().info("done")
        return True


def main():
    rclpy.init()
    node = DemoMotion()
    try:
        ok = node.run()
    except KeyboardInterrupt:
        ok = False
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
