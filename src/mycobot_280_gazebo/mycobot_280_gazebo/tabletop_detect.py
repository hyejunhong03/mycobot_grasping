"""Find a graspable object without being told its colour, its class or its size.

The colour detector this sits beside (object_detect.py) needs three things told to it: what
hue the object is, that it is sitting on a plane, and how high that plane is. All three are
assumptions about the scene rather than measurements of it, and each one is a way for the
system to be quietly wrong about a scene it was not tuned for.

This one measures instead, from the depth camera's point cloud:

    plane       fitted to the cloud by RANSAC, rather than assumed at z = size/2
    object      whatever stands above that plane, rather than whatever is red
    width       the cluster's extent across the grip axis, rather than object_size

The width is what the gripper actually needs -- angle_for_width() in gripper_gap.py turns
it into a closing angle -- so measuring it is what lets an object of unknown size be
picked up.

    ros2 run mycobot_280_gazebo tabletop_detect
    ros2 run mycobot_280_gazebo tabletop_detect --ros-args -p report_error:=false
"""

import math
import struct

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Float64
from tf2_ros import Buffer, TransformListener


def read_xyz(msg, stride):
    """The cloud's XYZ as an (N, 3) array, dropping non-finite points.

    Written out rather than pulled from sensor_msgs_py so the field offsets are visible:
    Gazebo publishes 32-byte points as xyz + rgb, and reading them wrong is silent.
    """
    names = {f.name: f for f in msg.fields}
    for want in ("x", "y", "z"):
        if want not in names or names[want].datatype != 7:      # 7 = FLOAT32
            raise ValueError(f"cloud has no float32 '{want}' field")
    off = [names[c].offset for c in ("x", "y", "z")]
    raw = np.frombuffer(msg.data, dtype=np.uint8)
    raw = raw.reshape(-1, msg.point_step)[::stride]
    xyz = np.stack([raw[:, o:o + 4].copy().view(np.float32).ravel() for o in off], axis=1)
    return xyz[np.isfinite(xyz).all(axis=1)]


def fit_plane(points, iterations, tolerance, rng):
    """RANSAC plane through the biggest flat thing in the cloud: (normal, offset, inliers)."""
    best = (None, None, np.zeros(len(points), dtype=bool))
    if len(points) < 3:
        return best
    for _ in range(iterations):
        idx = rng.choice(len(points), 3, replace=False)
        a, b, c = points[idx]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n = n / norm
        d = -float(n @ a)
        inliers = np.abs(points @ n + d) < tolerance
        if inliers.sum() > best[2].sum():
            best = (n, d, inliers)
    return best


def cluster_idx(points, spacing):
    """Group points that are within `spacing` of each other, on a voxel grid.

    Returns index arrays into `points`, largest group first, rather than the points
    themselves: the caller usually holds a second array in the same row order -- the same
    points before they were transformed into the world, say -- and getting the grouping
    back as indices is what lets it carry that along. cluster() below is this plus the
    indexing, for callers that only want the points.
    """
    if not len(points):
        return []
    keys = np.floor(points / spacing).astype(np.int64)
    order = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
    keys = keys[order]
    lookup = {}
    for i, k in enumerate(map(tuple, keys)):
        lookup.setdefault(k, []).append(i)

    seen, groups = set(), []
    for start in lookup:
        if start in seen:
            continue
        stack, members = [start], []
        seen.add(start)
        while stack:
            cell = stack.pop()
            members.extend(lookup[cell])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        nb = (cell[0] + dx, cell[1] + dy, cell[2] + dz)
                        if nb in lookup and nb not in seen:
                            seen.add(nb)
                            stack.append(nb)
        # `members` index the lexsorted copy; `order` maps them back to the caller's rows.
        groups.append(order[members])
    groups.sort(key=len, reverse=True)
    return groups


def cluster(points, spacing):
    """The groups of cluster_idx() as point arrays, largest first."""
    return [points[i] for i in cluster_idx(points, spacing)]


class TabletopDetect(Node):
    def __init__(self):
        super().__init__("tabletop_detect")
        self.declare_parameter("cloud", "/camera/hand_depth/points")
        self.declare_parameter("world_frame", "world")
        self.declare_parameter("stride", 4)
        self.declare_parameter("ransac_iterations", 120)
        self.declare_parameter("plane_tolerance", 0.004)
        self.declare_parameter("min_height", 0.006)
        self.declare_parameter("max_height", 0.10)
        self.declare_parameter("cluster_spacing", 0.006)
        self.declare_parameter("min_points", 40)
        # What the gripper can physically close on: it opens to 43.4 mm and shuts to
        # 3.6 mm. A cluster outside that is not a candidate whatever it is, which is what
        # separates the object from the robot's own arm -- the arm is simply too big.
        # This is a limit of the hardware, not an assumption about the scene.
        self.declare_parameter("min_width", 0.005)
        self.declare_parameter("max_width", 0.043)
        self.declare_parameter("report_error", True)

        self.world = self.get_parameter("world_frame").value
        self.rng = np.random.default_rng(0)
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.pose_pub = self.create_publisher(PoseStamped, "/detected_object", 10)
        self.width_pub = self.create_publisher(Float64, "/detected_width", 10)
        self.create_subscription(
            PointCloud2, self.get_parameter("cloud").value, self._on_cloud, 1)

        self.truth = None
        if self.get_parameter("report_error").value:
            from gazebo_msgs.msg import ModelStates
            from rclpy.qos import QoSProfile, ReliabilityPolicy
            self.create_subscription(
                ModelStates, "/gazebo/model_states", self._on_truth,
                QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        self._warned = False
        self.get_logger().info(
            "looking for whatever stands on the table; no colour or size assumed")

    def _on_truth(self, msg):
        if "cube" in msg.name:
            p = msg.pose[msg.name.index("cube")].position
            self.truth = (p.x, p.y, p.z)

    def _on_cloud(self, msg):
        try:
            pts = read_xyz(msg, int(self.get_parameter("stride").value))
        except ValueError as exc:
            if not self._warned:
                self.get_logger().error(str(exc))
                self._warned = True
            return
        if len(pts) < 200:
            return
        try:
            # At the cloud's own timestamp, not the latest available. The cloud is up
            # to a frame old, and asking for "now" pairs it with wherever the arm has
            # moved to since -- which is how a camera on a moving arm reports an object
            # that has not moved. Falling back to the latest is fine once the arm is
            # still, and is what happens before the buffer has any history.
            stamp = rclpy.time.Time.from_msg(msg.header.stamp)
            try:
                tr = self.tf.lookup_transform(self.world, msg.header.frame_id, stamp)
            except Exception:
                tr = self.tf.lookup_transform(
                    self.world, msg.header.frame_id, rclpy.time.Time())
        except Exception:
            return

        t = tr.transform.translation
        q = tr.transform.rotation
        world = _rotate((q.x, q.y, q.z, q.w), pts) + np.array([t.x, t.y, t.z])

        n, d, inliers = fit_plane(
            world,
            int(self.get_parameter("ransac_iterations").value),
            float(self.get_parameter("plane_tolerance").value),
            self.rng)
        if n is None or inliers.sum() < 100:
            return
        if n[2] < 0:                      # point the normal up, so height is signed sanely
            n, d = -n, -d

        height = world @ n + d
        lo = float(self.get_parameter("min_height").value)
        hi = float(self.get_parameter("max_height").value)
        above = world[(height > lo) & (height < hi)]
        if len(above) < int(self.get_parameter("min_points").value):
            return

        lo_w = float(self.get_parameter("min_width").value)
        hi_w = float(self.get_parameter("max_width").value)
        floor = int(self.get_parameter("min_points").value)

        # Largest cluster the gripper could actually close on. Taking the largest outright
        # picks the robot's own arm, which at 110 x 77 mm dwarfs a 25 mm cube.
        obj = None
        for g in cluster(above, float(self.get_parameter("cluster_spacing").value)):
            if len(g) < floor:
                continue
            spans = g.max(axis=0) - g.min(axis=0)
            # The gripper closes horizontally, so the width that matters is the smaller of
            # the two horizontal spans: that is the face the pads meet, and the one
            # angle_for_width has to be given.
            w = float(min(spans[0], spans[1]))
            if lo_w <= w <= hi_w:
                obj, width = g, w
                break
        if obj is None:
            return
        centre = obj.mean(axis=0)

        out = PoseStamped()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = self.world
        out.pose.position.x = float(centre[0])
        out.pose.position.y = float(centre[1])
        out.pose.position.z = float(centre[2])
        out.pose.orientation.w = 1.0
        self.pose_pub.publish(out)
        self.width_pub.publish(Float64(data=width))

        if self.truth is not None:
            err = math.dist(centre[:2], self.truth[:2])
            self.get_logger().info(
                f"({centre[0] * 1000:6.1f}, {centre[1] * 1000:6.1f}) mm  "
                f"truth ({self.truth[0] * 1000:6.1f}, {self.truth[1] * 1000:6.1f})  "
                f"off by {err * 1000:5.1f} mm   width {width * 1000:5.1f} mm   "
                f"{len(obj)} pts, plane {inliers.sum()} pts",
                throttle_duration_sec=1.0,
            )


def _rotate(q, v):
    """Rotate an (N, 3) array of points by a quaternion."""
    x, y, z, w = q
    u = np.array([x, y, z])
    return v + 2.0 * (np.cross(u, np.cross(u, v) + w * v))


def main(argv=None):
    rclpy.init(args=argv)
    node = TabletopDetect()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
