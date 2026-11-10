"""Find the object in the camera image and report where it is in the world.

One RGB camera cannot measure depth, so this does not try to. The object is known to be
sitting on the table, and the table height is known, so a ray cast from the camera through
the object's pixel meets the plane z = size/2 at exactly one point -- and that is the
answer. No depth camera, no stereo, no learned model.

    camera_info  ->  intrinsics  ->  ray through the pixel, in the optical frame
    TF           ->  that ray in the world frame
    plane z = size/2  ->  where it lands

Accuracy is therefore limited by the pixel centroid and by TF, not by any depth estimate,
which is why it can be checked against Gazebo's own answer to within a millimetre or two.
`report_error` does exactly that and logs the difference; it is how this node was
verified, and it is worth leaving on until you trust it.

    ros2 run mycobot_280_gazebo object_detect
    ros2 run mycobot_280_gazebo object_detect --ros-args -p object_size:=0.035

The colour is an HSV range, defaulting to the cube's red. For a colour that does not wrap
around hue 0, put it in the first band and disable the second:

    -p hsv1_lo:="[100, 120, 70]" -p hsv1_hi:="[130, 255, 255]" \
    -p hsv2_lo:="[255, 0, 0]" -p hsv2_hi:="[0, 0, 0]"
"""

import math

import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformListener

import cv2

# Default: the red of the cube in object_sdf.py. Red sits at both ends of the hue circle,
# so it needs two bands; most other colours need only the first, and hsv2_lo/hsv2_hi can
# be left at the disabling value. OpenCV hue runs 0-179, not 0-359.
HSV1_LO, HSV1_HI = [0, 120, 70], [10, 255, 255]
HSV2_LO, HSV2_HI = [170, 120, 70], [180, 255, 255]


class ObjectDetect(Node):
    def __init__(self):
        super().__init__("object_detect")
        self.declare_parameter("object_size", 0.025)
        self.declare_parameter("image", "/camera/hand_camera/image_raw")
        self.declare_parameter("camera_info", "/camera/hand_camera/camera_info")
        self.declare_parameter("world_frame", "world")
        self.declare_parameter("min_area", 60.0)
        # The colour to look for, as HSV bounds. Two bands because red straddles the wrap
        # at hue 0; set hsv2_lo above hsv2_hi to use only the first, which is what any
        # colour that does not wrap wants.
        self.declare_parameter("hsv1_lo", HSV1_LO)
        self.declare_parameter("hsv1_hi", HSV1_HI)
        self.declare_parameter("hsv2_lo", HSV2_LO)
        self.declare_parameter("hsv2_hi", HSV2_HI)
        self.declare_parameter("report_error", True)
        self.size = self.get_parameter("object_size").value
        self.world = self.get_parameter("world_frame").value
        self.min_area = self.get_parameter("min_area").value
        self.bands = []
        for lo_p, hi_p in (("hsv1_lo", "hsv1_hi"), ("hsv2_lo", "hsv2_hi")):
            lo = [int(v) for v in self.get_parameter(lo_p).value]
            hi = [int(v) for v in self.get_parameter(hi_p).value]
            if lo[0] <= hi[0]:
                self.bands.append((np.array(lo), np.array(hi)))
        if not self.bands:
            raise SystemExit("no usable HSV band: hsv1_lo must not be above hsv1_hi")

        self.bridge = CvBridge()
        self.k = None
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.pub = self.create_publisher(PoseStamped, "/detected_object", 10)

        self.create_subscription(
            CameraInfo, self.get_parameter("camera_info").value, self._on_info, 10)
        self.create_subscription(
            Image, self.get_parameter("image").value, self._on_image, 10)

        self.truth = None
        if self.get_parameter("report_error").value:
            from gazebo_msgs.msg import ModelStates
            from rclpy.qos import QoSProfile, ReliabilityPolicy
            self.create_subscription(
                ModelStates, "/gazebo/model_states", self._on_truth,
                QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))

        self._said = False
        bands = "  ".join(f"H{lo[0]}-{hi[0]} S{lo[1]}-{hi[1]} V{lo[2]}-{hi[2]}"
                          for lo, hi in self.bands)
        self.get_logger().info(
            f"looking for a {self.size * 1000:.0f} mm object on the plane "
            f"z={self.size / 2 * 1000:.1f} mm, colour {bands}"
        )

    def _on_info(self, msg):
        self.k = np.array(msg.k, dtype=float).reshape(3, 3)

    def _on_truth(self, msg):
        if "cube" in msg.name:
            p = msg.pose[msg.name.index("cube")].position
            self.truth = (p.x, p.y, p.z)

    def _centroid(self, image):
        """Pixel centre of the largest red blob, or None."""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask = None
        for lo, hi in self.bands:
            band = cv2.inRange(hsv, lo, hi)
            mask = band if mask is None else cv2.bitwise_or(mask, band)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        biggest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(biggest) < self.min_area:
            return None
        m = cv2.moments(biggest)
        if m["m00"] == 0:
            return None
        return m["m10"] / m["m00"], m["m01"] / m["m00"], cv2.contourArea(biggest)

    def _on_image(self, msg):
        if self.k is None:
            return
        found = self._centroid(self.bridge.imgmsg_to_cv2(msg, "bgr8"))
        if found is None:
            return
        u, v, area = found

        # Pixel to a direction in the optical frame: z forward, x right, y down.
        ray = np.array([(u - self.k[0, 2]) / self.k[0, 0],
                        (v - self.k[1, 2]) / self.k[1, 1],
                        1.0])

        try:
            # At the image's own timestamp, not the latest available. The image is up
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
        except Exception as exc:
            if not self._said:
                self.get_logger().warn(f"no transform to {self.world} yet: {exc}")
                self._said = True
            return

        t = tr.transform.translation
        q = tr.transform.rotation
        origin = np.array([t.x, t.y, t.z])
        direction = _rotate((q.x, q.y, q.z, q.w), ray)

        # Where that ray crosses the plane the object's centre sits on.
        plane = self.size / 2
        if abs(direction[2]) < 1e-6:
            return                      # looking along the plane; no useful intersection
        s = (plane - origin[2]) / direction[2]
        if s <= 0:
            return                      # the plane is behind the camera
        hit = origin + s * direction

        out = PoseStamped()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = self.world
        out.pose.position.x, out.pose.position.y, out.pose.position.z = hit
        out.pose.orientation.w = 1.0
        self.pub.publish(out)

        if self.truth is not None:
            err = math.dist(hit[:2], self.truth[:2])
            self.get_logger().info(
                f"({hit[0] * 1000:6.1f}, {hit[1] * 1000:6.1f}) mm   "
                f"truth ({self.truth[0] * 1000:6.1f}, {self.truth[1] * 1000:6.1f})   "
                f"off by {err * 1000:5.1f} mm   blob {area:.0f} px",
                throttle_duration_sec=1.0,
            )


def _rotate(q, v):
    x, y, z, w = q
    t = 2.0 * np.cross([x, y, z], v)
    return v + w * t + np.cross([x, y, z], t)


def main(argv=None):
    rclpy.init(args=argv)
    node = ObjectDetect()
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
