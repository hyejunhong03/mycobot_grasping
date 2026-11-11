"""Which object the instruction meant, found by geometry and chosen by language.

tabletop_detect finds objects without assuming their colour, class or size, but it cannot
be told which one to take: it reports whichever cluster is largest, and measurement showed
that swapping two cubes' positions swaps its answer. That is not a criterion, it is an
artefact of the sort order.

This node keeps the geometry and replaces the choice. The candidates come from the depth
cloud exactly as before -- still no colour or class assumption in the proposal -- and are
then projected back into the colour image so a grounder can score each crop against the
instruction. Size is deliberately not asked of the grounder: a crop is resized before it
reaches any model, which destroys scale, while the cluster's own extent is measured to
better than a millimetre.
"""

import json

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from std_msgs.msg import Float64, String
from tf2_ros import Buffer, TransformListener

from . import grounding
from .tabletop_detect import _rotate, cluster_idx, fit_plane, read_xyz


class GroundedDetect(Node):
    def __init__(self):
        super().__init__("grounded_detect")
        self.declare_parameter("cloud", "/camera/hand_depth/points")
        self.declare_parameter("image", "/camera/hand_camera/image_raw")
        self.declare_parameter("camera_info", "/camera/hand_camera/camera_info")
        self.declare_parameter("world_frame", "world")
        self.declare_parameter("stride", 4)
        self.declare_parameter("ransac_iterations", 120)
        self.declare_parameter("plane_tolerance", 0.004)
        self.declare_parameter("min_height", 0.006)
        self.declare_parameter("max_height", 0.10)
        self.declare_parameter("cluster_spacing", 0.006)
        self.declare_parameter("min_points", 40)
        # The gripper shuts to 3.6 mm and opens to 43.4 mm; anything outside that cannot be
        # picked, and this is what stops the robot's own arm being offered as a candidate.
        self.declare_parameter("min_width", 0.005)
        self.declare_parameter("max_width", 0.043)
        self.declare_parameter("instruction", "the red cube")
        self.declare_parameter("grounder", "hsv")
        self.declare_parameter("ground_threshold", 0.3)
        self.declare_parameter("crop_pad", 6)
        self.declare_parameter("save_crops", "")
        self.declare_parameter("report_error", True)

        self.world = self.get_parameter("world_frame").value
        self.bridge = CvBridge()
        self.rng = np.random.default_rng(0)
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.image = None
        self.k = None
        self.truth = {}
        self._warned = False
        self._saved = False

        name = self.get_parameter("grounder").value
        self.grounder = grounding.make(name)
        self.get_logger().info(f"grounding with {self.grounder.name}")

        self.pose_pub = self.create_publisher(PoseStamped, "/detected_object", 10)
        self.width_pub = self.create_publisher(Float64, "/detected_width", 10)
        self.report_pub = self.create_publisher(String, "/grounding_report", 10)

        self.create_subscription(Image, self.get_parameter("image").value,
                                 self._on_image, 1)
        self.create_subscription(CameraInfo, self.get_parameter("camera_info").value,
                                 self._on_info, 10)
        self.create_subscription(PointCloud2, self.get_parameter("cloud").value,
                                 self._on_cloud, 1)
        if self.get_parameter("report_error").value:
            from gazebo_msgs.msg import ModelStates
            self.create_subscription(
                ModelStates, "/gazebo/model_states", self._on_truth,
                QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))

    def _on_info(self, msg):
        self.k = np.array(msg.k, dtype=float).reshape(3, 3)

    def _on_image(self, msg):
        self.image = self.bridge.imgmsg_to_cv2(msg, "bgr8")

    def _on_truth(self, msg):
        self.truth = {n: p for n, p in zip(msg.name, msg.pose)
                      if n not in ("ground_plane", "mycobot_280")}

    def _project(self, optical):
        """Pixel bounding box of points given in the camera's optical frame.

        The depth and colour sensors sit on the same link with the same field of view and
        the same 640x480 image, so this needs no transform between them -- only the
        intrinsics. That is worth stating because getting it wrong produces crops that
        look plausible and are of the wrong object.
        """
        z = optical[:, 2]
        good = z > 1e-6
        if not good.any():
            return None
        p = optical[good]
        u = self.k[0, 0] * p[:, 0] / p[:, 2] + self.k[0, 2]
        v = self.k[1, 1] * p[:, 1] / p[:, 2] + self.k[1, 2]
        return float(u.min()), float(v.min()), float(u.max()), float(v.max())

    def _crop(self, box, shape):
        pad = int(self.get_parameter("crop_pad").value)
        h, w = shape[:2]
        x0 = max(0, int(box[0]) - pad)
        y0 = max(0, int(box[1]) - pad)
        x1 = min(w, int(box[2]) + 1 + pad)
        y1 = min(h, int(box[3]) + 1 + pad)
        if x1 <= x0 or y1 <= y0:
            return None, (x0, y0, x1, y1)
        return self.image[y0:y1, x0:x1], (x0, y0, x1, y1)

    def _candidates(self, msg):
        """(centre, width, height, box, crop) for every graspable cluster in view."""
        stride = int(self.get_parameter("stride").value)
        try:
            optical = read_xyz(msg, stride)
        except ValueError as exc:
            if not self._warned:
                self._warned = True
                self.get_logger().error(f"cannot read the cloud: {exc}")
            return []
        if len(optical) < 200:
            return []

        try:
            tf = self.buffer.lookup_transform(self.world, msg.header.frame_id,
                                              Time.from_msg(msg.header.stamp))
        except Exception:
            try:
                tf = self.buffer.lookup_transform(self.world, msg.header.frame_id, Time())
            except Exception:
                return []
        q = tf.transform.rotation
        t = tf.transform.translation
        world = _rotate((q.x, q.y, q.z, q.w), optical) + np.array([t.x, t.y, t.z])

        n, d, inliers = fit_plane(world,
                                  int(self.get_parameter("ransac_iterations").value),
                                  float(self.get_parameter("plane_tolerance").value),
                                  self.rng)
        if n is None or inliers.sum() < 100:
            return []
        if n[2] < 0:
            n, d = -n, -d
        height = world @ n + d
        keep = np.where((height > float(self.get_parameter("min_height").value))
                        & (height < float(self.get_parameter("max_height").value)))[0]
        floor = int(self.get_parameter("min_points").value)
        if len(keep) < floor:
            return []
        above_world, above_optical, above_height = world[keep], optical[keep], height[keep]

        lo_w = float(self.get_parameter("min_width").value)
        hi_w = float(self.get_parameter("max_width").value)
        out = []
        for idx in cluster_idx(above_world,
                               float(self.get_parameter("cluster_spacing").value)):
            if len(idx) < floor:
                continue
            g = above_world[idx]
            spans = g.max(axis=0) - g.min(axis=0)
            width = float(min(spans[0], spans[1]))
            if not lo_w <= width <= hi_w:
                continue
            box = self._project(above_optical[idx])
            if box is None:
                continue
            crop, box = self._crop(box, self.image.shape)
            out.append({"centre": g.mean(axis=0), "width": width,
                        "height": float(spans[2]), "box": box, "crop": crop,
                        # How much of the candidate sits at its own top. A cube and a
                        # cylinder both read about 0.93 and a sphere about 0.33, which is
                        # the one shape distinction the overhead picture cannot make.
                        "flatness": grounding.flatness(above_height[idx]),
                        # Kept only for _save()'s cand{i}_height.npy -- a geometry-only
                        # characterisation (e.g. a new shape's flatness distribution) needs
                        # the raw points, not just the one statistic they were reduced to.
                        "heights": above_height[idx]})
        return out

    def _nearest(self, centre):
        """(name, planar error) of the truth model closest to `centre`, or (None, None)
        if no ground truth is available (report_error:=false, or model_states not seen
        yet).
        """
        if not self.truth:
            return None, None
        name, pose = min(
            self.truth.items(),
            key=lambda kv: (kv[1].position.x - centre[0]) ** 2
            + (kv[1].position.y - centre[1]) ** 2)
        err = float(np.hypot(pose.position.x - centre[0], pose.position.y - centre[1]))
        return name, err

    def _save(self, cands):
        where = self.get_parameter("save_crops").value
        if not where or self._saved:
            return
        self._saved = True
        import os
        os.makedirs(where, exist_ok=True)
        cv2.imwrite(os.path.join(where, "frame.png"), self.image)
        marked = self.image.copy()
        candidates_json = []
        for i, c in enumerate(cands):
            x0, y0, x1, y1 = c["box"]
            cv2.rectangle(marked, (x0, y0), (x1, y1), (0, 255, 0), 2)
            cv2.putText(marked, str(i), (x0, max(12, y0 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            if c["crop"] is not None:
                cv2.imwrite(os.path.join(where, f"cand{i}.png"), c["crop"])
            np.save(os.path.join(where, f"cand{i}_height.npy"), c["heights"])
            nearest, err = self._nearest(c["centre"])
            candidates_json.append({
                "index": i, "box": [int(v) for v in c["box"]],
                "centre": [round(float(v), 5) for v in c["centre"]],
                "width": round(c["width"], 5), "extent_z": round(c["height"], 5),
                "points": int(len(c["heights"])),
                "nearest": nearest,
                "nearest_error": None if err is None else round(err, 5)})
        cv2.imwrite(os.path.join(where, "boxes.png"), marked)
        truth = {n: [round(p.position.x, 5), round(p.position.y, 5), round(p.position.z, 5)]
                 for n, p in self.truth.items()}
        with open(os.path.join(where, "scene.json"), "w") as f:
            json.dump({"truth": truth, "candidates": candidates_json}, f, indent=2)
        self.get_logger().info(f"saved {len(cands)} candidate crops to {where}")

    def _on_cloud(self, msg):
        if self.image is None or self.k is None:
            return
        cands = self._candidates(msg)
        if not cands:
            return
        self._save(cands)

        instruction = self.get_parameter("instruction").value
        threshold = float(self.get_parameter("ground_threshold").value)
        image = self.image if getattr(self.grounder, "needs_image", False) else None
        scores = self.grounder.score(image, [c["box"] for c in cands],
                                     [c["crop"] for c in cands], instruction,
                                     [{"width": c["width"], "extent_z": c["height"],
                                       "flatness": c["flatness"]} for c in cands])
        chosen = grounding.pick(scores, [c["width"] for c in cands],
                                instruction, threshold)

        report = {"instruction": instruction, "grounder": self.grounder.name,
                  "threshold": threshold, "chosen": chosen,
                  "candidates": [{"centre": [round(float(v), 4) for v in c["centre"]],
                                  "width": round(c["width"], 4),
                                  "height": round(c["height"], 4),
                                  "flatness": (None if c["flatness"] is None
                                               else round(c["flatness"], 3)),
                                  "box": [int(v) for v in c["box"]],
                                  "score": round(float(s), 4)}
                                 for c, s in zip(cands, scores)]}
        self.report_pub.publish(String(data=json.dumps(report)))

        if chosen is None:
            # Refusing is the intended answer when nothing matches, so it is logged rather
            # than published: demo_motion waits on /detected_object and must not move.
            self.get_logger().warn(
                f"nothing here matches {instruction!r} "
                f"(best {max(scores):.2f} of {len(cands)} candidates, "
                f"threshold {threshold:.2f}); not picking anything",
                throttle_duration_sec=3.0)
            return

        won = cands[chosen]
        out = PoseStamped()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = self.world
        out.pose.position.x, out.pose.position.y, out.pose.position.z = won["centre"]
        out.pose.orientation.w = 1.0
        self.pose_pub.publish(out)
        self.width_pub.publish(Float64(data=won["width"]))

        near_name, err = self._nearest(won["centre"])
        if near_name is not None:
            self.get_logger().info(
                f"{instruction!r} -> candidate {chosen} of {len(cands)} "
                f"at ({won['centre'][0]*1000:.1f}, {won['centre'][1]*1000:.1f}) mm, "
                f"{won['width']*1000:.1f} mm across, score {scores[chosen]:.2f}; "
                f"nearest model is {near_name} at {err*1000:.1f} mm",
                throttle_duration_sec=1.0)


def main(argv=None):
    rclpy.init(args=argv)
    node = GroundedDetect()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
