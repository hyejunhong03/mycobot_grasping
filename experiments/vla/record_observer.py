#!/usr/bin/env python3
"""Record the Gazebo observer Image topic directly; no desktop/window APIs.

Save lossless PNGs plus sensor timestamps. Encoding video is a separate step so
the rollout does not compete with a video encoder. A full writer queue is an error.
"""
import argparse
import csv
import json
from pathlib import Path
import queue
import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, CameraInfo


class Recorder(Node):
    def __init__(self, output, topic):
        super().__init__('observer_video_recorder')
        self.output = output
        (output/'rgb').mkdir(parents=True, exist_ok=False)
        self.pending = queue.Queue(maxsize=120)
        self.error = None
        self.count = 0
        self.written = 0
        self.max_queue = 0
        self.camera_info = None
        qos = QoSProfile(depth=30, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Image, topic, self.receive, qos)
        self.create_subscription(CameraInfo, topic.rsplit('/', 1)[0]+'/camera_info', self.info, qos)
        self.thread = threading.Thread(target=self.write, daemon=True)
        self.thread.start()

    def info(self, msg):
        if self.camera_info is None:
            self.camera_info = dict(frame_id=msg.header.frame_id, width=msg.width,
                                    height=msg.height, k=list(msg.k), d=list(msg.d), p=list(msg.p))

    def receive(self, msg):
        if self.error:
            raise RuntimeError('Observer writer failed') from self.error
        self.pending.put_nowait((self.count, msg, time.monotonic()))
        self.count += 1
        self.max_queue = max(self.max_queue, self.pending.qsize())

    def write(self):
        try:
            with (self.output/'frames.csv').open('w') as f:
                rows = csv.writer(f)
                rows.writerow(['index', 'stamp', 'wall_monotonic_s', 'filename', 'encoding'])
                while True:
                    item = self.pending.get()
                    if item is None:
                        break
                    index, msg, wall = item
                    if msg.encoding not in ('rgb8', 'bgr8'):
                        raise ValueError('Unsupported encoding: '+msg.encoding)
                    pixels = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
                    bgr = pixels[:, :msg.width*3].reshape(msg.height, msg.width, 3)
                    if msg.encoding == 'rgb8':
                        bgr = cv2.cvtColor(bgr, cv2.COLOR_RGB2BGR)
                    filename = f'rgb/{index:06d}.png'
                    if not cv2.imwrite(str(self.output/filename), bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                        raise RuntimeError('PNG write failed')
                    stamp = msg.header.stamp.sec + msg.header.stamp.nanosec*1e-9
                    rows.writerow([index, stamp, wall, filename, msg.encoding])
                    self.written += 1
                    if index == 0:
                        f.flush()
                        (self.output/'ready.json').write_text(json.dumps(dict(stamp=stamp, width=msg.width, height=msg.height, frame_id=msg.header.frame_id)))
        except BaseException as exc:
            self.error = exc

    def close(self):
        if self.thread.is_alive():
            self.pending.put(None, timeout=5)
            self.thread.join(timeout=30)
        if self.thread.is_alive():
            raise RuntimeError('Observer writer drain timeout')
        if self.error:
            raise RuntimeError('Observer writer failed') from self.error
        if not self.written or self.written != self.count:
            raise RuntimeError('Observer recording empty or incomplete')
        (self.output/'recording.json').write_text(json.dumps(dict(
            source='ROS sensor_msgs/Image from Gazebo fixed observer camera',
            screen_capture=False, received_frames=self.count, saved_frames=self.written,
            max_writer_queue=self.max_queue, camera_info=self.camera_info), indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--topic', default='/observer/overview/image_raw')
    p.add_argument('--duration-wall', type=float, default=300.)
    args = p.parse_args()
    cv2.setNumThreads(1)
    rclpy.init(args=[])
    node = Recorder(args.output.resolve(), args.topic)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    deadline = time.monotonic()+args.duration_wall
    try:
        while time.monotonic() < deadline and not (args.output/'stop').exists():
            executor.spin_once(timeout_sec=.1)
            if node.error:
                raise RuntimeError('Observer writer failed') from node.error
    finally:
        executor.remove_node(node)
        executor.shutdown()
        node.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
