"""Lossless M1 recorder; ROS callbacks enqueue disk work without dropping samples.

The bag stores RGB as lossless PNG CompressedImage, with the original header.
Object truth is intentionally absent: the experiment evaluator stores it separately.
"""
import csv
import json
import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import rosbag2_py
from rclpy.serialization import serialize_message
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String


def seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


class EpisodeRecorder:
    def __init__(self, directory, config):
        self.path = Path(directory)
        self.path.mkdir(parents=True, exist_ok=False)
        (self.path / 'rgb').mkdir()
        self.config = config
        self.frames = []
        self.rows = {k: [] for k in ('joints', 'arm', 'gripper')}
        self.events = []
        self.error = None
        self.pending = queue.Queue(maxsize=20000)
        self.max_queue = 0
        # record_raw=False skips the rosbag (about 44 MB/episode). Training and evaluation read only
        # rgb/, frames.csv, signals.npz and episode_events.json, which are written either way.
        self.record_raw = bool(config.get('record_raw', True))
        self.writer = rosbag2_py.SequentialWriter() if self.record_raw else None
        if self.writer:
            self.writer.open(rosbag2_py.StorageOptions(uri=str(self.path / 'raw'), storage_id='sqlite3'),
                             rosbag2_py.ConverterOptions('', ''))
        self.topics = {
            'clock': ('/clock', 'rosgraph_msgs/msg/Clock'),
            'joints': (config['topics']['joints'], 'sensor_msgs/msg/JointState'),
            'arm': (config['arm']['state'], 'control_msgs/msg/JointTrajectoryControllerState'),
            'gripper': (config['gripper']['state'], 'control_msgs/msg/JointTrajectoryControllerState'),
            'camera_info': (config['topics']['camera_info'], 'sensor_msgs/msg/CameraInfo'),
            'rgb': ('/vla/hand_camera/image_lossless', 'sensor_msgs/msg/CompressedImage'),
            'event': ('/vla/episode_events', 'std_msgs/msg/String'),
        }
        for topic, typ in (self.topics.values() if self.writer else ()):
            self.writer.create_topic(rosbag2_py.TopicMetadata(name=topic, type=typ, serialization_format='cdr'))
        self.thread = threading.Thread(target=self._write, daemon=True)
        self.thread.start()

    def _enqueue(self, key, msg, received, wall, index=None):
        if self.error:
            raise RuntimeError('Recorder writer failed') from self.error
        # Queue exhaustion fails the episode; it never silently discards a frame.
        self.pending.put_nowait((key, msg, received, wall, index))
        self.max_queue = max(self.max_queue, self.pending.qsize())

    def event(self, event, sim_s, **fields):
        row = dict(event=event, sim_s=float(sim_s), wall_monotonic_s=time.monotonic(), **fields)
        self.events.append(row)
        self._enqueue('event', String(data=json.dumps(row)), sim_s, row['wall_monotonic_s'])

    def consume(self, key, msg, received):
        if key not in self.topics:
            return
        wall = time.monotonic()
        index = None
        if key == 'rgb':
            index = len(self.frames)
            self.frames.append(dict(index=index, stamp=seconds(msg.header.stamp),
                                    received_sim=received, wall_monotonic_s=wall,
                                    filename=f'rgb/{index:06d}.png', encoding=msg.encoding))
        elif key == 'joints':
            values = dict(zip(msg.name, msg.position))
            drive = values[self.config['gripper']['joints'][0]]
            grip = self.config['gripper']
            actual = [values[n] for n in self.config['arm']['joints']]
            actual.append((drive-grip['closed_rad'])/(grip['open_rad']-grip['closed_rad']))
            self.rows[key].append([seconds(msg.header.stamp), received, wall, *actual])
        elif key in ('arm', 'gripper'):
            if list(msg.joint_names) != self.config[key]['joints']:
                raise ValueError('Controller joint order changed')
            if len(msg.reference.positions) != 6 or len(msg.feedback.positions) != 6:
                raise ValueError('Missing desired/actual controller fields')
            self.rows[key].append([seconds(msg.header.stamp), received, wall,
                                   *msg.reference.positions, *msg.feedback.positions])
        self._enqueue(key, msg, received, wall, index)

    def _write(self):
        try:
            with (self.path / 'receipts.jsonl').open('w') as receipts:
                while True:
                    item = self.pending.get()
                    if item is None:
                        break
                    key, msg, received, wall, index = item
                    if key == 'rgb':
                        if msg.encoding not in ('rgb8', 'bgr8'):
                            raise ValueError('Unsupported RGB encoding: ' + msg.encoding)
                        data = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
                        rgb = data[:, :msg.width*3].reshape(msg.height, msg.width, 3)
                        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) if msg.encoding == 'rgb8' else rgb
                        ok, png = cv2.imencode('.png', bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                        if not ok:
                            raise RuntimeError('PNG encoding failed')
                        (self.path / self.frames[index]['filename']).write_bytes(png.tobytes())
                        image = CompressedImage(header=msg.header, format='bgr8; png compressed bgr8')
                        image.data = png.tobytes()
                        msg = image
                    topic = self.topics[key][0]
                    if self.writer:
                        self.writer.write(topic, serialize_message(msg), round(received*1e9))
                    receipts.write(json.dumps(dict(topic=topic, received_sim=received,
                                                   wall_monotonic_s=wall, frame_index=index))+'\n')
        except BaseException as exc:
            self.error = exc

    def close(self):
        if self.thread.is_alive():
            self.pending.put(None, timeout=5)
            self.thread.join(timeout=30)
        if self.thread.is_alive():
            raise TimeoutError('Recorder drain timeout')
        del self.writer  # Flush rosbag metadata before returning.
        if self.error:
            raise RuntimeError('Recorder writer failed') from self.error
        with (self.path / 'frames.csv').open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(self.frames[0]) if self.frames else
                                    ['index', 'stamp', 'received_sim', 'wall_monotonic_s', 'filename', 'encoding'])
            writer.writeheader()
            writer.writerows(self.frames)
        np.savez_compressed(self.path / 'signals.npz', **{k: np.asarray(v, dtype=np.float64)
                                                        for k, v in self.rows.items()})
        (self.path / 'episode_events.json').write_text(json.dumps(self.events, indent=2))
        return dict(frames=len(self.frames), samples={k: len(v) for k, v in self.rows.items()},
                    max_writer_queue=self.max_queue, lossless_rgb=True, raw_bag=self.record_raw)
