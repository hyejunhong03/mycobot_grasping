#!/usr/bin/env python3
"""Preview the actual wrist RGB at the observation pose, without collecting episodes."""
import argparse
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import rclpy
import yaml
from m0_audit import Audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--camera-z', type=float, help='Expected mount z for a preview override; does not change defaults')
    args = parser.parse_args()
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    config = yaml.safe_load((ROOT/'configs/vla/m0.yaml').read_text())
    camera = yaml.safe_load((ROOT/'configs/vla/camera.yaml').read_text())
    if args.camera_z is not None:
        xyz = camera['camera_xyz'].split()
        xyz[2] = str(args.camera_z)
        camera['camera_xyz'] = ' '.join(xyz)
        camera['view_id'] = f"preview_ccw90_z{args.camera_z:g}m"
    rclpy.init(args=[])
    node = Audit(config, out)
    try:
        node.wait(lambda: all(k in node.latest for k in ('rgb','joints','urdf','models')), 30)
        if 'mycobot_280' not in node.latest['models'].name:
            raise RuntimeError('Expected simulator model missing')
        if node.child('go_home', [], 'home')['exit']:
            raise RuntimeError('Home failed')
        if node.child('go_look', [], 'look')['exit']:
            raise RuntimeError('Observation pose failed')
        node.spin(1)
        origin = ET.fromstring(node.latest['urdf']).find("joint[@name='camera_mount_joint']/origin")
        actual = dict(origin.attrib)
        for field, key in [('xyz', 'camera_xyz'), ('rpy', 'camera_rpy')]:
            if any(abs(float(a)-float(b))>1e-8 for a,b in zip(actual[field].split(), camera[key].split())):
                raise RuntimeError('Camera transform differs from requested configuration')
        frame = node.save_image('camera_rgb')
        (out/'capture.json').write_text(json.dumps(dict(camera=camera, actual_mount=actual,
                                                       image=frame, qg=node.current().tolist()), indent=2))
        print(out/'camera_rgb.png', flush=True)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
