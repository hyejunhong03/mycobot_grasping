#!/usr/bin/env python3
"""Export recorded observer PNGs at 1x simulation time, preserving timestamp gaps."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--recording', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--episode', type=Path, help='Crop to episode_start_sim through end_sim')
    p.add_argument('--fps', type=float, default=15.)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    codecs = {'.webm': 'VP80', '.mp4': 'mp4v'}
    if args.output.suffix.lower() not in codecs:
        raise ValueError('Use .webm (VP8) or .mp4 (MPEG-4)')
    codec = codecs[args.output.suffix.lower()]
    if args.fps <= 0:
        raise ValueError('fps must be positive')
    cv2.setNumThreads(1)
    rows = list(csv.DictReader((args.recording/'frames.csv').open()))
    stamps = np.array([float(r['stamp']) for r in rows])
    if len(stamps)<2 or not np.isfinite(stamps).all() or np.any(np.diff(stamps)<0):
        raise ValueError('Missing images or invalid camera time axis')
    start, end = stamps[0], stamps[-1]
    if args.episode:
        meta = json.loads((args.episode/'metadata.json').read_text())
        start, end = meta['episode_start_sim'], meta['end_sim']
        if stamps[0]>start or stamps[-1]<end:
            raise ValueError('Recording does not cover the full episode')
    if end <= start:
        raise ValueError('Invalid video interval')
    first = cv2.imread(str(args.recording/rows[0]['filename']))
    if first is None:
        raise ValueError('First image is unreadable')
    h, w = first.shape[:2]
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*codec), args.fps, (w,h))
    if not writer.isOpened():
        raise RuntimeError('Video encoder unavailable: '+codec)
    total = math.ceil((end-start)*args.fps)
    previous = -1
    repeated = 0
    try:
        for n in range(total):
            stamp = start+n/args.fps
            index = min(len(rows)-1, max(0, int(np.searchsorted(stamps,stamp,side='right')-1)))
            if index != previous:
                image = cv2.imread(str(args.recording/rows[index]['filename']))
                if image is None or image.shape != first.shape:
                    raise ValueError('Missing image or changed camera resolution')
                previous = index
            else:
                repeated += 1
            writer.write(image)
            if n == total//2:
                cv2.imwrite(str(args.output.with_suffix('.jpg')),image)
    finally:
        writer.release()
    # Check the entire encoded artifact, not only the container header.
    reader = cv2.VideoCapture(str(args.output))
    decoded = 0
    while True:
        ok, image = reader.read()
        if not ok:
            break
        if image.shape != first.shape:
            raise ValueError('Decoded dimensions differ')
        decoded += 1
    reader.release()
    if decoded != total:
        raise RuntimeError('Incomplete video decoding')
    selected = stamps[(stamps>=start)&(stamps<=end)]
    report = dict(source='Gazebo observer ROS Image topic',screen_capture=False,codec=codec,
                  playback='1x simulation time; causal hold-last resampling',
                  camera_frames=len(rows),episode_camera_frames=len(selected),
                  video_frames=total,fps=args.fps,width=w,height=h,
                  start_sim_s=float(start),end_sim_s=float(end),duration_s=total/args.fps,
                  max_camera_frame_gap_s=float(np.diff(selected).max()) if len(selected)>1 else None,
                  duplicate_camera_timestamps=int((np.diff(stamps)==0).sum()),
                  repeated_output_frames=repeated,full_decode_passed=True,
                  sha256=hashlib.sha256(args.output.read_bytes()).hexdigest())
    args.output.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__':
    main()
