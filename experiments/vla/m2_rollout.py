#!/usr/bin/env python3
"""Guarded streaming CLIP-ACT rollouts in Gazebo with an independent evaluator.

Object truth is used by inherited scenario setup/evaluation only. The policy path
reads RGB, language, and causal measured q/g; no IK, elapsed-time or episode-ID input.
"""
import argparse
import copy
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import rclpy
import torch
import yaml
from vla.inference_worker import PolicyWorker
from vla.checkpoint import load,assert_camera_mount


from m1_collect import save
from vla.probe import sha256
from m2_runtime import LearnedCollector


def run(args):
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    cfg=yaml.safe_load((ROOT/'configs/vla/m2.yaml').read_text());cfg['execution']=yaml.safe_load((ROOT/'configs/vla/m2_execution.yaml').read_text());cfg['_teacher']=args.teacher;cfg['execution']['mode']=args.execution_mode;robot=yaml.safe_load((ROOT/'configs/vla/m0.yaml').read_text());plan=yaml.safe_load((ROOT/'configs/vla/m1.yaml').read_text())
    torch.set_num_threads(2);device='cuda' if torch.cuda.is_available() else 'cpu'
    policy,checkpoint=load(args.checkpoint,device=device);checkpoint['_path']=str(args.checkpoint)
    expected=copy.deepcopy(checkpoint['contract']);expected.update(camera=yaml.safe_load((ROOT/'configs/vla/camera.yaml').read_text()),clip=cfg['clip'],
       joint_names=robot['arm']['joints'],joint_lower=robot['arm']['lower'],joint_upper=robot['arm']['upper'],gripper=robot['gripper'],timing=robot['timing'])
    if expected!=checkpoint['contract']:raise ValueError('Checkpoint/runtime contract mismatch')
    execution_cfg=copy.deepcopy(robot)
    for k in ('arm','gripper'):
        execution_cfg[k]['probe_velocity_rad_s']=cfg['rollout'][k+'_velocity_rad_s']
        execution_cfg[k]['probe_acceleration_rad_s2']=cfg['rollout'][k+'_acceleration_rad_s2']
    encoder=None if args.teacher else PolicyWorker(args.checkpoint,cfg['clip'],plan['instruction'],device);before={} if encoder is None else encoder.before
    node=LearnedCollector(execution_cfg,plan,out);progress=[]
    save(out/'protocol.json',dict(config=cfg,execution_contract=execution_cfg,checkpoint_contract=checkpoint['contract'],checkpoint_sha256=sha256(args.checkpoint)))
    try:
        node.wait(lambda:node.sim>0 and all(k in node.latest for k in ('joints','arm','gripper','rgb','models','urdf')),30)
        if 'mycobot_280' not in node.latest['models'].name:raise ValueError('Expected simulator robot missing')
        assert_camera_mount(node.latest['urdf'],checkpoint['contract']['camera'])
        (out/'robot.urdf').write_text(node.latest['urdf'])
        for source in ['vla/remote_recording.py','vla/inference_worker.py','experiments/vla/m2_runtime.py','vla/runtime.py','vla/ros_stream.py','configs/vla/m2_execution.yaml','experiments/vla/m2_rollout.py','vla/contracts.py','vla/ros_executor.py','experiments/vla/m1_collect.py','vla/models/act.py','vla/models/clip_encoder.py','vla/checkpoint.py','configs/vla/m2.yaml']:
            dst=out/'source_snapshot'/source;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes((ROOT/source).read_bytes())
        scenes=args.scenes or cfg['rollout']['scenes']
        for scene in scenes:
            row=node.learned(out/(scene+'_00'),scene,policy,encoder,checkpoint,cfg);progress.append(row)
            save(out/'progress.json',dict(rollouts=progress,completed=len(progress)==len(scenes)))
            print(f'RESULT {row["visual_mode"]}/{scene}: success={row["evaluation"]["success"]}, reason={row["execution"]["reason"]}',flush=True)
        if encoder is not None:encoder.close()
        after={} if encoder is None else encoder.after
        if before!=after:raise RuntimeError('CLIP changed during rollout')
        save(out/'clip_integrity.json',dict(before=before,after=after,changed_tensors=0))
    finally:
        if encoder is not None and not encoder.closed:encoder.close()
        if node.recorder:
            recorder=node.recorder;node.recorder=None;recorder.close()
        node.destroy_node()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--scenes',nargs='+',choices=['S0','S1','S2']);p.add_argument('--teacher',action='store_true');p.add_argument('--execution-mode',choices=['streaming','sequential','complete_chunk'],default='streaming');args=p.parse_args()
    rclpy.init(args=[])
    try:run(args)
    finally:
        if rclpy.ok():rclpy.shutdown()
