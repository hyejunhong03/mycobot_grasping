#!/usr/bin/env python3
"""Collect two separate evaluation-only paths using the unchanged M1 executor."""
import argparse
import inspect
import json
from pathlib import Path

import numpy as np
import rclpy
import yaml

from m1_collect import ROOT, Collector, run, save
from verify_m1 import teacher_events, require
from mycobot_280_gazebo.kinematics import DOWN, FINGER_AXIS, forward, solve


def path_evidence(source, references):
    """Require changes in ARM targets, not only gripper values or episode names."""
    vector = teacher_events(source).reshape(12, 6)
    trace = [json.loads(line) for line in (source/'teacher_actions.jsonl').read_text().splitlines()]
    requests = [r for r in trace if r['event'] == 'request']
    require(all(len(r['goal']['trajectory']['points']) == 1 for r in requests), 'expected single-point teacher actions')
    labels = [(r['label'], r['phase']) for r in requests]
    arm = np.array([i for i,r in enumerate(requests) if r['label'] == 'arm'])
    differences = {}
    for reference in references:
        other_trace = [json.loads(line) for line in (reference/'teacher_actions.jsonl').read_text().splitlines()]
        other_requests = [r for r in other_trace if r['event'] == 'request']
        require([(r['label'], r['phase']) for r in other_requests] == labels, 'different action schema')
        require(all(len(r['goal']['trajectory']['points']) == 1 for r in other_requests), 'reference action is not single-point')
        other = teacher_events(reference).reshape(12, 6)
        per_target = np.max(np.abs(vector-other),axis=1)
        difference = float(per_target[arm].max())
        require(difference > .02, f'Arm path insufficiently different from {reference.name}: {difference}')
        differences[reference.name] = dict(max_arm_target_delta_rad=difference,
                                         per_action_max_delta_rad=per_target.tolist())
    angles = [float(np.degrees(np.arccos(np.clip((forward(q)[:3,:3]@FINGER_AXIS)@DOWN,-1,1))))
              for q in vector[arm]]
    require(max(angles) < .1, 'finger direction at arm targets differs from DOWN')
    return dict(passed=True, minimum_required_max_arm_delta_rad=.02,
                comparisons=differences, arm_target_down_error_deg=angles,
                labels=labels, twelve_goal_targets=vector.tolist())


class AdditionalCollector(Collector):
    baseline = None

    def prepare(self, path, scene, mode):
        meta = super().prepare(path, scene, mode)
        meta.update(split='verification_only',
                    purpose='Additional distinct-path replay evidence; excluded from the 30-episode training manifest')
        return meta

    def teacher(self, path, scene):
        row = super().teacher(path, scene)
        references = [self.baseline/'episodes'/f'{s}_00' for s in ('S0','S1','S2')]
        references += sorted(p for p in path.parent.iterdir()
                             if p.is_dir() and p != path and (p/'distinctness.json').exists())
        evidence = path_evidence(path, references)
        save(path/'distinctness.json', evidence)
        print(f'DISTINCT {path.name}: minimum separation '
              f'{min(v["max_arm_target_delta_rad"] for v in evidence["comparisons"].values()):.6f} rad', flush=True)
        return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--baseline', type=Path, default=ROOT/'experiments/vla/artifacts/m1_z20')
    args = parser.parse_args()
    args.limit = 0
    args.plan = ROOT/'configs/vla/m1_additional.yaml'
    AdditionalCollector.baseline = args.baseline.resolve()
    require(not Path(args.output).resolve().is_relative_to(AdditionalCollector.baseline), 'Use a separate output root')
    base = json.loads((AdditionalCollector.baseline/'progress.json').read_text())['plan']
    plan = yaml.safe_load(args.plan.read_text())
    for key in ('alignment','camera_view_id','place_xy','object_id','object_size_m','instruction'):
        require(plan[key] == base[key], 'Changed baseline contract: '+key)
    require(plan['episode']['terminal_hold_s'] == base['episode']['terminal_hold_s'], 'Changed terminal hold')
    for key,value in base['replay'].items():
        if key not in ('s0_gate_count','other_scene_checks'):
            require(plan['replay'][key] == value, 'Changed replay threshold: '+key)
    require(np.array_equal(inspect.signature(solve).parameters['finger_direction'].default, DOWN), 'Teacher IK default is not DOWN')
    rclpy.init(args=[])
    try:
        run(args, collector_type=AdditionalCollector)
    finally:
        if rclpy.ok():
            rclpy.shutdown()
