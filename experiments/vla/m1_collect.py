#!/usr/bin/env python3
"""M1 teacher recording and measured-desired replay; isolated Gazebo only.

Scenario setup/evaluation may use object truth. Replay uses ONLY the saved desired
trajectory and current joint feedback, never IK, depth or object poses.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2
import numpy as np
import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy
import yaml
from gazebo_msgs.srv import SetEntityState
from std_msgs.msg import String
from m0_audit import Audit, command
from vla.contracts import split_actions
from vla.data.recording import EpisodeRecorder
from vla.data.alignment import label_episode, replay_path, interpolate, desired
from vla.ros_executor import goal


def save(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False,
                              default=lambda x: x.item() if isinstance(x, np.generic) else str(x)))
    tmp.replace(path)


class Collector(Audit):
    def __init__(self, cfg, plan, root, sensor_qos=None):
        self.recorder = None
        self.attach_events = []
        # M0 snapshots use a depth-5 sensor queue. Continuous recording must absorb
        # disk/serialization bursts without dropping high-rate joint messages.
        super().__init__(cfg, root, sensor_qos=sensor_qos or QoSProfile(depth=1000, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.plan = plan
        self.camera = yaml.safe_load((ROOT/'configs/vla/camera.yaml').read_text())
        self.create_subscription(String, '/grasp_attach/events', self.attach_event, 100)

    def clock(self, msg):
        super().clock(msg)
        if self.recorder:
            self.recorder.consume('clock', msg, self.sim)

    def receive(self, key, msg):
        super().receive(key, msg)
        if self.recorder:
            self.recorder.consume(key, msg, self.sim)

    def attach_event(self, msg):
        if self.recorder:
            row = json.loads(msg.data)
            row['received_sim'] = self.sim
            self.attach_events.append(row)

    def event(self, name, **fields):
        if self.recorder:
            self.recorder.event(name, self.sim, **fields)

    def child(self, module, args, label, timeout=90):
        before = time.monotonic()
        logfile = self.out / (label + '.log')
        env = dict(os.environ, MYCOBOT_ACTION_TRACE=str(self.out / (label + '_actions.jsonl')))
        proc = None
        with logfile.open('w') as stream:
            try:
                proc = subprocess.Popen([sys.executable, '-m', 'mycobot_280_gazebo.'+module,
                                         '--ros-args', '-p', 'use_sim_time:=true', *args],
                                        env=env, stdout=stream, stderr=subprocess.STDOUT)
                while proc.poll() is None:
                    if time.monotonic()-before > timeout or self.gate.reset_required:
                        raise RuntimeError('Teacher timeout or clock reversal')
                    rclpy.spin_once(self, timeout_sec=.005)
                if proc.returncode:
                    raise RuntimeError(f'{module} failed: {logfile}')
            finally:
                if proc and proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(3)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
        return dict(exit=proc.returncode, wall_s=time.monotonic()-before)

    def make_recorder(self, path):
        return EpisodeRecorder(path, self.cfg)

    def prepare(self, path, scene, mode):
        if self.gate.reset_required:
            raise RuntimeError('Restart Gazebo after clock reversal')
        self.out = path.parent
        self.child('go_home', [], path.name+'_reset')
        self.out = path
        self.recorder = self.make_recorder(path)
        self.attach_events = []
        self.truth = []
        self.record_truth = True
        self.event('episode_start', mode=mode)
        xy = self.plan['scenes'][scene]['xy']
        req = SetEntityState.Request()
        req.state.name = self.plan['object_id']
        req.state.reference_frame = 'world'
        req.state.pose.position.x, req.state.pose.position.y = map(float, xy)
        req.state.pose.position.z = float(self.plan['object_size_m'])/2
        req.state.pose.orientation.w = 1.
        if not self.service(SetEntityState, '/gazebo/set_entity_state', req).success:
            raise RuntimeError('Scene reset failed')
        self.event('initial_placement', scene=scene)
        self.spin(self.plan['episode']['initial_settle_s'])
        self.child('go_look', [], 'observation_pose')
        self.spin(.5)
        self.event('language_command', language=self.plan['instruction'])
        ready = self.sim
        self.event('observation_ready')
        self.save_image('initial_rgb')
        # Fixed-colour visibility check is a SCENE SETUP check, not policy grounding.
        bgr = cv2.imread(str(path/'initial_rgb.png'))
        mask = (bgr[:, :, 2] > 90) & (bgr[:, :, 2] > bgr[:, :, 1]*1.6) & (bgr[:, :, 2] > bgr[:, :, 0]*1.6)
        y, x = np.nonzero(mask)
        visible = len(x) >= 64 and x.min() >= 8 and x.max() < bgr.shape[1]-8 and y.min() >= 8 and y.max() < bgr.shape[0]-8
        if not visible and self.plan.get('require_initial_visibility', True):
            raise RuntimeError(f'{scene}: cube not sufficiently visible from observation pose')
        return dict(scene=scene, scene_family=self.plan['episode']['initial_scene_family'],
                    camera=self.camera, episode_start_sim=self.recorder.events[0]['sim_s'],
                    split='train', purpose='M1 recorder/replay verification; not generalization evaluation',
                    language=self.plan['instruction'], mode=mode, ready_sim=ready,
                    initial_qg=self.current().tolist(),
                    visibility=dict(visible=bool(visible), red_pixels=len(x), bbox=[int(x.min()), int(y.min()), int(x.max()), int(y.max())] if len(x) else None),
                    contract=self.cfg, preprocessing='rgb8_black_square_pad_bicubic_224_no_normalization',
                    reset_id=path.name, layout_seed=0, teacher_version=command(['git','rev-parse','HEAD'])['stdout'].strip())

    def finish(self, path, meta, execution):
        self.event('terminal_hold_begin')
        hold_start = self.sim
        self.wait(lambda: self.sim >= hold_start+self.plan['episode']['terminal_hold_s'], 10)
        meta.update(end_sim=self.sim, terminal_hold_start=hold_start, execution=execution)
        self.event('episode_end')
        self.record_truth = False
        tracepath = path/'teacher_actions.jsonl'
        if tracepath.exists():
            for line in tracepath.read_text().splitlines():
                self.event('controller_action_trace', record=json.loads(line))
        recorder = self.recorder
        self.recorder = None
        meta['recording'] = recorder.close()
        save(path/'metadata.json', meta)
        (path/'evaluation').mkdir(exist_ok=True)
        np.save(path/'evaluation/object.npy', np.asarray(self.truth))
        save(path/'evaluation/attach_events.json', self.attach_events)
        evaluation = score(path, self.plan)
        save(path/'evaluation/outcome.json', evaluation)
        meta['success'] = evaluation['success']
        save(path/'metadata.json', meta)
        return evaluation

    def teacher(self, path, scene):
        meta = self.prepare(path, scene, 'teacher')
        execution = self.child('demo_motion', ['-p', 'place:='+str(self.plan['place_xy'])], 'teacher')
        evaluation = self.finish(path, meta, execution)
        alignment = label_episode(path, self.cfg, self.plan['alignment'])
        if not evaluation['success'] or alignment['missing_fraction'] >= self.plan['alignment']['max_missing_fraction']:
            raise RuntimeError(f'Teacher/data gate failed: {path}; inspect outcome/alignment before collecting more')
        return dict(path=str(path.relative_to(ROOT)), scene=scene, evaluation=evaluation, alignment=alignment)

    def replay(self, source, path, scene):
        offsets, positions, correction = replay_path(source, self.cfg, self.plan['replay']['sample_dt_s'])
        # Validate the saved data before any replay command. Teacher velocities may
        # exceed M0's small-probe limits, but must stay within the model's URDF limits.
        arm, fingers = split_actions(positions, self.cfg)
        physical = np.c_[arm, fingers[:, 0]]
        velocity = np.abs(np.diff(physical, axis=0)/np.diff(offsets)[:, None])
        limits = np.r_[[self.cfg['arm']['urdf_velocity_rad_s']]*6, self.cfg['gripper']['urdf_velocity_rad_s']]
        if np.any(velocity > limits+1e-3):
            raise RuntimeError('Replay exceeds URDF velocity limits')
        meta = self.prepare(path, scene, 'replay')
        current = self.current()
        if (np.max(np.abs(current[:6]-positions[0, :6])) > self.plan['replay']['initial_arm_tolerance_rad']
                or abs(current[6]-positions[0, 6]) > self.plan['replay']['initial_gripper_tolerance']):
            raise RuntimeError('Replay initial state mismatch')
        start = self.sim+self.plan['replay']['start_lead_s']
        initial_drive = self.cfg['gripper']['closed_rad']+current[6]*(self.cfg['gripper']['open_rad']-self.cfg['gripper']['closed_rad'])
        goals = [goal(self.cfg[k]['joints'], values[1:], start+offsets[1:], start, initial=initial)
                 for k, values, initial in zip(('arm','gripper'), (arm,fingers),
                     (current[:6], initial_drive*np.asarray(self.cfg['gripper']['multipliers'])))]
        self.event('replay_goal', planned_start_sim=start, source_episode=source.name,
                   points=len(offsets), gripper_numerical_projection_max=correction)
        epoch = self.gate.epoch
        result = self.paired_executor.execute(goals, timeout=float(offsets[-1]+15),
                                              valid=lambda: self.gate.epoch==epoch and not self.gate.reset_required)
        meta.update(source_episode=source.name, replay_start_sim=start)
        evaluation = self.finish(path, meta, result)
        comparison = compare_replay(source, path, offsets, self.cfg, self.plan)
        save(path/'comparison.json', comparison)
        if not result['ok'] or not evaluation['success'] or not comparison['passed']:
            raise RuntimeError(f'Replay gate failed: {path}; do not collect more episodes')
        return dict(path=str(path.relative_to(ROOT)), source=source.name,
                    evaluation=evaluation, comparison=comparison)


def score(path, plan):
    meta = json.loads((path/'metadata.json').read_text())
    a = np.load(path/'evaluation/object.npy')
    a = a[a[:, 0] >= meta['ready_sim']]
    events = json.loads((path/'evaluation/attach_events.json').read_text())
    base = plan['object_size_m']/2
    lifted = a[:, 3] > base+.03
    begin = None
    duration = 0.
    for row, up in zip(a, lifted):
        if up and begin is None:
            begin = row[0]
        if not up:
            begin = None
        if begin is not None:
            duration = max(duration, row[0]-begin)
    lift_time = float(a[np.flatnonzero(lifted)[0], 0]) if lifted.any() else None
    tail = a[a[:, 0] >= meta['end_sim']-1]
    place_errors = np.linalg.norm(tail[:, 1:3]-plan['place_xy'], axis=1)
    place = len(tail) > 20 and np.max(place_errors) < .02 and np.max(np.abs(tail[:, 3]-base)) < .005 and np.max(np.linalg.norm(tail[:, 4:7], axis=1)) < .01
    signals = np.load(path/'signals.npz')
    qtail = signals['joints'][signals['joints'][:, 0] >= meta['end_sim']-1, 3:10]
    stable = len(qtail)>20 and np.max(np.ptp(qtail, axis=0)) < .003
    ordered = [e['event'] for e in events] == ['attach', 'detach']
    if ordered:
        ordered = events[0]['object_id']==plan['object_id'] and events[1]['object_id']==plan['object_id'] and lift_time is not None and events[0]['sim_s'] <= lift_time < events[1]['sim_s']
    execution = meta['execution']
    controller_ok = execution.get('ok', execution.get('exit')==0)
    return dict(success=bool(controller_ok and duration>=.5 and place and stable and ordered),
                controller_ok=bool(controller_ok), lift_hold_s=duration, lift_start_sim=lift_time,
                place_ok=bool(place), final_place_error_m=float(place_errors[-1]),
                terminal_pose_stable=bool(stable), attach_lift_detach_order=bool(ordered),
                events=events, max_lift_m=float(a[:, 3].max()-base))


def compare_replay(source, replay, offsets, config, plan):
    teacher = json.loads((source/'metadata.json').read_text())
    replay_meta = json.loads((replay/'metadata.json').read_text())
    left = np.load(source/'signals.npz')
    right = np.load(replay/'signals.npz')
    qa = teacher['ready_sim']+offsets
    qb = replay_meta['replay_start_sim']+offsets
    target_a, va, _ = desired(left, qa, config, .06)
    target_b, vb, _ = desired(right, qb, config, .06)
    actual_a, aa = interpolate(left['joints'][:, 0], left['joints'][:, 3:10], qa, .02)
    actual_b, ab = interpolate(right['joints'][:, 0], right['joints'][:, 3:10], qb, .02)
    valid = va & vb & aa & ab
    if not valid.all():
        return dict(passed=False, reason='Missing comparison samples')
    ref_error = np.max(np.abs(target_a-target_b), axis=0)
    actual_error = np.max(np.abs(actual_a-actual_b), axis=0)
    events_a = json.loads((source/'evaluation/attach_events.json').read_text())
    events_b = json.loads((replay/'evaluation/attach_events.json').read_text())
    same = [e['event'] for e in events_a] == [e['event'] for e in events_b] == ['attach','detach']
    event_delta = [abs((a['sim_s']-teacher['ready_sim'])-(b['sim_s']-replay_meta['replay_start_sim']))
                   for a,b in zip(events_a, events_b)]
    limits = plan['replay']
    passed = (same and max(event_delta, default=999)<limits['event_time_tolerance_s']
              and max(ref_error[:6])<limits['reference_max_error_rad']
              and max(actual_error[:6])<limits['actual_max_error_rad']
              and max(ref_error[6], actual_error[6])<limits['gripper_max_error'])
    return dict(passed=bool(passed), max_reference_error_7d=ref_error.tolist(),
                max_actual_error_7d=actual_error.tolist(), event_time_delta_s=event_delta,
                same_event_order=same, sample_count=len(offsets))


def run(args, collector_type=Collector):
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=args.resume)
    plan = yaml.safe_load(Path(getattr(args, 'plan', ROOT/'configs/vla/m1.yaml')).read_text())
    cfg = yaml.safe_load((ROOT/'configs/vla/m0.yaml').read_text())
    camera = yaml.safe_load((ROOT/'configs/vla/camera.yaml').read_text())
    if plan['camera_view_id'] != camera['view_id']:
        raise RuntimeError('M1 plan and camera view ID differ')
    progress_path = out/'progress.json'
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else dict(episodes=[], replays=[], plan=plan, completed=False)
    if progress['plan'] != plan:
        raise RuntimeError('Cannot resume with a different scene/timing configuration')
    node = collector_type(cfg, plan, out)
    try:
        node.wait(lambda: node.sim>0 and all(k in node.latest for k in ['joints','arm','gripper','rgb','models','urdf']), 30)
        if 'mycobot_280' not in node.latest['models'].name:
            raise RuntimeError('Expected Gazebo model missing')
        mount = ET.fromstring(node.latest['urdf']).find("joint[@name='camera_mount_joint']/origin")
        if mount is None:
            raise RuntimeError('Camera mount missing from actual robot description')
        for field, key in [('xyz','camera_xyz'), ('rpy','camera_rpy')]:
            if not np.allclose([float(x) for x in mount.get(field).split()],
                               [float(x) for x in camera[key].split()], atol=1e-9, rtol=0):
                raise RuntimeError('Actual camera differs from the frozen M1 configuration')
        if node.count_publishers('/grasp_attach/events') == 0:
            raise RuntimeError('Restart simulator with M1 grasp_attach event publisher')
        if not (out/'parameters.json').exists():
            node.dump_runtime()
            (out/'robot.urdf').write_text(node.latest['urdf'])
            (out/'source.diff').write_text(command(['git','diff'])['stdout'])
            files=subprocess.check_output(['git','ls-files','--cached','--others','--exclude-standard'],cwd=ROOT,text=True).splitlines()
            hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files if p.startswith(('vla/','configs/vla/','experiments/vla/','src/mycobot_280_gazebo/','tests/vla/')) and (ROOT/p).is_file()}
            for name in hashes:
                snapshot=out/'source_snapshot'/name
                snapshot.parent.mkdir(parents=True, exist_ok=True)
                snapshot.write_bytes((ROOT/name).read_bytes())
            save(out/'provenance.json', dict(git=command(['git','rev-parse','HEAD']), source_sha256=hashes,
                                           ros_domain=os.environ.get('ROS_DOMAIN_ID'), plan=plan, camera=camera))
        (out/'episodes').mkdir(exist_ok=True)
        (out/'replays').mkdir(exist_ok=True)
        for scene, settings in plan['scenes'].items():
            for index in range(settings['episodes']):
                name=f'{scene}_{index:02d}'
                source=out/'episodes'/name
                if not any(Path(e['path']).name==name for e in progress['episodes']):
                    row=node.teacher(source, scene)
                    progress['episodes'].append(row)
                    save(progress_path, progress)
                    print(f"TEACHER {name}: success, frames={json.loads((source/'metadata.json').read_text())['recording']['frames']}, missing={row['alignment']['missing_fraction']:.3%}", flush=True)
                need_replay = (scene=='S0' and index<plan['replay']['s0_gate_count']) or (scene!='S0' and index<plan['replay']['other_scene_checks'])
                if need_replay and not any(e['source']==name for e in progress['replays']):
                    row=node.replay(source, out/'replays'/name, scene)
                    progress['replays'].append(row)
                    save(progress_path, progress)
                    print(f"REPLAY {name}: passed, event deltas={row['comparison']['event_time_delta_s']}", flush=True)
                if args.limit and len(progress['episodes']) >= args.limit:
                    print('Requested collection limit reached; resume to finish remaining scenes', flush=True)
                    return
        progress['completed']=True
        save(progress_path, progress)
    except BaseException as exc:
        progress['last_error']=repr(exc)
        save(progress_path, progress)
        raise
    finally:
        if node.recorder:
            recorder=node.recorder
            node.recorder=None
            recorder.close()
        node.destroy_node()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--limit', type=int, default=0)
    arguments=parser.parse_args()
    rclpy.init(args=[])
    try:
        run(arguments)
    finally:
        if rclpy.ok():
            rclpy.shutdown()
