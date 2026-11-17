#!/usr/bin/env python3
"""Read-only five-step verification against the PRE-EXISTING M1 manifest.

Does not regenerate hashes, labels, manifest or outcomes in the dataset. Replay is
reassessed from existing live-run recordings; this script does not move a simulator.
Interpolation and success scoring here are independent of the collection functions.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import JointState
from control_msgs.msg import JointTrajectoryControllerState
from vla.data.dataset import EpisodeSamples


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def interpolate(t, y, query, gap):
    """Independent NumPy interpolation; no extrapolated value counts as valid."""
    t, y, query = np.asarray(t), np.asarray(y), np.asarray(query)
    require(len(t) >= 2 and np.isfinite(t).all() and (np.diff(t) > 0).all(), 'nonmonotonic signal')
    require(np.isfinite(y).all() and np.isfinite(query).all(), 'nonfinite signal')
    flat = query.reshape(-1)
    right = np.searchsorted(t, flat).clip(1, len(t)-1)
    exact = np.isclose(flat, t[right], atol=1e-8, rtol=0) | np.isclose(flat, t[right-1], atol=1e-8, rtol=0)
    valid = (flat >= t[0]) & (flat <= t[-1]) & ((t[right]-t[right-1] <= gap) | exact)
    result = np.column_stack([np.interp(flat, t, y[:, i]) for i in range(y.shape[1])])
    return result.reshape((*query.shape, y.shape[1])), valid.reshape(query.shape)


def reference(signals, query, cfg):
    arm, av = interpolate(signals['arm'][:, 0], signals['arm'][:, 3:9], query, .06)
    grip, gv = interpolate(signals['gripper'][:, 0], signals['gripper'][:, 3:4], query, .06)
    g = (grip-cfg['gripper']['closed_rad'])/(cfg['gripper']['open_rad']-cfg['gripper']['closed_rad'])
    return np.concatenate([arm, np.clip(g, 0, 1)], axis=-1), av & gv


def cluster_paths(signatures, tolerance=.005):
    """Complete-link grouping of nominal goal endpoints, ignoring timing/noise."""
    groups = []
    for name, vector in signatures.items():
        for members in groups:
            if all(vector.shape == signatures[m].shape and np.max(np.abs(vector-signatures[m])) <= tolerance for m in members):
                members.append(name)
                break
        else:
            groups.append([name])
    return groups


def load_signals(path):
    with np.load(path/'signals.npz', allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def hash_check(root, row):
    p = root/row['path']
    actual = {key: digest(p/file) for key, file in
              [('steps_sha256', 'steps.npz'), ('signals_sha256', 'signals.npz'), ('metadata_sha256', 'metadata.json')]}
    bags = list((p/'raw').glob('*.db3'))
    require(len(bags) == 1, 'unexpected bag count')
    actual['raw_bag_sha256'] = digest(bags[0])
    rgb = sorted((p/'rgb').glob('*.png'))
    require(len(rgb) == int(row['frames']), 'PNG count differs from manifest')
    aggregate = hashlib.sha256()
    for file in rgb:
        aggregate.update(bytes.fromhex(digest(file)))
    actual['rgb_sequence_sha256'] = aggregate.hexdigest()
    matches = {k: actual[k] == row[k] for k in actual}
    require(all(matches.values()), 'SHA-256 mismatch: '+str(matches))
    return dict(passed=True, matches=matches, actual=actual)


def structure_check(path, row, meta, steps):
    n = int(row['steps'])
    shapes = {'t_decision': (n,), 't_obs': (n,), 'image_received_sim': (n,), 'frame_index': (n,),
              'qg_actual': (n, 7), 'action': (n, 16, 7), 'action_mask': (n, 16),
              'action_time': (n, 16), 'source_goal_ids': (n, 16, 2)}
    for key, shape in shapes.items():
        require(key in steps and steps[key].shape == shape, f'{key}: wrong shape')
        if key != 'source_goal_ids':
            require(np.isfinite(steps[key]).all(), key+': nonfinite')
    require(steps['action_mask'].dtype == np.bool_, 'action mask must be bool')
    require(np.issubdtype(steps['frame_index'].dtype, np.integer), 'frame index must be integer')
    for key in ('t_decision', 't_obs', 'frame_index'):
        require((np.diff(steps[key]) > 0).all(), key+': backward/reused sample')
    require((steps['t_obs'] <= steps['t_decision']).all(), 'future image')
    require((steps['image_received_sim'] <= steps['t_decision']).all(), 'image not received yet')
    require((steps['t_decision']-steps['t_obs'] <= .1+1e-9).all(), 'stale image')
    require((steps['t_obs'] >= meta['ready_sim']).all() and (steps['t_decision'] < meta['end_sim']).all(), 'observation outside episode')
    require(np.allclose(steps['action_time'], steps['t_obs'][:, None]+.1*np.arange(1, 17), atol=1e-9, rtol=0), 'future label timeline')
    mask = steps['action_mask']
    require((steps['action_time'][mask] <= meta['end_sim']).all(), 'target crosses boundary')
    require((steps['action'][~mask] == 0).all(), 'nonzero padding')
    with (path/'frames.csv').open() as f:
        frames = list(csv.DictReader(f))
    require(len(frames) == int(row['frames']), 'frame CSV count')
    indices = steps['frame_index']
    require(indices.min() >= 0 and indices.max() < len(frames), 'frame index outside RGB sequence')
    stamps = np.array([float(f['stamp']) for f in frames])
    receipts = np.array([float(f['received_sim']) for f in frames])
    require((np.diff(stamps) > 0).all(), 'RGB clock reversal')
    require(np.allclose(steps['t_obs'], stamps[indices], atol=1e-9, rtol=0), 'image header does not match steps')
    require(np.allclose(steps['image_received_sim'], receipts[indices], atol=1e-9, rtol=0), 'image receipt does not match steps')
    for frame in frames:
        rgb = cv2.imread(str(path/frame['filename']))
        require(rgb is not None and rgb.shape == (480, 640, 3) and rgb.dtype == np.uint8, 'bad raw RGB')
    loader = EpisodeSamples(path)
    require(len(loader) == n, 'loader length')
    for i in range(n):
        sample = loader[i]
        require(set(sample) == {'rgb', 'language', 'qg_actual', 'action', 'action_mask'}, 'input allowlist')
        require(sample['rgb'].shape == (3, 224, 224) and sample['rgb'].dtype == np.uint8, 'RGB training shape')
        require(sample['qg_actual'].shape == (7,) and sample['action'].shape == (16, 7), 'training q/g/action shape')
        require(sample['language'] == row['language'], 'language mismatch')
    return dict(passed=True, raw_rgb_checked=len(frames), model_samples_checked=n,
                q_shape=[n, 6], g_shape=[n, 1], action_shape=[n, 16, 7], mask_shape=[n, 16],
                rgb_storage='steps.frame_index -> rgb/*.png; loader returns uint8 [3,224,224]')


def raw_signals_check(path, signals, cfg):
    """Verify EVERY raw joint/controller message, not only the manifest metadata."""
    bag = next((path/'raw').glob('*.db3'))
    counts = {}
    with sqlite3.connect('file:'+str(bag)+'?mode=ro', uri=True) as db:
        topics = dict(db.execute('SELECT name,id FROM topics'))
        for key in ('joints', 'arm', 'gripper'):
            topic = cfg['topics']['joints'] if key == 'joints' else cfg[key]['state']
            rows = []
            order = None
            for received, blob in db.execute('SELECT timestamp,data FROM messages WHERE topic_id=? ORDER BY id', (topics[topic],)):
                msg = deserialize_message(blob, JointState if key == 'joints' else JointTrajectoryControllerState)
                stamp = msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
                if key == 'joints':
                    names = tuple(msg.name)
                    if order is None or names != previous_names:
                        require(len(set(names)) == len(names), 'duplicate actual joint names')
                        required = cfg['arm']['joints']+[cfg['gripper']['joints'][0]]
                        order = [names.index(name) for name in required]
                        previous_names = names
                    values = [msg.position[i] for i in order]
                    values[6] = (values[6]-cfg['gripper']['closed_rad'])/(cfg['gripper']['open_rad']-cfg['gripper']['closed_rad'])
                else:
                    require(list(msg.joint_names) == cfg[key]['joints'], key+': wrong controller joint order')
                    require(len(msg.reference.positions) == len(msg.feedback.positions) == 6, 'missing desired/actual')
                    values = [*msg.reference.positions, *msg.feedback.positions]
                rows.append([stamp, received*1e-9, *values])
            raw = np.asarray(rows)
            stored = signals[key][:, [0, 1, *range(3, signals[key].shape[1])]]
            require(raw.shape == stored.shape and np.allclose(raw, stored, atol=1e-10, rtol=0), key+': signals differ from raw bag')
            require(np.isfinite(stored).all() and (np.diff(stored[:, 0]) > 0).all(), key+': time reversal or nonfinite')
            require((np.diff(stored[:, 1]) >= -1e-9).all(), key+': receipt time reversed')
            counts[key] = len(rows)
    return counts


def timeseries_check(path, meta, steps, signals):
    cfg = meta['contract']
    counts = raw_signals_check(path, signals, cfg)
    actual = []
    for obs, decision in zip(steps['t_obs'], steps['t_decision']):
        j = signals['joints']
        available = j[(j[:, 0] <= decision) & (j[:, 1] <= decision)]
        value, valid = interpolate(available[:, 0], available[:, 3:10], np.array([obs]), .02)
        require(valid[0], 'actual interpolation has unavailable/gapped bracket')
        actual.append(value[0])
    require(np.allclose(actual, steps['qg_actual'], atol=1e-10, rtol=0), 'actual values do not match source interpolation')
    target, valid = reference(signals, steps['action_time'], cfg)
    valid &= steps['action_time'] <= meta['end_sim']
    require(np.array_equal(valid, steps['action_mask']), 'action mask differs from signal coverage/boundary')
    require(np.allclose(target[valid], steps['action'][valid], atol=1e-10, rtol=0), 'actions are not interpolated desired')
    commanded = steps['action'][valid]
    require((commanded[:, :6] >= cfg['arm']['lower']).all() and (commanded[:, :6] <= cfg['arm']['upper']).all(), 'desired radian joint limits')
    require(((commanded[:, 6] >= 0) & (commanded[:, 6] <= 1)).all(), 'desired g range')
    return dict(passed=True, raw_messages_checked=counts, actual_reconstruction_max_error=float(np.max(np.abs(np.asarray(actual)-steps['qg_actual']))),
                desired_reconstruction_max_error=float(np.max(np.abs(target[valid]-steps['action'][valid]))),
                max_header_gap_s={k:float(np.max(np.diff(v[:, 0]))) for k,v in signals.items()})


def teacher_events(path):
    trace = [json.loads(line) for line in (path/'teacher_actions.jsonl').read_text().splitlines()]
    require([x['event'] for x in trace] == ['request','accepted','result']*12, 'incomplete action trace')
    signature = []
    for i in range(0, len(trace), 3):
        req, accept, result = trace[i:i+3]
        require(req['label'] == accept['label'] == result['label'], 'controller transaction labels')
        require(req['phase'] == accept['phase'] == result['phase'], 'controller phase labels')
        require(req['sim_s'] <= accept['sim_s'] <= result['sim_s'], 'action time reversal')
        require(result['status'] == 4 and result['error_code'] == 0, 'controller action failed')
        require(len(accept['goal_id']) == 16, 'missing goal UUID')
        signature.extend(req['goal']['trajectory']['points'][-1]['positions'])
    return np.asarray(signature)


def success_check(path, meta, plan, signals, teacher=True):
    if teacher:
        teacher_events(path)
    else:
        results = meta['execution']['results']
        require(len(results) == 2 and all(r and r['status']==4 and r['error_code']==0 for r in results), 'replay controller failed')
    a = np.load(path/'evaluation/object.npy', allow_pickle=False)
    require(a.ndim == 2 and a.shape[1] == 7 and np.isfinite(a).all(), 'bad evaluator trajectory')
    require((np.diff(a[:, 0]) >= 0).all(), 'evaluator time reversed')
    a = a[(a[:, 0] >= meta['ready_sim']) & (a[:, 0] <= meta['end_sim'])]
    held = a[:, 3] > plan['object_size_m']/2+.03
    transitions = np.diff(np.r_[False, held, False].astype(int))
    starts, ends = np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1)-1
    longest = max((a[b, 0]-a[c, 0] for c,b in zip(starts, ends)), default=0.)
    require(longest >= .5, 'lift not sustained')
    attach = read(path/'evaluation/attach_events.json')
    require([x['event'] for x in attach] == ['attach','detach'], 'wrong attach/detach sequence')
    require(all(x['object_id'] == plan['object_id'] for x in attach), 'wrong grasped object')
    lift_start = a[np.flatnonzero(held)[0], 0]
    require(attach[0]['sim_s'] <= lift_start < attach[1]['sim_s'], 'grasp/lift/release order')
    tail = a[a[:, 0] >= meta['end_sim']-1]
    require(len(tail) > 20 and tail[-1,0]-tail[0,0] >= .9, 'insufficient final object observations')
    error = np.linalg.norm(tail[:,1:3]-plan['place_xy'], axis=1)
    require(error.max() < .02 and np.max(np.abs(tail[:,3]-plan['object_size_m']/2)) < .005, 'place position/height failed')
    require(np.linalg.norm(tail[:,4:7], axis=1).max() < .01, 'object not stable after place')
    qtail = signals['joints'][signals['joints'][:,0] >= meta['end_sim']-1, 3:10]
    require(len(qtail) > 20 and np.ptp(qtail, axis=0).max() < .003, 'terminal robot pose not stable')
    require(meta['end_sim']-meta['terminal_hold_start'] >= 2.-1e-6, 'terminal hold shorter than 2s')
    if teacher:
        xy = plan['scenes'][meta['scene']]['xy']
        require(np.linalg.norm(np.median(a[:10,1:3],axis=0)-xy) < .001, 'initial object layout mismatch')
    return dict(passed=True, target_id=plan['object_id'], lift_hold_s=float(longest),
                final_place_error_m=float(error[-1]), terminal_hold_s=meta['end_sim']-meta['terminal_hold_start'])


def replay_check(root, entry, plan):
    source = root/'episodes'/entry['source']
    path = root/'replays'/entry['source']
    a, b = read(source/'metadata.json'), read(path/'metadata.json')
    sa, sb = load_signals(source), load_signals(path)
    counts = raw_signals_check(path, sb, b['contract'])
    ta = np.arange(a['ready_sim'], a['end_sim']-.03, plan['replay']['sample_dt_s'])
    tb = b['replay_start_sim']+(ta-ta[0])
    ref_a, va = reference(sa, ta, a['contract'])
    ref_b, vb = reference(sb, tb, b['contract'])
    act_a, aa = interpolate(sa['joints'][:,0], sa['joints'][:,3:10], ta, .02)
    act_b, ab = interpolate(sb['joints'][:,0], sb['joints'][:,3:10], tb, .02)
    require((va & vb & aa & ab).all(), 'replay comparison signal coverage')
    ref_error, actual_error = np.max(np.abs(ref_a-ref_b),axis=0), np.max(np.abs(act_a-act_b),axis=0)
    ea, eb = read(source/'evaluation/attach_events.json'), read(path/'evaluation/attach_events.json')
    require([x['event'] for x in ea] == [x['event'] for x in eb] == ['attach','detach'], 'replay event order differs')
    timing = [abs((x['sim_s']-a['ready_sim'])-(y['sim_s']-b['replay_start_sim'])) for x,y in zip(ea,eb)]
    limits = plan['replay']
    require(ref_error[:6].max() < limits['reference_max_error_rad'], 'replay reference error')
    require(actual_error[:6].max() < limits['actual_max_error_rad'], 'replay actual error')
    require(max(ref_error[6], actual_error[6]) < limits['gripper_max_error'], 'replay gripper error')
    require(max(timing) < limits['event_time_tolerance_s'], 'replay attach/detach timing')
    outcome = success_check(path, b, plan, sb, teacher=False)
    return dict(passed=True, source=entry['source'], raw_messages_checked=counts,
                max_reference_error_7d=ref_error.tolist(), max_actual_error_7d=actual_error.tolist(),
                event_time_delta_s=timing, outcome=outcome)


def run(root, output):
    output.mkdir(parents=True, exist_ok=False)
    manifest_path = root/'manifest.csv'
    baseline = digest(manifest_path)
    with manifest_path.open() as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 30 and len({r['episode_id'] for r in rows}) == 30, 'expected 30 distinct episode IDs')
    progress = read(root/'progress.json')
    plan = progress['plan']
    report = dict(date='2026-11-17', dataset=str(root), baseline_manifest_sha256=baseline,
                  scope='Read-only verification of existing recordings; no new simulator rollout', stages={})
    details = {r['episode_id']: {} for r in rows}
    def stage(number, function):
        errors = []
        for row in rows:
            try:
                details[row['episode_id']][str(number)] = function(row)
            except Exception as exc:
                errors.append(dict(episode=row['episode_id'], error=str(exc)))
        report['stages'][str(number)] = dict(passed=not errors, checked=len(rows), errors=errors)
        print(f'Stage {number}: {len(rows)-len(errors)}/{len(rows)} passed', flush=True)
        (output/'report.json').write_text(json.dumps(report, indent=2))
    stage(1, lambda row: hash_check(root, row))
    if not report['stages']['1']['passed']:
        report['verdict'] = 'integrity_failed; downstream evidence not trusted'
    else:
        stage(2, lambda r: structure_check(root/r['path'],r,read(root/r['path']/'metadata.json'),np.load(root/r['path']/'steps.npz',allow_pickle=False)))
        stage(3, lambda r: timeseries_check(root/r['path'],read(root/r['path']/'metadata.json'),np.load(root/r['path']/'steps.npz',allow_pickle=False),load_signals(root/r['path'])))
        replays, replay_errors = [], []
        for entry in progress['replays']:
            try:
                replays.append(replay_check(root,entry,plan))
            except Exception as exc:
                replay_errors.append(dict(source=entry['source'],error=str(exc)))
        signatures = {e['source']: teacher_events(root/'episodes'/e['source']) for e in progress['replays']}
        groups = cluster_paths(signatures)
        within = [float(max((np.max(np.abs(signatures[a]-signatures[b])) for a in g for b in g),default=0)) for g in groups]
        report['stages']['4'] = dict(passed=not replay_errors and len(groups)>=5,
                                    recorded_replays=len(progress['replays']), revalidated_replays=len(replays),
                                    distinct_nominal_paths=len(groups), required_distinct_paths=5,
                                    interpretation='Distinct geometric command paths, not repetitions with timing or numeric jitter',
                                    grouping_tolerance_rad=.005, groups=groups, max_within_group_delta=within,
                                    sensitivity_counts={str(t):len(cluster_paths(signatures,t)) for t in (1e-4,.001,.005,.01)},
                                    errors=replay_errors, details=replays)
        print(f'Stage 4: {len(replays)} recorded replays verified, {len(groups)} distinct nominal paths',flush=True)
        stage(5, lambda r: success_check(root/r['path'],read(root/r['path']/'metadata.json'),plan,load_signals(root/r['path'])))
        report['all_five_stages_passed'] = all(s['passed'] for s in report['stages'].values())
        report['verdict'] = 'passed' if report['all_five_stages_passed'] else 'not_fully_passed_under_five_distinct_path_requirement'
    require(digest(manifest_path)==baseline, 'Original manifest was modified during verification')
    report['manifest_unchanged'] = True
    report['episode_details'] = details
    report['verification_script_sha256'] = digest(Path(__file__))
    (output/'report.json').write_text(json.dumps(report, indent=2))
    (output/'verify_m1.py').write_bytes(Path(__file__).read_bytes())
    print(report['verdict'],flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset',type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    run(args.dataset.resolve(),args.output.resolve())
