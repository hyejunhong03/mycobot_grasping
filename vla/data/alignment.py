"""Offline causal image selection and future desired labels, with no Gazebo imports."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def interpolate(stamps, values, query, max_gap):
    stamps = np.asarray(stamps, dtype=float)
    values = np.asarray(values, dtype=float)
    query = np.asarray(query, dtype=float)
    if len(stamps) < 2 or not np.isfinite(stamps).all() or np.any(np.diff(stamps) <= 0):
        raise ValueError('nonmonotonic or missing signal')
    if not np.isfinite(values).all() or not np.isfinite(query).all():
        raise ValueError('nonfinite signal')
    right = np.searchsorted(stamps, query, side='left').clip(1, len(stamps)-1)
    left = right-1
    interval = stamps[right]-stamps[left]
    exact = np.isclose(query, stamps[left], atol=1e-8, rtol=0) | np.isclose(query, stamps[right], atol=1e-8, rtol=0)
    valid = (query >= stamps[0]) & (query <= stamps[-1]) & ((interval <= max_gap) | exact)
    weight = ((query-stamps[left])/interval)[..., None]
    out = values[left] + weight*(values[right]-values[left])
    return out, valid


def desired(signals, query, config, max_gap):
    arm, av = interpolate(signals['arm'][:, 0], signals['arm'][:, 3:9], query, max_gap)
    drive, gv = interpolate(signals['gripper'][:, 0], signals['gripper'][:, 3:4], query, max_gap)
    grip = config['gripper']
    g = (drive-grip['closed_rad'])/(grip['open_rad']-grip['closed_rad'])
    valid = av & gv
    if np.any(((g < -1e-4) | (g > 1+1e-4)) & valid[..., None]):
        raise ValueError('Desired gripper outside numerical tolerance')
    g = np.where(valid[..., None], g, 0.)
    # Only numerical endpoint noise is projected; report the correction explicitly.
    correction = float(np.max(np.abs(np.clip(g, 0, 1)-g))) if g.size else 0.
    return np.concatenate([arm, np.clip(g, 0, 1)], axis=-1), valid, correction


def make_steps(signals, frames, ready, end, config, alignment, *, first_observation=None, first_decision=None):
    stamps = np.array([f['stamp'] for f in frames])
    received = np.array([f['received_sim'] for f in frames])
    if len(stamps) < 2 or np.any(np.diff(stamps) <= 0):
        raise ValueError('Image timestamps not strictly increasing')
    # Rephased datasets can retain the last settled RGB before motion while starting
    # decisions only once that image was actually received. Default M1 is unchanged.
    observation_start = ready if first_observation is None else first_observation
    decision_start = ready if first_decision is None else first_decision
    if decision_start < observation_start:
        raise ValueError('Decision cannot precede the first permitted observation')
    decisions = np.arange(decision_start, end, alignment['dt_s'])
    horizon = alignment['horizon']
    rows, rejected = [], dict(no_causal_image=0, stale_image=0, missing_state=0, reused_image=0)
    last = -1
    correction = 0.
    for decision in decisions:
        candidates = np.flatnonzero((stamps >= observation_start) & (stamps <= decision) & (received <= decision))
        if not len(candidates):
            rejected['no_causal_image'] += 1
            continue
        i = int(candidates[-1])
        if decision-stamps[i] > alignment['max_image_age_s']:
            rejected['stale_image'] += 1
            continue
        if i == last:
            rejected['reused_image'] += 1
            continue
        joints = signals['joints']
        joints = joints[(joints[:, 0] <= decision) & (joints[:, 1] <= decision)]
        if len(joints) < 2:
            rejected['missing_state'] += 1
            continue
        actual, ok = interpolate(joints[:, 0], joints[:, 3:10],
                                 np.array([stamps[i]]), alignment['max_joint_gap_s'])
        if not ok[0]:
            rejected['missing_state'] += 1
            continue
        query = stamps[i]+(np.arange(horizon)+1)*alignment['dt_s']
        action, valid, delta = desired(signals, query, config, alignment['max_reference_gap_s'])
        valid &= query <= end
        action[~valid] = 0  # Padding is identified only by mask, never a learned target.
        rows.append((decision, stamps[i], received[i], i, actual[0], action, valid, query))
        correction = max(correction, delta)
        last = i
    if not rows:
        raise ValueError('No valid training observations')
    data = dict(t_decision=np.array([x[0] for x in rows]), t_obs=np.array([x[1] for x in rows]),
                image_received_sim=np.array([x[2] for x in rows]), frame_index=np.array([x[3] for x in rows]),
                qg_actual=np.array([x[4] for x in rows]), action=np.array([x[5] for x in rows]),
                action_mask=np.array([x[6] for x in rows]), action_time=np.array([x[7] for x in rows]))
    report = dict(candidate_steps=len(decisions), steps=len(rows), rejected=rejected,
                  missing_fraction=1-len(rows)/len(decisions), valid_targets=int(data['action_mask'].sum()),
                  gripper_numerical_projection_max=correction)
    return data, report


def label_episode(directory, config, alignment):
    path = Path(directory)
    meta = json.loads((path/'metadata.json').read_text())
    with np.load(path/'signals.npz') as archive:
        signals = {k: archive[k] for k in archive.files}
    with (path/'frames.csv').open() as stream:
        frames = [{**r, 'stamp': float(r['stamp']), 'received_sim': float(r['received_sim'])}
                  for r in csv.DictReader(stream)]
    data, report = make_steps(signals, frames, meta['ready_sim'], meta['end_sim'], config, alignment)
    report['implementation_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    # Goal UUIDs are provenance, never model inputs. Resolve the active/holding goal
    # separately for each controller at each future target time.
    events = [json.loads(line) for line in (path/'teacher_actions.jsonl').read_text().splitlines()]
    ids = np.full((*data['action_time'].shape, 2), '', dtype='<U32')
    for column, label in enumerate(('arm', 'gripper')):
        accepted = [e for e in events if e['event']=='accepted' and e['label']==label]
        for event in accepted:
            uuid = bytes(event['goal_id']).hex()
            ids[:, :, column][data['action_time'] >= event['sim_s']] = uuid
    data['source_goal_ids'] = ids
    np.savez_compressed(path/'steps.npz', **data)
    (path/'alignment.json').write_text(json.dumps(report, indent=2))
    return report


def replay_path(directory, config, dt=.02, max_gap=.06):
    path = Path(directory)
    meta = json.loads((path/'metadata.json').read_text())
    signals = np.load(path/'signals.npz')
    times = np.arange(meta['ready_sim'], meta['end_sim']-.03, dt)
    positions, valid, correction = desired(signals, times, config, max_gap)
    if not valid.all():
        raise ValueError('Missing desired samples on replay path')
    return times-times[0], positions, correction
