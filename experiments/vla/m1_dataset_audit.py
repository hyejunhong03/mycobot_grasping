#!/usr/bin/env python3
"""Independent on-disk M1 checks, manifest and train-only normalization export."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
from vla.data.dataset import EpisodeSamples
from vla.contracts import split_actions
from vla.data.alignment import label_episode


def read(path):
    return json.loads(path.read_text())


def sha256(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            digest.update(chunk)
    return digest.hexdigest()


def audit(root, require_complete=True, relabel=False):
    root=Path(root)
    progress=read(root/'progress.json')
    if require_complete and not progress['completed']:
        raise ValueError('Collection is not complete')
    expected={k:v['episodes'] for k,v in progress['plan']['scenes'].items()}
    counts=Counter(x['scene'] for x in progress['episodes'])
    if require_complete and dict(counts)!=expected:
        raise ValueError('Episode counts do not match scene plan')
    required_replays = {f'S0_{i:02d}' for i in range(progress['plan']['replay']['s0_gate_count'])}
    required_replays |= {f'{scene}_{i:02d}' for scene in expected if scene!='S0'
                        for i in range(progress['plan']['replay']['other_scene_checks'])}
    if require_complete and {r['source'] for r in progress['replays']} != required_replays:
        raise ValueError('Required replay checks are incomplete')
    for entry in progress['replays']:
        path=ROOT/entry['path']
        comparison=read(path/'comparison.json')
        outcome=read(path/'evaluation/outcome.json')
        execution=read(path/'metadata.json')['execution']
        if not comparison['passed'] or not outcome['success'] or not execution['ok']:
            raise ValueError('Failed replay in completed dataset')
        if not all(r and r['status']==4 and r['error_code']==0 for r in execution['results']):
            raise ValueError('Replay controller failure')
    manifests=[]
    all_actual=[]
    all_action=[]
    episode_stats=[]
    for entry in progress['episodes']:
        path=ROOT/entry['path']
        meta=read(path/'metadata.json')
        if meta['camera']['view_id']!=progress['plan']['camera_view_id']:
            raise ValueError('Mixed camera views in one dataset')
        if relabel:
            label_episode(path,meta['contract'],progress['plan']['alignment'])
        outcome=read(path/'evaluation/outcome.json')
        alignment=read(path/'alignment.json')
        if not meta['success'] or not outcome['success']:
            raise ValueError('Failed episode in training manifest')
        if alignment['missing_fraction']>=.02:
            raise ValueError('Missing step fraction exceeds 2 percent')
        data=np.load(path/'steps.npz')
        signals=np.load(path/'signals.npz')
        n=len(data['t_obs'])
        if data['action'].shape!=(n,16,7) or data['action_mask'].shape!=(n,16):
            raise ValueError('Shape mismatch')
        if not np.all(data['t_obs']<=data['t_decision']) or not np.all(data['image_received_sim']<=data['t_decision']):
            raise ValueError('Noncausal RGB input')
        if np.max(data['t_decision']-data['t_obs'])>.1+1e-8 or np.any(np.diff(data['frame_index'])<=0):
            raise ValueError('Stale or reused RGB input')
        if not np.allclose(data['action_time'],data['t_obs'][:,None]+.1*np.arange(1,17)):
            raise ValueError('Future target times mismatch')
        if np.any(data['action_time'][data['action_mask']]>meta['end_sim']):
            raise ValueError('Target crosses episode boundary')
        if not np.isfinite(data['qg_actual']).all() or not np.isfinite(data['action']).all():
            raise ValueError('Nonfinite model data')
        split_actions(data['action'][data['action_mask']],meta['contract'])
        j=signals['joints']
        right=np.searchsorted(j[:,0],data['t_obs'],side='left').clip(1,len(j)-1)
        if np.any(j[right,0]>data['t_decision']) or np.any(j[right,1]>data['t_decision']) or np.any(j[right-1,1]>data['t_decision']):
            raise ValueError('Joint interpolation used a sample unavailable at decision time')
        trace=[json.loads(line) for line in (path/'teacher_actions.jsonl').read_text().splitlines()]
        groups={k:[e for e in trace if e['event']==k] for k in ('request','accepted','result')}
        if not len(groups['request'])==len(groups['accepted'])==len(groups['result'])==12:
            raise ValueError('Incomplete teacher action trace')
        if any(e['status']!=4 or e['error_code']!=0 for e in groups['result']):
            raise ValueError('Controller failure in accepted dataset')
        events=[]
        for requested,accepted,result in zip(groups['request'],groups['accepted'],groups['result']):
            signal=signals[requested['label']]
            interval=signal[(signal[:,0]>=accepted['sim_s']) & (signal[:,0]<=result['sim_s'])]
            moving=np.flatnonzero(np.max(np.abs(np.diff(interval[:,3:9],axis=0)),axis=1)>1e-6)
            # Observation of reference change at 50 Hz, not exact controller onset.
            onset=float(interval[moving[0]+1,0]) if len(moving) else None
            events.append(dict(controller=requested['label'], phase=requested['phase'],
                               goal_id=bytes(accepted['goal_id']).hex(), request_sim=requested['sim_s'],
                               accepted_sim=accepted['sim_s'], reference_motion_start_sim=onset,
                               onset_resolution_s=.02, result_sim=result['sim_s'], status=result['status'],
                               error_code=result['error_code']))
        (path/'controller_events.json').write_text(json.dumps(events,indent=2))
        bags=list((path/'raw').glob('*.db3'))
        if len(bags)!=1:
            raise ValueError('Expected exactly one raw SQLite bag')
        with sqlite3.connect('file:'+str(bags[0])+'?mode=ro',uri=True) as connection:
            raw_counts=dict(connection.execute('SELECT topics.name,COUNT(*) FROM messages JOIN topics ON messages.topic_id=topics.id GROUP BY topics.id'))
        if raw_counts.get('/vla/hand_camera/image_lossless')!=meta['recording']['frames']:
            raise ValueError('Raw RGB bag/frame count mismatch')
        for key in ('joints','arm','gripper'):
            topic=meta['contract']['topics']['joints'] if key=='joints' else meta['contract'][key]['state']
            if raw_counts.get(topic)!=len(signals[key]):
                raise ValueError('Raw bag/signal count mismatch: '+key)
        files=sorted((path/'rgb').glob('*.png'))
        if len(files)!=meta['recording']['frames']:
            raise ValueError('Missing RGB files')
        for index in (0,len(files)//2,len(files)-1):
            image=cv2.imread(str(files[index]))
            if image is None or image.shape!=(480,640,3):
                raise ValueError('Invalid RGB frame')
        sample=EpisodeSamples(path)[0]
        if set(sample)!={'rgb','language','qg_actual','action','action_mask'}:
            raise ValueError('Training allowlist violated')
        # This small local-neighbourhood verification set stays in ONE scene family.
        # Splitting the repetitions into train/val/test would leak scene identity.
        if meta['split']!='train':
            raise ValueError('Unexpected smoke-data split')
        all_actual.append(data['qg_actual'][:,:6])
        all_action.append(data['action'][data['action_mask']][:,:6])
        digest=hashlib.sha256()
        for file in files:
            digest.update(bytes.fromhex(sha256(file)))
        manifest=dict(episode_id=path.name,scene=entry['scene'],scene_family=meta['scene_family'],
                      camera_view_id=meta['camera']['view_id'],
                      split=meta['split'],language=meta['language'],path=str(path.relative_to(root)),
                      frames=len(files),steps=n,steps_sha256=sha256(path/'steps.npz'),
                      signals_sha256=sha256(path/'signals.npz'),rgb_sequence_sha256=digest.hexdigest(),
                      raw_bag_sha256=sha256(bags[0]),metadata_sha256=sha256(path/'metadata.json'))
        manifests.append(manifest)
        stamp_gaps={k:float(np.max(np.diff(signals[k][:,0]))) for k in signals.files}
        episode_stats.append(dict(episode_id=path.name,frames=len(files),steps=n,
                                  missing_fraction=alignment['missing_fraction'],
                                  valid_action_targets=int(data['action_mask'].sum()),
                                  max_signal_gap_s=stamp_gaps,teacher_action_count=len(events),
                                  place_error_m=outcome['final_place_error_m']))
    normalization={}
    for key,values in [('q_actual',all_actual),('q_desired',all_action)]:
        a=np.concatenate(values)
        normalization[key]=dict(mean=a.mean(axis=0).tolist(),std=np.maximum(a.std(axis=0),1e-3).tolist(),
                                std_floor=1e-3,count=len(a))
    normalization.update(source_split='train',gripper='unchanged',source_episodes=[x['episode_id'] for x in manifests])
    with (root/'manifest.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(manifests[0]))
        writer.writeheader();writer.writerows(manifests)
    stats=dict(episodes=len(manifests),scene_counts=dict(counts),frames=sum(x['frames'] for x in manifests),
               steps=sum(x['steps'] for x in manifests),split_counts={'train':len(manifests),'validation':0,'test':0},
               scene_families=sorted(set(x['scene_family'] for x in manifests)),
               max_missing_fraction=max(x['missing_fraction'] for x in episode_stats),
               replay_count=len(progress['replays']),episodes_detail=episode_stats,normalization=normalization,
               scope='M1 mechanics verification; no independent generalization split or learned VLA evaluation')
    (root/'stats.json').write_text(json.dumps(stats,indent=2))
    print(json.dumps({k:v for k,v in stats.items() if k not in ['episodes_detail','normalization']},indent=2))
    return stats


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root')
    parser.add_argument('--partial',action='store_true')
    parser.add_argument('--relabel',action='store_true')
    args=parser.parse_args()
    audit(Path(args.root).resolve(),not args.partial,args.relabel)
