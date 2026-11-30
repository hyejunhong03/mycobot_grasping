#!/usr/bin/env python3
"""P2-2: rephase + cache the recovery episodes (same procedure and frozen contract as d_cache.py).

The only addition is the detour mask: an action whose target time lies in [detour arm request,
correction arm request] (teacher_actions.jsonl) is not a training target (action_mask False).
Those actions move the arm to the deliberately wrong point; only the correction is learned.
Observations taken during the detour stay, with the later (correction) part of their chunk.

    python3 experiments/vla/p2_cache.py rephase
    python3 experiments/vla/p2_cache.py cache
"""
import argparse,csv,json,os,sys
from pathlib import Path
import numpy as np,yaml
sys.path.insert(0,str(Path(__file__).resolve().parent))
import d_cache
from d_cache import ROOT,onset_and_frame,make_steps,desired,sha,save,rgb_digest
D=ROOT/'experiments/vla/artifacts/p2_collect_20261127';REPH=D/'rephased';CACHE=D/'cache'
PHASES={'approach':('approach','approach_correct'),'descend':('detour','descend_correct')}


def collected():
    return sorted(json.loads((D/'progress.json').read_text())['episodes'],key=lambda e:e['order'])


def detour_window(trace,stage):
    a,b=PHASES[stage];req=lambda ph:next(r['sim_s'] for r in trace if r['event']=='request' and r['label']=='arm' and r['phase']==ph)
    return req(a),req(b)


def rephase(limit=None):
    plan=yaml.safe_load((ROOT/'configs/vla/b_series.yaml').read_text());m1=yaml.safe_load((ROOT/'configs/vla/m1.yaml').read_text());robot=yaml.safe_load((ROOT/'configs/vla/m0.yaml').read_text())
    (REPH/'episodes').mkdir(parents=True,exist_ok=True);rows=[];audit=[]
    for e in collected()[:limit]:
        name=e['id'];p=D/'episodes'/name;dest=REPH/'episodes'/name
        if not (dest/'steps.npz').exists():
            dest.mkdir(exist_ok=True)
            meta=json.loads((p/'metadata.json').read_text());signals=dict(np.load(p/'signals.npz'))
            frames=[{**r,'stamp':float(r['stamp']),'received_sim':float(r['received_sim'])} for r in csv.DictReader((p/'frames.csv').open())]
            trace=[json.loads(l) for l in (p/'teacher_actions.jsonl').read_text().splitlines()]
            al=onset_and_frame(signals,frames,meta,trace,plan['initial_alignment'])
            steps,report=make_steps(signals,frames,al['first_decision_sim'],meta['end_sim'],robot,m1['alignment'],first_observation=al['first_frame_stamp'],first_decision=al['first_decision_sim'])
            target,valid,_=desired(signals,steps['action_time'],robot,m1['alignment']['max_reference_gap_s']);valid&=steps['action_time']<=meta['end_sim']
            assert np.array_equal(valid,steps['action_mask']) and np.allclose(target[valid],steps['action'][valid],atol=1e-12,rtol=0)
            t0,t1=detour_window(trace,meta['perturbation']['stage']);hide=(steps['action_time']>=t0)&(steps['action_time']<=t1)
            steps['action_mask']=steps['action_mask']&~hide
            np.savez_compressed(dest/'steps.npz',**steps)
            meta.update(source_episode=str(p),ready_sim=al['first_decision_sim'],episode_start_sim=al['first_frame_stamp'],initial_qg=steps['qg_actual'][0].tolist(),rephase=al,
                        detour_mask=dict(start_sim=t0,end_sim=t1,masked_actions=int(hide.sum()),rule='action_time in [detour request, correction request]'))
            save(dest/'metadata.json',meta);save(dest/'alignment.json',report)
            for n in ['rgb','signals.npz','frames.csv','teacher_actions.jsonl','episode_events.json','evaluation']:
                if not (dest/n).exists():os.symlink(p/n,dest/n,target_is_directory=(p/n).is_dir())
            audit.append(dict(episode=name,steps=len(steps['t_obs']),masked_actions=int(hide.sum()),detour=[t0,t1],**al));print('rephased',name,len(steps['t_obs']),'masked',int(hide.sum()),flush=True)
        rows.append(dict(episode_id=name,steps_sha256=sha(dest/'steps.npz'),metadata_sha256=sha(dest/'metadata.json'),rgb_sequence_sha256=rgb_digest(p)))
    with (REPH/'manifest.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    old=json.loads((REPH/'rephase_audit.json').read_text())['episodes'] if (REPH/'rephase_audit.json').exists() else []
    save(REPH/'rephase_audit.json',dict(episodes=old+audit,procedure='d_cache.rephase + detour action mask'))
    print(f'REPHASE COMPLETE {len(rows)} episodes',flush=True)


def cache(out=CACHE,limit=None):
    d_cache.REPH=REPH;d_cache.collected=collected;d_cache.cache(out,limit)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('cmd',choices=['rephase','cache']);a.add_argument('--limit',type=int);a.add_argument('--out',type=Path);args=a.parse_args()
    if args.cmd=='rephase':rephase(args.limit)
    else:cache(args.out or CACHE,args.limit)
