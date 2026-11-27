#!/usr/bin/env python3
"""Rebuild causal observation/label alignment at actual approach onset; immutable M1."""
import csv,hashlib,json,os,sys
from pathlib import Path
import numpy as np,yaml
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from vla.data.alignment import make_steps,interpolate,desired
from m2_d5_analyze import sha,save


def onset_and_frame(signals,frames,meta,trace,settings):
    request=next(r['sim_s'] for r in trace if r['event']=='request' and r['phase']=='approach' and r['label']=='arm')
    j=signals['joints'];base=np.median(j[(j[:,0]>=request-.2)&(j[:,0]<request),3:9],axis=0)
    mask=(j[:,0]>=request)&(j[:,0]<=request+1.5);times=j[mask,0];delta=np.max(abs(j[mask,3:9]-base),axis=1)
    threshold=settings['onset_arm_max_displacement_rad'];onset=None
    for i in np.flatnonzero(delta>threshold):
        end=np.searchsorted(times,times[i]+settings['onset_sustained_s'])
        if end<len(times) and np.all(delta[i:end+1]>threshold):onset=float(times[i]);break
    if onset is None:raise ValueError('No sustained actual approach onset')
    fi=max(i for i,f in enumerate(frames) if f['stamp']<=onset)
    frame=frames[fi];q,valid=interpolate(j[:,0],j[:,3:10],np.array([frame['stamp']]),.02)
    assert valid[0] and onset-frame['stamp']<=settings['first_frame_max_lead_to_onset_s']
    error=float(abs(q[0,:6]-np.asarray(meta['initial_qg'])[:6]).max())
    assert error<=settings['first_frame_max_initial_arm_error_rad']
    return dict(approach_request_sim=request,actual_onset_sim=onset,first_frame_index=fi,
                first_frame_stamp=frame['stamp'],first_decision_sim=frame['received_sim'],initial_arm_error_rad=error)


def run():
    plan=yaml.safe_load((ROOT/'configs/vla/b_series.yaml').read_text());m1=yaml.safe_load((ROOT/'configs/vla/m1.yaml').read_text());robot=yaml.safe_load((ROOT/'configs/vla/m0.yaml').read_text())
    source=ROOT/plan['base_dataset'];out=ROOT/plan['output']/'rephased_m1';out.mkdir(parents=True,exist_ok=False)
    manifest=list(csv.DictReader((source/'manifest.csv').open()));rows=[];evidence=[];source_hashes={}
    for row in manifest:
        p=source/row['path'];dest=out/row['path'];dest.mkdir(parents=True)
        for file,key in [('steps.npz','steps_sha256'),('signals.npz','signals_sha256'),('metadata.json','metadata_sha256')]:
            h=sha(p/file);assert h==row[key];source_hashes[str((p/file).relative_to(ROOT))]=h
        meta=json.loads((p/'metadata.json').read_text());signals=dict(np.load(p/'signals.npz'))
        frames=[{**r,'stamp':float(r['stamp']),'received_sim':float(r['received_sim'])} for r in csv.DictReader((p/'frames.csv').open())]
        trace=[json.loads(l) for l in (p/'teacher_actions.jsonl').read_text().splitlines()]
        alignment=onset_and_frame(signals,frames,meta,trace,plan['initial_alignment'])
        steps,report=make_steps(signals,frames,alignment['first_decision_sim'],meta['end_sim'],robot,m1['alignment'],
            first_observation=alignment['first_frame_stamp'],first_decision=alignment['first_decision_sim'])
        assert steps['frame_index'][0]==alignment['first_frame_index']
        assert np.all(steps['t_obs']<=steps['t_decision']) and np.all(steps['image_received_sim']<=steps['t_decision'])
        target,valid,_=desired(signals,steps['action_time'],robot,m1['alignment']['max_reference_gap_s']);valid&=steps['action_time']<=meta['end_sim']
        assert np.array_equal(valid,steps['action_mask']) and np.allclose(target[valid],steps['action'][valid],atol=1e-12,rtol=0)
        np.savez_compressed(dest/'steps.npz',**steps)
        meta.update(source_episode=str(p),source_metadata_sha256=row['metadata_sha256'],ready_sim=alignment['first_decision_sim'],
            episode_start_sim=alignment['first_frame_stamp'],initial_qg=steps['qg_actual'][0].tolist(),rephase=alignment,
            purpose='B1/B3 causal rephasing at actual approach; physical timestamps and terminal holds preserved')
        save(dest/'metadata.json',meta);save(dest/'alignment.json',report)
        for name in ['rgb','signals.npz','frames.csv','teacher_actions.jsonl','episode_events.json','evaluation','raw']:
            os.symlink(p/name,dest/name,target_is_directory=(p/name).is_dir())
        updated={**row,'steps':len(steps['t_obs']),'steps_sha256':sha(dest/'steps.npz'),'metadata_sha256':sha(dest/'metadata.json')};rows.append(updated)
        evidence.append(dict(episode=row['episode_id'],removed_observations=int(row['steps'])-len(steps['t_obs']),
            first_t_obs_relative_original=steps['t_obs'][0]-json.loads((p/'metadata.json').read_text())['ready_sim'],
            end_sim=meta['end_sim'],terminal_hold_start=meta['terminal_hold_start'],**alignment))
    with (out/'manifest.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    save(out/'rephase_audit.json',dict(episodes=evidence,source_hashes=source_hashes,label_queries_unchanged='t_obs + (1..16)*0.1',
        caveat='Shared RGB/raw/signal paths are references to original immutable M1; only derived metadata/steps are new'))
    assert all(sha(ROOT/p)==h for p,h in source_hashes.items());print('Rephased 30 episodes',flush=True)


if __name__=='__main__':run()
