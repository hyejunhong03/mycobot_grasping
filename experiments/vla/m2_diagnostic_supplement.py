#!/usr/bin/env python3
"""Detailed boundary timing, intrinsic chunk rates, posterior event/paired effects."""
import collections,csv,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np,torch
from m2_diagnostic_common import read,save
from m2_diagnose_offline import metrics,event_errors,gripper_events
from vla.diagnostics import motion_details
A=ROOT/'experiments/vla/artifacts';OUT=A/'m2_diagnostics_20261117'

def main():
    cfg=read(A/'m2_rollout_global_matched/protocol.json')['execution_contract'];intrinsic=[];boundaries=[]
    for mode in ('global','patch'):
        for scene in ('S0','S1','S2'):
            path=A/f'm2_rollout_{mode}_matched/{scene}_00';commands=read(path/'policy_commands.json');rows=read(OUT/f'd2_{mode}_{scene}_commands.json');signals=np.load(path/'signals.npz');meta=read(path/'metadata.json')
            for row in rows:
                c=commands[row['command']];start=row['scheduled_header_start'];end=row['target_times'][-1];onsets={}
                for key in ('arm','gripper'):
                    s=signals[key];t=s[:,0];ref=s[:,3:9];before=np.flatnonzero(t<=start)
                    base=ref[before[-1]];changed=np.max(abs(ref-base),axis=1)>1e-5;ix=np.flatnonzero((t>start)&(t<=end)&changed)
                    onsets[key]=dict(first_reference_change=float(t[ix[0]]) if len(ix) else None,resolution_s=.02,threshold_rad=1e-5,not_internal_controller_start=True) if row['executed'] else None
                row['controller_reference_change']=onsets
                row['logged_accept_wall_s']=c.get('execution',{}).get('accept_wall_s')
                if row['detail']['events']:
                    boundaries.append(dict(mode=mode,scene=scene,command=row['command'],elapsed_sim_s=start-meta['ready_sim'],actual_velocity=row['actual_velocity'],header_start=start,first_interval=row['detail']['intervals'][0],header_gap=row.get('header_gap_from_previous_target_s'),same_time_revision=row.get('revision_at_same_future_time'),actual_minus_previous_last=row.get('actual_minus_previous_last'),events=row['detail']['events']))
                a=np.array(c['predicted_chunk']);physical=a.copy();physical[:,6]=cfg['gripper']['closed_rad']+a[:,6]*(cfg['gripper']['open_rad']-cfg['gripper']['closed_rad']);v=np.diff(physical,axis=0)/.1;times=c['t_obs']+.1*np.arange(1,17)
                detail=motion_details(a[1:],times[1:],a[0],times[0],v[0],cfg)
                row['intrinsic_full_prediction_rate_events']=detail['events']
                for e in detail['events']:intrinsic.append(dict(mode=mode,scene=scene,command=row['command'],**e,predicted_horizon_index=e['point']+1,scope='Pure predicted H16 internal rates; most targets not sent; not execution rejection'))
            save(OUT/f'd2_{mode}_{scene}_commands.json',rows)
    save(OUT/'d2_boundary_summary.json',boundaries);save(OUT/'d2_intrinsic_full_chunk_violations.json',intrinsic)
    violations=read(OUT/'d2_all_violations.json')
    with (OUT/'d2_all_violations.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(violations[0]));w.writeheader();w.writerows(violations)
    data=torch.load(A/'m2_cache/features.pt',weights_only=True);mask=data['mask'].numpy();target=data['physical_action'].numpy();eps=np.array(data['episode_ids']);events={ep:gripper_events(A/'m1_z20/episodes'/ep,cfg) for ep in sorted(set(eps))};result={}
    for mode in ('global','patch'):
        p=np.load(OUT/f'd4_{mode}_predictions.npz');sample_names=[n for n in p.files if n.startswith('posterior_sample')];e={k:event_errors(p[k],mask,data,events) for k in sample_names};save(OUT/f'd4_{mode}_all_sample_events.json',e)
        per_scene={}
        for scene in ('S0','S1','S2'):
            ix=np.array([ep.startswith(scene) for ep in eps]);m0=metrics(p['z0'][ix],target[ix],mask[ix]);mm=metrics(p['posterior_mean'][ix],target[ix],mask[ix]);ms={n:metrics(p[n][ix],target[ix],mask[ix]) for n in sample_names}
            per_scene[scene]=dict(z0=m0,posterior_mean=mm,posterior_sample_average={k:float(np.mean([m[k] for m in ms.values()])) for k in ('arm_mae_rad','gripper_mae')})
        # Cluster on scene to avoid falsely counting overlapping windows as independent.
        boot=np.random.default_rng(20261117).integers(0,3,(10000,3));effects={}
        for comparator in ('posterior_mean','posterior_sample_average'):
            effects[comparator]={}
            for key in ('arm_mae_rad','gripper_mae'):
                values=np.array([r['z0'][key]-r[comparator][key] for r in per_scene.values()]);samples=values[boot].mean(1)
                effects[comparator][key]=dict(mean_scene_paired_difference=float(values.mean()),scene_cluster_bootstrap_95_interval=np.percentile(samples,[2.5,97.5]).tolist(),scene_differences=values.tolist())
        result[mode]=dict(per_scene=per_scene,effects=effects,bootstrap_warning='Only three training scene clusters; descriptive uncertainty, not held-out significance',sample_event_summary={k:dict(mean=float(np.mean([v[k] for v in e.values()])),minimum=float(min(v[k] for v in e.values())),maximum=float(max(v[k] for v in e.values()))) for k in ('missing_crossings','timing_mae_s','timing_max_s')})
    save(OUT/'d4_paired_effects.json',result);print('intrinsic_full_H_violations',len(intrinsic));print(json.dumps(result,indent=2))
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=OUT)
    OUT=parser.parse_args().output.resolve();main()
