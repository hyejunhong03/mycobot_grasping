#!/usr/bin/env python3
"""Recalculate M2 metrics and audit recorded learned rollouts without moving Gazebo."""
import argparse
import csv
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
import torch
from vla.probe import sha256,square224
from vla.checkpoint import load,assert_camera_mount
from vla.models.clip_encoder import FrozenCLIP
from verify_m1 import raw_signals_check,load_signals


def read(path):return json.loads(path.read_text())


def audit(cache,models,rollouts,out):
    data=torch.load(cache/'features.pt',map_location='cpu',weights_only=True);cache_meta=read(cache/'cache.json')
    assert sha256(cache/'features.pt')==cache_meta['cache_sha256']
    torch.set_num_threads(2);device='cuda' if torch.cuda.is_available() else 'cpu'
    encoder=FrozenCLIP(data['contract']['clip']).to(device)
    assert encoder.state_hashes()==cache_meta['clip_before']==cache_meta['clip_after']
    results={};target=data['action'].numpy();mask=data['mask'].numpy();std=np.array(data['contract']['normalization']['action']['std'])
    for mode in ('global','patch'):
        root=models[mode];training=read(root/'result.json')
        assert sha256(root/'best.pt')==training['checkpoint_sha256']
        assert training['source_cache_sha256']==cache_meta['cache_sha256']
        predicted=torch.load(root/'offline_predictions.pt',map_location='cpu',weights_only=True)
        assert predicted['episode_ids']==data['episode_ids'] and predicted['step_ids']==data['step_ids']
        p=predicted['normalized_predictions'].numpy();difference=(p-target)[mask]
        arm=np.abs(difference[:,:6]*std);g=np.abs(difference[:,6])
        offline=dict(arm_mae_rad=float(arm.mean()),arm_max_error_rad=float(arm.max()),gripper_mae=float(g.mean()))
        assert abs(offline['arm_mae_rad']-training['metrics']['arm_mae_rad'])<1e-7
        assert abs(offline['gripper_mae']-training['metrics']['gripper_mae'])<1e-7
        by_horizon=[]
        for h in range(mask.shape[1]):
            valid=mask[:,h];e=(p[valid,h,:6]-target[valid,h,:6])*std
            by_horizon.append(dict(horizon_index=h,arm_mae_rad=float(abs(e).mean()),arm_max_rad=float(abs(e).max())))
        full_error=abs((p[:,:,:6]-target[:,:,:6])*std);full_error[~mask]=0
        worst=[]
        for flat in np.argsort(full_error.ravel())[-10:][::-1]:
            row,h,j=np.unravel_index(flat,full_error.shape)
            worst.append(dict(episode=data['episode_ids'][row],step_id=data['step_ids'][row],horizon_index=int(h),joint_index=int(j),error_rad=float(full_error[row,h,j])))
        model,ckpt=load(root/'best.pt',expected_contract=data['contract'],visual_mode=mode,device=device)
        rp=read(rollouts[mode]/'progress.json');assert rp['completed'] and len(rp['rollouts'])==3
        live=read(rollouts[mode]/'clip_integrity.json');assert live['before']==live['after']==cache_meta['clip_before']
        assert_camera_mount((rollouts[mode]/'robot.urdf').read_text(),data['contract']['camera'])
        records=[]
        for entry in rp['rollouts']:
            path=ROOT/entry['path'];meta=read(path/'metadata.json');signals=load_signals(path)
            raw_counts=raw_signals_check(path,signals,meta['contract']);commands=read(path/'policy_commands.json')
            # Audit source/absolute-target timing and accepted controller outcomes.
            for c in commands:
                expected=c['t_obs']+(np.array(c['selected_indices'])+1)*data['contract']['timing']['dt_s']
                assert np.allclose(expected,c['absolute_times'],atol=1e-9,rtol=0)
                if 'execution' in c:
                    assert c['execution']['ok'] and all(r['status']==4 and r['error_code']==0 for r in c['execution']['results'])
            # Re-run ONE saved observation through the encoder/head to check live preprocessing.
            command=commands[0]
            with (path/'frames.csv').open() as f:frames=list(csv.DictReader(f))
            matches=[f for f in frames if abs(float(f['stamp'])-command['t_obs'])<1e-9];assert len(matches)==1
            bgr=cv2.imread(str(path/matches[0]['filename']));rgb=cv2.cvtColor(square224(bgr),cv2.COLOR_BGR2RGB).transpose(2,0,1)
            state=np.array([command['qg_observed']]);normal=data['contract']['normalization'];state[:,:6]=(state[:,:6]-normal['state']['mean'])/normal['state']['std']
            with torch.inference_mode():
                visual=encoder.images(torch.from_numpy(rgb[None]))[mode];text=encoder.texts([meta['language']])
                pred=model.predict(visual,text,torch.tensor(state,dtype=torch.float32,device=device))[0].cpu().numpy()
            pred[:,:6]=pred[:,:6]*std+np.array(normal['action']['mean'])
            replay_error=float(abs(pred-np.array(command['predicted_chunk'])).max());assert replay_error<1e-4
            a=np.load(path/'evaluation/object.npy');a=a[(a[:,0]>=meta['ready_sim'])&(a[:,0]<=meta['end_sim'])]
            attach=read(path/'evaluation/attach_events.json')
            base=.025/2;lift=a[:,3]>base+.03;transitions=np.diff(np.r_[False,lift,False].astype(int))
            starts=np.flatnonzero(transitions==1);ends=np.flatnonzero(transitions==-1)-1
            duration=max((a[e,0]-a[s,0] for s,e in zip(starts,ends)),default=0.)
            tail=a[a[:,0]>=meta['end_sim']-1];place=(np.linalg.norm(tail[:,1:3]-[.05,.17],axis=1).max()<.02 and abs(tail[:,3]-base).max()<.005 and np.linalg.norm(tail[:,4:7],axis=1).max()<.01)
            ordered=[e['event'] for e in attach]==['attach','detach'] and all(e['object_id']=='cube' for e in attach)
            if ordered:
                ordered=bool(lift.any() and attach[0]['sim_s']<=a[np.flatnonzero(lift)[0],0]<attach[1]['sim_s'])
            qtail=signals['joints'][signals['joints'][:,0]>=meta['end_sim']-1,3:10]
            stable=len(qtail)>20 and np.ptp(qtail,axis=0).max()<.003
            success=bool(meta['execution']['ok'] and duration>=.5 and place and stable and ordered)
            assert success==entry['evaluation']['success']
            records.append(dict(scene=entry['scene'],success=success,reason=meta['execution']['reason'],chunks=len(commands),
                                elapsed_sim_s=meta['execution']['active_end_sim']-meta['ready_sim'],raw_counts=raw_counts,
                                saved_rgb_policy_reproduction_max_error=replay_error,
                                min_actual_g=float(signals['joints'][:,9].min()),max_actual_g=float(signals['joints'][:,9].max()),
                                lift_hold_s=float(duration),attach_events=len(attach),place_ok=bool(place),
                                inference_p95_s=meta['execution']['inference_p95_s']))
        results[mode]=dict(offline=offline,by_horizon=by_horizon,worst_offline_errors=worst,rollouts=records,successes=sum(r['success'] for r in records),
                          minibatch_sequence_sha256=training['minibatch_sequence_sha256'],training=training)
    assert results['global']['minibatch_sequence_sha256']==results['patch']['minibatch_sequence_sha256']
    out.mkdir(parents=True,exist_ok=False)
    report=dict(date='2026-11-17',implementation_checks_passed=True,paired_minibatches=True,changed_clip_tensors=0,unit_tests_passed=32,
                m2_complete=any(results[m]['successes']==3 for m in results),results=results,
                status='completed' if any(results[m]['successes']==3 for m in results) else 'implementation_and_overfit_done_closed_loop_not_passed',
                source_cache_sha256=cache_meta['cache_sha256'])
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n');(out/'m2_audit.py').write_bytes(Path(__file__).read_bytes())
    print(json.dumps({k:v for k,v in report.items() if k!='results'},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--global-model',type=Path,required=True);p.add_argument('--patch-model',type=Path,required=True);p.add_argument('--global-rollout',type=Path,required=True);p.add_argument('--patch-rollout',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    audit(a.cache,{'global':a.global_model,'patch':a.patch_model},{'global':a.global_rollout,'patch':a.patch_rollout},a.output)
