#!/usr/bin/env python3
"""B-series evidence: causal rephasing, shared first observations, actual trajectories."""
import argparse,collections,csv,json,sys
from pathlib import Path
import cv2,numpy as np,torch
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from m2_d5_analyze import save,sha,geometry,load_episode,TEACHER,tool
from mycobot_280_gazebo.kinematics import forward
from vla.checkpoint import load
from vla.probe import square224
BASE=ROOT/'experiments/vla/artifacts/b_series_20261118';A=ROOT/'experiments/vla/artifacts'


def ambiguity():
    result={}
    for name,source in [('original',A/'m1_z20'),('rephased',BASE/'rephased_m1')]:
        pairs=bad=samples=0;near=set();conflicting=set();per=[]
        for p in sorted((source/'episodes').iterdir()):
            if not p.is_dir():continue
            s=np.load(p/'steps.npz');ix=np.flatnonzero(s['t_obs']<s['t_obs'][0]+2.);imgs={}
            localpairs=localbad=0
            for ai,i in enumerate(ix):
                for j in ix[ai+1:]:
                    if abs(s['qg_actual'][i,:6]-s['qg_actual'][j,:6]).max()>.001 or abs(s['qg_actual'][i,6]-s['qg_actual'][j,6])>.002:continue
                    for k in [i,j]:
                        if k not in imgs:imgs[k]=square224(cv2.imread(str(p/'rgb'/f'{s["frame_index"][k]:06d}.png'))).astype(np.int16)
                    # Same padded 224x224 RGB space and thresholds as D8.
                    if abs(imgs[i]-imgs[j]).mean()>1:continue
                    mask=s['action_mask'][i]&s['action_mask'][j];delta=s['action'][i,mask]-s['action'][j,mask]
                    conflict=np.sqrt(np.mean(delta[:,:6]**2))>.02 or abs(delta[:,6]).max()>.05
                    pairs+=1;localpairs+=1;bad+=int(conflict);localbad+=int(conflict)
                    near.update([(p.name,int(i)),(p.name,int(j))])
                    if conflict:conflicting.update([(p.name,int(i)),(p.name,int(j))])
            samples+=len(ix);per.append(dict(episode=p.name,pairs=localpairs,conflicts=localbad))
        result[name]=dict(window='first 2 seconds after each dataset start',samples=samples,near_pairs=pairs,conflicting_pairs=bad,pair_conflict_fraction=bad/pairs if pairs else None,samples_with_near_neighbor=len(near),samples_with_conflict=len(conflicting),per_episode=per)
    save(BASE/'initial_ambiguity.json',result)


def first_targets(names):
    torch.set_num_threads(2);payload=torch.load(BASE/'cache/B1/features.pt',map_location='cpu',weights_only=True)
    ids=sorted(set(payload['episode_ids']));ix=[payload['episode_ids'].index(e) for e in ids];q=payload['physical_state'];target=payload['physical_action'][ix,1].numpy();rows=[];common=[]
    for name in names:
        path=A/'m2_patch_matched/best.pt' if name=='B0' else BASE/'models'/name/'best.pt'
        if not path.exists():continue
        model,ck=load(path);norm=ck['contract']['normalization'];x=q.clone();x[:,:6]=(x[:,:6]-torch.tensor(norm['state']['mean']))/torch.tensor(norm['state']['std'])
        predictions=[]
        with torch.inference_mode():
            for start in range(0,len(x),128):
                sl=slice(start,start+128);predictions.append(model.predict(payload['patch_features'][sl],payload['text_features'][sl],x[sl]).numpy())
        pred=np.concatenate(predictions)
        pred[:,:,:6]=pred[:,:,:6]*np.array(norm['action']['std'])+np.array(norm['action']['mean'])
        error=abs(pred-payload['physical_action'].numpy());valid=payload['mask'].numpy();delta=error[valid]
        common.append(dict(model=name,observations=len(x),arm_mae_rad=float(delta[:,:6].mean()),gripper_mae=float(delta[:,6].mean()),first_executable_arm_mae_rad=float(error[valid[:,1],1,:6].mean())))
        for ep,p,t in zip(ids,pred[ix,1],target):
            rows.append(dict(model=name,episode=ep,first_executable_horizon_index=1,arm_mae_rad=float(abs(p[:6]-t[:6]).mean()),g_error=float(abs(p[6]-t[6])),fixed_tcp_error_mm=float(np.linalg.norm(forward(p[:6],tool)[:3,3]-forward(t[:6],tool)[:3,3])*1000)))
    save(BASE/'first_targets_shared_observations.json',dict(scope='All models receive identical B1 first frame and measured qg. Same immediate-approach label at t_obs+0.2; no native-label timing confound.',rows=rows))
    save(BASE/'common_teacher_errors.json',dict(scope='Same rephased six original Teacher episodes for every model; overlapping training trajectories, not held-out generalization.',rows=common))


def trajectories():
    teacher=load_episode(TEACHER);mask=teacher['t']<10.
    tree=cKDTree(teacher['fixed'][mask])
    canonical=np.load(BASE/'rephased_m1/episodes/S0_00/steps.npz')['action'][0]
    rows=[]
    for p in sorted((BASE/'evaluation').glob('*/*/result.json')):
        episode=p.parent;row=json.loads(p.read_text());meta=json.loads((episode/'metadata.json').read_text())
        j=np.load(episode/'signals.npz')['joints'];j=j[(j[:,0]>=meta['ready_sim'])&(j[:,0]<=row['execution']['active_end_sim'])];j=j[::10]
        g=geometry(j[:,3:10]);dist,_=tree.query(g['fixed']);t=j[:,0]-meta['ready_sim']
        obj=np.load(episode/'evaluation/object.npy');cube=np.column_stack([np.interp(j[:,0],obj[:,0],obj[:,k]) for k in [1,2,3]])
        commands=json.loads((episode/'policy_commands.json').read_text())
        first_executed=next((c for c in commands if 'transaction_index' in c),None);first_live_error=None
        if row['condition']=='normal' and first_executed is not None:
            index=first_executed['selected_indices'][0];qpred=np.array(first_executed['predicted_chunk'])[index,:6]
            first_live_error=float(np.linalg.norm(forward(qpred,tool)[:3,3]-forward(canonical[index,:6],tool)[:3,3])*1000)
        contacts=json.loads((episode/'contacts.json').read_text());contact_pairs=collections.Counter((v['collision1'],v['collision2']) for contact in contacts for v in contact['states'])
        fault=row['execution'].get('measured_state_fault');detail={}
        if commands:
            last=commands[-1]
            if all(k in last for k in ['predicted_chunk','selected_indices','current_qg','current_velocity','header_start_sim','absolute_times']):
                values=np.array(last['predicted_chunk'])[last['selected_indices']].copy();current=np.array(last['current_qg']);values[:,6]=-.74+.89*values[:,6];current[6]=-.74+.89*current[6]
                dt=np.diff(np.r_[last['header_start_sim'],last['absolute_times']]);velocity=np.diff(np.vstack([current,values]),axis=0)/dt[:,None];accel=np.diff(np.vstack([last['current_velocity'],velocity]),axis=0)/dt[:,None]
                detail=dict(last_command_max_axis_velocity_rad_s=abs(velocity).max(0),last_command_max_axis_acceleration_rad_s2=abs(accel).max(0))
        def crossing(threshold):
            indices=np.flatnonzero(dist>threshold);return float(t[indices[0]]) if len(indices) else None
        rows.append(dict(model=row['model'],condition=row['condition'],replica=row['replica'],success=row['evaluation']['success'],abort_reason=row['execution']['reason'],elapsed_s=float(t[-1]),min_tcp_cube_mm=float(np.linalg.norm(g['tcp']-cube,axis=1).min()*1000),first_executed_tcp_error_common_start_mm=first_live_error,first_executed_reference='S0 rephased initial-frame desired at the same selected horizon; normal cases only',first_path_5mm_s=crossing(.005),first_path_10mm_s=crossing(.01),max_lift_m=row['evaluation']['max_lift_m'],attach=any(e['event']=='attach' for e in row['evaluation']['events']),chunks=len(commands),source=str(episode),measured_state_fault=fault,contact_pairs=[dict(pair=pair,samples=count) for pair,count in contact_pairs.items()],first_contact_s=contacts[0]['stamp']-meta['ready_sim'] if contacts else None,**detail))
        rows[-1].update(lift_success=row['evaluation']['lift_hold_s']>=.5,place_success=row['evaluation']['place_ok'],terminal_pose_stable=row['evaluation']['terminal_pose_stable'])
    save(BASE/'rollout_metrics.json',rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--ambiguity',action='store_true');p.add_argument('--first',nargs='*');p.add_argument('--trajectories',action='store_true');a=p.parse_args()
    if a.ambiguity:ambiguity()
    if a.first:first_targets(a.first)
    if a.trajectories:trajectories()
