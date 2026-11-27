#!/usr/bin/env python3
"""D7 offline modality swaps and early closed-loop error trace; no fitting/ROS goals."""
import argparse
import csv
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from m2_d6_analyze import (sources, shaped_geometry, metrics, phase_at, H, T0,
                          CHECKPOINT, EXPECTED_CHECKPOINT, RUNS, TEACHER)
from m2_d5_analyze import A, read, save, sha, first_sustained
from vla.data.alignment import interpolate, desired
from vla.probe import square224
from vla.inference_worker import live_rgb_view

OUT=A/'m2_d7_patch_20261117'
D6=A/'m2_d6_patch_20261117'
CFG=yaml.safe_load((ROOT/'configs/vla/m0.yaml').read_text())
CONDITIONS=['A','B','C','D']


def checked_interp(t,values,query,gap=.02):
    out,valid=interpolate(t,values,np.asarray(query),gap)
    assert valid.all(), 'Out-of-range/gapped interpolation'
    return out


def extra_sources(datasets,hashes):
    manifests={name:read(path/'file_sha256.json') for name,path in [('D6',D6),('runs',RUNS)]}
    teacher_manifest=next(r for r in csv.DictReader((A/'m1_z20/manifest.csv').open()) if r['episode_id']=='S0_00')
    paths=[ROOT/'configs/vla/m0.yaml']
    for name,data in datasets.items():
        paths.extend([D6/f'{name}_inference.npz',next((data['path']/'raw').glob('*.db3'))])
    for p in paths:
        h=sha(p);hashes[str(p.relative_to(ROOT))]=h
        if p.is_relative_to(D6):assert h==manifests['D6'][str(p.relative_to(D6))]
        if p.is_relative_to(RUNS):assert h==manifests['runs'][str(p.relative_to(RUNS))]
        if p.parent==TEACHER/'raw':assert h==teacher_manifest['raw_bag_sha256']


def pairs_for(data,teacher):
    pt=data['t']-data['meta']['ready_sim'];tt=teacher['t']-T0
    # Include first pre-ready image and every stored command through pre-Lift.
    pi=np.flatnonzero((pt>=-.1)&(pt<11.093))
    ti=np.array([np.argmin(abs(tt-t)) for t in pt[pi]])
    assert np.max(abs(pt[pi]-tt[ti]))<.101
    return pi,ti


def rgb_at(data,i,teacher=False):
    bgr=cv2.imread(str(data['images'][i]));assert bgr is not None
    if teacher:bgr=square224(bgr)
    assert bgr.shape==(224,224,3)
    return live_rgb_view(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB).transpose(2,0,1))


def inference(datasets,hashes):
    import torch
    from vla.checkpoint import load
    from vla.models.clip_encoder import FrozenCLIP
    torch.set_num_threads(2)
    model,ck=load(CHECKPOINT,device='cuda')
    config=yaml.safe_load((ROOT/'configs/vla/m2.yaml').read_text())
    encoder=FrozenCLIP(config['clip']).to('cuda')
    assert ck['visual_mode']=='patch'
    def model_hashes():
        return {k:hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest() for k,v in model.state_dict().items()}
    clip_before=encoder.state_hashes();act_before=model_hashes()
    text=encoder.texts([datasets['Teacher']['meta']['language']])
    sn=ck['contract']['normalization']['state'];an=ck['contract']['normalization']['action']
    with torch.inference_mode():
        dummy=encoder.images(torch.zeros(1,3,224,224,dtype=torch.uint8))['patch']
        model.predict(dummy,text,torch.zeros(1,7,device='cuda'))
    cached={};rgb_cache={}
    def features(name,i):
        key=(name,int(i))
        if key not in cached:
            rgb=rgb_at(datasets[name],int(i),name=='Teacher');rgb_cache[key]=rgb
            cached[key]=encoder.images(torch.from_numpy(rgb[None]))['patch']
        return cached[key]
    def predict(v,q):
        state=q[None].copy();state[:,:6]=(state[:,:6]-sn['mean'])/sn['std']
        with torch.inference_mode():
            p=model.predict(v,text,torch.tensor(state,dtype=torch.float32,device='cuda'))[0].cpu().numpy()
        p[:,:6]=p[:,:6]*np.asarray(an['std'])+np.asarray(an['mean'])
        return p
    baseline={name:np.load(D6/f'{name}_inference.npz')['prediction'] for name in datasets}
    checks={}
    for name in ['E0','E1']:
        data=datasets[name];teacher=datasets['Teacher'];pi,ti=pairs_for(data,teacher)
        preds=[];ft=[];fp=[];rgb_mae=[]
        for n,(i,j) in enumerate(zip(pi,ti)):
            vt=features('Teacher',j);vp=features(name,i);qt=teacher['qg'][j];qp=data['qg'][i]
            preds.append(np.array([predict(vt,qt),predict(vp,qt),predict(vt,qp),predict(vp,qp)]))
            ft.append(vt[0].cpu().numpy());fp.append(vp[0].cpu().numpy())
            rgb_mae.append(np.abs(rgb_cache[('Teacher',int(j))].astype(float)-rgb_cache[(name,int(i))]).mean())
            if n%30==0:print(name,'paired inputs',n+1,'/',len(pi),flush=True)
        preds=np.array(preds)
        checks[name]=dict(pairs=len(pi),teacher_replay_max_abs=float(abs(preds[:,0]-baseline['Teacher'][ti]).max()),
                         policy_replay_max_abs=float(abs(preds[:,3]-data['logged'][pi]).max()))
        assert max(checks[name]['teacher_replay_max_abs'],checks[name]['policy_replay_max_abs'])<1e-5,checks[name]
        np.savez_compressed(OUT/f'{name}_swaps.npz',prediction=preds,policy_index=pi,teacher_index=ti,
            teacher_t=teacher['t'][ti]-T0,policy_t=data['t'][pi]-data['meta']['ready_sim'],
            teacher_qg=teacher['qg'][ti],policy_qg=data['qg'][pi],teacher_features=np.array(ft),
            policy_features=np.array(fp),rgb_mae=np.array(rgb_mae))
    assert clip_before==encoder.state_hashes() and act_before==model_hashes()
    assert sha(CHECKPOINT)==EXPECTED_CHECKPOINT
    save(OUT/'inference_integrity.json',dict(checks=checks,inputs=hashes,checkpoint=EXPECTED_CHECKPOINT,
         clip_before=clip_before,clip_after=encoder.state_hashes(),act_before=act_before,act_after=model_hashes(),
         changed_clip_tensors=0,changed_act_tensors=0,training=False,latent='z=0'))


def write_csv(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def feature_distance(x,y):
    return dict(patch_cosine_distance=float(np.mean(1-np.sum(x*y,axis=-1))),
                feature_rms=float(np.sqrt(np.mean((x-y)**2))))


def swap_analysis(datasets):
    rows=[];effects=[];summaries={}
    for name in ['E0','E1']:
        z=np.load(OUT/f'{name}_swaps.npz');p=z['prediction'];pg=shaped_geometry(p)
        qt=z['teacher_qg'];qp=z['policy_qg'];cg=shaped_geometry(np.stack([qt,qt,qp,qp],axis=1))
        obj=np.load(TEACHER/'evaluation/object.npy')
        cube=checked_interp(obj[:,0],obj[:,1:4],T0+z['teacher_t'],gap=.1)
        reference=datasets['Teacher']['desired'][z['teacher_index']]
        rg=shaped_geometry(reference)
        for i in range(len(p)):
            phase=phase_at(z['policy_t'][i]);k=1
            for ci,condition in enumerate(CONDITIONS):
                current={key:v[i,ci] for key,v in cg.items()}
                row=dict(run=name,pair=i,policy_index=int(z['policy_index'][i]),teacher_index=int(z['teacher_index'][i]),
                    condition=condition,t_s=float(z['policy_t'][i]),teacher_t_s=float(z['teacher_t'][i]),
                    pairing_delta_s=float(z['teacher_t'][i]-z['policy_t'][i]),phase=phase,
                    current_g=float(qt[i,6] if ci<2 else qp[i,6]))
                row.update(metrics(p[i,ci],{key:v[i,ci] for key,v in pg.items()},current,cube[i]))
                row['already_closing']=row['current_g']<.98
                row['new_close_onset_h_s']=None if row['already_closing'] else row['close_onset_h_s']
                row['first_target_arm_l2_to_A_rad']=float(np.linalg.norm(p[i,ci,k,:6]-p[i,0,k,:6]))
                row['first_target_g_delta_to_A']=float(p[i,ci,k,6]-p[i,0,k,6])
                row['first_target_tcp_to_A_mm']=float(np.linalg.norm(pg['tcp'][i,ci,k]-pg['tcp'][i,0,k])*1000)
                row['first_target_fixed_tcp_to_A_mm']=float(np.linalg.norm(pg['fixed'][i,ci,k]-pg['fixed'][i,0,k])*1000)
                row['first_target_arm_l2_to_teacher_desired_rad']=float(np.linalg.norm(p[i,ci,k,:6]-reference[i,k,:6]))
                row['first_target_tcp_to_teacher_desired_mm']=float(np.linalg.norm(pg['tcp'][i,ci,k]-rg['tcp'][i,k])*1000)
                row['full_horizon_mean_tcp_to_A_mm']=float(np.linalg.norm(pg['tcp'][i,ci]-pg['tcp'][i,0],axis=-1).mean()*1000)
                rows.append(row)
            for label,left,right in [('RGB_at_teacher_q','B','A'),('RGB_at_policy_q','D','C'),
                                     ('state_at_teacher_RGB','C','A'),('state_at_policy_RGB','D','B')]:
                a=CONDITIONS.index(left);b=CONDITIONS.index(right);delta=p[i,a]-p[i,b]
                effects.append(dict(run=name,pair=i,t_s=float(z['policy_t'][i]),phase=phase,effect=label,
                    first_target_arm_l2_rad=float(np.linalg.norm(delta[k,:6])),
                    first_target_g_abs=float(abs(delta[k,6])),
                    first_target_tcp_mm=float(np.linalg.norm(pg['tcp'][i,a,k]-pg['tcp'][i,b,k])*1000),
                    horizon_mean_tcp_mm=float(np.linalg.norm(pg['tcp'][i,a]-pg['tcp'][i,b],axis=-1).mean()*1000)))
        np.savez_compressed(OUT/f'{name}_swap_geometry.npz',**pg,cube=cube)
        groups={}
        windows=[('first_2s',-.1,2.),('after_2s',2.,11.093),('descend_window',6.001,9.044)]
        for window,start,end in windows:
            groups[window]={}
            for condition in CONDITIONS:
                rs=[r for r in rows if r['run']==name and r['condition']==condition and start<=r['t_s']<end]
                keys=['min_z_mm','descent_mm','arm_only_descent_mm','min_cube_distance_mm','min_gap_mm',
                      'first_target_arm_l2_to_A_rad','first_target_tcp_to_A_mm','full_horizon_mean_tcp_to_A_mm']
                groups[window][condition]=dict(n=len(rs),**{k:float(np.median([r[k] for r in rs])) for k in keys})
            groups[window]['effects']={}
            for effect in sorted({r['effect'] for r in effects}):
                rs=[r for r in effects if r['run']==name and r['effect']==effect and start<=r['t_s']<end]
                groups[window]['effects'][effect]={k:float(np.median([r[k] for r in rs]))
                    for k in ['first_target_arm_l2_rad','first_target_g_abs','first_target_tcp_mm','horizon_mean_tcp_mm']}
        summaries[name]=dict(pairs=len(p),unique_teacher_observations=len(set(z['teacher_index'].tolist())),
            max_pairing_abs_delta_s=float(abs(z['teacher_t']-z['policy_t']).max()),windows=groups,
            representative_pairs={str(t):int(np.argmin(abs(z['policy_t']-t))) for t in [0,.25,.5,1.,1.5,2.,7.5]})
    write_csv(OUT/'A_conditions.csv',rows);write_csv(OUT/'A_sensitivity.csv',effects)
    save(OUT/'A_summary.json',summaries)
    return rows,effects


def raw_joints(data,end_s=2.5):
    """Read measured velocity from original JointState, never infer it from q."""
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import JointState
    t0=data['meta']['ready_sim'];db=next((data['path']/'raw').glob('*.db3'))
    con=sqlite3.connect(f'file:{db}?mode=ro',uri=True)
    topic=con.execute("SELECT id FROM topics WHERE name='/joint_states'").fetchone()[0]
    rows=[]
    try:
        for blob, in con.execute('SELECT data FROM messages WHERE topic_id=? AND timestamp BETWEEN ? AND ? ORDER BY timestamp',
                                (topic,int((t0-.25)*1e9),int((t0+end_s+.05)*1e9))):
            msg=deserialize_message(blob,JointState);t=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
            pos=dict(zip(msg.name,msg.position));vel=dict(zip(msg.name,msg.velocity))
            names=CFG['arm']['joints']+[CFG['gripper']['joints'][0]]
            assert all(n in vel for n in names)
            q=[pos[n] for n in names];q[-1]=(q[-1]+.74)/.89
            rows.append([t,*q,*[vel[n] for n in names]])
    finally:con.close()
    out=np.array(rows);assert np.all(np.diff(out[:,0])>0)
    dense=np.load(data['path']/'signals.npz')['joints']
    q=checked_interp(dense[:,0],dense[:,3:10],out[:,0])
    assert abs(q-out[:,1:8]).max()<1e-9
    return out


def early_analysis(datasets):
    teacher=datasets['Teacher'];ts=np.load(TEACHER/'signals.npz');tj=ts['joints']
    traw=raw_joints(teacher)
    # Spatial nearest distance removes phase-speed differences. Fixed TCP removes g geometry.
    attach=next(r['sim_s'] for r in read(TEACHER/'evaluation/attach_events.json') if r['event']=='attach')
    grid=np.arange(T0,attach+.0001,.01)
    tg=shaped_geometry(checked_interp(tj[:,0],tj[:,3:10],grid))
    tree=cKDTree(tg['fixed'])
    all_rows=[];summaries={}
    for name in ['E0','E1']:
        data=datasets[name];t0=data['meta']['ready_sim'];signals=np.load(data['path']/'signals.npz');j=signals['joints']
        commands=read(data['path']/'policy_commands.json');z=np.load(OUT/f'{name}_swaps.npz');raw=raw_joints(data)
        dt=np.arange(0,2.001,.001)
        actual=checked_interp(j[:,0],j[:,3:10],t0+dt);teacher_actual=checked_interp(tj[:,0],tj[:,3:10],T0+dt)
        geom=shaped_geometry(actual);tgeom=shaped_geometry(teacher_actual)
        distance,nearest=tree.query(geom['fixed']);distance*=1000
        events={}
        # Longer saved trace used solely to confirm 0.5 s persistence after a <=2 s crossing.
        ext=np.arange(0,3.001,.001);eq=checked_interp(j[:,0],j[:,3:10],t0+ext)
        eg=shaped_geometry(eq);ed=tree.query(eg['fixed'])[0]*1000
        for threshold in [5,10]:
            hits=np.flatnonzero(distance>threshold)
            instant=float(dt[hits[0]]) if len(hits) else None
            sustained=first_sustained(ext,ed>threshold,.5)
            events[str(threshold)]=dict(first_crossing_s=instant,
                sustained_0_5s_start_s=sustained if sustained is not None and sustained<=2 else None,
                nearest_teacher_t_s=None if instant is None else float(grid[nearest[hits[0]]]-T0))
        vel=checked_interp(raw[:,0],raw[:,8:15],t0+dt)
        tv=checked_interp(traw[:,0],traw[:,8:15],T0+dt)
        np.savez_compressed(OUT/f'{name}_early_dense.npz',t=dt,path_distance_mm=distance,
            qg=actual,teacher_qg=teacher_actual,velocity=vel,teacher_velocity=tv,
            fixed_tcp=geom['fixed'],teacher_fixed_tcp=tgeom['fixed'],raw_joint_state=raw)
        runrows=[]
        for pair,index in enumerate(z['policy_index']):
            c=commands[int(index)];elapsed=c['t_obs']-t0
            if elapsed>=2:continue
            indices=np.array(c['selected_indices']);assert np.array_equal(indices,[1,2]);k=int(indices[0])
            targets=np.asarray(c['predicted_chunk']);target_time=c['absolute_times'][0]-t0
            gt,valid,_=desired(ts,np.array([T0+target_time]),CFG,.06);assert valid.all()
            predicted_tcp=shaped_geometry(targets[[k]])['fixed'][0];gt_tcp=shaped_geometry(gt)['fixed'][0]
            accepted=max(c['execution']['accept_sim']);nextc=commands[int(index)+1]
            next_obs=nextc['t_obs'];next_accept=max(nextc['execution']['accept_sim'])
            observed_teacher=checked_interp(tj[:,0],tj[:,3:10],np.array([T0+elapsed]))[0]
            row=dict(run=name,command_index=int(index),pair=pair,t_obs_s=elapsed,
                teacher_pair_t_s=float(z['teacher_t'][pair]),header_s=c['header_start_sim']-t0,
                accept_s=accepted-t0,first_target_s=target_time,next_accept_s=next_accept-t0,
                replaced_before_first_target=bool(next_accept<c['absolute_times'][0]),
                first_target_arm_l2_error_rad=float(np.linalg.norm(targets[k,:6]-gt[0,:6])),
                first_target_arm_max_error_rad=float(np.max(abs(targets[k,:6]-gt[0,:6]))),
                first_target_g_error=float(targets[k,6]-gt[0,6]),
                first_target_fixed_tcp_error_mm=float(np.linalg.norm(predicted_tcp-gt_tcp)*1000),
                observed_arm_l2_vs_teacher_rad=float(np.linalg.norm(data['qg'][index,:6]-observed_teacher[:6])),
                observed_g_vs_teacher=float(data['qg'][index,6]-observed_teacher[6]),
                rgb_mae_vs_paired_teacher=float(z['rgb_mae'][pair]),
                **feature_distance(z['policy_features'][pair],z['teacher_features'][pair]))
            if pair:
                for key,val in feature_distance(z['policy_features'][pair],z['policy_features'][pair-1]).items():row['since_previous_'+key]=val
            for stage,when in [('post_accept_10ms',accepted+.01),('next_observation',next_obs),('planned_first_target',c['absolute_times'][0])]:
                aq=checked_interp(raw[:,0],raw[:,1:8],np.array([when]))[0]
                av=checked_interp(raw[:,0],raw[:,8:15],np.array([when]))[0]
                tq=checked_interp(traw[:,0],traw[:,1:8],np.array([T0+when-t0]))[0]
                vref=checked_interp(traw[:,0],traw[:,8:15],np.array([T0+when-t0]))[0]
                # Position-derived 20 ms velocity is reported alongside raw physical velocity.
                qa=checked_interp(j[:,0],j[:,3:9],np.array([when-.01,when+.01]))
                qr=checked_interp(tj[:,0],tj[:,3:9],np.array([T0+when-t0-.01,T0+when-t0+.01]))
                delta_v=((qa[1]-qa[0])-(qr[1]-qr[0]))/.02
                row[stage+'_s']=float(when-t0)
                row[stage+'_arm_l2_vs_teacher_rad']=float(np.linalg.norm(aq[:6]-tq[:6]))
                row[stage+'_velocity_l2_vs_teacher_rad_s']=float(np.linalg.norm(av[:6]-vref[:6]))
                row[stage+'_position_derived_velocity_delta_rad_s']=float(np.linalg.norm(delta_v))
                row[stage+'_g_delta']=float(aq[6]-tq[6])
                row[stage+'_drive_velocity_delta_rad_s']=float(av[6]-vref[6])
                for axis in range(6):
                    row[f'{stage}_q{axis+1}_delta_rad']=float(aq[axis]-tq[axis])
                    row[f'{stage}_v{axis+1}_delta_rad_s']=float(av[axis]-vref[axis])
            for axis in range(6):row[f'first_target_q{axis+1}_error_rad']=float(targets[k,axis]-gt[0,axis])
            runrows.append(row);all_rows.append(row)
        # Controller tracking is distinct from disagreement with Teacher goals.
        tracking={}
        for key in ['arm','gripper']:
            values=signals[key];v=values[(values[:,0]>=t0)&(values[:,0]<=t0+2)]
            tracking[key]=dict(max_error_rad=float(abs(v[:,3:9]-v[:,9:15]).max()),mean_error_rad=float(abs(v[:,3:9]-v[:,9:15]).mean()))
        summaries[name]=dict(commands_first_2s=len(runrows),departure=events,controller_tracking=tracking,
            representative_commands={str(t):min(runrows,key=lambda r:abs(r['t_obs_s']-t)) for t in [0,.25,.5,1,1.5,2]},
            first_two_commands=runrows[:2],raw_velocity_source='JointState.velocity from original rosbag; last dimension is physical gripper drive rad/s',
            position_velocity_definition='central position difference over 20 ms; separate from instantaneous measured velocity')
    write_csv(OUT/'B_command_trace.csv',all_rows);save(OUT/'B_summary.json',summaries)
    return all_rows


def plots(a_rows,effects,b_rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors={'A':'#2878b5','B':'#42a56a','C':'#b44bba','D':'#e4792c'}
    fig,axes=plt.subplots(3,2,figsize=(13,10),sharex=True)
    for col,name in enumerate(['E0','E1']):
        for condition in CONDITIONS:
            rs=[r for r in a_rows if r['run']==name and r['condition']==condition and r['t_s']<2.1]
            for row,key in enumerate(['min_z_mm','first_target_tcp_to_A_mm','min_cube_distance_mm']):
                axes[row,col].plot([r['t_s'] for r in rs],[r[key] for r in rs],'.-',color=colors[condition],label=condition)
        axes[0,col].set_title(name+' input swaps, unchanged z=0 policy')
        for row in range(3):axes[row,col].grid(alpha=.2);axes[row,col].legend()
        axes[2,col].set_xlabel('Observation time since ready (s)')
    for ax,label in zip(axes[:,0],['Minimum future TCP z (mm)','First target distance from A (mm)','Minimum future cube distance (mm)']):ax.set_ylabel(label)
    fig.suptitle('A: Teacher RGB + Teacher q/g; B: policy RGB + Teacher q/g\nC: Teacher RGB + policy q/g; D: policy RGB + policy q/g')
    fig.tight_layout();fig.savefig(OUT/'D7_A_early_swaps.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(3,2,figsize=(13,10),sharex=True)
    tj=np.load(TEACHER/'signals.npz')['joints']
    for col,name in enumerate(['E0','E1']):
        z=np.load(OUT/f'{name}_swaps.npz');g=np.load(OUT/f'{name}_swap_geometry.npz')
        i=int(np.argmin(abs(z['policy_t']-7.5)))
        q=checked_interp(tj[:,0],tj[:,3:10],T0+z['teacher_t'][i]+H)
        actual=shaped_geometry(q);cube=g['cube'][i]
        for ci,condition in enumerate(CONDITIONS):
            for row,values in enumerate([g['tcp'][i,ci,:,2]*1000,
                         np.linalg.norm(g['tcp'][i,ci]-cube,axis=-1)*1000,g['gap'][i,ci]*1000]):
                axes[row,col].plot(H,values,color=colors[condition],label=condition)
        for row,values in enumerate([actual['tcp'][:,2]*1000,
                     np.linalg.norm(actual['tcp']-cube,axis=-1)*1000,actual['gap']*1000]):
            axes[row,col].plot(H,values,'k--',label='Teacher actual future')
            axes[row,col].grid(alpha=.2)
        axes[0,col].set_title(f'{name} obs {z["policy_t"][i]:.3f}s / Teacher {z["teacher_t"][i]:.3f}s')
        axes[0,col].legend();axes[1,col].axhline(20,color='gray',linestyle=':')
        axes[2,col].axhline(26.5,color='gray',linestyle=':');axes[2,col].set_xlabel('Future horizon (s)')
    for ax,label in zip(axes[:,0],['TCP height (mm)','Cube distance (mm)','Gripper pad gap (mm)']):ax.set_ylabel(label)
    fig.suptitle('D7 A: descend forecasts under RGB / q-g swaps; synthetic B/C inputs')
    fig.tight_layout();fig.savefig(OUT/'D7_A_descend_swaps.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(3,2,figsize=(13,10))
    for col,name in enumerate(['E0','E1']):
        z=np.load(OUT/f'{name}_early_dense.npz');rs=[r for r in b_rows if r['run']==name]
        axes[0,col].plot(z['t'],z['path_distance_mm'],label='Nearest Teacher path distance')
        for mm in [5,10]:axes[0,col].axhline(mm,color='gray',linestyle='--')
        axes[1,col].plot([r['t_obs_s'] for r in rs],[r['first_target_fixed_tcp_error_mm'] for r in rs],'.-',label='First selected target vs Teacher desired')
        axes[1,col].plot([r['t_obs_s'] for r in rs],[r['first_target_fixed_tcp_to_A_mm'] for r in a_rows if r['run']==name and r['condition']=='D' and r['t_s']<2],'.-',label='First target D vs A (fixed TCP)')
        axes[2,col].plot([r['t_obs_s'] for r in rs],[r['patch_cosine_distance'] for r in rs],'.-',label='Patch cosine distance to Teacher')
        axes[0,col].set_title(name)
        for row in range(3):axes[row,col].set_xlim(-.05,2);axes[row,col].grid(alpha=.2);axes[row,col].legend(fontsize=8)
        axes[2,col].set_xlabel('Time since ready (s)')
    for ax,label in zip(axes[:,0],['Fixed TCP path distance (mm)','First selected target error (mm)','Mean patch cosine distance']):ax.set_ylabel(label)
    fig.suptitle('D7 B: first 2 seconds; controller timeline and measured state in CSV')
    fig.tight_layout();fig.savefig(OUT/'D7_B_first_2s.png',dpi=160);plt.close(fig)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--reuse-inference',action='store_true');args=parser.parse_args()
    OUT.mkdir(exist_ok=args.reuse_inference)
    datasets,hashes=sources();extra_sources(datasets,hashes)
    if args.reuse_inference:assert hashes==read(OUT/'inference_integrity.json')['inputs']
    else:inference(datasets,hashes)
    a,e=swap_analysis(datasets);b=early_analysis(datasets);plots(a,e,b)
    assert all(sha(ROOT/p)==h for p,h in hashes.items())
    save(OUT/'input_verification.json',dict(files=len(hashes),all_unchanged=True))
    print('D7 complete:',OUT,flush=True)


if __name__=='__main__':main()
