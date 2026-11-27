#!/usr/bin/env python3
"""Fresh, perturbed-state IK Teacher demonstrations; never a policy fallback."""
import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np,rclpy,yaml
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from m2_runtime import LearnedCollector
from m2_d10_live import observe
from m2_d5_analyze import save,sha
from vla.contracts import validate_motion
from vla.runtime import measured_state_reason
from vla.ros_executor import goal
from vla.data.alignment import make_steps
from mycobot_280_gazebo.kinematics import forward,solve,FINGER_AXIS,DOWN
from mycobot_280_gazebo.gripper_gap import angle_for_width,pad_vertices,pad_reach_below
BASE=ROOT/'experiments/vla/artifacts/b_series_20261118'


def plan_path(actual,nominal,anchor,cfg):
    pads=pad_vertices();close,_,tool=angle_for_width(pads,.025,clearance=-.001)
    release,_,_=angle_for_width(pads,.025,clearance=-.004)
    z=max(.0125,pad_reach_below(pads,close)+.004)
    def g(a):return (a-cfg['gripper']['closed_rad'])/(cfg['gripper']['open_rad']-cfg['gripper']['closed_rad'])
    q=actual.copy();q[6]=np.clip(q[6],0,1);points=[];offsets=[];trace=[];elapsed=0
    def segment(name,xyz,duration,grip=None,direction=DOWN):
        nonlocal q,elapsed
        target=q.copy()
        if xyz is not None:
            solved,reached,error=solve(xyz,tool,seed=q[:6],finger_direction=direction)
            if error>.001:raise RuntimeError(f'IK error {name}: {error}')
            target[:6]=solved
        else:error=0
        if grip is not None:target[6]=grip
        trace.append(dict(name=name,begin_s=elapsed,duration_s=duration,seed=q.copy(),target=target.copy(),xyz=xyz,ik_position_error_m=error))
        n=int(np.ceil(duration/.05));t=np.linspace(0,duration,n+1)[1:];u=t/duration;s=10*u**3-15*u**4+6*u**5
        points.extend(q+(target-q)*s[:,None]);offsets.extend(elapsed+t);elapsed+=duration;q=target
    nominal_pose=forward(nominal[:6],tool)
    segment('recover_to_nominal_path',nominal_pose[:3,3],.8,direction=nominal_pose[:3,:3]@FINGER_AXIS)
    if anchor<6:
        segment('approach',[.18,0,.09],max(.6,6.001-anchor),1.)
        segment('descend',[.18,0,z],3.)
    else:segment('descend',[.18,0,z],max(.6,9.044-anchor),1.)
    segment('close',None,2.,g(close));segment('lift',[.18,0,.14],3.)
    segment('move',[.05,.17,.14],4.);segment('lower',[.05,.17,z],3.5)
    segment('release',None,1.5,g(release));segment('clear1',[.05,.17,z+.02],.833)
    segment('clear2',[.05,.17,z+.06],1.667);segment('open',None,1.5,1.)
    segment('retreat',[.05,.17,.12],3.)
    return np.array(offsets),np.array(points),trace


def run(limit):
    out=BASE/'recovery';out.mkdir(parents=True,exist_ok=True);(out/'episodes').mkdir(exist_ok=True)
    config=yaml.safe_load((ROOT/'configs/vla/b_series.yaml').read_text());cfg=yaml.safe_load((ROOT/'configs/vla/m0.yaml').read_text())
    m2=yaml.safe_load((ROOT/'configs/vla/m2.yaml').read_text());m1=yaml.safe_load((ROOT/'configs/vla/m1.yaml').read_text())
    for k in ['arm','gripper']:
        cfg[k]['probe_velocity_rad_s']=m2['rollout'][k+'_velocity_rad_s'];cfg[k]['probe_acceleration_rad_s2']=m2['rollout'][k+'_acceleration_rad_s2']
    source=ROOT/'experiments/vla/artifacts/m1_z20/episodes/S0_00';steps=np.load(source/'steps.npz');meta0=json.loads((source/'metadata.json').read_text())
    cases=[dict(anchor_s=a,**p) for p in config['recovery']['perturbations'] for a in config['recovery']['anchor_s']]
    node=LearnedCollector(cfg,m1,out);rows=[]
    try:
        node.wait(lambda:node.sim>0 and all(k in node.latest for k in ['joints','arm','gripper','rgb','models','urdf']),30)
        for i,case in enumerate(cases[:limit]):
            path=out/'episodes'/f'R_{i:02d}'
            if path.exists():
                if not (path/'accepted.json').exists():raise RuntimeError('Incomplete earlier attempt: '+str(path))
                rows.append(json.loads((path/'accepted.json').read_text()));continue
            assert not (case['joint']==5 and case['delta_rad']==.005)
            meta=node.prepare(path,'S0','teacher')
            index=np.argmin(abs(steps['t_obs']-meta0['ready_sim']-case['anchor_s']));nominal=steps['qg_actual'][index].copy()
            assert abs(nominal[6]-np.clip(nominal[6],0,1))<1e-4;nominal[6]=np.clip(nominal[6],0,1)
            setup=node.move(nominal,duration=3,start_delay=.05)
            if not setup['ok']:raise RuntimeError('Anchor setup failed')
            target=nominal.copy();target[case['joint']-1]+=case['delta_rad']
            perturb=node.move(target,duration=.8,start_delay=.05)
            if not perturb['ok']:raise RuntimeError('Perturbation setup failed')
            node.spin(.1);actual=node.current();offsets,points,trace=plan_path(actual,nominal,case['anchor_s'],cfg)
            # Spin after CPU-only IK, then get a genuinely new wrist image at the perturbed posture.
            node.spin(.1);stamp,q,bgr,receipt=observe(node,node.sim)
            assert np.max(abs(q[:6]-target[:6]))<.001
            current=node.current();start=node.sim+.05
            arm,fingers=validate_motion(points,start+offsets,current,start,cfg,current_velocity=node.velocity())
            xyz=np.array([forward(v)[:3,3] for v in arm])
            assert not ((xyz<m2['rollout']['workspace_min_m']).any() or (xyz>m2['rollout']['workspace_max_m']).any())
            drive=cfg['gripper']['closed_rad']+current[6]*(cfg['gripper']['open_rad']-cfg['gripper']['closed_rad'])
            goals=[goal(cfg[k]['joints'],v,start+offsets,start,initial=initial) for k,v,initial in zip(['arm','gripper'],[arm,fingers],[current[:6],drive*np.array(cfg['gripper']['multipliers'])])]
            meta.update(ready_sim=receipt,episode_start_sim=stamp,initial_qg=q.tolist(),purpose='Successful recovery from actual perturbation; new seeded IK labels',recovery=case,source_episode='S0_00',nominal_qg=nominal.tolist(),recovery_start_sim=start)
            save(path/'recovery_plan.json',dict(case=case,setup=setup,perturbation=perturb,actual_seed=actual,first_observed_qg=q,first_frame_stamp=stamp,first_frame_received=receipt,segments=trace,offsets=offsets,planned_points=points))
            node.event('recovery_teacher_start',case=case,start_sim=start)
            result=node.paired_executor.execute(goals,timeout=float(offsets[-1]+40),valid=lambda:not node.gate.reset_required and measured_state_reason(node.current(),cfg) is None)
            outcome=node.finish(path,meta,result)
            frames=[{**f,'stamp':float(f['stamp']),'received_sim':float(f['received_sim'])} for f in csv.DictReader((path/'frames.csv').open())]
            data,report=make_steps(dict(np.load(path/'signals.npz')),frames,receipt,meta['end_sim'],cfg,m1['alignment'],first_observation=stamp,first_decision=receipt)
            np.savez_compressed(path/'steps.npz',**data);save(path/'alignment.json',report)
            if not outcome['success'] or report['missing_fraction']>=.02:raise RuntimeError(f'Recovery/data gate failed: {path}: {outcome}, {report}')
            h=hashlib.sha256()
            for p in sorted((path/'rgb').glob('*.png')):h.update(bytes.fromhex(sha(p)))
            row=dict(episode_id=path.name,scene='S0',steps=len(data['t_obs']),steps_sha256=sha(path/'steps.npz'),metadata_sha256=sha(path/'metadata.json'),signals_sha256=sha(path/'signals.npz'),rgb_sequence_sha256=h.hexdigest())
            save(path/'accepted.json',row);rows.append(row)
            with (out/'manifest.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(rows)
            print(f'RECOVERY {len(rows)}/24 SUCCESS {case} steps={len(data["t_obs"])}',flush=True)
    finally:
        if node.recorder:node.recorder.close();node.recorder=None
        node.destroy_node()
    save(out/'collection.json',dict(successful=len(rows),held_out=config['recovery']['held_out'],config=config))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--limit',type=int,default=24);a=p.parse_args();rclpy.init(args=[])
    try:run(a.limit)
    finally:rclpy.shutdown()
