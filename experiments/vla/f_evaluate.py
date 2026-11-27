#!/usr/bin/env python3
"""Direct B1/R-series full rollouts and matched-image q5 one-chunk D10 probes."""
import argparse,copy,json,sys,time
from pathlib import Path
import cv2,numpy as np,rclpy,yaml
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from r_prepare import SOURCE
BASE=ROOT/"experiments/vla/artifacts/f_series_20261118"
from b_evaluate import run as rollouts
from m2_d10_live import observe
from m2_runtime import LearnedCollector
from m2_d5_analyze import save,sha
from vla.checkpoint import load,assert_camera_mount
from vla.inference_worker import PolicyWorker
from vla.probe import square224
from vla.contracts import validate_motion,ContractError
from vla.ros_executor import goal
from vla.runtime import measured_state_reason
from mycobot_280_gazebo.kinematics import forward
from gazebo_msgs.srv import SetEntityState


def checkpoints():
    return {k:Path(v) for k,v in json.loads((BASE/'selection.json').read_text())['paths'].items()}


def completed_or_archive(out,checkpoint):
    if not out.exists():return False
    integrity=out/'integrity.json'
    if integrity.exists():
        d=json.loads(integrity.read_text())
        assert d['checkpoint_sha256']==sha(checkpoint)
        assert d['completed'] and d['clip_before']==d['clip_after']
        print('SKIP complete',out,flush=True);return True
    archive=BASE/'interrupted';archive.mkdir(exist_ok=True)
    out.rename(archive/(out.parent.name+'_'+out.name+'_'+str(time.time_ns())))
    return False

def local(paths):
    cfg=yaml.safe_load((ROOT/'configs/vla/m0.yaml').read_text());m2=yaml.safe_load((ROOT/'configs/vla/m2.yaml').read_text());plan=yaml.safe_load((ROOT/'configs/vla/m1.yaml').read_text());rp=yaml.safe_load((ROOT/'configs/vla/r_series.yaml').read_text())
    for k in ['arm','gripper']:
        cfg[k]['probe_velocity_rad_s']=m2['rollout'][k+'_velocity_rad_s'];cfg[k]['probe_acceleration_rad_s2']=m2['rollout'][k+'_acceleration_rad_s2']
    cases_path=ROOT/'experiments/vla/artifacts/m2_d8_d10_20261117/D10/cases.json'
    cases=[c for c in json.loads(cases_path.read_text()) if c['anchor'] in rp['evaluation']['local_q5_anchors_s'] and c['joint'] in [-1,4] and (c['joint']==-1 or abs(c['delta'])==.005)]
    assert len(cases)==12
    for name,checkpoint in paths.items():
        out=BASE/'q5_local'/name
        if completed_or_archive(out,checkpoint):continue
        out.mkdir(parents=True,exist_ok=False);_,ck=load(checkpoint);norm=ck['contract']['normalization']['state'];node=LearnedCollector(cfg,plan,out);worker=None;records=[]
        save(out/'protocol.json',dict(config=cfg,model_config=m2,cases=cases,source_cases_sha256=sha(cases_path),checkpoint_sha256=sha(checkpoint),definition='D10 matched fresh RGB/qg, measured-state validated complete K2, nominal counterpart at each anchor. Evaluation only; not recovery training data.'))
        try:
            node.wait(lambda:node.sim>0 and all(k in node.latest for k in ['joints','arm','gripper','rgb','models','urdf']),30)
            assert_camera_mount(node.latest['urdf'],ck['contract']['camera']);(out/'robot.urdf').write_text(node.latest['urdf'])
            node.child('go_home',[],'local_reset')
            req=SetEntityState.Request();req.state.name='cube';req.state.reference_frame='world';req.state.pose.position.x=.18;req.state.pose.position.z=.0125;req.state.pose.orientation.w=1.
            assert node.service(SetEntityState,'/gazebo/set_entity_state',req).success;node.spin(.2)
            worker=PolicyWorker(checkpoint,m2['clip'],plan['instruction']);last_anchor=None
            for number,case in enumerate(cases):
                target=np.array(case['qg']);projection=float(abs(np.clip(target[6],0,1)-target[6]));assert projection<=1e-4;target[6]=np.clip(target[6],0,1)
                setup=node.move(target,duration=2 if last_anchor!=case['anchor'] else .7,start_delay=.05,timeout=12)
                if not setup['ok']:raise RuntimeError('Local setup failed')
                node.spin(.12);stamp,q,bgr,receipt=observe(node,node.sim);last_anchor=case['anchor']
                assert max(abs(q[:6]-target[:6]))<.001 and abs(q[6]-target[6])<.001
                state=q[None].copy();state[:,:6]=(state[:,:6]-norm['mean'])/norm['std'];image=out/'policy_rgb'/f'{number:04d}.png'
                request=worker.submit(cv2.cvtColor(square224(bgr),cv2.COLOR_BGR2RGB).transpose(2,0,1),state,image);node.wait(request.done,2);prediction=request.result()
                node.wait(lambda:0<=node.sim-node.control_rows[-1][0]<=.02,1);current=node.current();velocity=node.velocity();now=node.sim
                models=node.latest['models'];pos=models.pose[models.name.index('cube')].position;cube=np.array([pos.x,pos.y,pos.z]);assert np.linalg.norm(cube-[.18,0,.0125])<.001
                row=dict(model=name,case=case,setup=setup,setup_projection=projection,observed_qg=q,stamp=stamp,decision=receipt,dispatch_sim=now,current_qg=current,current_velocity=velocity,prediction=prediction,image=str(image.relative_to(out)),image_sha256=request.reply['image_sha256'],cube=cube,executed=False,reason=None)
                try:
                    if now-stamp>.1:raise ContractError('stale_prediction')
                    selected,times,indices=node.gate.select(prediction,stamp,now,node.gate.episode,node.gate.epoch,cfg);row.update(selected_indices=indices,absolute_times=times)
                    if not np.array_equal(indices,[1,2]):raise ContractError('selection_differs_from_K2_comparison')
                    arm,fingers=validate_motion(selected,times,current,now,cfg,current_velocity=velocity);points=np.array([forward(q)[:3,3] for q in arm])
                    if (points<m2['rollout']['workspace_min_m']).any() or (points>m2['rollout']['workspace_max_m']).any():raise ContractError('workspace_limit')
                    drive=cfg['gripper']['closed_rad']+current[6]*(cfg['gripper']['open_rad']-cfg['gripper']['closed_rad'])
                    goals=[goal(cfg[k]['joints'],v,times,now,initial=initial) for k,v,initial in zip(['arm','gripper'],[arm,fingers],[current[:6],drive*np.array(cfg['gripper']['multipliers'])])]
                    execution=node.paired_executor.execute(goals,timeout=4,valid=lambda:not node.gate.reset_required and measured_state_reason(node.current(),cfg) is None)
                    row.update(executed=True,execution=execution)
                    if not execution['ok']:raise RuntimeError('Local controller failure')
                    node.spin(.02);row.update(after_qg=node.current(),after_sim=node.sim)
                except ContractError as exc:row['reason']=str(exc)
                records.append(row);save(out/'records.json',records)
                print('Q5',name,number+1,'/12',flush=True)
            worker.close();assert worker.before==worker.after
            save(out/'integrity.json',dict(checkpoint_sha256=sha(checkpoint),clip_before=worker.before,clip_after=worker.after,completed=True))
        finally:
            if worker and not worker.closed:worker.close()
            node.destroy_node()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['all','rollouts','local'],default='all');a=p.parse_args();rclpy.init(args=[])
    try:
        paths=checkpoints()
        if a.phase in ['all','local']:local(paths)
        if a.phase in ['all','rollouts']:
            for name,checkpoint in paths.items():
                if not completed_or_archive(BASE/'evaluation'/name,checkpoint):
                    rollouts([name],3,True,output_root=BASE/'evaluation',checkpoints=paths)
    finally:rclpy.shutdown()
