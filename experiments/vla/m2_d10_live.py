#!/usr/bin/env python3
"""Gazebo-only matched RGB/q-g perturbation probes, one unchanged K=2 chunk each.

Setup positioning is not a learned action. Policy outputs keep their original
observation-relative times and existing rate/range/workspace checks.
"""
import argparse,copy,json,sys,time
from pathlib import Path
import cv2,numpy as np,yaml,rclpy
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from m2_runtime import LearnedCollector
from m2_d8_d10_offline import OUT,CHECKPOINT,EXPECTED_CHECKPOINT
from m2_d5_analyze import save,sha
from vla.checkpoint import load,assert_camera_mount
from vla.inference_worker import PolicyWorker
from vla.probe import square224
from vla.data.alignment import interpolate
from vla.contracts import validate_motion,ContractError
from vla.ros_executor import goal
from vla.runtime import measured_state_reason
from mycobot_280_gazebo.kinematics import forward


def observe(node,after):
    result=[]
    def ready():
        m=node.latest['rgb'];stamp=m.header.stamp.sec+m.header.stamp.nanosec*1e-9
        if not (after<stamp<=node.sim and 0<=node.sim-stamp<=.1):return False
        rows=np.array(node.control_rows)
        if len(rows)<2 or rows[-1,0]<stamp:return False
        q,valid=interpolate(rows[:,0],rows[:,3:10],np.array([stamp]),.02)
        if not valid[0]:return False
        bgr=np.frombuffer(m.data,np.uint8).reshape(m.height,m.step)[:,:m.width*3].reshape(m.height,m.width,3).copy()
        if m.encoding=='rgb8':bgr=cv2.cvtColor(bgr,cv2.COLOR_RGB2BGR)
        elif m.encoding!='bgr8':raise ValueError(m.encoding)
        result.append((stamp,q[0],bgr,node.sim));return True
    node.wait(ready,3)
    return result[0]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    out=args.output.resolve();out.mkdir(exist_ok=False,parents=True)
    cfg=yaml.safe_load((ROOT/'configs/vla/m0.yaml').read_text());m2=yaml.safe_load((ROOT/'configs/vla/m2.yaml').read_text())
    plan=yaml.safe_load((ROOT/'configs/vla/m1.yaml').read_text())
    for k in ['arm','gripper']:
        cfg[k]['probe_velocity_rad_s']=m2['rollout'][k+'_velocity_rad_s']
        cfg[k]['probe_acceleration_rad_s2']=m2['rollout'][k+'_acceleration_rad_s2']
    _,ck=load(CHECKPOINT);norm=ck['contract']['normalization']['state']
    cases=[c for c in json.loads((OUT/'D10/cases.json').read_text()) if c['anchor'] in [0,4,6.1,7.5]]
    save(out/'protocol.json',dict(cases=cases,config=cfg,model_config=m2,checkpoint=EXPECTED_CHECKPOINT,
        purpose='Matched real Gazebo posture/RGB plus one completed K=2 policy chunk; not full grasp rollouts',
        anchors_excluded_from_live=[8.7],exclusion_reason='Keep local probes above near-contact close transition',
        setup_gripper_projection='Only measured Teacher endpoint noise <=1e-4 projected to [0,1] for setup commands'))
    rclpy.init(args=[]);node=LearnedCollector(cfg,plan,out);worker=None;records=[]
    try:
        node.wait(lambda:node.sim>0 and all(k in node.latest for k in ['joints','arm','gripper','rgb','models','urdf']),30)
        assert 'mycobot_280' in node.latest['models'].name
        assert_camera_mount(node.latest['urdf'],ck['contract']['camera'])
        (out/'robot.urdf').write_text(node.latest['urdf'])
        worker=PolicyWorker(CHECKPOINT,m2['clip'],plan['instruction'])
        last_anchor=None
        for number,case in enumerate(cases):
            target=np.array(case['qg']);projection=float(abs(np.clip(target[6],0,1)-target[6]));assert projection<=1e-4
            target[6]=np.clip(target[6],0,1)
            move=node.move(target,duration=2.0 if last_anchor!=case['anchor'] else .7,start_delay=.05,timeout=12)
            if not move['ok']:raise RuntimeError('Setup move failed: '+case['case_id'])
            node.spin(.12);after=node.sim;last_anchor=case['anchor']
            stamp,q,bgr,decision=observe(node,after)
            assert max(abs(q[:6]-target[:6]))<.001 and abs(q[6]-target[6])<.001
            rgb=cv2.cvtColor(square224(bgr),cv2.COLOR_BGR2RGB).transpose(2,0,1)
            image=out/'policy_rgb'/f'{number:04d}.png';state=q[None].copy();state[:,:6]=(state[:,:6]-norm['mean'])/norm['std']
            request=worker.submit(rgb,state,image);node.wait(request.done,2);prediction=request.result()
            node.wait(lambda:0<=node.sim-node.control_rows[-1][0]<=.02,1)
            current=node.current();velocity=node.velocity();now=node.sim
            model=node.latest['models'];idx=model.name.index('cube');cp=model.pose[idx].position
            cube=np.array([cp.x,cp.y,cp.z]);assert np.linalg.norm(cube-[.18,0,.0125])<.001,'Cube moved during local probes'
            row=dict(case=case,setup_projection=projection,setup=move,observed_qg=q,stamp=stamp,decision=decision,
                     dispatch_sim=now,current_qg=current,current_velocity=velocity,
                     image=str(image.relative_to(out)),image_sha256=request.reply['image_sha256'],
                     prediction=prediction,cube=cube,executed=False,reason=None)
            try:
                if now-stamp>.1:raise ContractError('stale_prediction')
                selected,times,indices=node.gate.select(prediction,stamp,now,node.gate.episode,node.gate.epoch,cfg)
                row.update(selected_indices=indices,absolute_times=times)
                if not np.array_equal(indices,[1,2]):raise ContractError('selection_differs_from_K2_comparison')
                arm,fingers=validate_motion(selected,times,current,now,cfg,current_velocity=velocity)
                points=np.array([forward(q)[:3,3] for q in arm])
                if (points<m2['rollout']['workspace_min_m']).any() or (points>m2['rollout']['workspace_max_m']).any():raise ContractError('workspace_limit')
                drive=cfg['gripper']['closed_rad']+current[6]*(cfg['gripper']['open_rad']-cfg['gripper']['closed_rad'])
                goals=[goal(cfg[k]['joints'],values,times,now,initial=initial)
                       for k,values,initial in zip(['arm','gripper'],[arm,fingers],[current[:6],drive*np.array(cfg['gripper']['multipliers'])])]
                result=node.paired_executor.execute(goals,timeout=4,
                    valid=lambda:not node.gate.reset_required and measured_state_reason(node.current(),cfg) is None)
                row.update(executed=True,execution=result)
                if not result['ok']:raise RuntimeError('Policy chunk controller failure')
                node.spin(.02);row.update(after_qg=node.current(),after_sim=node.sim)
            except ContractError as exc:row['reason']=str(exc)
            records.append(row);save(out/'records.json',records)
            if number%12==0:print(f'D10 LIVE {number+1}/{len(cases)} {case["case_id"]} executed={row["executed"]} {row["reason"]}',flush=True)
        worker.close();assert worker.before==worker.after and sha(CHECKPOINT)==EXPECTED_CHECKPOINT
        save(out/'integrity.json',dict(clip_before=worker.before,clip_after=worker.after,checkpoint=EXPECTED_CHECKPOINT,
                                     cases=len(records),executed=sum(r['executed'] for r in records),completed=True))
    finally:
        if worker is not None and not worker.closed:worker.close()
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()


if __name__=='__main__':main()
