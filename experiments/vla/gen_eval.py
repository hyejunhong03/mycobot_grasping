#!/usr/bin/env python3
"""Generalisation rollouts for B1/F0 under K8/K16/TE: trained scenes S1/S2, unseen cube
positions, and initial-pose perturbations of single joints.

Same checkpoints, executor, limits and measurement_tolerance (0.005) as exec_variants.py.
The simulator is deterministic (replicas differ by ~1 mm), so each condition runs once.

  --set scenes    S1, S2 (in B1's 6 training demos: S0/S1/S2 _00,_01)
  --set unseen    cube positions not in any demo (interpolation and extrapolation)
  --set perturb   one joint offset from the observation pose before the episode starts

    python3 experiments/vla/gen_eval.py --variant k8 --k 8 --set scenes unseen perturb
    python3 experiments/vla/gen_eval.py --variant te_k2 --te --set perturb
"""
import argparse,copy,json,sys
from pathlib import Path
import numpy as np,rclpy,torch,yaml
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
import m2_runtime
from m2_runtime import LearnedCollector
from m2_d5_analyze import save,sha
from m2_d10_live import observe
from vla.checkpoint import load,assert_camera_mount
from vla.inference_worker import PolicyWorker
from exec_variants import ensembling_gate

A=ROOT/'experiments/vla/artifacts';F=A/'f_series_20261118'
# (label, scene used for the reference/teacher, cube xy override, joint index, delta rad)
SETS=dict(
    base=[('S0','S0',None,None,0.),('G01_trained','S0',(0.15,-0.015),None,0.),('G04_trained','S0',(0.15,0.03),None,0.),
          ('G11_trained','S0',(0.18,-0.015),None,0.),('G16_trained','S0',(0.195,-0.015),None,0.)],
    scenes=[('S1','S1',None,None,0.),('S2','S2',None,None,0.)],
    unseen=[('U1_mid_S0S1','S0',(0.1775,0.005),None,0.),('U2_mid_S1S2','S0',(0.1675,0.0175),None,0.),
            ('U3_y_minus10','S0',(0.18,-0.01),None,0.),('U4_x_plus10','S0',(0.19,0.0),None,0.),
            ('U5_beyond_S2','S0',(0.15,0.035),None,0.)],
    perturb=[('q5_p001','S0',None,4,.001),('q5_p002','S0',None,4,.002),('q5_p005','S0',None,4,.005),
             ('q5_m002','S0',None,4,-.002),('q5_m005','S0',None,4,-.005),
             ('j1_p005','S0',None,0,.005),('j1_m005','S0',None,0,-.005),('j1_p030','S0',None,0,.03),
             ('j2_p005','S0',None,1,.005)])


class GenCollector(LearnedCollector):
    xy=None;joint=None;delta=0.
    def prepare(self,path,scene,mode):
        original=self.plan['scenes'][scene]
        if self.xy is not None:self.plan['scenes'][scene]=dict(original,xy=list(self.xy))
        try:meta=super().prepare(path,scene,mode)
        finally:self.plan['scenes'][scene]=original
        meta['object_xy']=list(self.xy if self.xy is not None else original['xy'])
        if self.delta:
            target=self.current().copy();target[self.joint]+=self.delta;target[6]=np.clip(target[6],0,1)
            result=self.move(target,duration=.8,start_delay=.05)
            if not result['ok']:raise RuntimeError('Perturbation setup failed')
            self.spin(.1);stamp,q,bgr,receipt=observe(self,self.sim)
            meta.update(ready_sim=receipt,episode_start_sim=stamp,initial_qg=q.tolist(),perturbation=dict(joint=self.joint+1,delta_rad=self.delta,setup=result))
            self.event('perturbed_observation_ready',joint=self.joint+1,delta_rad=self.delta)
        return meta


def run(a):
    out_root=a.root.expanduser().resolve()/a.variant;out_root.mkdir(parents=True,exist_ok=True)
    sel=json.loads((F/'selection.json').read_text())['paths']
    paths={m.split('=',1)[0]:Path(m.split('=',1)[1]) if '=' in m else Path(sel[m]) for m in a.models}
    paths={name:path.expanduser().resolve() for name,path in paths.items()}
    conds=[c for s in a.set for c in SETS[s]]
    if getattr(a,'conditions',None):
        assert set(a.conditions)<=set(c[0] for c in conds)
        conds=[c for c in conds if c[0] in a.conditions]
    cfg=yaml.safe_load((ROOT/'configs/vla/m2.yaml').read_text());cfg['execution']=yaml.safe_load((ROOT/'configs/vla/m2_execution.yaml').read_text());cfg['execution']['mode']='complete_chunk'
    if getattr(a,'connection',None):
        assert a.k==8 and not a.te
        cfg['execution']['connection']=a.connection
        cfg['execution']['connection_max_delay_s']=0.2 if a.connection in ['C2','C3','C3b','C3bR1'] else 0.
        if a.connection in ['C3b','C3bR1']:
            from vla.chunk_connection_c3b import DEFAULTS
            cfg['execution']['c3b']=dict(DEFAULTS)
            if a.connection=='C3bR1':cfg['execution']['c3b']['max_boundary_rebuilds']=2
    robot=yaml.safe_load((ROOT/'configs/vla/m0.yaml').read_text());plan=yaml.safe_load((ROOT/'configs/vla/m1.yaml').read_text());checkpoint_robot=copy.deepcopy(robot)
    for k in ['arm','gripper']:
        robot[k]['probe_velocity_rad_s']=cfg['rollout'][k+'_velocity_rad_s'];robot[k]['probe_acceleration_rad_s2']=cfg['rollout'][k+'_acceleration_rad_s2']
    if a.te:m2_runtime.ChunkGate=ensembling_gate(a.te_m)
    torch.set_num_threads(2)
    save(out_root/'override.json',dict(variant=a.variant,temporal_ensembling=a.te,te_m=a.te_m if a.te else None,execute_steps=a.k,measurement_tolerance=a.tolerance,
         checkpoints={k:str(v) for k,v in paths.items()},conditions=[dict(label=c[0],scene=c[1],xy=c[2],joint=None if c[3] is None else c[3]+1,delta_rad=c[4]) for c in conds]))
    for name,checkpoint in paths.items():
        policy,ck=load(checkpoint);ck['_path']=str(checkpoint)
        expected=copy.deepcopy(ck['contract']);expected.update(camera=yaml.safe_load((ROOT/'configs/vla/camera.yaml').read_text()),clip=cfg['clip'],joint_names=robot['arm']['joints'],joint_lower=robot['arm']['lower'],joint_upper=robot['arm']['upper'],gripper=checkpoint_robot['gripper'],timing=robot['timing'])
        assert expected==ck['contract']
        exec_robot=copy.deepcopy(robot);exec_robot['measurement_tolerance']=a.tolerance;exec_robot['timing']=dict(exec_robot['timing'],execute_steps=a.k)
        out=out_root/name;out.mkdir(exist_ok=True);node=GenCollector(exec_robot,copy.deepcopy(plan),out);worker=None
        try:
            node.wait(lambda:node.sim>0 and all(k in node.latest for k in ['joints','arm','gripper','rgb','models','urdf']),30)
            assert_camera_mount(node.latest['urdf'],ck['contract']['camera'])
            worker=PolicyWorker(checkpoint,cfg['clip'],plan['instruction'])
            for label,scene,xy,joint,delta in conds:
                path=out/label
                if (path/'result.json').exists():continue
                if path.exists():raise RuntimeError('Incomplete evaluation '+str(path))
                node.xy,node.joint,node.delta=xy,joint,delta
                reference=json.loads((A/f'm1_z20/episodes/{scene}_00/metadata.json').read_text())
                cfg['_initial_reference_qg']=list(reference['initial_qg'])
                if delta:cfg['_initial_reference_qg'][joint]+=delta
                cfg['_experiment_purpose']=f'{a.variant}/{name}/{label}: generalisation probe, unchanged checkpoint'
                try:row=node.learned(path,scene,policy,worker,ck,cfg)
                except RuntimeError as exc:
                    if 'not sufficiently visible' not in str(exc):raise
                    path.mkdir(exist_ok=True);row=dict(scene=scene,execution=dict(ok=False,reason='setup_not_visible'),evaluation=dict(success=False))
                row.update(condition=label,model=name,variant=a.variant,object_xy=list(xy) if xy else plan['scenes'][scene]['xy'],perturbation=None if not delta else dict(joint=joint+1,delta_rad=delta))
                save(path/'result.json',row)
                print(f'GEN {a.variant} {name} {label} success={row["evaluation"]["success"]} reason={row["execution"]["reason"]}',flush=True)
            worker.close();assert worker.before==worker.after
            save(out/'integrity.json',dict(checkpoint_sha256=sha(checkpoint),completed=True,conditions=[c[0] for c in conds]))
        finally:
            if worker and not worker.closed:worker.close()
            if node.recorder:node.recorder.close();node.recorder=None
            node.destroy_node()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--variant',required=True);p.add_argument('--k',type=int,default=8)
    p.add_argument('--te',action='store_true');p.add_argument('--te-m',type=float,default=0.01)
    p.add_argument('--set',nargs='+',choices=list(SETS),default=['scenes'])
    p.add_argument('--tolerance',type=float,default=0.005);p.add_argument('--models',nargs='+',default=['B1','F0'])
    p.add_argument('--root',type=Path,default=A/'gen_eval_20261120')
    p.add_argument('--connection',choices=['C1','C2','C3','C3b','C3bR1'])
    p.add_argument('--conditions',nargs='+')
    a=p.parse_args();rclpy.init(args=[])
    try:run(a)
    finally:rclpy.shutdown()
