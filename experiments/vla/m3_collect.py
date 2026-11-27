#!/usr/bin/env python3
"""Plan step 2: expanded Teacher data with -y cube positions and varied initial arm poses.

Same IK Teacher (demo_motion), camera, recorder, success/alignment gate and place target as
M1. Changes: a 4x5 grid of cube positions spanning y in [-0.03, 0.03], and for each
position one nominal episode (_00, the M1 observation pose) and one episode (_01) that starts
from a seeded random offset of every arm joint (j5/q5 +-0.01 rad, others +-0.03 rad), so
the Teacher's path from the start differs too.

Held out for evaluation (not on the grid): the gen_eval positions U1-U5 and two extra
off-grid points used later.

A position whose Teacher fails the gate is moved to rejected/ and skipped; it is not retried
with changed settings.

    bash experiments/vla/run_m1.sh  # environment only; use:
    python3 experiments/vla/b_sim_session.py --log <dir>/gazebo.log python3 experiments/vla/m3_collect.py
"""
import argparse,copy,json,shutil,sys,traceback
from pathlib import Path
import numpy as np,rclpy,yaml
sys.path.insert(0,str(Path(__file__).resolve().parent))
from m1_collect import ROOT,Collector,save

OUT=ROOT/'experiments/vla/artifacts/m3_expand_20261123'
XS=[0.15,0.165,0.18,0.195];YS=[-0.03,-0.015,0.0,0.015,0.03]
OFFSET_RAD=np.array([.03,.03,.03,.03,.01,.03])


class ExpandCollector(Collector):
    offset=None
    def prepare(self,path,scene,mode):
        meta=super().prepare(path,scene,mode)
        meta.update(split='train',purpose='M3 expanded Teacher data: -y positions and varied initial pose',object_xy=list(self.plan['scenes'][scene]['xy']))
        if self.offset is not None:
            target=self.current().copy();target[:6]+=self.offset;target[6]=np.clip(target[6],0,1)
            result=self.move(target,duration=1.0,start_delay=.05)
            if not result['ok']:raise RuntimeError('Initial pose offset failed')
            self.spin(.4);q=self.current()
            meta.update(ready_sim=self.sim,initial_qg=q.tolist(),initial_offset=dict(rad=self.offset.tolist(),setup=result))
            self.event('initial_offset_ready',offset=self.offset.tolist())
        return meta


def plan_for():
    plan=yaml.safe_load((ROOT/'configs/vla/m1.yaml').read_text());plan=copy.deepcopy(plan)
    plan['scenes']={f'G{i:02d}':dict(xy=[x,y],episodes=2,purpose='M3 grid') for i,(x,y) in enumerate((x,y) for x in XS for y in YS)}
    plan['episode']['initial_scene_family']='m3_red_cube_grid_y_pm30mm'
    return plan


def run(a):
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'episodes').mkdir(exist_ok=True);(OUT/'rejected').mkdir(exist_ok=True)
    plan=plan_for();cfg=yaml.safe_load((ROOT/'configs/vla/m0.yaml').read_text())
    prog_path=OUT/'progress.json';prog=json.loads(prog_path.read_text()) if prog_path.exists() else dict(plan=plan,episodes=[],rejected=[])
    assert prog['plan']==plan,'plan changed'
    node=ExpandCollector(cfg,plan,OUT)
    try:
        node.wait(lambda:node.sim>0 and all(k in node.latest for k in ['joints','arm','gripper','rgb','models','urdf']),30)
        if node.count_publishers('/grasp_attach/events')==0:raise RuntimeError('grasp_attach events missing')
        if not (OUT/'robot.urdf').exists():(OUT/'robot.urdf').write_text(node.latest['urdf'])
        done={e['name'] for e in prog['episodes']}|{e['name'] for e in prog['rejected']}
        for si,(scene,s) in enumerate(plan['scenes'].items()):
            for index in range(s['episodes']):
                name=f'{scene}_{index:02d}'
                if name in done:continue
                if index>0 and any(r['name']==f'{scene}_00' for r in prog['rejected']):
                    prog['rejected'].append(dict(name=name,reason='nominal episode of this position failed'));save(prog_path,prog);continue
                node.offset=None if index==0 else np.random.default_rng(1000+si*10+index).uniform(-1,1,6)*OFFSET_RAD
                path=OUT/'episodes'/name
                try:
                    row=node.teacher(path,scene);row.update(name=name,xy=s['xy'],offset=None if node.offset is None else node.offset.tolist())
                    prog['episodes'].append(row);print(f'TEACHER {name} xy={s["xy"]} ok missing={row["alignment"]["missing_fraction"]:.3%}',flush=True)
                except Exception as exc:
                    if node.recorder:node.recorder.close();node.recorder=None
                    if path.exists():shutil.move(str(path),str(OUT/'rejected'/name))
                    prog['rejected'].append(dict(name=name,xy=s['xy'],reason=repr(exc)[:300]));print(f'REJECT {name} xy={s["xy"]} {exc!r}'[:300],flush=True)
                    if 'Restart Gazebo' in str(exc):raise
                save(prog_path,prog)
        prog['completed']=True;save(prog_path,prog)
    finally:
        if node.recorder:node.recorder.close();node.recorder=None
        node.destroy_node()


if __name__=='__main__':
    p=argparse.ArgumentParser();a=p.parse_args();rclpy.init(args=[])
    try:run(a)
    finally:rclpy.shutdown()
