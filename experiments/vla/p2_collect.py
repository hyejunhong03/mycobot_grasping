#!/usr/bin/env python3
"""P2-2: recovery demonstrations. The Teacher deliberately goes to a wrong point, stops, and corrects.

Why: in D200 the arm always flies straight from the observation pose to the cube, so the joint state
alone tells which cube the arm is heading for; the policy learned to ignore the image during the
approach (cube-nudge tracking 0.13, P2_RESULTS.md). A detour puts the arm off that path, so only the
image says where to go back to.

Positions: same wedge as D (p_protocol.REGION), new seed, >= 6 mm from every V/T position, farthest-
point order. Every episode is perturbed (demo_motion perturb_offset), alternating stages:
  even order: "approach" detour, wrong point at approach height, offset 15-35 mm, random direction
  odd order : "descend"  detour, approach flown normally, then wrong point at 55 mm height,
              offset 10-25 mm, corrected sideways before the normal descend
Start pose: always the observation pose (the D series already covers start offsets).
Training labels for the detour itself are masked later (p2_cache.py): any action whose target time
falls between the detour request and the correction request is not a training target.
Gates as D: Teacher success, alignment missing < 2 %, cube bbox >= 16 px from the image edge.
An unreachable detour (IK) rejects the position at once.

    python3 experiments/vla/p2_collect.py plan
    bash experiments/vla/run_p2_collect.sh [--target N]      # default 200
"""
import argparse,copy,json,math,shutil,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from m1_collect import ROOT,save,label_episode
from p_protocol import REGION,EXCLUDE,IMAGE_MARGIN_PX,IMAGE_WH,OUT as P
from d_collect import holdout,HOLDOUT_RADIUS_M,MAX_ATTEMPTS
OUT=ROOT/'experiments/vla/artifacts/p2_collect_20261127'
SEED=20261127
N_PLAN=400
STAGES={'approach':dict(mm=[15,35],height=None),'descend':dict(mm=[10,25],height=.055)}


def plan():
    rng=np.random.default_rng(SEED);hold=np.array([p['xy'] for p in holdout()])
    t=np.radians(rng.uniform(REGION['az_min_deg'],REGION['az_max_deg'],60000))
    r=np.sqrt(rng.uniform(REGION['r_min']**2,REGION['r_max']**2,60000))
    pool=np.c_[r*np.cos(t),r*np.sin(t)]
    keep=np.min(np.linalg.norm(pool[:,None]-hold[None],axis=2),1)>=HOLDOUT_RADIUS_M
    for e in EXCLUDE:keep&=np.linalg.norm(pool-np.array(e['xy']),axis=1)>=e['radius_m']
    pool=pool[keep];order=[int(rng.integers(len(pool)))];d=np.linalg.norm(pool-pool[order[0]],axis=1)
    for _ in range(N_PLAN-1):
        k=int(np.argmax(d));order.append(k);d=np.minimum(d,np.linalg.norm(pool-pool[k],axis=1))
    pos=[]
    for i,k in enumerate(order):
        g=np.random.default_rng(SEED+1000+i);stage='approach' if i%2==0 else 'descend';lo,hi=STAGES[stage]['mm']
        ang=g.uniform(0,2*math.pi);mag=g.uniform(lo,hi)/1000
        pos.append(dict(id=f'P{i:03d}',order=i,xy=[round(float(v),4) for v in pool[k]],stage=stage,
                        offset_m=[round(mag*math.cos(ang),4),round(mag*math.sin(ang),4)],height_m=STAGES[stage]['height']))
    data=dict(schema=1,seed=SEED,region=REGION,holdout_radius_m=HOLDOUT_RADIUS_M,exclude=EXCLUDE,n_planned=N_PLAN,stages=STAGES,
              holdout_sha256={n:json.loads((P/f'{n}.json').read_text())['sha256'] for n in ['V','T']},positions=pos)
    path=OUT/'positions.json';OUT.mkdir(parents=True,exist_ok=True)
    if path.exists() and json.loads(path.read_text())!=data:raise RuntimeError('positions.json differs from this code; keep it or use a new output directory')
    save(path,data);return data


def perturb_args(p):
    a=['-p','perturb_offset:='+json.dumps(p['offset_m']),'-p','perturb_stage:='+p['stage']]
    if p['height_m'] is not None:a+=['-p',f"perturb_height:={p['height_m']}"]
    return a


def collect(target):
    import rclpy,yaml
    from m1_collect import Collector
    class PCollector(Collector):
        def make_recorder(self,path):
            from vla.data.recording import EpisodeRecorder
            return EpisodeRecorder(path,dict(self.cfg,record_raw=False))
        def prepare(self,path,scene,mode):
            meta=super().prepare(path,scene,mode);b=meta['visibility']['bbox'];w,h=IMAGE_WH
            if b is None or min(b[0],b[1],w-1-b[2],h-1-b[3])<IMAGE_MARGIN_PX:raise RuntimeError(f'{scene}: near_image_edge bbox={b}')
            meta.update(split='train',purpose='P2 recovery demonstrations (Teacher detour then correction)',object_xy=list(self.cur['xy']),
                        perturbation=dict(stage=self.cur['stage'],offset_m=self.cur['offset_m'],height_m=self.cur['height_m']),p2_collect=dict(order=self.cur['order']))
            return meta
        def teacher(self,path,scene):
            meta=self.prepare(path,scene,'teacher')
            execution=self.child('demo_motion',['-p','place:='+str(self.plan['place_xy']),*perturb_args(self.cur)],'teacher')
            evaluation=self.finish(path,meta,execution)
            alignment=label_episode(path,self.cfg,self.plan['alignment'])
            if not evaluation['success'] or alignment['missing_fraction']>=self.plan['alignment']['max_missing_fraction']:
                raise RuntimeError(f'Teacher/data gate failed: {path}; inspect outcome/alignment before collecting more')
            return dict(path=str(path.relative_to(ROOT)),scene=scene,evaluation=evaluation,alignment=alignment)
    data=plan();(OUT/'episodes').mkdir(parents=True,exist_ok=True);(OUT/'rejected').mkdir(exist_ok=True)
    spec=copy.deepcopy(yaml.safe_load((ROOT/'configs/vla/m1.yaml').read_text()))
    spec['scenes']={p['id']:dict(xy=p['xy'],episodes=1,purpose='P2 recovery') for p in data['positions']}
    spec['episode']['initial_scene_family']='p2_red_cube_protocol_wedge_recovery'
    cfg=yaml.safe_load((ROOT/'configs/vla/m0.yaml').read_text())
    pp=OUT/'progress.json';prog=json.loads(pp.read_text()) if pp.exists() else dict(target=target,episodes=[],attempts=[],rejected_positions=[])
    prog['target']=max(prog.get('target',0),target);prog['completed']=False
    node=PCollector(cfg,spec,OUT)
    try:
        node.wait(lambda:node.sim>0 and all(k in node.latest for k in ['joints','arm','gripper','rgb','models','urdf']),30)
        if node.count_publishers('/grasp_attach/events')==0:raise RuntimeError('grasp_attach events missing')
        for p in data['positions']:
            if len(prog['episodes'])>=target:break
            if p['id'] in {e['id'] for e in prog['episodes']}|{r['id'] for r in prog['rejected_positions']}:continue
            if shutil.disk_usage(OUT).free<3*1024**3:raise RuntimeError('Less than 3 GiB free; stopped')
            node.cur=p
            while True:
                n=sum(a['id']==p['id'] for a in prog['attempts']);path=OUT/'episodes'/p['id']
                if path.exists():shutil.move(str(path),str(OUT/'rejected'/f"{p['id']}_interrupted{n}"))
                try:
                    row=node.teacher(path,p['id']);row.update(id=p['id'],order=p['order'],xy=p['xy'],stage=p['stage'],offset_m=p['offset_m'],attempt=n)
                    prog['episodes'].append(row);print(f"TEACHER {p['id']} ({len(prog['episodes'])}/{target}) xy={p['xy']} {p['stage']} {p['offset_m']} ok missing={row['alignment']['missing_fraction']:.2%}",flush=True)
                    break
                except Exception as exc:
                    if node.recorder:node.recorder.close();node.recorder=None
                    if path.exists():shutil.move(str(path),str(OUT/'rejected'/f"{p['id']}_a{n}"))
                    log=(OUT/'rejected'/f"{p['id']}_a{n}"/'teacher.log');ik=log.exists() and 'cannot reach the ' in log.read_text()
                    reason=repr(exc)[:300];prog['attempts'].append(dict(id=p['id'],attempt=n,reason=reason,ik=ik))
                    edge='near_image_edge' in reason or 'not sufficiently visible' in reason
                    print(f"REJECT {p['id']} attempt {n} {'IK ' if ik else ''}{reason}"[:300],flush=True)
                    if edge or ik or n+1>=MAX_ATTEMPTS:
                        prog['rejected_positions'].append(dict(id=p['id'],xy=p['xy'],reason='near_image_edge' if edge else 'detour_ik' if ik else 'teacher_or_alignment_gate',last=reason));save(pp,prog);break
                    save(pp,prog)
                    if 'Restart Gazebo' in reason:raise
            save(pp,prog)
        prog['completed']=len(prog['episodes'])>=target;save(pp,prog)
    finally:
        if node.recorder:node.recorder.close();node.recorder=None
        node.destroy_node()


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('cmd',choices=['plan','collect']);a.add_argument('--target',type=int,default=200);a=a.parse_args()
    if a.cmd=='plan':d=plan();print(len(d['positions']),'planned;',d['positions'][:2])
    else:
        import rclpy;rclpy.init(args=[])
        try:collect(a.target)
        finally:rclpy.try_shutdown()
