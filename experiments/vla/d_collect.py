#!/usr/bin/env python3
"""P1: Teacher data over the protocol wedge (same region as V/T), collected in a fixed order.

Positions
  * Region = p_protocol.REGION (r 0.150-0.228 m, azimuth -20..80 deg), minus 6 mm around every V/T
    position and R5. (10 mm would remove ~70 % of the wedge; with 6 mm, V/T sit between training
    positions: this tests unseen positions inside the trained region, not extrapolation.)
  * Order = farthest-point ordering of a dense seeded pool, so every prefix (first 100, 200, 400)
    covers the whole wedge roughly evenly. 400 are planned; collection stops at --target accepted.
  * Even order index: M1 observation pose. Odd: seeded start offset (M3 _01 magnitudes:
    q5 +-0.01 rad, other joints +-0.03 rad).
Gates (same as M1/M3): Teacher success + alignment missing < 2 %. Plus the protocol visibility
rule: cube bbox >= 16 px from the image edge. A failing position is retried up to 2 more times
(same settings); then it is rejected and the next position in the order is used.
Recording: no raw rosbag (record_raw=False); rgb/, frames.csv, signals.npz, events, steps are kept.

    python3 experiments/vla/d_collect.py plan            # offline: positions.json + map
    bash experiments/vla/run_d_collect.sh [--target N]   # Gazebo, resumable (default target 200)
    python3 experiments/vla/d_collect.py map             # offline: collection_map.png
"""
import argparse,copy,json,math,shutil,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from m1_collect import ROOT,save
from p_protocol import REGION,EXCLUDE,IMAGE_MARGIN_PX,IMAGE_WH,OUT as P
OUT=ROOT/'experiments/vla/artifacts/d_collect_20261125'
SEED=20261126
N_PLAN=400
HOLDOUT_RADIUS_M=.006
OFFSET_RAD=np.array([.03,.03,.03,.03,.01,.03])
MAX_ATTEMPTS=3


def holdout():
    pts=[]
    for name in ['V','T']:
        pts+=[dict(set=name,**r) for r in json.loads((P/f'{name}.json').read_text())['positions']]
    return pts


def plan():
    rng=np.random.default_rng(SEED);hold=np.array([p['xy'] for p in holdout()])
    t=np.radians(rng.uniform(REGION['az_min_deg'],REGION['az_max_deg'],60000))
    r=np.sqrt(rng.uniform(REGION['r_min']**2,REGION['r_max']**2,60000))   # uniform in area
    pool=np.c_[r*np.cos(t),r*np.sin(t)]
    keep=np.min(np.linalg.norm(pool[:,None]-hold[None],axis=2),1)>=HOLDOUT_RADIUS_M
    for e in EXCLUDE:keep&=np.linalg.norm(pool-np.array(e['xy']),axis=1)>=e['radius_m']
    pool=pool[keep];order=[int(rng.integers(len(pool)))];d=np.linalg.norm(pool-pool[order[0]],axis=1)
    for _ in range(N_PLAN-1):
        k=int(np.argmax(d));order.append(k);d=np.minimum(d,np.linalg.norm(pool-pool[k],axis=1))
    pos=[]
    for i,k in enumerate(order):
        off=None if i%2==0 else (np.random.default_rng(SEED+1000+i).uniform(-1,1,6)*OFFSET_RAD).round(5).tolist()
        pos.append(dict(id=f'D{i:03d}',order=i,xy=[round(float(v),4) for v in pool[k]],start='nominal' if off is None else 'offset',offset_rad=off))
    data=dict(schema=1,seed=SEED,region=REGION,holdout_radius_m=HOLDOUT_RADIUS_M,exclude=EXCLUDE,n_planned=N_PLAN,
              ordering='farthest-point over a uniform-area pool; every prefix covers the wedge',
              holdout_sha256={n:json.loads((P/f'{n}.json').read_text())['sha256'] for n in ['V','T']},positions=pos)
    path=OUT/'positions.json'
    OUT.mkdir(parents=True,exist_ok=True)
    if path.exists() and json.loads(path.read_text())!=data:raise RuntimeError('positions.json differs from this code; keep it or use a new output directory')
    save(path,data);return data


def collect(target):
    import rclpy,yaml
    from m3_collect import ExpandCollector
    class DCollector(ExpandCollector):
        def make_recorder(self,path):
            from vla.data.recording import EpisodeRecorder
            return EpisodeRecorder(path,dict(self.cfg,record_raw=False))
        def prepare(self,path,scene,mode):
            meta=super().prepare(path,scene,mode);b=meta['visibility']['bbox'];w,h=IMAGE_WH
            if b is None or min(b[0],b[1],w-1-b[2],h-1-b[3])<IMAGE_MARGIN_PX:raise RuntimeError(f'{scene}: near_image_edge bbox={b}')
            meta.update(purpose='P1 Teacher data over the protocol wedge',d_collect=dict(order=self.cur['order'],start=self.cur['start']))
            return meta
    data=plan();(OUT/'episodes').mkdir(parents=True,exist_ok=True);(OUT/'rejected').mkdir(exist_ok=True)
    spec=copy.deepcopy(yaml.safe_load((ROOT/'configs/vla/m1.yaml').read_text()))
    spec['scenes']={p['id']:dict(xy=p['xy'],episodes=1,purpose='P1 wedge') for p in data['positions']}
    spec['episode']['initial_scene_family']='p1_red_cube_protocol_wedge'
    cfg=yaml.safe_load((ROOT/'configs/vla/m0.yaml').read_text())
    pp=OUT/'progress.json';prog=json.loads(pp.read_text()) if pp.exists() else dict(target=target,episodes=[],attempts=[],rejected_positions=[])
    prog['target']=max(prog.get('target',0),target);prog['completed']=False
    node=DCollector(cfg,spec,OUT)
    try:
        node.wait(lambda:node.sim>0 and all(k in node.latest for k in ['joints','arm','gripper','rgb','models','urdf']),30)
        if node.count_publishers('/grasp_attach/events')==0:raise RuntimeError('grasp_attach events missing')
        if not (OUT/'robot.urdf').exists():(OUT/'robot.urdf').write_text(node.latest['urdf'])
        for p in data['positions']:
            if len(prog['episodes'])>=target:break
            if p['id'] in {e['id'] for e in prog['episodes']}|{r['id'] for r in prog['rejected_positions']}:continue
            if shutil.disk_usage(OUT).free<3*1024**3:raise RuntimeError('Less than 3 GiB free; stopped')
            node.cur=p;node.offset=None if p['offset_rad'] is None else np.array(p['offset_rad'])
            while True:
                n=sum(a['id']==p['id'] for a in prog['attempts']);path=OUT/'episodes'/p['id']
                if path.exists():shutil.move(str(path),str(OUT/'rejected'/f"{p['id']}_interrupted{n}"))
                try:
                    row=node.teacher(path,p['id']);row.update(id=p['id'],order=p['order'],xy=p['xy'],start=p['start'],offset=p['offset_rad'],attempt=n)
                    prog['episodes'].append(row);print(f"TEACHER {p['id']} ({len(prog['episodes'])}/{target}) xy={p['xy']} {p['start']} ok missing={row['alignment']['missing_fraction']:.2%}",flush=True)
                    break
                except Exception as exc:
                    if node.recorder:node.recorder.close();node.recorder=None
                    if path.exists():shutil.move(str(path),str(OUT/'rejected'/f"{p['id']}_a{n}"))
                    reason=repr(exc)[:300];prog['attempts'].append(dict(id=p['id'],attempt=n,reason=reason))
                    edge='near_image_edge' in reason or 'not sufficiently visible' in reason
                    print(f"REJECT {p['id']} attempt {n} {reason}"[:300],flush=True)
                    if edge or n+1>=MAX_ATTEMPTS:
                        prog['rejected_positions'].append(dict(id=p['id'],xy=p['xy'],reason='near_image_edge' if edge else 'teacher_or_alignment_gate',last=reason));save(pp,prog);break
                    save(pp,prog)
                    if 'Restart Gazebo' in reason:raise
            save(pp,prog)
        prog['completed']=len(prog['episodes'])>=target;save(pp,prog)
    finally:
        if node.recorder:node.recorder.close();node.recorder=None
        node.destroy_node()
    collection_map()


def collection_map():
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon,Rectangle
    data=plan();pp=OUT/'progress.json';prog=json.loads(pp.read_text()) if pp.exists() else dict(episodes=[],rejected_positions=[],target=0)
    got={e['id']:e for e in prog['episodes']};rej={r['id']:r for r in prog['rejected_positions']}
    plt.rcParams['font.family']='Noto Sans CJK JP';fig,ax=plt.subplots(figsize=(10,9))
    camera=ROOT/'experiments/vla/artifacts/reach_envelope_20261123/camera_footprint.json'
    if camera.exists():ax.add_patch(Polygon(np.array(json.loads(camera.read_text())['corners_world_m'])[:,:2]*100,facecolor='#6599ff',alpha=.10,label='초기 카메라 시야'))
    ax.add_patch(Rectangle((-6.751,-8.751),13.502,17.502,facecolor='gray',alpha=.25,hatch='//',label='베이스·큐브 배치 제외'))
    t=np.radians(np.linspace(REGION['az_min_deg'],REGION['az_max_deg'],200))
    wedge=np.r_[np.c_[REGION['r_min']*np.cos(t),REGION['r_min']*np.sin(t)],np.c_[REGION['r_max']*np.cos(t[::-1]),REGION['r_max']*np.sin(t[::-1])]]*100
    ax.add_patch(Polygon(wedge,fill=False,ls='--',ec='#da8521',lw=1.2,label='수집·평가 영역 (r 15.0–22.8 cm, 방위각 −20°~80°)'))
    m3=json.loads((ROOT/'experiments/vla/artifacts/m3_expand_20261123/progress.json').read_text())
    a=np.array([e['xy'] for e in m3['episodes']]+[[.18,0],[.175,.01],[.16,.025]])
    ax.scatter(a[:,0]*100,a[:,1]*100,marker='s',s=22,facecolor='none',ec='#7a7a7a',label=f'기존 학습 위치 (B1+M3): {len(set(map(tuple,a.tolist())))}곳',zorder=3)
    pend=np.array([p['xy'] for p in data['positions'] if p['id'] not in got and p['id'] not in rej])
    if len(pend):ax.scatter(pend[:,0]*100,pend[:,1]*100,s=6,c='#c8c8c8',label=f'계획만 됨 (미수집): {len(pend)}',zorder=2)
    for start,mk,lab in [('nominal','o','관측 자세 시작'),('offset','^','자세 오프셋 시작')]:
        b=np.array([e['xy'] for e in got.values() if e['start']==start])
        if len(b):ax.scatter(b[:,0]*100,b[:,1]*100,marker=mk,s=26,c='#208147',label=f'수집 완료 · {lab}: {len(b)}',zorder=4)
    if rej:
        b=np.array([r['xy'] for r in rej.values()]);ax.scatter(b[:,0]*100,b[:,1]*100,marker='x',s=36,c='#ce3333',label=f'제외 (가장자리·Teacher 실패): {len(b)}',zorder=5)
    hold=holdout()
    for s,c in [('V','#118eb3'),('T','#8f5aba')]:
        b=np.array([h['xy'] for h in hold if h['set']==s])
        ax.scatter(b[:,0]*100,b[:,1]*100,marker='*',s=70,c=c,ec='white',lw=.4,label=f'{"Validation" if s=="V" else "Test"} {s} (학습 제외, 반경 6 mm): {len(b)}',zorder=6)
    if got:
        g=np.array([e['xy'] for e in got.values()]);hd=np.array([h['xy'] for h in hold]);nn=np.min(np.linalg.norm(hd[:,None]-g[None],axis=2),1)*1000
        note=f'V/T에서 가장 가까운 수집 위치까지: 중앙값 {np.median(nn):.1f} mm, 최대 {nn.max():.1f} mm'
    else:note='아직 수집된 위치가 없습니다.'
    ax.set(xlim=(-8,30),ylim=(-12,26),xlabel='World X (cm)',ylabel='World Y (cm)',title=f'P1 Teacher 데이터 수집 위치 — {len(got)}/{prog.get("target",0)} 에피소드')
    ax.set_aspect('equal');ax.grid(alpha=.2);ax.legend(loc='upper right',fontsize=8)
    fig.text(.5,.02,note+'\n위치 순서는 고정(먼 점 우선)이라 앞에서부터 잘라도 영역 전체를 고르게 덮습니다. 짝수 순번은 관측 자세, 홀수 순번은 자세 오프셋에서 시작합니다.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.065,1,1));OUT.mkdir(parents=True,exist_ok=True);fig.savefig(OUT/'collection_map.png',dpi=160)
    print(f'map: {len(got)} collected, {len(rej)} rejected, {len(pend)} pending; {note}')


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['plan','collect','map']);a.add_argument('--target',type=int,default=200);args=a.parse_args()
    if args.mode=='plan':d=plan();print(f"{len(d['positions'])} positions planned");collection_map()
    elif args.mode=='map':collection_map()
    else:
        import rclpy;rclpy.init(args=[])
        try:collect(args.target)
        finally:rclpy.shutdown()
