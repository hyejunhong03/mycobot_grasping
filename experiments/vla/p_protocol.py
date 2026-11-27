#!/usr/bin/env python3
"""P0-2: fixed Validation (V) and Test (T) cube positions for the VLA roadmap.

Region: the wedge of the workspace sweep where the cube is visible from the observation pose AND
the Teacher completed pick-lift-place. In workspace_teacher_20261123 every visible point with
base radius 0.144-0.233 m succeeded (azimuth -14..+79 deg); every other visible point failed IK.
Candidates are Poisson-disk samples inside a slightly generous wedge; each candidate is then run
once with the Teacher in a fresh Gazebo (same path as workspace_teacher.py: pick:=xy, compact
recorder, no rosbag). Only candidates that are visible with an image margin AND fully succeed are
eligible; they are split into V and T in a fixed random order. Every candidate, rejection reason
and the final split are recorded.

    python3 experiments/vla/p_protocol.py plan          # offline: candidates.json
    bash experiments/vla/run_p_protocol.sh               # Gazebo: Teacher on every candidate (resumable)
    python3 experiments/vla/p_protocol.py select        # offline: V.json, T.json, protocol_map.png
"""
import argparse,hashlib,json,math,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
OUT=ROOT/'experiments/vla/artifacts/protocol_20261125'
SEED=20261125
REGION=dict(r_min=.150,r_max=.228,az_min_deg=-20.,az_max_deg=80.)   # generous; Teacher run decides
SPACING_M=.012
N_CANDIDATES=84
N_V,N_T=20,40
EXCLUDE=[dict(name='R5_validation',xy=[.15,.04],radius_m=.010)]
IMAGE_MARGIN_PX=16   # stricter than the collector's 8 px visibility check
IMAGE_WH=(640,480)


def save(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(d,indent=2,ensure_ascii=False));t.replace(p)


def in_region(x,y):
    r=math.hypot(x,y);a=math.degrees(math.atan2(y,x))
    if not (REGION['r_min']<=r<=REGION['r_max'] and REGION['az_min_deg']<=a<=REGION['az_max_deg']):return False
    return all(math.hypot(x-e['xy'][0],y-e['xy'][1])>=e['radius_m'] for e in EXCLUDE)


def poisson_disk(rng,spacing,tries=30):
    """Bridson sampling over the wedge's bounding box, keeping only in-region points."""
    lo=np.array([-.05,-.10]);hi=np.array([.24,.24]);cell=spacing/math.sqrt(2)
    shape=np.ceil((hi-lo)/cell).astype(int);grid=-np.ones(shape,int);pts=[];active=[]
    def ok(p):
        if not in_region(*p):return False
        i,j=((p-lo)/cell).astype(int)
        for a in range(max(i-2,0),min(i+3,shape[0])):
            for b in range(max(j-2,0),min(j+3,shape[1])):
                k=grid[a,b]
                if k>=0 and np.hypot(*(pts[k]-p))<spacing:return False
        return True
    def add(p):
        pts.append(p);active.append(len(pts)-1);i,j=((p-lo)/cell).astype(int);grid[i,j]=len(pts)-1
    while True:
        p=lo+rng.random(2)*(hi-lo)
        if ok(p):add(p);break
    while active:
        k=active[rng.integers(len(active))];found=False
        for _ in range(tries):
            r=spacing*(1+rng.random());t=2*math.pi*rng.random();q=pts[k]+r*np.array([math.cos(t),math.sin(t)])
            if np.all(q>=lo) and np.all(q<hi) and ok(q):add(q);found=True;break
        if not found:active.remove(k)
    return np.array(pts)


def plan():
    rng=np.random.default_rng(SEED);pts=poisson_disk(rng,SPACING_M);order=rng.permutation(len(pts))
    chosen=pts[order[:N_CANDIDATES]]
    cands=[dict(id='S0_control',xy=[.18,0.],kind='control')]+[dict(id=f'C{i:03d}',xy=[round(float(x),4),round(float(y),4)],kind='candidate') for i,(x,y) in enumerate(chosen)]
    data=dict(schema=1,seed=SEED,region=REGION,spacing_m=SPACING_M,poisson_population=int(len(pts)),n_candidates=len(cands)-1,exclude=EXCLUDE,
              image_margin_px=IMAGE_MARGIN_PX,split=dict(V=N_V,T=N_T),candidates=cands,
              source='workspace_teacher_20261123: visible & full_success for r 0.144-0.233 m, azimuth -14..79 deg')
    path=OUT/'candidates.json'
    if path.exists() and json.loads(path.read_text())!=data:raise RuntimeError('candidates.json differs from this code; keep it or use a new output directory')
    save(path,data);return data


def point(cid):
    """One Teacher episode in the current Gazebo (copied from workspace_teacher.point with our OUT)."""
    import rclpy,yaml
    from m1_collect import Collector
    from workspace_teacher import CompactRecorder
    class Probe(Collector):
        def make_recorder(self,path):return CompactRecorder(path,self.cfg)
    data=plan();p=next(c for c in data['candidates'] if c['id']==cid);path=OUT/'points'/cid
    if (path/'result.json').exists():return
    if path.exists():raise RuntimeError(f'Incomplete evidence retained at {path}; inspect before retrying')
    cfg=yaml.safe_load((ROOT/'configs/vla/m0.yaml').read_text());cfg['measurement_tolerance']=.005
    spec=yaml.safe_load((ROOT/'configs/vla/m1.yaml').read_text());spec['require_initial_visibility']=False;spec['scenes']={cid:dict(xy=p['xy'])}
    rclpy.init(args=[]);node=Probe(cfg,spec,OUT)
    try:
        node.wait(lambda:node.sim>0 and all(k in node.latest for k in ['joints','arm','gripper','rgb','models','urdf']),30)
        if node.count_publishers('/grasp_attach/events')==0:raise RuntimeError('attach event publisher missing')
        meta=node.prepare(path,cid,'protocol_teacher');meta.update(split='verification_only',purpose='P0 V/T candidate Teacher check',object_xy=p['xy'])
        error=None
        try:execution=node.child('demo_motion',['-p','pick_source:=gazebo','-p','pick:='+str(p['xy']),'-p','place:='+str(spec['place_xy'])],'teacher',timeout=120)
        except Exception as exc:execution=dict(ok=False,reason='teacher_execution_failed',detail=str(exc));error=str(exc)
        outcome=node.finish(path,meta,execution)
        log=(path/'teacher.log').read_text() if (path/'teacher.log').exists() else ''
        picked=bool(any(e['event']=='attach' for e in outcome['events']) and outcome['lift_hold_s']>=.5)
        status='full_success' if outcome['success'] else 'pick_lift_only' if picked else 'teacher_ik_failure' if 'cannot reach the ' in log else 'execution_failure' if error else 'grasp_failed'
        save(path/'result.json',dict(**p,status=status,full_success=outcome['success'],pick_lift_success=picked,evaluation=outcome,execution=execution,initial_visibility=meta['visibility'],collision_free_verified=False))
    except Exception as exc:
        save(OUT/'errors'/f'{cid}.json',dict(error=repr(exc)));raise
    finally:
        if node.recorder:node.recorder.close();node.recorder=None
        node.destroy_node();rclpy.shutdown()


def run(limit=None):
    data=plan();(OUT/'logs').mkdir(parents=True,exist_ok=True)
    sources=['experiments/vla/p_protocol.py','experiments/vla/workspace_teacher.py','experiments/vla/m1_collect.py','experiments/vla/b_sim_session.py','experiments/vla/launch_m0.sh',
             'configs/vla/m0.yaml','configs/vla/m1.yaml','configs/vla/camera.yaml','src/mycobot_280_gazebo/mycobot_280_gazebo/demo_motion.py']
    manifest={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in sources};mp=OUT/'source_hashes.json'
    if mp.exists() and json.loads(mp.read_text())!=manifest:raise RuntimeError('Sources changed since verification started; keep results and use a new output directory')
    save(mp,manifest);done=0;start=time.monotonic()
    for c in data['candidates']:
        res=OUT/'points'/c['id']/'result.json'
        if not res.exists():
            if limit is not None and done>=limit:break
            if shutil.disk_usage(OUT).free<2*1024**3:raise RuntimeError('Less than 2 GiB free; stopped')
            print(f"START {c['id']} {c['xy']}",flush=True)
            subprocess.run([sys.executable,'experiments/vla/b_sim_session.py','--log',str(OUT/'logs'/f"{c['id']}_gazebo.log"),
                            sys.executable,'experiments/vla/p_protocol.py','point',c['id']],cwd=ROOT,check=True)
            done+=1
        row=json.loads(res.read_text());print(f"RESULT {c['id']}: {row['status']} visible={row['initial_visibility']['visible']}",flush=True)
        if c['kind']=='control' and not row['full_success']:raise RuntimeError('S0 control failed; stop and inspect before the candidates')
    print(f'new runs {done}, {(time.monotonic()-start)/60:.1f} min',flush=True)


def eligible(row):
    v=row['initial_visibility'];b=v.get('bbox')
    if not v.get('visible') or b is None:return False,'not_visible'
    w,h=IMAGE_WH
    if min(b[0],b[1],w-1-b[2],h-1-b[3])<IMAGE_MARGIN_PX:return False,'near_image_edge'
    if not row['full_success']:return False,row['status']
    return True,'eligible'


def select():
    data=plan();rows=[];reasons={}
    for c in data['candidates']:
        if c['kind']!='candidate':continue
        f=OUT/'points'/c['id']/'result.json'
        if not f.exists():raise RuntimeError(f'{c["id"]} not verified yet; run the Teacher check first')
        r=json.loads(f.read_text());ok,why=eligible(r);reasons[why]=reasons.get(why,0)+1
        rows.append(dict(id=c['id'],xy=c['xy'],eligible=ok,reason=why,bbox=r['initial_visibility'].get('bbox')))
    good=[r for r in rows if r['eligible']]
    if len(good)<N_V+N_T:raise RuntimeError(f'only {len(good)} eligible (need {N_V+N_T}); widen candidates in a new directory and record it')
    order=np.random.default_rng(SEED+1).permutation(len(good))
    V=[dict(id=f'V{i:02d}',source=good[k]['id'],xy=good[k]['xy']) for i,k in enumerate(order[:N_V])]
    T=[dict(id=f'T{i:02d}',source=good[k]['id'],xy=good[k]['xy']) for i,k in enumerate(order[N_V:N_V+N_T])]
    unused=[good[k]['id'] for k in order[N_V+N_T:]]
    for name,s in [('V',V),('T',T)]:
        body=json.dumps(s,sort_keys=True).encode();save(OUT/f'{name}.json',dict(positions=s,sha256=hashlib.sha256(body).hexdigest(),
            use='model selection and stage gates' if name=='V' else 'final report only, after freezing model and settings'))
    summary=dict(population=data['poisson_population'],candidates=len(rows),reasons=reasons,eligible=len(good),V=len(V),T=len(T),unused_eligible=unused,rows=rows)
    save(OUT/'selection.json',summary);report(rows,V,T);print(json.dumps({k:summary[k] for k in ['population','candidates','reasons','eligible','V','T']},ensure_ascii=False))


def report(rows,V,T):
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    plt.rcParams['font.family']='Noto Sans CJK JP';fig,ax=plt.subplots(figsize=(8,8))
    t=np.radians(np.linspace(REGION['az_min_deg'],REGION['az_max_deg'],100))
    for r in [REGION['r_min'],REGION['r_max']]:ax.plot(100*r*np.cos(t),100*r*np.sin(t),'k--',lw=.8)
    bad=np.array([r['xy'] for r in rows if not r['eligible']])
    if len(bad):ax.scatter(bad[:,0]*100,bad[:,1]*100,marker='x',c='#ce3333',label=f'제외 {len(bad)}')
    for s,c,l in [(V,'#118eb3','Validation V'),(T,'#208147','Test T')]:
        a=np.array([p['xy'] for p in s]);ax.scatter(a[:,0]*100,a[:,1]*100,c=c,s=30,label=f'{l} {len(a)}')
    ax.scatter([18],[0],marker='*',c='k',s=120,label='S0');ax.set(xlabel='X (cm)',ylabel='Y (cm)',title='P0 평가 위치 (Teacher 검증 통과)');ax.set_aspect('equal');ax.grid(alpha=.3);ax.legend()
    fig.tight_layout();fig.savefig(OUT/'protocol_map.png',dpi=150)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['plan','point','run','select']);a.add_argument('id',nargs='?');a.add_argument('--limit',type=int);args=a.parse_args()
    if args.mode=='plan':d=plan();print(f"poisson population {d['poisson_population']}, candidates {d['n_candidates']} (+S0 control)")
    elif args.mode=='point':point(args.id)
    elif args.mode=='run':run(args.limit)
    else:select()
