#!/usr/bin/env python3
"""P0-5: modular baseline = frozen CLIP patch features -> ridge xy -> Teacher (IK) picks at the prediction.

Same training data as E4 (B1 6 + M3 40 episodes, first observation of each), same features ACT
receives (49x768 layer-12 patches, L2-normalised, black square pad, bicubic 224). The cube stays at
its true position; only the pick target given to demo_motion is the prediction. So this measures
"perception from the same data + a perfect planner/controller".

  fit      offline: ridge (lambda by leave-one-position-out), save model + LOPO error
  predict  offline: predict xy from the initial image already captured by the Teacher check
           (points/<source>/initial_rgb.png; the simulator is deterministic, so a rollout sees the
           same first frame) -> eval/<set>/modular/predictions.json
  point    Gazebo: one episode, cube at true xy, pick:=predicted xy
  run      one fresh Gazebo per position (resumable)

    python3 experiments/vla/modular_baseline.py fit
    python3 experiments/vla/modular_baseline.py predict --set V
    bash experiments/vla/run_p_eval.sh modular V

--data C (default, the 46 E4 episodes) or D100/D200 (+ first N D-collection episodes, P1). Non-C
models and results go to modular_<data>/ and eval/<set>/modular_<data>/.
"""
import argparse,json,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
from p_protocol import OUT as P,save
from p_eval import positions
A=ROOT/'experiments/vla/artifacts';M3=A/'m3_expand_20261123'
DC=A/'d_collect_20261125/cache'
def tag(data):return 'modular' if data=='C' else f'modular_{data}'
def model_path(data):return P/tag(data)/'ridge.npz'
LAMBDAS=[1e-3,1e-2,1e-1,1.,10.]


def train_data(data='C'):
    import torch
    p=torch.load(M3/'cache/C/features.pt',map_location='cpu',weights_only=True)
    prog=json.loads((M3/'progress.json').read_text());xy={e['name']:e['xy'] for e in prog['episodes']}
    xy.update({f'S{i}_{j:02d}':v for i,v in enumerate([[0.18,0],[0.175,0.01],[0.16,0.025]]) for j in range(2)})
    ids=np.array(p['episode_ids']);first=[int(np.flatnonzero(ids==e)[0]) for e in dict.fromkeys(ids)]
    E=ids[first];X=p['patch_features'][first].float().reshape(len(first),-1).numpy().astype(np.float64);Y=np.array([xy[e] for e in E],dtype=np.float64)
    if data!='C':
        n=int(data[1:]);d=torch.load(DC/'features.pt',map_location='cpu',weights_only=True,mmap=True);dids=np.array(d['episode_ids'])
        names=list(dict.fromkeys(d['episode_ids']))[:n];assert len(names)==n;dfirst=[int(np.flatnonzero(dids==e)[0]) for e in names]
        dxy={e['id']:e['xy'] for e in json.loads((A/'d_collect_20261125/progress.json').read_text())['episodes']}
        E=np.concatenate([E,names]);X=np.concatenate([X,d['patch_features'][dfirst].float().reshape(n,-1).numpy().astype(np.float64)])
        Y=np.concatenate([Y,np.array([dxy[e] for e in names],dtype=np.float64)])
    return E,X,Y


def ridge(X,y,lam):
    mu=X.mean(0);Xc=X-mu;ym=y.mean(0);a=np.linalg.solve(Xc@Xc.T+lam*np.eye(len(Xc)),y-ym)
    return mu,Xc.T@a,ym


def fit(data='C'):
    MODEL=model_path(data);E,X,Y=train_data(data);pos=np.array([f'{a*1000:.0f},{b*1000:.0f}' for a,b in Y]);res={}
    for lam in LAMBDAS:
        err=[]
        for g in sorted(set(pos)):
            tr=pos!=g;mu,W,ym=ridge(X[tr],Y[tr],lam);err.append(np.abs((X[~tr]-mu)@W+ym-Y[~tr]))
        e=np.concatenate(err)*1000;res[lam]=dict(mae_x_mm=float(e[:,0].mean()),mae_y_mm=float(e[:,1].mean()))
    lam=min(res,key=lambda k:res[k]['mae_x_mm']+res[k]['mae_y_mm']);mu,W,ym=ridge(X,Y,lam)
    MODEL.parent.mkdir(parents=True,exist_ok=True);np.savez(MODEL,mu=mu,W=W,ym=ym,lam=lam,episodes=E)
    save(MODEL.parent/'fit.json',dict(data=data,lambda_=lam,lopo=res,episodes=len(E),positions=len(set(pos)),
        train_xy_range=dict(x=[float(Y[:,0].min()),float(Y[:,0].max())],y=[float(Y[:,1].min()),float(Y[:,1].max())]),
        features='first-observation patch 49x768 flattened (ACT input), m3 cache C (+ D cache fp16)'))
    print(f'lambda {lam}; LOPO MAE x {res[lam]["mae_x_mm"]:.1f} y {res[lam]["mae_y_mm"]:.1f} mm ({len(E)} episodes)')


def features(paths):
    import cv2,torch,yaml
    from vla.models.clip_encoder import FrozenCLIP
    cfg=yaml.safe_load((ROOT/'configs/vla/m2.yaml').read_text());clip=FrozenCLIP(cfg['clip']).eval();out=[]
    for f in paths:
        rgb=cv2.cvtColor(cv2.imread(str(f)),cv2.COLOR_BGR2RGB);h,w=rgb.shape[:2];s=max(h,w);t,l=(s-h)//2,(s-w)//2   # same as vla/data/dataset.py
        rgb=cv2.resize(cv2.copyMakeBorder(rgb,t,s-h-t,l,s-w-l,cv2.BORDER_CONSTANT,value=(0,0,0)),(224,224),interpolation=cv2.INTER_CUBIC)
        with torch.no_grad():out.append(clip.images(torch.from_numpy(rgb.transpose(2,0,1)[None].copy()))['patch'][0].reshape(-1).double().numpy())
    return np.stack(out)


def predict(name,data='C'):
    MODEL=model_path(data);m=np.load(MODEL);pos=positions(name)
    # consistency check: the same pipeline on training episodes' saved initial image must reproduce the cache-based fit
    E,_,Y=train_data();chk=[i for i,e in enumerate(E) if (M3/'episodes'/e/'initial_rgb.png').exists()][:6]
    Z=features([M3/'episodes'/E[i]/'initial_rgb.png' for i in chk]);ck=np.abs((Z-m['mu'])@m['W']+m['ym']-Y[chk])*1000
    Xp=features([P/'points'/r['source']/'initial_rgb.png' for r in pos]);pred=(Xp-m['mu'])@m['W']+m['ym']
    rows=[dict(id=r['id'],source=r['source'],xy=r['xy'],pred_xy=[round(float(v),4) for v in p],error_mm=float(np.hypot(*(p-np.array(r['xy'])))*1000)) for r,p in zip(pos,pred)]
    e=np.array([r['error_mm'] for r in rows])
    save(P/'eval'/name/tag(data)/'predictions.json',dict(data=data,model=str(MODEL),lambda_=float(m['lam']),train_image_check_mae_mm=ck.mean(0).tolist(),
         error_mm=dict(median=float(np.median(e)),mean=float(e.mean()),max=float(e.max()),within_10mm=int((e<=10).sum())),rows=rows))
    print(f'train-image check MAE {ck.mean(0).round(2)} mm (fit residual; should be small)')
    print(f'{name}: prediction error median {np.median(e):.1f} mm, mean {e.mean():.1f}, max {e.max():.1f}, <=10 mm {(e<=10).sum()}/{len(e)}')


def point(name,rid,data='C',nudge=None,variant=None):
    import rclpy,yaml
    from m1_collect import Collector
    from workspace_teacher import CompactRecorder
    from p_nudge import NudgeMixin,target_xy
    class Probe(NudgeMixin,Collector):
        def make_recorder(self,path):return CompactRecorder(path,self.cfg)
    Probe.nudge=nudge
    # nudge runs reuse the first-frame predictions (made before the cube moves) and go to eval/<set>/<variant>/modular_<data>/
    base=P/'eval'/name/tag(data);root=base if variant is None else P/'eval'/name/variant/tag(data);root.mkdir(parents=True,exist_ok=True)
    pr=json.loads((base/'predictions.json').read_text());r=next(x for x in pr['rows'] if x['id']==rid)
    path=root/rid
    if (path/'result.json').exists():return
    if path.exists():raise RuntimeError(f'Incomplete evidence retained at {path}; inspect before retrying')
    cfg=yaml.safe_load((ROOT/'configs/vla/m0.yaml').read_text());cfg['measurement_tolerance']=.005
    spec=yaml.safe_load((ROOT/'configs/vla/m1.yaml').read_text());spec['require_initial_visibility']=False;spec['scenes']={rid:dict(xy=r['xy'])}
    rclpy.init(args=[]);node=Probe(cfg,spec,root)
    try:
        node.wait(lambda:node.sim>0 and all(k in node.latest for k in ['joints','arm','gripper','rgb','models','urdf']),30)
        if node.count_publishers('/grasp_attach/events')==0:raise RuntimeError('attach event publisher missing')
        meta=node.prepare(path,rid,'modular_baseline');meta.update(split=name,purpose='P0 modular baseline: CLIP patch ridge -> IK Teacher',object_xy=r['xy'],pick_xy=r['pred_xy'])
        error=None
        try:execution=node.child('demo_motion',['-p','pick_source:=gazebo','-p','pick:='+str(r['pred_xy']),'-p','place:='+str(spec['place_xy'])],'teacher',timeout=120)
        except Exception as exc:execution=dict(ok=False,reason='teacher_execution_failed',detail=str(exc));error=str(exc)
        outcome=node.finish(path,meta,execution)
        log=(path/'teacher.log').read_text() if (path/'teacher.log').exists() else ''
        picked=bool(any(e['event']=='attach' for e in outcome['events']) and outcome['lift_hold_s']>=.5)
        status='full_success' if outcome['success'] else 'pick_lift_only' if picked else 'ik_failure' if 'cannot reach the ' in log else 'execution_failure' if error else 'grasp_failed'
        row=dict(**r,model=tag(data),data=data,protocol_set=name,status=status,evaluation=outcome,execution=execution,initial_visibility=meta['visibility'],object_xy=r['xy'])
        if nudge:row.update(nudge=nudge,nudged_xy=target_xy(r['xy'],nudge['tangential_mm']))
        save(path/'result.json',row)
    finally:
        if node.recorder:node.recorder.close();node.recorder=None
        node.destroy_node();rclpy.shutdown()


def run(name,limit=None,data='C',extra=(),variant=None,ids=None):
    base=P/'eval'/name/tag(data);root=base if variant is None else P/'eval'/name/variant/tag(data)
    pr=json.loads((base/'predictions.json').read_text());(root/'logs').mkdir(parents=True,exist_ok=True);done=0;t=time.monotonic()
    for r in pr['rows']:
        if ids and r['id'] not in ids:continue
        res=root/r['id']/'result.json'
        if not res.exists():
            if limit is not None and done>=limit:break
            if shutil.disk_usage(root).free<2*1024**3:raise RuntimeError('Less than 2 GiB free; stopped')
            subprocess.run([sys.executable,'experiments/vla/b_sim_session.py','--log',str(root/'logs'/f"{r['id']}_gazebo.log"),
                            sys.executable,'experiments/vla/modular_baseline.py','point',r['id'],'--set',name,'--data',data,*extra],cwd=ROOT,check=True);done+=1
        row=json.loads(res.read_text());print(f"{tag(data).upper()} {r['id']} pred_err={r['error_mm']:.1f}mm {row['status']}",flush=True)
    print(f'new runs {done}, {(time.monotonic()-t)/60:.1f} min',flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['fit','predict','point','run']);a.add_argument('id',nargs='?')
    a.add_argument('--set',default='V',choices=['V','T']);a.add_argument('--limit',type=int);a.add_argument('--final-test',action='store_true')
    a.add_argument('--data',default='C',choices=['C','D100','D200'])
    a.add_argument('--nudge-mm',type=float,default=0.);a.add_argument('--nudge-start',type=float,default=1.5);a.add_argument('--nudge-duration',type=float,default=.5)
    a.add_argument('--variant',help='required with --nudge-mm: results go to eval/<set>/<variant>/modular_<data>/');a.add_argument('--ids',nargs='+');args=a.parse_args()
    nudge=None;extra=[]
    if args.nudge_mm:
        from p_nudge import spec
        assert args.variant and args.set!='T';nudge=spec(args.nudge_mm,args.nudge_start,args.nudge_duration)
        extra=['--nudge-mm',str(args.nudge_mm),'--nudge-start',str(args.nudge_start),'--nudge-duration',str(args.nudge_duration),'--variant',args.variant]
    if args.set=='T' and args.mode in ('predict','run') and not args.final_test:raise SystemExit('T is final-report only: add --final-test')
    if args.mode=='fit':fit(args.data)
    elif args.mode=='predict':predict(args.set,args.data)
    elif args.mode=='point':point(args.set,args.id,args.data,nudge,args.variant if nudge else None)
    else:run(args.set,args.limit,args.data,extra,args.variant if nudge else None,args.ids)
