#!/usr/bin/env python3
"""Full-azimuth workspace pilot. Plan/report are offline; one point owns a fresh Gazebo.
Success refers to existing attach-based Teacher, not collision-free physical grasp proof.
"""
import argparse,json,sys,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
OUT=ROOT/'experiments/vla/artifacts/workspace_teacher_20261123'
def save(p,d):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2,ensure_ascii=False));t.replace(p)
def plan():
 points={}
 def add(x,y,kind):
  if np.hypot(x,y)>.2958+1e-8 or (abs(x)<.06751 and abs(y)<.08751):return
  key=(round(float(x),5),round(float(y),5))
  if key not in points:points[key]=dict(xy=list(key),kind=kind)
 add(.18,0,'S0_control')
 for x,y in [(.15,-.015),(.15,.03),(.18,-.015),(.195,-.015),(.175,.01),(.16,.025),(.1775,.005),(.1675,.0175),(.18,-.01),(.19,0),(.15,.035)]:add(x,y,'E_position')
 for x in np.arange(-.28,.281,.04):
  for y in np.arange(-.28,.281,.04):add(float(x),float(y),'40mm_grid')
 for r in [.10,.255,.29]:
  for a in np.arange(0,360,15):add(r*np.cos(np.deg2rad(a)),r*np.sin(np.deg2rad(a)),f'ring_{r}')
 for i,v in enumerate(points.values()):v['id']=f'P{i:03d}'
 data=dict(schema=1,radius_m=.2958,grid_spacing_m=.04,initial_visibility_required=False,cube_size_m=.025,place_xy=[.05,.17],points=list(points.values()),scope='All azimuths including IK-unresolved rear sector; cube/base bounding box excluded. Not a continuous or collision-free workspace proof.')
 path=OUT/'plan.json'
 if path.exists() and json.loads(path.read_text())!=data:raise RuntimeError('Existing plan differs; use a new output directory')
 save(path,data);return data
class CompactRecorder:
 """Keep numeric controller traces, events and initial snapshots only; no bags/RGB stream."""
 def __init__(self,path,cfg):
  self.path=path;path.mkdir(parents=True,exist_ok=False);self.cfg=cfg;self.events=[];self.rows={k:[] for k in ['joints','arm','gripper']}
 def event(self,event,sim_s,**kw):self.events.append(dict(event=event,sim_s=float(sim_s),**kw))
 def consume(self,key,m,received):
  if key not in self.rows:return
  import time
  stamp=m.header.stamp.sec+m.header.stamp.nanosec*1e-9
  if key=='joints':
   v=dict(zip(m.name,m.position));g=self.cfg['gripper'];q=[v[n] for n in self.cfg['arm']['joints']]+[(v[g['joints'][0]]-g['closed_rad'])/(g['open_rad']-g['closed_rad'])]
  else:
   if list(m.joint_names)!=self.cfg[key]['joints']:raise RuntimeError('joint order mismatch')
   q=[*m.reference.positions,*m.feedback.positions]
  self.rows[key].append([stamp,received,time.monotonic(),*q])
 def close(self):
  np.savez_compressed(self.path/'signals.npz',**{k:np.asarray(v) for k,v in self.rows.items()});save(self.path/'episode_events.json',self.events)
  return dict(samples={k:len(v) for k,v in self.rows.items()},rgb_stream=False,rosbag=False)
def point(name):
 import rclpy,yaml
 from m1_collect import Collector
 class Probe(Collector):
  def make_recorder(self,path):return CompactRecorder(path,self.cfg)
 data=plan();p=next(p for p in data['points'] if p['id']==name);p=dict(p,xy=[float(v) for v in p['xy']]);path=OUT/'points'/name
 if (path/'result.json').exists():return
 if path.exists():raise RuntimeError(f'Incomplete evidence retained at {path}; inspect before retrying')
 cfg=yaml.safe_load((ROOT/'configs/vla/m0.yaml').read_text());cfg['measurement_tolerance']=.005
 spec=yaml.safe_load((ROOT/'configs/vla/m1.yaml').read_text());spec['require_initial_visibility']=False;spec['scenes']={name:dict(xy=p['xy'])}
 rclpy.init(args=[]);node=Probe(cfg,spec,OUT);meta=None
 try:
  node.wait(lambda:node.sim>0 and all(k in node.latest for k in ['joints','arm','gripper','rgb','models','urdf']),30)
  if node.count_publishers('/grasp_attach/events')==0:raise RuntimeError('attach event publisher missing')
  meta=node.prepare(path,name,'workspace_teacher')
  meta.update(split='verification_only',purpose='full-azimuth Teacher workspace pilot',object_xy=p['xy'])
  error=None
  try:execution=node.child('demo_motion',['-p','pick_source:=gazebo','-p','pick:='+str(p['xy']),'-p','place:='+str(spec['place_xy'])],'teacher',timeout=120)
  except Exception as exc:execution=dict(ok=False,reason='teacher_execution_failed',detail=str(exc));error=str(exc)
  outcome=node.finish(path,meta,execution)
  log=(path/'teacher.log').read_text() if (path/'teacher.log').exists() else ''
  picked=bool(any(e['event']=='attach' for e in outcome['events']) and outcome['lift_hold_s']>=.5)
  status='full_success' if outcome['success'] else 'pick_lift_only' if picked else 'teacher_ik_failure' if 'cannot reach the ' in log else 'execution_failure' if error else 'grasp_failed'
  save(path/'result.json',dict(**p,status=status,pick_lift_success=picked,full_success=outcome['success'],evaluation=outcome,execution=execution,initial_visibility=meta['visibility'],collision_free_verified=False))
 except Exception as exc:
  save(OUT/'errors'/f'{name}.json',dict(error=repr(exc)));raise
 finally:
  if node.recorder:node.recorder.close();node.recorder=None
  node.destroy_node();rclpy.shutdown()
def report():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.patches import Polygon,Rectangle
 d=plan();rows=[]
 for p in d['points']:
  f=OUT/'points'/p['id']/'result.json';rows.append(json.loads(f.read_text()) if f.exists() else dict(**p,status='untested'))
 counts={k:sum(r['status']==k for r in rows) for k in sorted({r['status'] for r in rows})};save(OUT/'summary.json',dict(counts=counts,total=len(rows),tested=sum(r['status']!='untested' for r in rows),points=rows,scope=d['scope']))
 plt.rcParams['font.family']='Noto Sans CJK JP';fig,ax=plt.subplots(figsize=(10,9))
 colors={'untested':('#bcbcbc','미검증'),'full_success':('#208147','집기·들기·놓기 성공'),'pick_lift_only':('#118eb3','집기·들기 성공 / 전체 작업 실패'),'teacher_ik_failure':('#8f5aba','Teacher IK 실패 (불가능 판정 아님)'),'execution_failure':('#dc8a22','실행 실패'),'grasp_failed':('#ce3333','파지·들기 실패')}
 for k,(color,label) in colors.items():
  a=np.array([r['xy'] for r in rows if r['status']==k])
  if len(a):ax.scatter(a[:,0]*100,a[:,1]*100,c=color,s=23,label=f'{label}: {len(a)}',zorder=4)
 t=np.linspace(0,2*np.pi,361)
 for rad,c in [(.2958,'#da8521'),(.2538,'#008d92')]:ax.plot(rad*100*np.cos(t),rad*100*np.sin(t),'--',c=c,alpha=.65)
 camera=ROOT/'experiments/vla/artifacts/reach_envelope_20261123/camera_footprint.json'
 if camera.exists():ax.add_patch(Polygon(np.array(json.loads(camera.read_text())['corners_world_m'])[:,:2]*100,facecolor='#6599ff',alpha=.12,label='초기 카메라 시야 (검증 범위 제한 없음)'))
 ax.add_patch(Rectangle((-6.751,-8.751),13.502,17.502,facecolor='gray',alpha=.25,hatch='//',label='베이스·큐브 배치 제외'))
 ax.set(xlim=(-34,34),ylim=(-34,34),xlabel='World X (cm)',ylabel='World Y (cm)',title='전체 방향 Teacher 파지 검증 — 위치별 실행 결과');ax.set_aspect('equal');ax.grid(alpha=.2);ax.legend(loc='upper left',fontsize=8)
 fig.text(.5,.02,'점 사이 영역은 미검증입니다. attach 기반 환경이며, 충돌 없는 물리 파지를 보장하지 않습니다.\n점선은 이전 기구학 경계의 참고 원입니다. 뒤쪽 미확정 구간도 이번 검증에 포함합니다.',ha='center',fontsize=10)
 fig.tight_layout(rect=(0,.065,1,1));fig.savefig(OUT/'workspace_map.png',dpi=160);print(json.dumps(counts),flush=True)
def run(limit=None):
 import subprocess,shutil,time
 data=plan();(OUT/'points').mkdir(exist_ok=True);(OUT/'logs').mkdir(exist_ok=True)
 sources=['experiments/vla/workspace_teacher.py','experiments/vla/m1_collect.py','experiments/vla/b_sim_session.py','experiments/vla/launch_m0.sh','configs/vla/m0.yaml','configs/vla/m1.yaml','configs/vla/camera.yaml','src/mycobot_280_gazebo/mycobot_280_gazebo/demo_motion.py','src/mycobot_280_gazebo/urdf/mycobot_280_m5_adaptive_gripper_gazebo.urdf.xacro']
 manifest={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in sources}
 manifest_path=OUT/'source_hashes.json'
 if manifest_path.exists() and json.loads(manifest_path.read_text())!=manifest:raise RuntimeError('Source changed since validation started; retain old results and use a new output directory')
 save(manifest_path,manifest)
 completed=0;start=time.monotonic()
 try:
  for p in data['points']:
   result=OUT/'points'/p['id']/'result.json'
   if not result.exists():
    if limit is not None and completed>=limit:break
    if shutil.disk_usage(OUT).free<2*1024**3:raise RuntimeError('Less than 2GiB disk free; stopped without deleting evidence')
    print(f"START {p['id']} {p['xy']}",flush=True)
    subprocess.run([sys.executable,'experiments/vla/b_sim_session.py','--log',str(OUT/'logs'/f"{p['id']}_gazebo.log"),sys.executable,'experiments/vla/workspace_teacher.py','point',p['id']],cwd=ROOT,check=True)
    completed+=1
   row=json.loads(result.read_text())
   print(f"RESULT {p['id']}: {row['status']}",flush=True)
   if p['kind']=='S0_control' and not row['full_success']:raise RuntimeError('S0 control failed; stopped before workspace sweep. Inspect P000 evidence.')
   if completed and completed%10==0:report()
 finally:
  report();print(f'New runs: {completed}; elapsed wall minutes: {(time.monotonic()-start)/60:.1f}',flush=True)

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('mode',choices=['plan','point','report','run']);a.add_argument('id',nargs='?');a.add_argument('--limit',type=int);args=a.parse_args()
 if args.mode=='plan':print(len(plan()['points']))
 elif args.mode=='point':point(args.id)
 elif args.mode=='run':run(args.limit)
 else:report()
