#!/usr/bin/env python3
"""Retry precisely the 25 original elevated-place planning failures; preserve originals."""
import argparse,hashlib,json,subprocess,sys,shutil
from pathlib import Path
import workspace_teacher as w
BASE=w.OUT;OUT=BASE.parent/'workspace_place_retry_20261124';ROOT=w.ROOT

def selected_plan():
 import re
 baseline=json.loads((BASE/'plan.json').read_text());points=[]
 for p in baseline['points']:
  f=BASE/'points'/p['id'];r=json.loads((f/'result.json').read_text())
  if r['status']=='teacher_ik_failure' and re.search(r'cannot reach the place pose', (f/'teacher.log').read_text()):points.append(p)
 assert len(points)==25,f'Expected 25 baseline place failures, got {len(points)}'
 data=dict(baseline,points=points,scope='Only 25 baseline place-IK failures. Opt-in alternative seeds only for elevated place; no full collision certification.',baseline=str(BASE))
 dest=OUT/'plan.json'
 if dest.exists() and json.loads(dest.read_text())!=data:raise RuntimeError('Retry plan changed')
 w.save(dest,data);return data

def configure():
 w.OUT=OUT;w.plan=selected_plan
 from m1_collect import Collector
 child=Collector.child
 def redirected(self,module,args,label,timeout=90):
  return child(self,'place_retry_teacher' if module=='demo_motion' else module,args,label,timeout)
 Collector.child=redirected

def run(limit=None):
 data=selected_plan();(OUT/'points').mkdir(parents=True,exist_ok=True);(OUT/'logs').mkdir(exist_ok=True)
 files=list(json.loads((BASE/'source_hashes.json').read_text()))+['experiments/vla/workspace_place_retry.py','src/mycobot_280_gazebo/mycobot_280_gazebo/place_retry_teacher.py']
 manifest={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files}
 # Refuse to mix a changed original Teacher/config with the baseline evidence.
 for f,h in json.loads((BASE/'source_hashes.json').read_text()).items():
  if manifest[f]!=h:raise RuntimeError('Baseline source changed: '+f)
 dest=OUT/'source_hashes.json'
 if dest.exists() and json.loads(dest.read_text())!=manifest:raise RuntimeError('Retry source changed since start')
 w.save(dest,manifest);done=0
 try:
  for p in data['points']:
   if (OUT/'points'/p['id']/'result.json').exists():continue
   if limit is not None and done>=limit:break
   if shutil.disk_usage(OUT).free<2*1024**3:raise RuntimeError('Less than 2GiB free')
   print('RETRY',p['id'],p['xy'],flush=True)
   subprocess.run([sys.executable,'experiments/vla/b_sim_session.py','--log',str(OUT/'logs'/f"{p['id']}_gazebo.log"),sys.executable,__file__,'point',p['id']],cwd=ROOT,check=True)
   done+=1;w.report()
 finally:w.report()

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('mode',choices=['plan','point','run','report']);a.add_argument('id',nargs='?');a.add_argument('--limit',type=int);args=a.parse_args();configure()
 if args.mode=='plan':print([p['id'] for p in selected_plan()['points']])
 elif args.mode=='point':w.point(args.id)
 elif args.mode=='report':w.report()
 else:run(args.limit)
