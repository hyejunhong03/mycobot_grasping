"""Fixed E4_s43 checkpoint: K8 vs existing K16, identical H16 and safety contract."""
import argparse,copy,hashlib,json,shutil
from collections import Counter
from pathlib import Path
import numpy as np
import yaml
from e_bias_analysis import grasp_point
ROOT=Path(__file__).resolve().parents[2];A=ROOT/'experiments/vla/artifacts'
OUT=A/'e4_k8_20261125';MODEL='E4_s43';TRAIN=A/'e4_combined_20261124'
BASE=TRAIN/'evaluation/k16'/MODEL;NEW=OUT/'evaluation/k8'/MODEL;CK=TRAIN/'models'/MODEL/'step_24000.pt'
def read(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def save(p,data):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False));tmp.replace(p)
def preflight():
 integrity=read(BASE/'integrity.json');digest=sha(CK)
 assert integrity['completed'] and len(integrity['conditions'])==21
 assert digest==integrity['checkpoint_sha256']==read(TRAIN/'models'/MODEL/'complete.json')['checkpoint_sha256']
 ref=read(BASE/'S0/metadata.json');robot=yaml.safe_load((ROOT/'configs/vla/m0.yaml').read_text());cfg=yaml.safe_load((ROOT/'configs/vla/m2.yaml').read_text())
 for joint in ['arm','gripper']:
  robot[joint]['probe_velocity_rad_s']=cfg['rollout'][joint+'_velocity_rad_s'];robot[joint]['probe_acceleration_rad_s2']=cfg['rollout'][joint+'_acceleration_rad_s2']
 robot['measurement_tolerance']=.005;robot['timing']['execute_steps']=16
 assert robot==ref['contract'],'Runtime robot configuration differs from K16'
 execution=yaml.safe_load((ROOT/'configs/vla/m2_execution.yaml').read_text());execution['mode']='complete_chunk'
 assert execution==ref['execution_config']
 assert yaml.safe_load((ROOT/'configs/vla/camera.yaml').read_text())==ref['camera']
 paths=['experiments/vla/gen_eval.py','experiments/vla/m2_runtime.py','experiments/vla/e4_k8_compare.py','vla/ros_executor.py','vla/contracts.py','experiments/vla/launch_m0.sh','src/mycobot_280_gazebo/launch/gazebo.launch.py','src/mycobot_280_gazebo/urdf/mycobot_280_m5_adaptive_gripper_gazebo.urdf.xacro','configs/vla/m0.yaml','configs/vla/m2.yaml','configs/vla/m2_execution.yaml','configs/vla/camera.yaml','configs/vla/m1.yaml']
 manifest=dict(checkpoint_sha256=digest,baseline=str(BASE),execute_steps=8,horizon=16,conditions=integrity['conditions'],sources={f:sha(ROOT/f) for f in paths})
 dest=OUT/'protocol.json'
 if dest.exists():assert read(dest)==manifest,'K8 experiment sources changed since start'
 save(dest,manifest)
 remaining=21-len(list(NEW.glob('*/result.json')))
 required=(1+remaining*.15)*1024**3
 if shutil.disk_usage(OUT).free<required:raise RuntimeError(f'Free at least {required/1024**3:.1f} GiB for remaining evaluation; no files deleted')
 print(f'Preflight passed: fixed checkpoint, H16, K8; {remaining} conditions remaining',flush=True)
def compare_contracts(a,b):
 expected=copy.deepcopy(a);assert expected['timing']['horizon']==16 and expected['timing']['execute_steps']==16
 expected['timing']['execute_steps']=8
 if expected!=b:raise ValueError('K8 contract differs beyond execute_steps')
def report():
 protocol=read(OUT/'protocol.json') if (OUT/'protocol.json').exists() else {'conditions':read(BASE/'integrity.json')['conditions'],'checkpoint_sha256':read(BASE/'integrity.json')['checkpoint_sha256']}
 off=read(A/'e_series_20261123/bias_analysis.json')['teacher_grasp_offset_mm'];groups={};pending=[]
 for label,folder in [('K16',BASE),('K8',NEW)]:
  rows=[];poses=[]
  for cond in protocol['conditions']:
   path=folder/cond
   if not (path/'result.json').exists():
    if label=='K8':pending.append(cond)
    continue
   r=read(path/'result.json');m=read(path/'metadata.json');baseline=read(BASE/cond/'metadata.json')
   assert m['checkpoint_sha256']==protocol['checkpoint_sha256'] and r['execution']==m['execution'] and r['evaluation']==read(path/'evaluation/outcome.json')
   if label=='K8':
    compare_contracts(baseline['contract'],m['contract']);assert baseline['execution_config']==m['execution_config'] and baseline['camera']==m['camera']
    br=read(BASE/cond/'result.json');assert r['object_xy']==br['object_xy'] and r['perturbation']==br['perturbation']
   ev=r['evaluation'];row=dict(condition=cond,perturbation=r['perturbation'],success=ev['success'],reason=r['execution'].get('reason'),attach=any(e['event']=='attach' for e in ev.get('events',[])),chunks=r['execution'].get('chunks'),initial_arm_delta_from_K16_rad=float(np.max(np.abs(np.array(m['initial_qg'][:6])-baseline['initial_qg'][:6]))))
   if r['perturbation'] is None:
    rad,tan,at=grasp_point(path,r['object_xy'],ev.get('events',[]));row['grasp']=dict(radial_mm=rad-off[0],tangential_mm=tan-off[1],at=at);poses.append(m['initial_qg'][:6])
   rows.append(row)
  position=[r for r in rows if r['perturbation'] is None];perturb=[r for r in rows if r['perturbation'] is not None]
  metrics=dict(completed=len(rows),position_success=sum(r['success'] for r in position),position_tested=len(position),perturb_success=sum(r['success'] for r in perturb),perturb_tested=len(perturb),failure_reasons=dict(Counter(r['reason'] or 'task_failure' for r in rows if not r['success'])))
  if position:
   gs=[r['grasp'] for r in position];metrics.update(tangential_bias_mm=float(np.mean([g['tangential_mm'] for g in gs])),tangential_mae_mm=float(np.mean([abs(g['tangential_mm']) for g in gs])),radial_mae_mm=float(np.mean([abs(g['radial_mm']) for g in gs])),horizontal_error_mean_mm=float(np.mean([np.hypot(g['radial_mm'],g['tangential_mm']) for g in gs])))
  groups[label]=dict(metrics=metrics,rows=rows)
 transitions=[];previous={r['condition']:r for r in groups['K16']['rows']}
 for r in groups['K8']['rows']:
  old=previous[r['condition']]
  if old['success']!=r['success']:transitions.append(dict(condition=r['condition'],K16=old['success'],K8=r['success'],reason_K8=r['reason']))
 save(OUT/'comparison.json',dict(groups=groups,pending=pending,changed_outcomes=transitions,complete=not pending,caveat='One rollout per condition, seed43 pilot only. Failure reasons are stop conditions, not proven physical causes. Grasp metric uses existing gripper_base offset definition.'))
 print(json.dumps({k:v['metrics'] for k,v in groups.items()},indent=2));print('Pending:',len(pending))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['preflight','report']);args=p.parse_args()
 if args.mode=='preflight':preflight()
 else:report()
