"""One local command, isolated variants, bounded failures, resumable manifest."""
import os,sys,json,subprocess,hashlib
from pathlib import Path
import yaml
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'experiments/vla/artifacts/p3_bundle_20261119';BASE.mkdir(exist_ok=True)
config=yaml.safe_load((ROOT/'configs/vla/p3_bundle.yaml').read_text());manifest=BASE/'status.json';status=json.loads(manifest.read_text()) if manifest.exists() else {}
# Reuse completed A as historical evidence, not a new paired baseline.
A=ROOT/'experiments/vla/artifacts/gripper_physics_20261119'
for mode in ['true','false']:
 assert json.loads((A/f'P3A_{mode}/complete.json').read_text())['completed']
status['A']=dict(status='reused_existing',sources={str(A/f'P3A_{m}/protocol.json'):hashlib.sha256((A/f'P3A_{m}/protocol.json').read_bytes()).hexdigest() for m in ['true','false']})
for name,spec in config['variants'].items():
 if name in status:continue
 if name!='baseline' and status.get('baseline',{}).get('status')!='evaluated':
  status[name]=dict(status='skipped_baseline_failed');manifest.write_text(json.dumps(status,indent=2));continue
 out=BASE/name
 if out.exists():raise RuntimeError(f'Unrecorded partial output {out}; preserve and inspect before resuming')
 env=dict(os.environ,P3_VARIANT=name,P3_LAUNCH_ARGS=json.dumps(spec['args']))
 print('START',name,spec,flush=True)
 with (BASE/f'{name}.log').open('w') as f:
  result=subprocess.run([sys.executable,'experiments/vla/p3_bundle_session.py','--log',str(BASE/f'gazebo_{name}.log'),sys.executable,'experiments/vla/gripper_p3_bundle_trial.py'],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
 done=out/'complete.json';status[name]=json.loads(done.read_text()) if result.returncode==0 and done.exists() else dict(status='execution_or_setup_failed',exit_code=result.returncode)
 manifest.write_text(json.dumps(status,indent=2));print('FINISH',name,status[name],flush=True)
# Compact combined summary including failed preflights, never count them as successes.
rows=[]
for p in BASE.glob('*/*/diagnostic_result.json'):
 r=json.loads(p.read_text());rows.append(dict(variant=p.parent.parent.name,case=p.parent.name,reason=r['reason'],fault=r['fault'],duration_s=r['end']-r['ready']))
(BASE/'summary.json').write_text(json.dumps(dict(status=status,rollouts=rows),indent=2));print('BUNDLE FINISHED; inspect status.json and summary.json',flush=True)
