"""Fresh B/D run; preserve old failures and report both variants together."""
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'experiments/vla/artifacts'/('p3_bd_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
BASE.mkdir(exist_ok=False)
status={}
variants={'B':['gripper_control:=position_pid'], 'D':['diagnostic_gripper_mimic:=true']}
for name,args in variants.items():
    env=dict(os.environ,P3_VARIANT=name,P3_LAUNCH_ARGS=json.dumps(args),P3_OUTPUT_ROOT=str(BASE),P3_MIMIC_INTERFACES='true' if name=='D' else 'false')
    print(f'Running {name}; logs: {BASE}',flush=True)
    with (BASE/f'{name}.log').open('w') as log:
        result=subprocess.run([sys.executable,'experiments/vla/p3_bundle_session.py','--log',str(BASE/f'gazebo_{name}.log'),sys.executable,'experiments/vla/gripper_p3_bundle_trial.py'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    complete=BASE/name/'complete.json'
    status[name]=json.loads(complete.read_text()) if result.returncode==0 and complete.exists() else dict(status='execution_or_setup_failed',exit_code=result.returncode)
    (BASE/'status.json').write_text(json.dumps(status,indent=2)+'\n')
rows=[]
for p in sorted(BASE.glob('*/*/diagnostic_result.json')):
    r=json.loads(p.read_text());rows.append(dict(variant=p.parent.parent.name,case=p.parent.name,reason=r['reason'],fault=r['fault']))
summary=dict(status=status,rollouts=rows,baseline='p3_bundle_20261119/baseline',scope='Single pilot, setup/preflight failures are not grasp failures')
(BASE/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print('\nB + D combined result:\n'+json.dumps(summary,ensure_ascii=False,indent=2))
print(f'Artifacts: {BASE}')
