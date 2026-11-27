#!/usr/bin/env python3
import json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'experiments/vla/artifacts/r_series_20261118';SOURCE=ROOT/'experiments/vla/artifacts/b_series_20261118'
if __name__=='__main__':
    deadline=time.monotonic()+1800
    while True:
        decision=BASE/'R3_decision.json'
        if decision.exists():
            d=json.loads(decision.read_text())
            if not d['passed'] or (BASE/'models/R3/result.json').exists():break
        if 'Traceback' in (BASE/'training.log').read_text():raise RuntimeError('Training failed')
        if time.monotonic()>deadline:raise TimeoutError('Training wait')
        time.sleep(2)
    link=BASE/'rephased_m1'
    if not link.exists():os.symlink(SOURCE/'rephased_m1',link,target_is_directory=True)
    with (BASE/'evaluation.log').open('w') as f:
        subprocess.run([sys.executable,'experiments/vla/b_sim_session.py','--log',str(BASE/'gazebo.log'),'python3','experiments/vla/r_evaluate.py'],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    with (BASE/'analysis.log').open('w') as f:subprocess.run([sys.executable,'experiments/vla/r_analyze.py'],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    (BASE/'pipeline_complete.json').write_text(json.dumps(dict(completed=True,R3_executed=d['passed'])))
    print('PIPELINE COMPLETE',flush=True)
