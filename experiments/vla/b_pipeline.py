#!/usr/bin/env python3
"""Sequential training/evaluation; waits for the separately owned recovery session."""
import json,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'experiments/vla/artifacts/b_series_20261118'
def run(args,log):
    print('START '+log,flush=True)
    with (BASE/log).open('w') as f:subprocess.run([sys.executable,*args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    print('DONE '+log,flush=True)
if __name__=='__main__':
    deadline=time.monotonic()+2400
    while True:
        path=BASE/'recovery/collection.json'
        if path.exists() and json.loads(path.read_text())['successful']==24:break
        if 'Traceback' in (BASE/'recovery.log').read_text():raise RuntimeError('Recovery collection failed; inspect artifacts')
        if time.monotonic()>deadline:raise TimeoutError('Recovery collection')
        time.sleep(2)
    # Training runs give the previous simulator owner time to finish its shutdown.
    run(['experiments/vla/b_train.py','B2','B3'],'train_B2_B3.log')
    run(['experiments/vla/b_sim_session.py','--log',str(BASE/'evaluation_gazebo.log'),'python3','experiments/vla/b_evaluate.py','B0','B1','B2','B3','--video'],'evaluation.log')
    run(['experiments/vla/b_analyze.py','--first','B0','B1','B2','B3','--trajectories'],'analysis_factorial.log')
    run(['experiments/vla/b_train.py','N_floor','N_joint','N_hybrid'],'train_norm.log')
    run(['experiments/vla/b_sim_session.py','--log',str(BASE/'norm_gazebo.log'),'python3','experiments/vla/b_evaluate.py','N_floor','N_joint','N_hybrid','--replicas','1'],'evaluation_norm.log')
    run(['experiments/vla/b_analyze.py','--first','B0','B1','B2','B3','N_floor','N_joint','N_hybrid','--trajectories'],'analysis_all.log')
    (BASE/'pipeline_complete.json').write_text(json.dumps(dict(completed=True)))
