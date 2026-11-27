"""Matched S0 evaluation; unchanged gripper contract. No W2 or retraining."""
import json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import rclpy
from b_evaluate import run
from m2_d5_analyze import sha
BASE=ROOT/'experiments/vla/artifacts/w1_series_20261118';SOURCE=ROOT/'experiments/vla/artifacts/b_series_20261118'
paths={'B1':SOURCE/'models/B1/best.pt','F0':ROOT/'experiments/vla/artifacts/f_series_20261118/models/F0/step_2000.pt','W1':BASE/'model/best.pt'}
if __name__=='__main__':
    comparison=json.loads((BASE/'comparison.json').read_text())
    for name,path in paths.items():assert sha(path)==comparison['models'][name]['checkpoint_sha256']
    link=BASE/'rephased_m1'
    if not link.exists():link.symlink_to(SOURCE/'rephased_m1',target_is_directory=True)
    rclpy.init(args=[])
    try:
        for name,path in paths.items():
            out=BASE/'evaluation'/name
            if out.exists():
                integrity=out/'integrity.json'
                if integrity.exists():
                    d=json.loads(integrity.read_text());assert d['completed'] and d['checkpoint_sha256']==sha(path) and d['clip_before']==d['clip_after']
                    print('SKIP completed',name,flush=True);continue
                archive=BASE/'interrupted';archive.mkdir(exist_ok=True);out.rename(archive/(name+'_'+str(time.time_ns())))
            run([name],3,True,output_root=BASE/'evaluation',checkpoints=paths)
    finally:rclpy.shutdown()
    import b_analyze
    b_analyze.BASE=BASE;b_analyze.trajectories()
    (BASE/'evaluation_complete.json').write_text(json.dumps(dict(completed=True,normal_S0_per_model=3,heldout_initial_q5_plus005_per_model=1,gripper_limits_unchanged=True)))
    print('W1 CLOSED LOOP COMPLETE',flush=True)
