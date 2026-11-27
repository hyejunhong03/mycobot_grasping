#!/usr/bin/env python3
"""Re-run the F-series B1/F0 full rollouts with only measurement_tolerance changed.

F-series ended every B1/F0 normal rollout in measured_state_range right after finger-cube
contact, with measured g at most ~1.0007. colcon_ws/csv logs show the same drive joint
routinely sits 1.3-3.6 mrad above its 0.15 rad URDF limit (no object included), i.e. the
default 1e-4 g (0.089 mrad) guard flags ordinary ODE soft-limit overshoot. This run keeps
checkpoints, executor, command limits and scene identical and widens only the measured-state
tolerance, so any change in outcome is attributable to that guard.

    python3 experiments/vla/b_sim_session.py --log <dir>/gazebo.log \
        python3 experiments/vla/tol_reeval.py --tolerance 0.005
"""
import argparse,json,sys
from pathlib import Path
import rclpy
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
import b_evaluate

F=ROOT/'experiments/vla/artifacts/f_series_20261118'

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tolerance',type=float,default=0.005)
    p.add_argument('--models',nargs='+',default=['B1','F0']);p.add_argument('--replicas',type=int,default=3)
    p.add_argument('--out',type=Path,default=ROOT/'experiments/vla/artifacts/tol_reeval_20261119')
    a=p.parse_args()
    paths={k:Path(v) for k,v in json.loads((F/'selection.json').read_text())['paths'].items() if k in a.models}
    original=b_evaluate.EvaluationCollector.__init__
    def patched(self,cfg,*rest):
        cfg=dict(cfg);cfg['measurement_tolerance']=a.tolerance  # the collector's self.cfg feeds both guards
        original(self,cfg,*rest)
    b_evaluate.EvaluationCollector.__init__=patched
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'override.json').write_text(json.dumps(dict(measurement_tolerance=a.tolerance,default=1e-4,checkpoints={k:str(v) for k,v in paths.items()},
        unchanged='checkpoints, executor, command limits, velocity/acceleration limits, scene, instruction'),indent=2))
    rclpy.init(args=[])
    try:b_evaluate.run(list(paths),a.replicas,True,output_root=a.out,checkpoints=paths)
    finally:rclpy.shutdown()
