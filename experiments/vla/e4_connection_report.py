"""Protocol freeze and pilot aggregation; no simulation calls."""
import argparse,hashlib,json,shutil
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];A=ROOT/'experiments/vla/artifacts';OUT=A/'e4_connection_20261125'
CONDITIONS=['S0','S1','G04_trained','U3_y_minus10','S2']
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False))


def preflight():
    ck=A/'e4_combined_20261124/models/E4_s43/step_24000.pt'
    assert sha(ck)==read(A/'e4_combined_20261124/evaluation/k16/E4_s43/integrity.json')['checkpoint_sha256']
    assert (OUT/'offline.json').exists(),'Run offline analysis first'
    import yaml
    reference=read(A/'e4_k8_20261125/evaluation/k8/E4_s43/S0/metadata.json')
    cfg=yaml.safe_load((ROOT/'configs/vla/m0.yaml').read_text());model=yaml.safe_load((ROOT/'configs/vla/m2.yaml').read_text())
    for k in ['arm','gripper']:
        cfg[k]['probe_velocity_rad_s']=model['rollout'][k+'_velocity_rad_s'];cfg[k]['probe_acceleration_rad_s2']=model['rollout'][k+'_acceleration_rad_s2']
    cfg['measurement_tolerance']=.005;cfg['timing']['execute_steps']=8
    assert cfg==reference['contract']
    assert yaml.safe_load((ROOT/'configs/vla/camera.yaml').read_text())==reference['camera']
    # Preserve the agreed offline gate. Do not spend a Gazebo sweep on a connector
    # which already rejects the normal saved trajectories it must preserve.
    offline=read(OUT/'offline.json')
    accepted=offline['summary']['C2']['originally_accepted']
    if accepted['feasible']!=accepted['total']:
        raise RuntimeError(f"Pilot blocked by offline baseline-preservation gate: C2 connects {accepted['feasible']}/{accepted['total']} originally accepted commands. See CONNECTION_EXPERIMENT.md; do not relax limits to bypass this gate.")
    files=['vla/chunk_connection.py','vla/contracts.py','vla/ros_executor.py','vla/ros_stream.py',
        'experiments/vla/m2_runtime.py','experiments/vla/gen_eval.py','experiments/vla/e4_connection_live.py',
        'experiments/vla/e4_connection_offline.py','experiments/vla/e4_connection_report.py','experiments/vla/run_e4_connection.sh',
        'configs/vla/m0.yaml','configs/vla/m2.yaml','configs/vla/m2_execution.yaml','configs/vla/camera.yaml',
        'src/mycobot_280_gazebo/config/mycobot_280_controllers.yaml',
        'src/mycobot_280_gazebo/urdf/mycobot_280_m5_adaptive_gripper_gazebo.urdf.xacro']
    manifest=dict(checkpoint_sha256=sha(ck),conditions=CONDITIONS,max_delay_s=.2,grid_s=.01,
        interpolation='constrained_cubic_hermite',terminal_velocity=0.,horizon=16,k=8,
        sources={f:sha(ROOT/f) for f in files})
    path=OUT/'protocol.json'
    if path.exists():assert read(path)==manifest,'Sources changed since protocol freeze'
    assert shutil.disk_usage(OUT).free>2.5*1024**3,'Need 2.5 GiB free; no data deleted'
    save(path,manifest);print('Preflight passed. Pilot only; full 21-condition evaluation is not enabled.')


def report():
    groups={}
    paths={'K16':A/'e4_combined_20261124/evaluation/k16/E4_s43',
           'K8':A/'e4_k8_20261125/evaluation/k8/E4_s43',
           **{m:OUT/f'evaluation/{m}/E4_s43' for m in ['C1','C2']}}
    for name,path in paths.items():
        rows=[]
        for cond in CONDITIONS:
            f=path/cond/'result.json'
            if not f.exists():continue
            r=read(f);m=read(f.parent/'metadata.json');ev=r['evaluation']
            assert r['execution']==m['execution'] and ev==read(f.parent/'evaluation/outcome.json')
            if name in ['C1','C2']:
                base=read(paths['K8']/cond/'metadata.json')
                assert m['contract']==base['contract'] and m['camera']==base['camera'] and m['checkpoint_sha256']==base['checkpoint_sha256']
                assert m['execution_config']['connection']==name
            commands=read(f.parent/'policy_commands.json')
            planned=[c['connection']['delay_s'] for c in commands if c.get('connection',{}).get('ok')]
            rows.append(dict(condition=cond,success=ev['success'],reason=r['execution'].get('reason'),
                attach=any(e['event']=='attach' for e in ev.get('events',[])),lift_hold_s=ev['lift_hold_s'],place_ok=ev['place_ok'],
                planned_delays_s=planned,submitted_chunks=sum('transaction_index' in c for c in commands)))
        groups[name]=dict(completed=len(rows),success=sum(r['success'] for r in rows),rows=rows)
    save(OUT/'pilot_comparison.json',groups)
    print(json.dumps({k:{'completed':v['completed'],'success':v['success']} for k,v in groups.items()},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['preflight','report']);a=p.parse_args()
    if a.mode=='preflight':preflight()
    else:report()
