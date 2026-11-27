"""C3 protocol and pilot report. Rejections remain rejections in live execution."""
import argparse,hashlib,json,shutil
from pathlib import Path
import numpy as np
import yaml
ROOT=Path(__file__).resolve().parents[2];A=ROOT/'experiments/vla/artifacts';OUT=A/'e4_c3_20261125'
CONDITIONS=['S0','S1','G04_trained','U3_y_minus10','S2']
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False))


def preflight():
    offline=read(OUT/'offline.json');controller=read(OUT/'controller_check.json')
    for f,digest in offline['sources'].items():assert sha(ROOT/f)==digest, f'Offline audit stale: {f}'
    assert controller['passed'] and controller['offline_sha256']==sha(OUT/'offline.json')
    assert controller['controller_sha256']==sha(Path('/opt/ros/humble/lib/libjoint_trajectory_controller.so'))
    assert offline['summary']['all']['total']==687 and offline['summary']['all']['feasible']>0
    reference=read(A/'e4_k8_20261125/evaluation/k8/E4_s43/S0/metadata.json')
    cfg=yaml.safe_load((ROOT/'configs/vla/m0.yaml').read_text());model=yaml.safe_load((ROOT/'configs/vla/m2.yaml').read_text())
    for k in ['arm','gripper']:
        cfg[k]['probe_velocity_rad_s']=model['rollout'][k+'_velocity_rad_s'];cfg[k]['probe_acceleration_rad_s2']=model['rollout'][k+'_acceleration_rad_s2']
    cfg['measurement_tolerance']=.005;cfg['timing']['execute_steps']=8
    assert cfg==reference['contract']
    assert yaml.safe_load((ROOT/'configs/vla/camera.yaml').read_text())==reference['camera']
    checkpoint=A/'e4_combined_20261124/models/E4_s43/step_24000.pt'
    assert sha(checkpoint)==reference['checkpoint_sha256']
    sources=['vla/chunk_connection_c3.py','vla/chunk_connection.py','vla/contracts.py','vla/ros_executor.py',
        'experiments/vla/m2_runtime.py','experiments/vla/gen_eval.py','experiments/vla/e4_connection_live.py',
        'experiments/vla/e4_c3_report.py','experiments/vla/run_e4_c3.sh',
        'configs/vla/m0.yaml','configs/vla/m2.yaml','configs/vla/m2_execution.yaml','configs/vla/camera.yaml',
        'src/mycobot_280_gazebo/config/mycobot_280_controllers.yaml',
        'src/mycobot_280_gazebo/urdf/mycobot_280_m5_adaptive_gripper_gazebo.urdf.xacro']
    protocol=dict(checkpoint_sha256=sha(checkpoint),sources={f:sha(ROOT/f) for f in sources},
        conditions=CONDITIONS,max_delay_s=.2,grid_s=.01,bridge_max_interval_s=.02,
        recovery='measured-tolerance only, monotone inward, strict bounds by first internal knot; outward rejected',
        offline_sha256=sha(OUT/'offline.json'),gate='Every live command must pass all checks; offline preservation is a metric, not a 100% requirement for this diagnostic pilot')
    dest=OUT/'protocol.json'
    if dest.exists():assert read(dest)==protocol,'C3 experiment changed since first run'
    assert shutil.disk_usage(OUT).free>1.5*1024**3,'Need 1.5 GiB free; no files deleted'
    save(dest,protocol)
    print('C3 pilot preflight passed. Unconnectable states are rejected, never forwarded. Normal preservation:',offline['summary']['originally_accepted'])


def report():
    roots={'K16':A/'e4_combined_20261124/evaluation/k16/E4_s43',
        'K8':A/'e4_k8_20261125/evaluation/k8/E4_s43','C3':OUT/'evaluation/C3/E4_s43'}
    result={}
    for name,root in roots.items():
        rows=[]
        for cond in CONDITIONS:
            path=root/cond
            if not (path/'result.json').exists():continue
            r=read(path/'result.json');m=read(path/'metadata.json');ev=r['evaluation']
            assert m['execution']==r['execution'] and ev==read(path/'evaluation/outcome.json')
            if name=='C3':
                base=read(roots['K8']/cond/'metadata.json')
                assert m['contract']==base['contract'] and m['camera']==base['camera'] and m['checkpoint_sha256']==base['checkpoint_sha256']
                assert m['execution_config']['connection']=='C3'
            commands=read(path/'policy_commands.json');delays=[c['connection']['delay_s'] for c in commands if c.get('connection',{}).get('ok')]
            rows.append(dict(condition=cond,success=ev['success'],reason=r['execution'].get('reason'),
                attach=any(e['event']=='attach' for e in ev.get('events',[])),lift_hold_s=ev['lift_hold_s'],place_ok=ev['place_ok'],
                submitted_chunks=sum('transaction_index' in c for c in commands),planned_delays_s=delays,
                planning_wall_s=[c['connection_planning_wall_s'] for c in commands if 'connection_planning_wall_s' in c]))
        result[name]=dict(completed=len(rows),success=sum(r['success'] for r in rows),rows=rows)
    save(OUT/'pilot_comparison.json',result)
    print(json.dumps({k:dict(completed=v['completed'],success=v['success']) for k,v in result.items()},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['preflight','report']);a=p.parse_args()
    if a.mode=='preflight':preflight()
    else:report()
