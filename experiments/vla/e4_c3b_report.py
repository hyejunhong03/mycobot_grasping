"""C3b readiness gate, installed-controller check and first-submission report."""
import argparse,hashlib,json,shutil,subprocess
from collections import Counter
from pathlib import Path
import numpy as np
import yaml
ROOT=Path(__file__).resolve().parents[2];A=ROOT/'experiments/vla/artifacts';OUT=A/'e4_c3b_20261125'
VARIANT='C3b'
CONDITIONS=['S0','S1','G04_trained','U3_y_minus10','S2']
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False))


def controller_check():
    import sys
    sys.path.insert(0,str(ROOT))
    from vla.chunk_connection_c3 import physical
    from scipy.interpolate import CubicHermiteSpline
    data=read(OUT/'fresh_readiness.json')
    if data['summary']['ready']==0:
        reasons=dict(Counter(r.get('reason','unspecified') for r in data['rows']))
        save(OUT/'readiness_gate.json',dict(passed=False,total=data['summary']['total'],ready=0,
            reasons=reasons,fresh_readiness_sha256=sha(OUT/'fresh_readiness.json'),
            stage='before_controller_comparison',gazebo_started=False))
        print(f"C3b 준비 검사 불통과: 0/{data['summary']['total']}. Gazebo 파일럿은 시작하지 않았습니다.")
        for reason,count in reasons.items():print(f'  {reason}: {count}건')
        print('결과: experiments/vla/artifacts/e4_c3b_20261125/readiness_gate.json')
        print('동일 설정의 반복 실행 대신 거부 원인을 먼저 검토해야 합니다. 안전 검사는 유지합니다.')
        raise SystemExit(2)
    inc=Path('/opt/ros/humble/include');binary=OUT/'controller_probe'
    subprocess.run(['g++','-std=c++17','-O2','-I'+str(inc),*['-I'+str(p) for p in inc.iterdir() if p.is_dir()],
        str(ROOT/'experiments/vla/c3_controller_probe.cpp'),'-L/opt/ros/humble/lib','-Wl,-rpath,/opt/ros/humble/lib',
        '-ljoint_trajectory_controller','-lrclcpp','-lrcutils','-o',str(binary)],check=True)
    inputs=[];expected=[]
    for row in data['rows']:
        if not row['ready']:continue
        cfg=read(A/f"e4_c3_20261125/evaluation/C3/E4_s43/{row['condition']}/metadata.json")['contract']
        p=row['connection'];anchor=row['validation_anchor'];q=np.vstack([physical(anchor['qg'],cfg),physical(p['actions'],cfg)])
        v=np.vstack([anchor['velocity'],p['velocities']]);times=np.r_[anchor['sim_s'],p['times']]
        for i,dt in enumerate(np.diff(times)):
            h=round(float(dt)*1e9)/1e9
            for j in range(7):
                curve=CubicHermiteSpline([0,h],q[i:i+2,j],v[i:i+2,j])
                for frac in [0,.25,.5,.75,1]:
                    t=round(frac*h*1e9)/1e9
                    inputs.append(' '.join(map(str,[h,q[i,j],v[i,j],q[i+1,j],v[i+1,j],t])))
                    expected.append([float(curve(t,k)) for k in [0,1,2]])
    out=subprocess.run([str(binary)],input='\n'.join(inputs)+'\n',text=True,capture_output=True,check=True)
    actual=np.array([[float(v) for v in s.split()] for s in out.stdout.splitlines()]);error=np.max(abs(actual-expected),axis=0)
    assert np.all(error<1e-6)
    save(OUT/'controller_check.json',dict(passed=True,scalar_samples=len(expected),max_errors=error.tolist(),
        fresh_readiness_sha256=sha(OUT/'fresh_readiness.json'),library_sha256=sha(Path('/opt/ros/humble/lib/libjoint_trajectory_controller.so'))))
    print('Installed controller interpolation check passed:',len(expected),'samples')


def preflight():
    old=read(A/'e4_k8_20261125/evaluation/k8/E4_s43/S0/metadata.json')
    model=yaml.safe_load((ROOT/'configs/vla/m2.yaml').read_text());cfg=yaml.safe_load((ROOT/'configs/vla/m0.yaml').read_text())
    for k in ['arm','gripper']:
        cfg[k]['probe_velocity_rad_s']=model['rollout'][k+'_velocity_rad_s'];cfg[k]['probe_acceleration_rad_s2']=model['rollout'][k+'_acceleration_rad_s2']
    cfg['measurement_tolerance']=.005;cfg['timing']['execute_steps']=8
    assert cfg==old['contract'] and cfg['timing']['max_image_age_s']==.1
    assert yaml.safe_load((ROOT/'configs/vla/camera.yaml').read_text())==old['camera']
    ck=A/'e4_combined_20261124/models/E4_s43/step_24000.pt';assert sha(ck)==old['checkpoint_sha256']
    fresh=read(OUT/'fresh_readiness.json');controller=read(OUT/'controller_check.json');ready=read(OUT/'readiness.json')
    assert fresh['checkpoint_sha256']==sha(ck) and fresh['clip_unchanged'] and fresh['summary']['ready']>0
    assert controller['passed'] and controller['fresh_readiness_sha256']==sha(OUT/'fresh_readiness.json')
    assert controller['library_sha256']==sha(Path('/opt/ros/humble/lib/libjoint_trajectory_controller.so'))
    for data in [ready,fresh]:
        for f,digest in data['sources'].items():assert sha(ROOT/f)==digest,f'Readiness evidence changed: {f}'
    files=['vla/chunk_connection_c3b.py','vla/chunk_connection_c3.py','vla/chunk_connection.py','vla/contracts.py','vla/ros_executor.py',
        'experiments/vla/c3b_runtime.py','experiments/vla/m2_runtime.py','experiments/vla/gen_eval.py','experiments/vla/e4_connection_live.py',
        'experiments/vla/e4_c3b_report.py','experiments/vla/run_e4_c3b.sh','configs/vla/m0.yaml','configs/vla/m2.yaml','configs/vla/m2_execution.yaml',
        'src/mycobot_280_gazebo/config/mycobot_280_controllers.yaml',
        'src/mycobot_280_gazebo/urdf/mycobot_280_m5_adaptive_gripper_gazebo.urdf.xacro']
    if VARIANT=='C3bR1':files+=['experiments/vla/e4_c3b_r1.py','experiments/vla/run_e4_c3b_r1.sh']
    proto=dict(variant=VARIANT,conditions=CONDITIONS,checkpoint_sha256=sha(ck),fresh_readiness_sha256=sha(OUT/'fresh_readiness.json'),
        sources={f:sha(ROOT/f) for f in files},observation_lifetime_s=.1,max_delay_s=.2,episode_budget_s=70.)
    path=OUT/'protocol.json'
    if path.exists():assert read(path)==proto,'C3b protocol changed after first pilot'
    assert shutil.disk_usage(OUT).free>1.5*1024**3,'Need 1.5 GiB free; nothing deleted'
    save(path,proto);print('C3b readiness/preflight passed; pilot remains a test of real first submission and tracking.')


def report():
    roots={'K16':A/'e4_combined_20261124/evaluation/k16/E4_s43','K8':A/'e4_k8_20261125/evaluation/k8/E4_s43',
        'C3':A/'e4_c3_20261125/evaluation/C3/E4_s43',
        'C3b':A/'e4_c3b_20261125/evaluation/C3b/E4_s43',VARIANT:OUT/f'evaluation/{VARIANT}/E4_s43'};groups={}
    for label,root in roots.items():
        rows=[]
        for name in CONDITIONS:
            path=root/name
            if not (path/'result.json').exists():continue
            r=read(path/'result.json');m=read(path/'metadata.json');ev=r['evaluation'];assert ev==read(path/'evaluation/outcome.json') and r['execution']==m['execution']
            if label==VARIANT:
                old=read(roots['K8']/name/'metadata.json')
                assert m['contract']==old['contract'] and m['checkpoint_sha256']==old['checkpoint_sha256'] and m['camera']==old['camera']
            cmds=read(path/'policy_commands.json');sent=[c for c in cmds if 'transaction_index' in c]
            row=dict(condition=name,first_submitted=bool(sent),first_accepted=bool(sent and all(sent[0].get('execution',{}).get('accepted',[False]))),
                submitted_chunks=len(sent),success=ev['success'],attach=any(e['event']=='attach' for e in ev.get('events',[])),
                reason=r['execution'].get('reason'),lift_hold_s=ev['lift_hold_s'],place_ok=ev['place_ok'],refreshes=r['execution'].get('c3b_refreshes'),
                discarded_reasons=[c['discarded'] for c in cmds if 'discarded' in c])
            if sent:
                z=np.load(path/'signals.npz');start=sent[0]['header_start_sim'];end=r['execution']['active_end_sim']
                for k in ['arm','gripper']:
                    samples=z[k];samples=samples[(samples[:,0]>=start)&(samples[:,0]<=end)]
                    if len(samples):row[k+'_reference_actual_mae_rad']=float(np.mean(abs(samples[:,3:9]-samples[:,9:15])))
                if label==VARIANT:
                    assert all(c['c3b_dispatch_observation_age_s']<=.1+1e-9 and c['absolute_times'][0]>c['c3b_dispatch_sim'] for c in sent)
                    row['max_dispatch_age_s']=max(c['c3b_dispatch_observation_age_s'] for c in sent)
            rows.append(row)
        groups[label]=dict(completed=len(rows),first_submitted=sum(r['first_submitted'] for r in rows),success=sum(r['success'] for r in rows),rows=rows)
    save(OUT/'pilot_comparison.json',groups);print(json.dumps({k:{f:v[f] for f in ['completed','first_submitted','success']} for k,v in groups.items()},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['controller','preflight','report']);a=p.parse_args()
    {'controller':controller_check,'preflight':preflight,'report':report}[a.mode]()
