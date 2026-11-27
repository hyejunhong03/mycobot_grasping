"""P3-A read-only paired audit, contact and six-joint metrics."""
import json,hashlib
from pathlib import Path
import numpy as np,yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'experiments/vla/artifacts/gripper_physics_20261119'
read=lambda p:json.loads(p.read_text())
true=yaml.safe_load((BASE/'P3A_true/generated_controllers.yaml').read_text());false=yaml.safe_load((BASE/'P3A_false/generated_controllers.yaml').read_text());assert true['gripper_trajectory_controller']['ros__parameters']['open_loop_control'] is True
true['gripper_trajectory_controller']['ros__parameters']['open_loop_control']=False;assert true==false
rows=[]
for mode in ['true','false']:
 folder=BASE/('P3A_'+mode);assert read(folder/'complete.json')['cases']==6
 protocol=read(folder/'protocol.json');assert protocol['live_parameter'].strip().lower().endswith(mode)
 for p in sorted(folder.glob('P3A_*')):
  if not p.is_dir():continue
  r=read(p/'diagnostic_result.json');meta=read(p/'metadata.json');spec=read(p/'limits_and_mapping.json');mapping=spec['gripper_mapping'];names=mapping['joints'];sign=np.array(mapping['multipliers']);commands=read(p/'commands.json');last=commands[-1];assert abs(last['offsets'][-1]-last['offsets'][-2]-2)<1e-9
  assert hashlib.sha256(Path(meta['source_command_file']).read_bytes()).hexdigest()==meta['source_command_sha256']
  if r['fault']:assert last['execution']['cancel_verified']
  contacts=read(p/'contacts.json');records=[];forces=[]
  for c in contacts:
   if not r['ready']<=c['stamp']<=r['end']:continue
   for state in c['states']:
    if 'cube::' not in state['collision1'] and 'cube::' not in state['collision2']:continue
    records.append((c,state));f=state.get('total_wrench',{}).get('force')
    if f is not None:forces.append([c['stamp']-r['ready'],float(np.linalg.norm(f))])
  contact=min((c['stamp']-r['ready'] for c,s in records),default=None)
  coupling={k:[] for k in ['pre','post']};tracking={k:[] for k in ['pre','post']};effort=[];latest=-1
  for line in (p/'joint_controller_trace.jsonl').open():
   x=json.loads(line);t=x['stamp']-r['ready'];latest=max(latest,x['stamp'])
   if not 0<=t<=r['end']-r['ready']:continue
   phase='post' if contact is not None and t>=contact else 'pre'
   if x['kind']=='joints':
    q=np.array([x['position'][x['names'].index(n)] for n in names]);coupling[phase].append(q-sign*q[0])
   elif x['kind']=='gripper':tracking[phase].append(np.array(x['actual_position'])-x['desired_position'])
   elif x['kind']=='effort_observation' and len(x['effort'])==len(x['names']):effort.append([x['effort'][x['names'].index(n)] for n in names])
  s=np.load(p/'signals.npz');j=s['joints'];j=j[(j[:,0]>=r['ready'])&(j[:,0]<=r['end'])];g=j[:,9];drive=mapping['closed_rad']+(mapping['open_rad']-mapping['closed_rad'])*g
  exceed=np.flatnonzero(g>1+spec['normalized_tolerance']);fault_time=r['fault']['sim_s']-r['ready'] if r['fault'] else None
  phases={k:dict(samples=len(coupling[k]),coupling_max_abs_rad=np.max(abs(np.array(coupling[k])),axis=0).tolist() if coupling[k] else None,tracking_max_abs_rad=np.max(abs(np.array(tracking[k])),axis=0).tolist() if tracking[k] else None) for k in coupling}
  rows.append(dict(mode=mode,case=p.name,duration_s=r['end']-r['ready'],reason=r['reason'],contact_s=contact,fault_s=fault_time,first_g_exceed_s=float(j[exceed[0],0]-r['ready']) if len(exceed) else None,max_g=float(g.max()),max_drive_rad=float(drive.max()),phases=phases,joint_order=names,force_samples=len(forces),nonzero_force_samples=sum(f>0 for t,f in forces),contact_total_force_norm_max_N=max((f for t,f in forces),default=None),contact_total_force_norm_p95_N=float(np.percentile([f for t,f in forces],95)) if forces else None,force_peak_time_s=max(forces,key=lambda x:x[1])[0] if forces else None,effort_abs_max=np.max(abs(np.array(effort)),axis=0).tolist() if effort else None,contact_pairs=sorted(set((s['collision1'],s['collision2']) for c,s in records)),source_sha256=meta['source_command_sha256'],cancel_verified=last['execution']['cancel_verified'] if r['fault'] else None))
(BASE/'P3A_analysis.json').write_text(json.dumps(dict(changed_parameter_only=True,conditions=rows,force_definition='Norm of reported total force vector per ContactState, not normal force or calibrated hardware grip force',effort_definition='JointState effort observation, not joint reaction wrench'),indent=2)+'\n')
lines=['# P3-A: open_loop_control 단일 변수 비교','', '**true/false 모두 같은 3개 조건에서 그리퍼 범위 초과가 발생했다. 이번 파일럿에서 open_loop_control 변경만으로 문제를 해결하지 못했다. 기본값은 true로 유지한다.**','', '각각 G2/G3/G4 × B1/F0 6회, 총 12회. 실제 parameter 조회와 생성 controller YAML 비교로 gripper open_loop_control boolean만 달라졌음을 확인했다. 마지막 2초 유지까지 기존 watchdog을 적용했고 모든 fault에서 목표 취소를 확인했다.','', '| 조건 | true 종료 | false 종료 | true 최대 g | false 최대 g |','|---|---|---|---:|---:|']
for case in sorted(set(r['case'] for r in rows)):
 a,b=[next(r for r in rows if r['case']==case and r['mode']==m) for m in ['true','false']];lines.append(f'| {case} | {a["reason"] or "완료"} | {b["reason"] or "완료"} | {a["max_g"]:.9f} | {b["max_g"]:.9f} |')
lines+=['','invalidated의 실제 fault는 measured_state_range다. G2 두 조건은 큐브 접촉 없이 완료. G3_F0는 양쪽 모두 접촉 및 2초 유지 후에도 guard 초과 없이 완료했다. G3_B1, G4_B1, G4_F0는 양쪽 모두 중단됐다. 이전 G5에서 G3_F0가 중단된 것과 달라, 한 번의 재생만으로 재현 확률이나 설정 우열을 확정하면 안 된다.','', '## 접촉 및 연동 계측','', '| 설정/조건 | 첫 접촉 s | fault s | 접촉 후 최대 연동 편차 rad | 힘 샘플/비영 샘플 | total force norm 최대 N |','|---|---:|---:|---:|---|---:|']
for r in rows:
 coupling=r['phases']['post']['coupling_max_abs_rad'];value=max(coupling) if coupling else None
 lines.append(f'| {r["mode"]}/{r["case"]} | {r["contact_s"]} | {r["fault_s"]} | {value} | {r["force_samples"]}/{r["nonzero_force_samples"]} | {r["contact_total_force_norm_max_N"]} |')
lines+=['','힘은 기존 pad contact ROS 메시지의 total_wrench.force 벡터 크기다. 두 손가락 합력이나 접촉 법선 성분, 실제 하드웨어 파지력으로 해석하지 않는다. 법선과 개별 wrench, contact positions는 원시 JSONL/contacts에 보존했다. JointState effort도 기록했지만 관절 반력 센서와 동등하지 않다.','', '## 해석과 후속 범위','', '현재 position 인터페이스에서 open_loop_control은 궤적 시작 기준 등에 영향을 주며 false만으로 힘 기반 PID가 생기지 않는다. 이 비교로 일반적인 피드백 제어의 유효성까지 부정할 수 없다. 설치 버전 소스와 경로는 GRIPPER_PHYSICS_RESULTS.md에 기록했다.','', '기존 실행기는 각 새 goal에 실측 initial anchor를 넣는다. 이미 실측 anchor가 명시돼 있어 open_loop_control 변경 효과가 제한될 가능성이 있으며, 이는 소스와 실행 계약에 근거한 해석이지 모든 controller 동작의 동등성 증명은 아니다.','', 'P3-B에서는 position 구현/PID 사용 여부를 검토할 수 있지만, 기존 position_pid 설정의 초기 자세 추종과 command/state interface를 먼저 검증해야 한다. P3-C/D와 동시에 변경하지 않는다. Effort 전환·충돌 제거·limit 완화·측정 clipping·정책 재학습은 수행하지 않았다. 현재 근본 원인은 확정되지 않았고 물리/제어 문제 해결도 완료되지 않았다.','']
(ROOT/'experiments/vla/GRIPPER_P3A_RESULTS.md').write_text('\n'.join(lines))
for r in rows:print(r['mode'],r['case'],r['reason'],'force_max',r['contact_total_force_norm_max_N'],'post_coupling',max(r['phases']['post']['coupling_max_abs_rad'] or [0]))
