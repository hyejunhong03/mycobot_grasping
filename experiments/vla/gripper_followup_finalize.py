import json,hashlib,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'experiments/vla/artifacts/gripper_followup_20261118'
read=lambda p:json.loads(p.read_text())
a=read(BASE/'analysis.json');assert len(a['cases'])==14;by={r['case']:r for r in a['cases']};audit=[]
for r in a['cases']:
 p=BASE/r['case'];m=read(p/'metadata.json');d=read(p/'diagnostic_result.json');commands=read(p/'commands.json');last=commands[-1];assert d['hold_watchdog'] and m['hold_watchdog']
 assert abs(last['offsets'][-1]-last['offsets'][-2]-2)<1e-9
 assert np.array_equal(last['targets'][-1],last['targets'][-2])
 if d['fault']:assert last['execution']['cancel_verified'] and d['fault']['reason']=='measured_state_range'
 if 'source_command_file' in m:assert hashlib.sha256(Path(m['source_command_file']).read_bytes()).hexdigest()==m['source_command_sha256']
 trace=p/'joint_controller_trace.jsonl';count=0;latest=-1
 for line in trace.open():
  x=json.loads(line);latest=max(latest,x['receipt']);count+=1
 audit.append(dict(case=r['case'],samples=count,recording_last_receipt=latest,active_end=d['end'],finalization_sim_gap=m['end_sim']-d['end'],fault=d['fault'],cancel_verified=last['execution']['cancel_verified'] if d['fault'] else None,terminal_hold_requested_s=2,source_verified=True))
(BASE/'final_integrity.json').write_text(json.dumps(dict(cases=audit,conditions=14),indent=2)+'\n')
fig,axes=plt.subplots(2,2,figsize=(12,8))
for ax,(label,model) in zip(axes.flat,[('G3','B1'),('G3','F0'),('G4','B1'),('G4','F0')]):
 for experiment in ['G5','G7' if label=='G3' else 'G8']:
  name=f'{experiment}_{label}_{model}';r=by[name];p=BASE/name;d=read(p/'diagnostic_result.json');s=np.load(p/'signals.npz');j=s['joints'];mask=(j[:,0]>=d['ready'])&(j[:,0]<=d['end']);j=j[mask];contact=r['first_cube_contact_s'];t=j[:,0]-d['ready']-contact
  ax.plot(t,j[:,9],label=name)
 ax.axhline(1.0001,color='red',ls='--',label='Existing g guard');ax.axvline(0,color='gray',ls=':');ax.set_xlim(-.15,.8);ax.set_xlabel('Seconds from first logged cube contact');ax.set_ylabel('Measured g');ax.set_title(label+' '+model);ax.legend(fontsize=8)
fig.tight_layout();fig.savefig(BASE/'contact_comparison.png',dpi=160)
g6=read(BASE/'G6/audit.json');assert g6['sdf_conversion_returncode']==0
lines=['# G5–G8 그리퍼 추가 진단 결과','', '**유지 구간 감시를 포함한 baseline과 0.005rad OPEN 여유 조건 모두 큐브 접촉 조건에서 범위 초과가 발생했다. 이번 여유값은 해결책으로 채택하지 않는다.**','', '## G5: 유지 구간 감시','', 'G1~G4의 7조건을 재실행했다. 마지막 제어 목표에 2초 동일 자세 유지점을 추가하고 executor valid callback 및 상세 기록을 유지했다. 큐브가 없는 3조건은 완료, 큐브가 있는 4조건은 모두 measured_state_range로 취소됐다. 8개 전체 fault 조건(baseline+margin)의 cancel_verified=True를 확인했다. 이전처럼 의도적으로 2초의 무감시 hold를 추가하지 않았다.','', '다만 기록 종료 후 Collector 마무리 처리에서 마지막 G8_F0는 sim 0.011초가 더 진행됐다. 이는 2초 hold 공백과 다르며 cancel 확인 후의 정리 시간이다. 무한 시간 물리 정지나 모든 미래 상태까지 감시했다고 주장하지 않는다.','', '## G6: 모델 구조','', '- 실제 robot_description에서 gripper_controller lower=-0.74, upper=0.15rad. OPEN=0.15rad와 동일하다. SDF 변환에도 같은 한계와 velocity=1rad/s, effort=0.5가 남았다.','- 6개 그리퍼 관절은 position command interface를 각각 가지며 mimic 태그는 없다. 명령 부호·비율이 연동을 지정하며 접촉 중 실제 위치 관계는 별도로 측정해야 한다.','- controller 설정 파일에는 open_loop_control=true가 있다. 이 사실만으로 하드웨어/물리 엔진 전체가 피드백 없이 동작한다고 단정할 수 없다.','- SDF는 로드된 URDF의 오프라인 변환 결과이며 Gazebo 엔진 내부 상태 덤프가 아니다. effort 태그 존재만으로 현재 position 경로가 힘을 어떻게 제한하는지 확인한 것은 아니다.','', '## G7/G8: OPEN 여유 비교','', 'G7 OPEN=0.145rad. G8은 원본 g에 (1−0.005/0.89)를 곱해 CLOSED는 유지하고 OPEN endpoint를 줄였다. 원본 매핑·관절 한계·watchdog은 변경하지 않았다.','', '| 조건 | 종료 | 최대 g | drive 최대 URDF 초과 rad | 첫 접촉 s | guard 초과 s |','|---|---|---:|---:|---|---|']
for r in a['cases']:lines.append(f'| {r["case"]} | {r["reason"] or "완료"} | {r["actual_g_max"]:.9f} | {r["joints"]["gripper_controller"]["max_excess_rad"]:.9f} | {r["first_cube_contact_s"]} | {r["first_normalized_guard_exceed_s"]} |')
lines+=['','큐브 없는 margin 조건의 g 최대값에는 시작 시 기존 OPEN 위치에서 안쪽 목표로 이동하는 구간이 포함된다. 따라서 그 값만으로 여유 목표에 도달하지 못했다고 판단하지 않는다. 접촉 조건은 baseline 4/4, margin 4/4에서 중단했다.','', '### 시간 및 최대값 해석','', '- G5_G3_F0는 joint state guard 초과 timestamp가 첫 contact message timestamp보다 약 5ms 빠르다. 두 topic의 발행/수신 시각 차이 때문에 모든 조건에서 “접촉 메시지가 먼저, 초과가 나중”이라고 단정할 수 없다.','- 접촉은 양 조건에 기록됐지만 OPEN 변경은 손가락 자세·접촉 기하와 시각도 바꾼다. 같은 힘·같은 접촉 면적을 통제한 비교가 아니다.','- 최대 g에는 최초 fault 이후 취소 처리 중 샘플이 포함될 수 있다. 예를 들어 G8_F0의 첫 fault g≈1.000437과 기록 최대 g≈1.003137은 다르다. 최대 초과값만으로 동역학 악화 정도를 비교하지 않는다.','- 각 조건 단일 pilot이며 “0.005rad가 이번 접촉에서 초과를 방지하지 못했다”까지 결론 낸다. 모든 여유값이 무효라고 일반화하지 않는다.','', '## 다음 조사','', '추가 학습이나 OPEN 여유 확대보다, 현재 position 제어 경로가 접촉 시 관절 위치·속도를 어떻게 적용하는지와 그리퍼 충돌/연동 구조를 점검하는 것이 우선이다. 설치된 gazebo_ros2_control 구현과 적용된 contact/constraint 설정을 확인해야 한다. 이후 제어 방식이나 물리 파라미터 하나씩 바꾼 실험을 구성하며, effort/position_pid 전환을 바로 해결책으로 단정하지 않는다.','', '이번 결과는 command OPEN과 물리 범위가 달라 생긴 단순 정규화 문제를 지지하지 않는다. 측정 g clipping이나 상한 확대는 시행하지 않는다. W1 명령 속도 초과와 전체 파지 정책의 경로 오차는 별개로 남아 있다.','', '원시 기록 및 G6 사본: artifacts/gripper_followup_20261118/. hold 및 취소 검증: final_integrity.json. 가중치·원본 시연·URDF·제어기 설정을 변경하지 않았다.','']
(ROOT/'experiments/vla/GRIPPER_FOLLOWUP_RESULTS.md').write_text('\n'.join(lines));print('FOLLOWUP REPORT COMPLETE')
