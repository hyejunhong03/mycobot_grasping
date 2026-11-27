"""Read-only evaluation audit and report; no training or simulator."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from m2_d5_analyze import sha,save
BASE=ROOT/'experiments/vla/artifacts/w1_series_20261118'
read=lambda p:json.loads(p.read_text())
rows=read(BASE/'rollout_metrics.json');compare=read(BASE/'comparison.json');assert len(rows)==12
summary={};failures=[]
for name in ['B1','F0','W1']:
 p=BASE/'evaluation'/name;integrity=read(p/'integrity.json');assert integrity['completed'] and integrity['clip_before']==integrity['clip_after'] and integrity['checkpoint_sha256']==compare['models'][name]['checkpoint_sha256']
 movie=read(p/(name+'_S0.json'));assert movie['full_decode_passed'] and not movie['screen_capture'] and sha(p/(name+'_S0.webm'))==movie['sha256']
 rr=[r for r in rows if r['model']==name and r['condition']=='normal'];assert len(rr)==3
 summary[name]={k:float(np.median([r[k] for r in rr])) for k in ['min_tcp_cube_mm','first_path_5mm_s','first_path_10mm_s','first_executed_tcp_error_common_start_mm']}
 for r in [r for r in rows if r['model']==name]:
  ep=Path(r['source']);cmd=read(ep/'policy_commands.json');last=cmd[-1];result=read(ep/'result.json');meta=read(ep/'metadata.json');assert meta['checkpoint_sha256']==compare['models'][name]['checkpoint_sha256']
  values=np.array(last['predicted_chunk'])[last['selected_indices']];current=np.array(last['current_qg']);v=np.array(r['last_command_max_axis_velocity_rad_s']);a=np.array(r['last_command_max_axis_acceleration_rad_s2'])
  failures.append(dict(model=name,condition=r['condition'],replica=r['replica'],reason=r['abort_reason'],failure=result['execution']['failure'],rejected_before_submission='transaction_index' not in last,current_g=float(current[6]),selected_g=values[:,6],selected_indices=last['selected_indices'],velocity_violating_axes=np.flatnonzero(v>np.array([2.]*6+[1.])).tolist(),acceleration_violating_axes=np.flatnonzero(a>10.).tolist(),axis_velocity_max_rad_s=v,axis_acceleration_max_rad_s2=a,first_contact_s=r['first_contact_s'],actual_state_fault=r['measured_state_fault']))
save(BASE/'closed_loop_audit.json',dict(summary_medians=summary,failures=failures,verified_rollouts=12,clip_changed_tensors=0,external_webm_verified=3,axis_order='arm q1..q6, gripper drive; zero-based axis 6 is gripper',note='Rates are endpoint finite differences with original executor timing; acceleration estimates can exceed limits even if velocity is the first reported rejection.'))
lines=['# W1: 실행 목표 가중 결과','', '**오프라인과 실제 첫 목표 정확도는 개선됐지만, 정상 폐루프 접근·파지 성능은 개선되지 않았다. W1 채택 및 W2 확대는 보류한다.**','', 'W1은 B1과 동일 정상 6개, 무작위 초기화 seed, 3000 update, minibatch 순서와 LR schedule을 사용했다. reconstruction의 index 1·2만 4배로 가중하고 valid 가중치 합으로 정규화했다. KL·그리퍼 상대 가중치, Frozen CLIP과 실행 제한은 유지했다. F0는 B1 추가 학습 2000회의 참고군이다.','', '## 정상 관측 오프라인','', '| 모델 | 첫 TCP 평균 mm | K2 arm MAE rad | K2 TCP p95/max mm |','|---|---:|---:|---|']
for n,r in compare['models'].items():
 g=r['groups']['K2'];lines.append(f'| {n} | {r["first_target_tcp_mean_mm"]:.3f} | {g["arm_mae_rad"]:.6f} | {g["tcp_p95_mm"]:.3f}/{g["tcp_max_mm"]:.3f} |')
lines+=['','학습에 사용한 동일 관측의 재현 지표이다. B1 대비 W1 첫 TCP 약 33%, K2 arm 약 12% 개선. 반면 K2 max, gripper MAE와 H16 arm MAE는 악화됐다. 평균 개선만으로 성공을 주장하지 않는다.','', '## 정상 S0 폐루프 (3회 중앙값)','', '| 모델 | 첫 제출 TCP mm | 최초 5mm 이탈 s | 최초 10mm 이탈 s | 최소 TCP–cube mm | 성공 |','|---|---:|---:|---:|---:|---|']
for n,s in summary.items():lines.append(f'| {n} | {s["first_executed_tcp_error_common_start_mm"]:.3f} | {s["first_path_5mm_s"]:.3f} | {s["first_path_10mm_s"]:.3f} | {s["min_tcp_cube_mm"]:.2f} | 0/3 |')
lines+=['','경로 이탈은 Teacher 파지 전 경로의 최근접 거리로 판단한 공간 이탈이며 같은 시각의 Teacher 위치 오차가 아니다. 첫 목표 개선이 지속적인 폐루프 경로 유지로 이어지지 않았다. 최소 거리는 중단 시점까지의 기록이며 실패 이후의 반사실적 성공 여부는 알 수 없다.','', '| 모델 | 조건/반복 | 최소 거리 mm | 첫 접촉 s | 종료 이유 | Attach/Lift/Place |','|---|---|---:|---|---|---|']
for r in rows:lines.append(f'| {r["model"]} | {r["condition"]}/{r["replica"]+1} | {r["min_tcp_cube_mm"]:.2f} | {r["first_contact_s"]} | {r["abort_reason"]} | {r["attach"]}/{r["lift_success"]}/{r["place_success"]} |')
lines+=['','## 중단 원인 분리','', '1. B1/F0 정상 6회: 한쪽 손가락 접촉 이후 measured_state_range. 정책 명령 범위와 URDF/연동 관절의 물리 실측 범위를 조사하는 3단계 대상이다. 접촉은 양쪽 패드 파지 또는 Attach를 의미하지 않는다.','2. W1 정상 3회: 큐브 접촉 기록 없이 16.19~17.09초에 validation 단계 velocity_limit. 마지막 요청은 전송되지 않았다. 제한을 넘긴 축은 팔이 아니라 그리퍼 drive다.','', '| W1 반복 | 현재 g | 다음 K2 g | 최대 gripper 속도 rad/s | 최대 gripper 가속도 rad/s² |','|---|---:|---|---:|---:|']
for r in failures:
 if r['model']=='W1' and r['condition']=='normal':lines.append(f'| {r["replica"]+1} | {r["current_g"]:.6f} | {r["selected_g"].tolist()} | {r["axis_velocity_max_rad_s"][6]:.3f} | {r["axis_acceleration_max_rad_s2"][6]:.3f} |')
lines+=['','기존 gripper 제한은 속도 1rad/s, 가속도 10rad/s²다. 재계산한 마지막 후보는 가속도도 초과하지만 검사 순서상 velocity_limit가 먼저 보고됐다. 허용 범위 안의 g 목표라도 짧은 시간에 도달하려 하면 속도 제한을 위반한다. 이는 접촉 후 실제 g>1 문제와 다른 현상이다.','', '3. 초기 q5 +0.005rad에서는 B1/W1이 acceleration_limit, F0가 velocity_limit로 약 0.34~0.35초에 중단됐다. W1은 팔 q3/q4의 가속도 위반이며 정상 실행의 그리퍼 속도 문제와 구별한다.','', '## 다음 판단','', 'W2를 바로 추가하기보다 3단계 G1~G4 그리퍼 독립 진단을 진행한다. B1/F0의 접촉 후 actual 범위 문제를 우선 조사하고 W1의 전송 전 gripper 목표 변화량/시간 계약도 별도 분석한다. 실제 범위 문제만 해결해도 W1의 접근 경로 손실과 명령 속도 초과가 자동으로 해결되는 것은 아니다. 정상 입력에서의 한 번 예측 정확도가 개선됐다는 것과 자신이 만든 상태에서 계속 성공하는 능력을 구분한다.','', '이번 결과는 단일 seed·정상 3회/교란 1회의 파일럿이며 W1의 4배 가중 조건에 관한 결과다. 모든 horizon 가중 방식이 무효라는 결론은 아니다. W2 학습, 제한 완화, clipping, 모델 교체는 하지 않았다.','', '검증: 비교 checkpoint 해시 및 실행 metadata 일치, 평가 CLIP 변경 0개, 외부 카메라 WebM 3개 해시/전체 decode 통과. 원시 기록은 artifacts/w1_series_20261118/evaluation/, 파생 감사는 closed_loop_audit.json에 있다.','']
(ROOT/'experiments/vla/W1_RESULTS.md').write_text('\n'.join(lines));print('W1 ANALYSIS AND INTEGRITY COMPLETE')
