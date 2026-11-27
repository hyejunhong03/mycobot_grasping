import json,sys,hashlib,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from m2_d5_analyze import geometry,save,sha
BASE=ROOT/'experiments/vla/artifacts/f_series_20261118';SOURCE=ROOT/'experiments/vla/artifacts/b_series_20261118'
read=lambda p:json.loads(p.read_text())
rows=read(BASE/'rollout_metrics.json');detail=[]
for r in rows:
 p=Path(r['source']);m=read(p/'metadata.json');result=read(p/'result.json');s=np.load(p/'signals.npz');cmd=read(p/'policy_commands.json');start=m['ready_sim'];end=result['execution']['active_end_sim']
 j=s['joints'];j=j[(j[:,0]>=start)&(j[:,0]<=end)][::20];g=geometry(j[:,3:10]);obj=np.load(p/'evaluation/object.npy');cube=np.column_stack([np.interp(j[:,0],obj[:,0],obj[:,k]) for k in [1,2,3]]);distance=np.linalg.norm(g['tcp']-cube,axis=1)*1000
 closing=next((c for c in cmd if 'transaction_index' in c and np.array(c['predicted_chunk'])[c['selected_indices'],6].min()<.95),None)
 close=None
 if closing:
  ix=np.argmin(abs(j[:,0]-closing['header_start_sim']));close=dict(time_s=closing['header_start_sim']-start,distance_mm=distance[ix],pad_gap_mm=g['gap'][ix]*1000)
 track={}
 for k in ['arm','gripper']:
  a=s[k];a=a[(a[:,0]>=start)&(a[:,0]<=end)];e=abs(a[:,3:9]-a[:,9:15]);track[k]=dict(max_rad=e.max(axis=0),p95_rad=np.percentile(e,95,axis=0))
 late=j[:,0]>=start+20
 d=dict(model=r['model'],condition=r['condition'],replica=r['replica'],close_below_095=close,g_actual_min=float(j[:,9].min()),g_actual_max=float(j[:,9].max()),tracking=track,inference_p50_s=result['execution']['inference_p50_s'],inference_p95_s=result['execution']['inference_p95_s'],selected_indices=sorted(set(tuple(c['selected_indices']) for c in cmd)),events=result['evaluation']['events'],tcp_start_distance_mm=distance[0],tcp_min_z_m=g['tcp'][:,2].min(),tcp_late_net_mm=float(np.linalg.norm(g['tcp'][-1]-g['tcp'][np.flatnonzero(late)[0]])*1000) if late.any() else None,policy_g_min=min(np.array(c['predicted_chunk'])[c['selected_indices'],6].min() for c in cmd),policy_g_max=max(np.array(c['predicted_chunk'])[c['selected_indices'],6].max() for c in cmd))
 detail.append(d)
save(BASE/'behavior_details.json',dict(close_definition='First submitted K2 command with g < 0.95 (diagnostic threshold, not grasp event)',rows=detail))
selection=read(BASE/'selection.json');checks=[]
for name,ck in selection['paths'].items():
 for sub in ['evaluation','q5_local']:
  p=BASE/sub/name;d=read(p/'integrity.json');assert d['completed'] and d['clip_before']==d['clip_after'] and d['checkpoint_sha256']==sha(Path(ck));checks.append(str(p))
 for p in (BASE/'evaluation'/name).glob('*/metadata.json'):assert read(p)['checkpoint_sha256']==sha(Path(ck))
 video=read(BASE/'evaluation'/name/(name+'_S0.json'));assert video['full_decode_passed'] and not video['screen_capture'];assert video['sha256']==sha(BASE/'evaluation'/name/(name+'_S0.webm'))
audit=read(ROOT/'experiments/vla/artifacts/r_series_20261118/group_audit.json')
for p,h in audit['source_hashes'].items():assert sha(Path(p))==h
save(BASE/'integrity_final.json',dict(source_hashes_matched=len(audit['source_hashes']),evaluation_integrities=checks,clip_changed_tensors=0,full_rollouts=len(rows),local_cases=36,video_hashes_and_decode_verified=True))
b=read(BASE/'B1_offline.json');gains=read(BASE/'q5_gains.json')
lines=['# B1 Fine-tuning F0/F1 결과','', 'F0/F1의 추가 학습과 동일 조건 평가를 완료했다. 정상 보존과 파지 성공을 함께 달성하지 못해 정책 채택 및 M2 완료는 보류한다.','', '## 통제와 체크포인트','', 'Frozen CLIP Patch, B1 가중치, 새 AdamW, LR=1e-5 고정, H16/K2, 정규화와 실행 제한을 유지했다. F0 정상만, F1 정상/교정/복구 이후 70/20/10. B1 tensor 및 첫 batch z=0 일치를 확인했다. 500/1000/2000회 모두 정상 arm MAE 또는 첫 TCP 오차의 B1 대비 20% 경고선을 넘었다. 2000회를 채택 모델이 아닌 진단 대상으로 고정했으며 held-out 결과로 선택하지 않았다.','', '| 모델/update | 정상 arm MAE rad | 교정 MAE rad | 정상 g MAE | 첫 TCP mm |','|---|---:|---:|---:|---:|',f'| B1 | {b["normal_arm_mae_rad"]:.6f} | {b["correction_target_arm_mae_rad"]:.6f} | {b["normal_gripper_mae"]:.6f} | {b["first_target_tcp_mm"]:.3f} |']
for name in ['F0','F1']:
 for r in selection['selection'][name]['checkpoints']:
  v=r['metrics'];lines.append(f'| {name}/{r["step"]} | {v["normal_arm_mae_rad"]:.6f} | {v["correction_target_arm_mae_rad"]:.6f} | {v["normal_gripper_mae"]:.6f} | {v["first_target_tcp_mm"]:.3f} |')
lines+=['','이 지표는 같은 학습 시연에 대한 재현 오차이며 독립 일반화 성능이 아니다. F0도 첫 TCP 오차가 악화됐다. 추가 학습 자체가 초기 행동을 바꿀 수 있으며, F1의 악화를 전부 Recovery 데이터 탓으로 돌릴 수 없다. F1은 F0보다 정상 오차가 커지고 교정 오차가 줄었다. Gradient conflict나 단일 원인은 아직 입증하지 않았다.','', '## 국소 q5 평가','', '4개 anchor × 명목/±0.005rad × 3모델 = 36개. 모든 24개 교란 목표가 검사를 통과했다. 공통 8개 교란 조건끼리 비교한다. 이전 R-series의 공통 12개 중앙값과 직접 동일 조건인 것처럼 비교하지 않는다.','', '| 모델 | 실제 G 중앙값 | G<1 |','|---|---:|---:|']
for n,v in gains['summary'].items():lines.append(f'| {n} | {v["G_actual_median"]:.3f} | {v["actual_contractions"]}/8 |')
lines+=['','F1의 G는 감소했지만 모든 사례에서 1보다 크다. 일부 q5 단일축 오차가 줄어도 전체 팔 6관절의 편차는 증폭된다. 정상 명목 행동 주변의 반응과 전체 파지 성공은 다르다. +0.005rad는 초기 교란 학습 조건에서 제외했으나 복구 궤적 중간의 유사 관절값까지 배제한 것은 아니다.','', '## 전체 폐루프','', '| 모델 | 조건/반복 | 최소 cube 거리 mm | 5/10mm 경로 이탈 s | Attach/Lift/Place | 종료 |','|---|---|---:|---|---|---|']
for r in rows:lines.append(f'| {r["model"]} | {r["condition"]}/{r["replica"]+1} | {r["min_tcp_cube_mm"]:.2f} | {r["first_path_5mm_s"]}/{r["first_path_10mm_s"]} | {r["attach"]}/{r["lift_success"]}/{r["place_success"]} | {r["abort_reason"] or "70초 예산 종료"} |')
lines+=['','정상 S0 성공은 모두 0/3, 초기 q5 +0.005rad도 모두 0/1이다. 유망한 성공 정책이 없어 10회 확대 및 더 큰 국소 교란은 진행하지 않았다. F1은 안전 중단 없이도 큐브에서 약 219mm 떨어져 접근을 완성하지 못한다. B1/F0는 한쪽 손가락-큐브 접촉 후 그리퍼 실제 상태 범위 초과로 중단된다. 접촉은 Attach나 양쪽 패드 사이 파지를 뜻하지 않는다. TCP 거리와 손가락 충돌 여부는 다른 기하학적 지표다.','', '## 그리퍼 및 실행 기록','', '닫힘 시작은 제출한 K2의 g<0.95 최초 시점으로 별도 정의했다. 실제 grasp event가 아니며 임계값 의존적이다. 상세 Desired/Actual 추종, 추론 p50/p95, 선택 index, 닫힘 시 TCP 거리/패드 간격은 behavior_details.json에 있다.','', '| 모델/조건/반복 | 명령 g 최소–최대 | 실제 g 최대 | 첫 접촉 s |','|---|---|---:|---:|']
for r,d in zip(rows,detail):lines.append(f'| {r["model"]}/{r["condition"]}/{r["replica"]+1} | {d["policy_g_min"]:.6f}–{d["policy_g_max"]:.6f} | {d["g_actual_max"]:.6f} | {r["first_contact_s"]} |')
lines+=['','B1/F0 명령 g는 [0,1] 안이지만 접촉 뒤 실측 g가 1을 넘는다. 명령 범위와 물리 실측 범위 문제를 구분해야 한다. coupled finger 위치/속도는 rollout_metrics.json의 fault에, 실제 URDF는 evaluation/<모델>/robot.urdf에 보존했다. 접촉과 초과의 시간적 연관은 확인되지만 물리 엔진·coupling·controller 중 원인을 확정하지 않았다. 실제값 clipping이나 제한 완화는 하지 않았다.','', '## 다음 판단','', 'F1을 채택하지 않는다. 정상 초기 행동의 손상과 그리퍼 접촉 후 실측 범위 초과를 분리해서 다뤄야 한다. F0의 초기 오차 악화는 새 optimizer/LR/시간축을 점검할 근거이며, F1의 정상-복구 간섭은 정상 보존 보조손실 또는 동결 범위를 하나씩 비교할 근거다. 그리퍼 인터페이스 조사 없이 학습만 바꾸어 모든 실패를 해결한다고 볼 수 없다. 후속 학습과 반복 시뮬레이션은 사용자 로컬 실행으로 진행한다.','', '## 검증과 한계','',f'원본 참조 {len(audit["source_hashes"])}개 SHA 일치, 평가 CLIP 변경 0개, 3개 외부 카메라 WebM 해시/전체 디코드 검증. 실행 영상은 artifacts/f_series_20261118/evaluation/에 있다. 중단된 F1 국소 7개는 interrupted/에 보존하고 통계에서 제외했다. 단일 학습 seed와 소수 반복 결과다.','', 'offline_K2.json에 모든 저장 체크포인트의 첫 K2 관절별 p95/max와 TCP p95/max가 있다. 기술 실행은 완료했으나, 계획서의 checkpoint 내부 전체 시간축/데이터 manifest 삽입과 배치별 교정 target 기여 로깅은 충분히 구현되지 않았다. 기존 원본 데이터 및 샘플링 계약을 참조해 검증했으며 완전한 계획서 준수로 과장하지 않는다.','']
(ROOT/'experiments/vla/F_SERIES_RESULTS.md').write_text('\n'.join(lines));print('FINAL ANALYSIS SAVED')
