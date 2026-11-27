"""Include passive terminal hold; distinguish active watchdog and post-replay data."""
import json,hashlib,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'experiments/vla/artifacts/gripper_independent_20261118'
read=lambda p:json.loads(p.read_text())
a=read(BASE/'analysis.json');tails=[];fig,axes=plt.subplots(4,2,figsize=(12,12));hashes={}
for ax,r in zip(axes.flat,a['cases']):
 p=BASE/r['case'];result=read(p/'diagnostic_result.json');meta=read(p/'metadata.json');j=np.load(p/'signals.npz')['joints'];j=j[(j[:,0]>=result['ready'])&(j[:,0]<=meta['end_sim'])];tail=j[j[:,0]>result['end']];drive=-.74+.89*tail[:,9];ex=np.flatnonzero(tail[:,9]>1.0001)
 row=dict(case=r['case'],passive_hold_duration_s=meta['end_sim']-result['end'],watchdog_active=False,tail_g_min=float(tail[:,9].min()),tail_g_max=float(tail[:,9].max()),tail_drive_max_rad=float(drive.max()),tail_drive_max_excess_rad=float(max(0,drive.max()-.15)),first_tail_normalized_exceed_s=float(tail[ex[0],0]-result['ready']) if len(ex) else None)
 tails.append(row)
 if 'source_command_file' in meta:
  actual=hashlib.sha256(Path(meta['source_command_file']).read_bytes()).hexdigest();assert actual==meta['source_command_sha256']
 for name in ['robot.urdf','limits_and_mapping.json','diagnostic_result.json','metadata.json','signals.npz','commands.json','contacts.json']:
  hashes[str((p/name).relative_to(BASE))]=hashlib.sha256((p/name).read_bytes()).hexdigest()
 ax.plot(j[:,0]-result['ready'],j[:,9],lw=1,label='Measured g');gr=np.load(p/'signals.npz')['gripper'];gr=gr[(gr[:,0]>=result['ready'])&(gr[:,0]<=meta['end_sim'])];ax.plot(gr[:,0]-result['ready'],(gr[:,3]+.74)/.89,lw=1,label='Desired g')
 ax.axhline(1.0001,color='red',ls='--',label='Existing guard');ax.axvline(result['active_s'] if 'active_s' in result else result['end']-result['ready'],color='gray',ls=':',label='Passive hold starts')
 if r['first_cube_contact_s'] is not None:ax.axvline(r['first_cube_contact_s'],color='orange',ls='--',label='First cube contact')
 ax.set_title(r['case']);ax.set_xlabel('Seconds from ready');ax.set_ylabel('g');ax.legend(fontsize=7)
axes.flat[-1].axis('off');fig.tight_layout();fig.savefig(BASE/'gripper_trace.png',dpi=150);plt.close(fig)
(BASE/'passive_hold_analysis.json').write_text(json.dumps(tails,indent=2)+'\n');(BASE/'verified_source_hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
lines=['# G1–G4 그리퍼 독립 진단','', '**접촉 관련 그리퍼 drive 상한 초과를 재현했다. 단순히 정책 OPEN 범위와 물리 한계가 서로 달라 발생한 문제로 설명할 수 없다. 물리·제어 구현 중 어느 요소가 원인인지는 추가 확인이 필요하다.**','', '## 범위 계약','', '실제로 로드한 7개 URDF에서 drive joint의 CLOSED=-0.74rad, OPEN=0.15rad는 URDF lower/upper와 동일하다. g=(q+0.74)/0.89이므로 g>1은 drive 명목 URDF 상한 초과다. 기존 g 허용오차 1e-4는 8.9e-5rad에 해당한다. 나머지 5개 제어 관절은 [-0.8,0.2] 또는 [-0.2,0.8]rad 범위이며, active 기록에서 물리 범위 초과는 없었다.','', '## Active 재생 구간','', '| 조건 | 종료 이유 | 최대 g | drive 최대 상한 초과 rad | 첫 접촉 s | g guard 초과 s |','|---|---|---:|---:|---|---|']
for r in a['cases']:
 lines.append(f'| {r["case"]} | {r["reason"] or "재생 완료"} | {r["actual_g_max"]:.9f} | {r["joints"]["gripper_controller"]["max_excess_rad"]:.9f} | {r["first_cube_contact_s"]} | {r["first_normalized_guard_exceed_s"]} |')
lines+=['','G1/G2에서도 명목 상한보다 약 6.28e-5rad 큰 미세 overshoot는 있었지만 기존 watchdog 허용오차 이내였다. 이를 수학적으로 한계를 전혀 넘지 않았다고 표현하지 않는다. G3_B1은 정책 없이 OPEN 유지 중 접촉 0.188초 후, G4_B1은 접촉 0.560초 후 정규화 guard 초과로 중단됐다. executor의 invalidated는 저장된 measured_state_range fault에 따른 중단이다.','', '## 반드시 구분할 종료 후 2초 유지 구간','', '구현상 trial_g는 active 구간 종료 후 monitor=False로 전환하고 Collector.finish에서 2초 terminal hold를 기록했다. 따라서 아래는 watchdog이 작동하지 않은 수동 관찰 구간이다. raw signals는 남았지만 상세 joint_controller_trace/contacts 로그는 active 종료 때 닫혔다. 이를 동일한 active guard 검증으로 합치지 않는다.','', '| 조건 | 유지 구간 최대 g | 유지 구간 drive 최대 rad | 물리 상한 초과 rad | 최초 유지 중 g guard 초과(ready 기준 s) |','|---|---:|---:|---:|---|']
for r in tails:lines.append(f'| {r["case"]} | {r["tail_g_max"]:.9f} | {r["tail_drive_max_rad"]:.9f} | {r["tail_drive_max_excess_rad"]:.9f} | {r["first_tail_normalized_exceed_s"]} |')
lines+=['','G4_F0의 재생 완료를 “범위 문제 없음”으로 판정할 수 없다. 유지 구간에서 최대 g≈1.00911, drive≈0.15811rad로 명목 상한을 약 0.00811rad 넘었다. 반면 G3_F0에서는 기록된 유지 구간에도 guard 초과가 없었다. F0 두 조건 모두 active 종료 직전 접촉하므로 active 통계만 비교하면 관찰 시간이 부족하다.','', '## 원인 해석','', '- 큐브 없는 정지/팔 이동에서는 guard 초과가 없고, 큐브 접촉을 포함한 B1 OPEN 유지에서도 초과가 나타났다. 정책의 닫힘 예측 없이도 재현돼 접촉/기구학/제어 인터페이스를 별도 원인으로 조사할 근거가 있다.','- B1 정책 재생과 F0 정책 재생의 유지 구간에서도 재현됐다. 어떤 모델도 무조건 안전하거나 문제가 없다고 볼 수 없다.','- 접촉 후 연동 관절 추종 편차도 증가했다. 단일 drive로 계산한 TCP/패드 간격이 실제 접촉 중 연동 관절 변형을 완전히 표현한다고 가정하면 안 된다.','- nominal URDF 상한이 실제 시뮬레이션에서 약간 넘을 수 있다는 관측과, 그 현상의 근본 원인이 controller/effort/collision constraint 중 무엇인지 입증하는 것은 별개다. 이번 로그만으로 원인을 하나로 확정하지 않는다.','', '## 다음 조치','', '1. 유지 구간까지 같은 watchdog과 6개 관절 상세 기록을 적용하는 후속 재현을 먼저 준비한다. 기존 실행 자료는 보존한다.','2. 로드된 URDF/SDF joint limit, controller interface 및 effort 적용, 연동 제약과 접촉 설정을 읽기 전용으로 점검한다.','3. 명령 OPEN을 물리 상한과 동일하게 둔 설계의 여유 문제를 검토하되, mapping 변경은 관측 정규화·학습 데이터·모델 계약을 바꾸므로 별도 실험으로 다룬다.','4. 허용범위 확대나 measured g clipping으로 성공 처리하지 않는다. W1의 그리퍼 목표 속도 초과는 이번 접촉 후 상태 초과와 별도 문제다.','', '## 범위와 한계','', '각 조건 1회의 pilot, B1/F0 normal_00 저장 목표 재생이다. chunk 내부 간격만 유지하고 새 현재시각/실측 anchor를 사용하여 원래 inter-chunk 지연은 재현하지 않았다. 동일 폐루프의 정확한 반복이나 파지 성공 실험이 아니다. G1~G4 7개 완료와 source command SHA를 확인했다. active 6개 관절 Desired/Actual 위치·속도 및 팔 정보는 joint_controller_trace.jsonl에 보존했다. 유지 구간 감시 공백은 명시된 구현 한계이며 해결 완료로 보고하지 않는다.','']
(ROOT/'experiments/vla/GRIPPER_DIAGNOSTICS_RESULTS.md').write_text('\n'.join(lines));print('REPORT AND PASSIVE HOLD AUDIT COMPLETE')
