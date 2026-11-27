#!/usr/bin/env python3
"""Render completed experimental evidence into the repository report and figures."""
import json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
BASE=ROOT/'experiments/vla/artifacts/b_series_20261118'

def main():
    integrity=json.loads((BASE/'integrity.json').read_text());rows=json.loads((BASE/'rollout_metrics.json').read_text())
    first=json.loads((BASE/'first_targets_shared_observations.json').read_text())['rows'];amb=json.loads((BASE/'initial_ambiguity.json').read_text())
    names=['B0','B1','B2','B3','N_floor','N_joint','N_hybrid']
    def fmt(v):return '미발생' if v is None else f'{v:.3f}'
    lines=['# B0–B3 수정 및 정규화 분리 실험 — 2026-11-18','',
        '요청한 데이터 수정과 분리 실험을 구현·실행했다. **복구 Teacher 24개는 모두 성공했지만, 학습 정책의 22회 평가에서는 Attach와 Full Success가 모두 0회였다.** B1의 첫 목표 오차와 접근 거리는 개선됐으나 경로 이탈 시점과 전체 파지 성공까지 개선되지는 않았다. B2/B3 및 입력 정규화 변경을 성공한 정책으로 채택할 근거는 얻지 못했다.',
        '', '| 모델 | 정상 S0 성공 | 정상 최소 TCP–cube 중앙값 (mm) | 보류 교란 성공 |', '|---|---:|---:|---:|']
    for name in names:
        normal=[r for r in rows if r['model']==name and r['condition']=='normal'];held=[r for r in rows if r['model']==name and r['condition']!='normal']
        lines.append(f'| {name} | {sum(r["success"] for r in normal)}/{len(normal)} | {np.median([r["min_tcp_cube_mm"] for r in normal]):.2f} | {sum(r["success"] for r in held)}/{len(held)} |')
    lines+=[ '',
        '## 실험 계약','',
        '- B0: 기존 Patch 체크포인트. B1: 초기 대기 정리. B2: 복구 시연 추가. B3: 두 수정 결합.',
        '- Frozen CLIP ViT-B/32, Patch 경로, 기존 ACT 구조·손실·optimizer·seed·3,000 steps, H=16/K=2 유지. 추론은 z=0.',
        '- 원본 M1 30개는 보존하고 30개 모두 별도 재정렬. 학습 비교는 기존 B0와 같은 6개(S0/S1/S2 각 2개)를 유지. B2/B3에만 복구 24개 추가. 따라서 일반화 실험이나 전체 M1 30개 학습 결과가 아니다.',
        '- B0–B3의 입력 및 Action 정규화 상수는 B0의 원래 숫자로 고정. 데이터 증가에 따라 재계산하지 않았다.',
        '- 전 조건 E1 complete_chunk 실행: 두 번째 목표 도달 및 두 Controller 종료를 기다린 뒤 재관측. 기존 속도·가속도·관절·Workspace·영상 신선도 검사를 유지.',
        '- B0–B3 정상 S0 각 3회, 미학습 q5 +0.005rad 초기 교란 각 1회. 정규화 후속 실험은 정상/교란 각 1회 파일럿. 표본 수가 적고 seed가 하나이므로 통계적 우월성 주장은 하지 않는다.',
        '', '## 초기 대기 정리','',
        'Teacher 접근 명령 이후 실제 관절 변위 0.001rad가 0.05초 지속되는 시점을 탐지했다. 그 직전 촬영된, 안정된 초기 자세에서 0.005rad 이내인 RGB를 유지하고 실제 수신 이후부터 결정을 시작한다. 정답은 원본 물리 시각의 t_obs + 0.1…1.6초 Desired를 다시 조회했다. Grasp/Release/최종 Hold는 보존했다.',
        '', '| 데이터의 첫 2초 | 유사 관측 쌍 | 정답 충돌 쌍 | 충돌 비율 |','|---|---:|---:|---:|']
    for key,label in [('original','원본'),('rephased','정리 후')]:
        r=amb[key];ratio='정의 불가(유사 쌍 없음)' if r['pair_conflict_fraction'] is None else f'{r["pair_conflict_fraction"]*100:.2f}%'
        lines.append(f'| {label} | {r["near_pairs"]} | {r["conflicting_pairs"]} | {ratio} |')
    lines+=['','유사 관측: RGB 224×224 MAE≤1/255, arm max≤0.001rad, g≤0.002. 충돌: 16-step arm RMS 차이>0.02rad 또는 g max 차이>0.05. 제거 후 분모가 0이므로 충돌률 0%로 보고하지 않는다.',
        '', '## 복구 시연','',
        '24/24개가 Attach→Lift→Detach, Place, 종료 자세 안정성 및 기록 결측률 기준을 통과했다. S0의 기존 Teacher 2.5/4.0/6.5/7.5초 자세에서 q5 −0.005/−0.01/+0.01rad, q1 ±0.005rad, q2 −0.005rad를 적용했다. ±0.01rad는 작은 교란 파일럿 성공 후 수집했다.',
        '', '각 시연은 실제 교란 자세와 새 wrist RGB를 기록하고 실제 q를 seed로 복귀 목표 및 이후 모든 작업 waypoint의 IK를 새로 풀었다. 0.8초 복귀 구간과 나머지 파지·이동·놓기를 부드러운 관절 궤적으로 연결했다. 원래 Teacher의 관절 Action 배열을 복사하지 않았다. 설정 이동/IK 계산 대기는 학습에서 제외하고 raw 기록은 보존했다. IK는 Teacher 수집에만 사용된다.',
        '', 'q5 +0.005rad는 복구 학습 조건에서 전부 제외했다. 후속 평가는 기존 D10의 초기 자세 교란 사례이다. 추가 시연은 정상 파지 경로 주변의 4개 시점에 제한되며 임의의 실패 상태에서 복구할 수 있음을 보장하지 않는다.',
        '', '## 동일 첫 관측에서 첫 실행 목표 오차','',
        '모든 모델에 재정렬한 6개 학습 Episode의 동일 첫 RGB/qg를 입력하고, 같은 즉시 접근 정답(t_obs+0.2초, index=1)과 비교했다. 각 모델 고유 시작 시각의 서로 다른 정답을 비교한 값이 아니다. TCP는 기존 Teacher closed-width 고정 도구점을 사용했다.',
        '', '| 모델 | 평균 TCP 오차 (mm) |','|---|---:|']
    mean=[]
    for name in names:
        values=[r['fixed_tcp_error_mm'] for r in first if r['model']==name];v=float(np.mean(values));mean.append(v);lines.append(f'| {name} | {v:.3f} |')
    lines+=['','실제 정상 폐루프의 첫 제출 목표도 별도로 비교했다. 각 실행의 첫 목표를 같은 재정렬 S0 시작 정답의 동일 horizon과 비교한 값이다. 위 표는 6개 Teacher 첫 관측을 고정한 비교이고, 아래 표는 실제 촬영한 첫 관측을 사용한다. 교란 조건에는 이 무교란 정답을 적용하지 않았다.','','| 모델 | 실제 첫 제출 목표 TCP 오차 중앙값 (mm) |','|---|---:|']
    for name in names:
        v=[r['first_executed_tcp_error_common_start_mm'] for r in rows if r['model']==name and r['condition']=='normal' and r['first_executed_tcp_error_common_start_mm'] is not None]
        lines.append(f'| {name} | {np.median(v):.3f} |' if v else f'| {name} | 제출 없음 |')
    lines+=['','동일한 재정렬 Teacher 6개 전체 관측에서도 비교했다. 아래 값은 서로 다른 각 모델의 학습 데이터에서 계산한 오차를 섞은 값이 아니며, 독립적인 미학습 경로 검증도 아니다.','','| 모델 | 공통 Teacher arm MAE (rad) | 공통 Teacher g MAE |','|---|---:|---:|']
    for r in json.loads((BASE/'common_teacher_errors.json').read_text())['rows']:
        lines.append(f'| {r["model"]} | {r["arm_mae_rad"]:.6f} | {r["gripper_mae"]:.6f} |')
    lines+=['','## 실제 폐루프 결과','','| 모델 | 조건 | 반복 | Full Success | 최소 TCP–cube (mm) | 최초 경로 5mm 이탈 (s) | 10mm 이탈 (s) | 중단 이유 |','|---|---|---:|---|---:|---:|---:|---|']
    for r in rows:
        lines.append(f'| {r["model"]} | {r["condition"]} | {r["replica"]+1} | {r["success"]} | {r["min_tcp_cube_mm"]:.2f} | {fmt(r["first_path_5mm_s"])} | {fmt(r["first_path_10mm_s"])} | {r["abort_reason"] or "없음"} |')
    lines+=['','경로 이탈은 시간 맞춤 위치 오차가 아니라 기존 Teacher 파지 전(처음 10초) 고정 TCP 경로까지의 최근접 거리다. 정책이 성공하여 운반 단계로 넘어가면 이 경로를 벗어나는 것은 정상일 수 있으므로 성공 여부와 함께 해석해야 한다. 최소 TCP–cube 거리는 실제 gripper 개폐에 따른 pad midpoint를 사용한다. 안전 중단은 성공으로 집계하지 않는다.',
        '', '## 정규화 후속 실험','',
        '- N_floor: 입력 state의 std 하한을 0.02rad로 증가.',
        '- N_joint: 입력 state에 관절 한계 중점/반범위 스케일링.',
        '- N_hybrid: 기존 입력 평균, std=max(B0 std, 관절 전체 범위의 1%).',
        '- 세 조건 모두 B3와 같은 데이터, 학습 설정, Action 정규화 숫자를 사용했다. 입력 scaling만 변경했으며 체크포인트 contract에 방식과 숫자를 저장했다.',
        '', '## 해석과 다음 수정 우선순위','',
        '1. **대기 정리는 유지할 근거가 있다.** 동일 첫 관측의 평균 TCP 오차가 2.49→1.07mm, 정상 실행 최소 TCP–cube 거리의 중앙값이 93.06→46.12mm로 개선됐다. 다만 최초 10mm 경로 이탈 중앙값은 1.932→1.640초로 늦어지지 않았다. 접근 개선과 경로 안정성은 별도 문제다.',
        '2. **복구 Teacher 성공과 정책의 복구 학습 성공을 구분해야 한다.** B2/B3의 공통 Teacher arm MAE는 0.01226/0.01118rad로 B1의 0.00428rad보다 커졌다. 현재 데이터·샘플링·3,000-step 조합에서는 기존 정상 행동의 재현도 함께 나빠졌다. 복구 시연을 더 추가하면 해결된다고 단정할 수 없다.',
        '3. **다음에는 균형 샘플링을 먼저 분리 비교하는 것이 타당하다.** B3의 균일 관측 샘플링에서 원본은 21.5%, 실제 0.8초 복귀 구간은 약 2.3%다. 같은 3,000×64회 추출에서 원본 관측의 기대 노출은 B1의 192,000회에서 약 41,306회로 감소했다. 원본 초기 접근과 복귀 구간의 비중을 명시적으로 보존하고, 긴 복구 시연의 정상 후반부 반복을 줄이는 실험이 필요하다. 학습량 부족 여부는 업데이트 수만 바꾸는 별도 실험으로 확인해야 한다. 이 수치는 원인 후보의 근거이며 단독 원인을 증명하지 않는다.',
        '4. **복구 시연의 시간 프로파일 차이도 남아 있다.** 새 시연은 제한을 만족하는 quintic 구간을 사용했고, 기존 Teacher와 속도 프로파일이 완전히 같지는 않다. 이번 B2/B3는 이러한 새 시연 전체를 추가한 효과다. 향후 원래 경로에 합류한 뒤의 시간 프로파일을 맞춘 데이터와 비교하면 복구 상태 추가 효과를 더 엄밀하게 분리할 수 있다.',
        '5. **정규화 변경을 기본값으로 채택하지 않는다.** N_joint는 정상/교란 모두 70초를 실행했지만 최소 거리가 약 219mm에 머물렀다. 안전 중단이 없었다는 사실이 복귀나 파지 성공을 뜻하지 않는다. 세 방법 모두 첫 목표 오차와 공통 Teacher 오차가 B3보다 개선되지 않았다. 각각 1회인 실행 결과는 파일럿이다.',
        '', '안전 중단 상세: B0 첫 정상 실행은 gripper 목표 속도 약 1.915rad/s가 기존 1rad/s 제한을 넘었다. B2/B3 첫 정상 실행은 각각 q3 약 10.574rad/s², q4 약 10.908rad/s²가 기존 10rad/s² 제한을 넘었다. B1은 명령 범위 위반이 아니라 **큐브–왼쪽 손가락 접촉 이후 실제 g=1.000105~1.000306**이 측정 허용치 1+1e-4를 넘었다. 접촉과 범위 초과의 시간적 관계는 확인했지만 이를 단일 물리 원인으로 단정하지 않는다. 허용 오차나 안전 한계를 늘려 통과시키지 않았다.',
        '', 'B0도 이번 동일 설정에서 다시 평가했으며, 과거 70초 실행과 달리 정상 3회가 약 16.5~16.9초에 속도 제한으로 종료됐다. 이 보고서는 과거 단일 로그를 기준선으로 섞지 않는다. 과거와 달라진 정확한 원인은 이번 실험만으로 특정하지 않았다.',
        '', '## 검증 및 재현','',
        f'- 원본 파일 {integrity["original_sources_unchanged"]}개의 SHA-256 일치, B0 체크포인트 불변, 복구 24개 인과적 Action 라벨 재계산 일치.',
        '- Frozen CLIP cache 전후 가중치 일치, ACT 구조·손실·학습 설정 비교, q5 +0.005rad 학습 조건 혼입 0건.',
        '- 관련 테스트: 61개 통과. 테스트에는 실제 24개 후보 복구 계획의 기존 motion contract 통과 및 Cartesian 복귀 목표 검증이 포함된다.',
        '- 체크포인트 선택은 기존과 동일한 학습 데이터 오차 기반이며 독립 검증 성능으로 해석하지 않는다.',
        '', '```bash','source /opt/ros/humble/setup.bash','source install/local_setup.bash','export ROS_DOMAIN_ID=121 ROS_LOCALHOST_ONLY=1 GAZEBO_MASTER_URI=http://127.0.0.1:11355','export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2','export HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8',
        '# 기존 결과가 있으면 보존하며 이어서 처리; 실패한 부분 결과는 먼저 점검해야 함',
        'python3 experiments/vla/b_train.py B1 B2 B3',
        'python3 experiments/vla/b_sim_session.py --log /tmp/b_eval_gazebo.log python3 experiments/vla/b_evaluate.py B0 B1 B2 B3 --video',
        'python3 experiments/vla/b_integrity.py','python3 experiments/vla/b_report.py','```','',
        '결과와 모델: `experiments/vla/artifacts/b_series_20261118/`. 영상: `evaluation/B{0,1,2,3}/B{0,1,2,3}_S0.webm` (Gazebo 외부 관찰 카메라, 화면 녹화 아님).','']
    (ROOT/'experiments/vla/B_SERIES_RESULTS.md').write_text('\n'.join(lines))
    fig,axes=plt.subplots(1,2,figsize=(12,4));axes[0].bar(names,mean);axes[0].set_ylabel('Shared first-target TCP error (mm)');axes[0].tick_params(axis='x',rotation=30)
    for i,name in enumerate(names):
        normal=[r for r in rows if r['model']==name and r['condition']=='normal'];held=[r for r in rows if r['model']==name and r['condition']!='normal']
        axes[1].scatter([i-.12]*len(normal),[r['min_tcp_cube_mm'] for r in normal],label='Normal' if i==0 else None,c='tab:blue')
        axes[1].scatter([i+.12]*len(held),[r['min_tcp_cube_mm'] for r in held],label='Held-out q5 +.005' if i==0 else None,c='tab:orange',marker='x')
    axes[1].set_xticks(range(len(names)),names,rotation=30);axes[1].set_ylabel('Minimum actual TCP–cube distance (mm)');axes[1].axhline(20,color='gray',ls='--',lw=1,label='20 mm proximity');axes[1].legend();fig.tight_layout();fig.savefig(BASE/'comparison.png',dpi=160);plt.close(fig)
if __name__=='__main__':main()
