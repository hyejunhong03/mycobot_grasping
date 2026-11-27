#!/usr/bin/env python3
import json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from r_prepare import BASE

def main():
    audit=json.loads((BASE/'group_audit.json').read_text());decision=json.loads((BASE/'R3_decision.json').read_text());rollouts=json.loads((BASE/'rollout_metrics.json').read_text());gains=json.loads((BASE/'q5_gains.json').read_text());integrity=json.loads((BASE/'integrity.json').read_text())
    metrics={'B1':json.loads((BASE/'B1_offline.json').read_text())}
    for name in ['R1','R2','R3']:
        p=BASE/'models'/name/'result.json'
        if p.exists():metrics[name]=json.loads(p.read_text())['metrics']
    names=list(metrics)
    def fmt(x):return '—' if x is None else f'{x:.3f}'
    lines=['# Balanced Recovery Sampling — R1/R2 및 R3 선행 검토','',
        '2026-11-18. 기존 대기 정리 정상 시연 6개와 성공 Recovery 24개를 재사용했다. 신규 학습 시연, CLIP fine-tuning, ACT 구조·Loss·정규화·H=16/K=2·실행 제한 변경은 없다. B1 기반은 같은 데이터 전처리·정규화 및 같은 seed의 초기화를 뜻하며, B1 가중치에서 fine-tuning한 실험이 아니다.',
        '', '**R1/R2의 균형 샘플링은 교정 목표 오차와 q5 교란 증폭을 줄였지만, 정상 Teacher 재현 능력이 악화됐고 파지 성공으로 이어지지 않았다.** R1의 정상 행동 보존 기준 미충족으로 R3는 보류했다. 어떤 모델도 새 기본 정책으로 채택하지 않았다.',
        '', '## 1. 미래 교정 행동을 확인한 샘플링','',
        f'정상 {audit["counts"]["normal"]}개, 실제 교정 목표 포함 {audit["counts"]["correction"]}개, 복구 이후 {audit["counts"]["post_recovery"]}개 관측으로 분리했다. 경계 샘플 {audit["excluded"]}개는 세 그룹에서 제외했다.',
        '', '교정 그룹은 관측 시각만으로 정하지 않았다. valid 미래 Desired가 새 Teacher의 실제 0.8초 복귀 구간 안에 있고, 해당 IK 복귀 endpoint까지의 arm L2 거리를 현재 관측 대비 0.0001rad 이상 줄이며, seed→endpoint 방향으로 진행해야 한다. 실행되는 첫 K=2 후보(index 1 또는 2)에 이러한 목표가 적어도 하나 있어야 한다. 관측이 시작 직전이어도 미래 목표가 이 조건을 만족하면 포함한다. 복구 이후 그룹은 복귀 종료 이후 관측이다.',
        '', '교정 target mask는 진단 전용이다. 학습 Loss는 기존과 동일하게 H=16의 전체 valid 미래 목표에 적용한다. 따라서 “교정 그룹 30%”가 “전체 Loss target의 30%가 교정 동작”을 의미하지는 않는다. 그룹 ID·시각·Teacher endpoint는 sampler/평가에만 사용하며 모델 입력은 RGB·언어·실측 q/g뿐이다.',
        '', '| 모델 | Updates | 정상/교정/이후 비율 | 실제 추출 개수 |', '|---|---:|---|---|']
    for name in names[1:]:
        r=json.loads((BASE/'models'/name/'result.json').read_text());lines.append(f'| {name} | {r["updates"]} | {r["observed_ratios"]} | {r["sampled_counts"]} |')
    lines+=['','Batch 64 안에서는 정수 개수로 나누고 누적 오차를 다음 배치에서 보정했다. 그룹 안에서는 복원추출한다. 매 5개 배치에서 제안 비율이 정확히 맞고, 전체 3,000 update의 실제 비율도 검증했다. R1/R2는 동일 초기화와 별도 고정 sampler seed, 동일 posterior seed, 기존 optimizer/LR/손실을 사용한다. 평균 MAE가 가장 낮은 시점을 고르지 않고 **고정된 마지막 update 체크포인트**를 평가한다. B1의 기존 best도 3,000 update이다.',
        '', '## 2. 정상 재현과 실제 교정 오차','',
        '| 모델 | 정상 arm MAE (rad) | 정상 g MAE | 교정 target arm MAE (rad) | 교정 target g MAE | 첫 목표 TCP 평균 (mm) |', '|---|---:|---:|---:|---:|---:|']
    for name,r in metrics.items():lines.append(f'| {name} | {r["normal_arm_mae_rad"]:.6f} | {r["normal_gripper_mae"]:.6f} | {r["correction_target_arm_mae_rad"]:.6f} | {r["correction_target_gripper_mae"]:.6f} | {r["first_target_tcp_mm"]:.3f} |')
    lines+=['','전 모델을 동일한 정상 1,822개 관측 및 동일한 교정 valid target 844개로 비교했다. 첫 목표 TCP는 동일한 정상 6개 첫 관측에서 index=1 목표와 정답의 고정 closed-width TCP 차이다. 이 표는 학습에 쓰인 시연에서의 재현 지표이며 독립 미학습 성공률이 아니다. 교정 오차 감소만으로 정책을 선택하지 않는다.',
        '', 'R2는 R1보다 정상 arm MAE와 첫 목표 TCP 오차를 덜 악화시켰으나 B1 수준을 보존하지 못했다. R1은 교정 오차가 가장 작지만 정상 첫 목표 TCP 오차가 가장 크다. 정상 관측과 복구 관측을 함께 학습하는 현재 조건에서 상충이 관찰되며, 평균 Joint MAE나 교정 오차 하나만으로 성공 정책을 선택할 수 없다.',
        '', '## 3. 학습량 분리 비교의 선행 판단','',
        '결과 확인 전에 정상 arm MAE·g MAE·첫 목표 TCP 오차가 모두 B1의 1.10배 이내인 것을 R3 검토 기준으로 정했다. 10%는 이번 파일럿의 임시 비열화 허용폭이며 물리적 파지 성공 임계값은 아니다.',
        '', f'R1/B1 비율: arm MAE {decision["ratios"]["normal_arm_mae_rad"]:.3f}배, g MAE {decision["ratios"]["normal_gripper_mae"]:.3f}배, 첫 TCP 오차 {decision["ratios"]["first_target_tcp_mm"]:.3f}배.',
        '', '**R3 실행.**' if decision['passed'] else '**R3는 선행 기준 미충족으로 보류했다. 6,000 update의 효과는 측정하지 않았으므로, 추가 학습이 도움이 되지 않는다고 결론 내릴 수 없다.**',
        '', 'R3 실행 코드는 첫 3,000회의 LR·샘플링·난수열을 R1과 동일하게 유지하고 이후 기존 최소 LR로 3,000회 추가한다. 첫 3,000회 가중치가 R1과 정확히 일치하는지 검사한다. 전체 cosine 스케줄을 6,000회로 늘려 첫 구간의 LR까지 바꾸는 혼동을 피하도록 구성했다.',
        '', '## 4. 동일 폐루프 직접 비교','',
        '이번 세션에서 B1도 새로 실행했다. 모델별 정상 S0 3회, 학습에서 제외한 초기 q5 +0.005rad 1회다. E1 complete_chunk 방식과 기존 안전 제한을 동일하게 적용했다. 개별 실행은 모두 보고하며 시간 제한 도달과 안전 중단을 구분한다.',
        '', '| 모델 | 조건 | 반복 | 첫 제출 TCP 오차 mm | 최초 경로 5mm/10mm 이탈 s | 최소 TCP–cube mm | Attach/Lift/Place | Full Success | 중단 이유 |','|---|---|---:|---:|---|---:|---|---|---|']
    for r in rollouts:
        lines.append(f'| {r["model"]} | {r["condition"]} | {r["replica"]+1} | {fmt(r["first_executed_tcp_error_common_start_mm"])} | {fmt(r["first_path_5mm_s"])}/{fmt(r["first_path_10mm_s"])} | {r["min_tcp_cube_mm"]:.2f} | {r["attach"]}/{r["lift_success"]}/{r["place_success"]} | {r["success"]} | {r["abort_reason"] or "없음(시간 예산 종료)"} |')
    lines+=['','표의 —는 정의 불가 또는 중단 전 미발생이다. 첫 제출 오차는 실제 정상 첫 관측의 목표를 같은 재정렬 S0 시작 정답과 비교하며, 교란 조건에는 무교란 정답을 강제로 적용하지 않는다. 경로 이탈은 Teacher 파지 전 고정 TCP 경로의 최근접 거리이며 시간 대응 오차가 아니다. 최소 cube 거리는 실제 개폐에 따른 pad midpoint를 사용한다. 늦은 이탈이나 중단 없는 실행만으로는 성공을 판단하지 않는다.',
        '', '정상 S0는 세 모델 모두 성공 0/3이다. B1은 3회 모두 그리퍼 실측 범위 검사로 중단됐다. R1은 첫 반복에서 가속도 제한, 나머지 2회에서 그리퍼 실측 범위 검사로 중단됐다. R2는 3회 모두 시간 예산을 완료했으나 최소 TCP–cube 거리가 약 156~158mm로 남았다. R1의 최소 거리 34~35mm인 두 반복도 Attach에 이르지 못했다. R1 첫 반복의 경로 이탈 시각 없음은 조기 중단 전 이탈이 없었다는 뜻이며 안정적 추종을 입증하지 않는다.',
        '', '### R2 교란 실행의 시간 지연 오류와 별도 반복','',
        '최초 R2 q5 +0.005rad 실행의 `controller_partial_rejection`은 예측 속도·가속도 제한 위반과 구분한다. 두 controller 모두 목표를 거절했고 Gazebo 로그에 이미 종료 시각이 지난 궤적이라고 기록됐다. 마지막 목표 시각은 sim 656.845초, 수락 응답 처리 시각은 656.863초였다. 기록상 추론 wall time 0.218초 동안 관측된 clock 값이 갱신되지 않았으며, 발행 시점의 시간 여유 부족이 확인된다. 지연을 유발한 스케줄링 원인까지 특정한 것은 아니다.',
        '', '원래 실행을 보존하고 같은 체크포인트·실행 코드·제한으로 새 Gazebo에서 한 번 더 실행했다. 아래 반복은 본 비교 12회에 합치거나 최초 실패를 대체하지 않는다.',
        '', '| 별도 반복 | 경과 s | 최초 경로 5/10mm 이탈 s | 최소 TCP–cube mm | Attach/Lift/Place | Full Success | 중단 이유 |',
        '|---|---:|---|---:|---|---|---|']
    for r in json.loads((BASE/'retry/rollout_metrics.json').read_text()):
        lines.append(f'| R2 q5 +0.005rad | {r["elapsed_s"]:.3f} | {fmt(r["first_path_5mm_s"])}/{fmt(r["first_path_10mm_s"])} | {r["min_tcp_cube_mm"]:.2f} | {r["attach"]}/{r["lift_success"]}/{r["place_success"]} | {r["success"]} | {r["abort_reason"] or "없음(시간 예산 종료)"} |')
    lines+=['', '재실행은 컨트롤러 거절 없이 70초 예산을 완료했으나 큐브에 도달하지 못했다. 따라서 최초 실행의 중단 원인은 별도로 다루되, 정상 실행에서도 파지 미완성이 유지됐음을 확인했다.',
        '', '## 5. D10 q5 교란 증폭률','',
        '각 모델에서 Teacher 시각 0/4/6.1/7.5초의 명목 상태 및 q5 ±0.005/±0.01/±0.02rad를 실제 Gazebo 자세로 만들었다. 매번 새 wrist RGB와 동기화된 실측 q/g로 예측한 뒤 기존 검사를 통과한 K=2 목표만 실행했다. 새로운 Teacher 학습 데이터가 아닌 평가 관측이다.',
        '', '`G_actual = ||교란 실행 후 q6 − 동일 모델/시점 명목 실행 후 q6||₂ / ||교란 관측 q6 − 명목 관측 q6||₂`. G_first는 같은 식의 분자에 첫 실행 예측 목표를 사용한다. 거절된 경우나 명목 counterpart가 거절된 경우의 실제 G는 정의되지 않으며, 0이나 성공으로 집계하지 않는다. G<1도 편향된 명목 행동 주변의 국소 수축일 뿐 전체 작업 복구 성공은 아니다.',
        '', '| 모델 | 예측 G 중앙값(24개) | 교란 실행 가능 | 실제 G 쌍 수 | 실제 G 중앙값 | 실제 G<1 |','|---|---:|---:|---:|---:|---:|']
    for name,s in gains['summary'].items():lines.append(f'| {name} | {s["G_first_median"]:.3f} | {s["executed_perturbations"]}/24 | {s["actual_paired_cases"]} | {fmt(s["G_actual_median"])} | {s["actual_contractions"]}/{s["actual_paired_cases"]} |')
    lines+=['','q5 국소 실행 거절 사유:','','| 모델 | 가속도 제한 | 속도 제한 |','|---|---:|---:|']
    for name,s in gains['summary'].items():lines.append(f'| {name} | {s["rejections"].get("acceleration_limit",0)} | {s["rejections"].get("velocity_limit",0)} |')
    lines+=['',f'모든 모델이 명목/교란을 함께 실행한 공통 조건은 {gains["common_executable_case_count"]}개다. 생존 조건이 다른 전체 중앙값과 구분하여 아래에 같은 조건끼리 비교한다.','','| 모델 | 공통 조건 실제 G 중앙값 |','|---|---:|']
    for name,rr in gains['common_executable_rows'].items():lines.append(f'| {name} | {fmt(float(np.median([r["G_actual"] for r in rr])) if rr else None)} |')
    lines+=['','학습 시연의 초기 교란 조건으로 사용하지 않은 +0.005rad의 각 시점 결과:','','| 모델 | Teacher 시각 s | 예측 G | 실제 G | 실행 거절 이유 |','|---|---:|---:|---:|---|']
    for name,s in gains['summary'].items():
        for r in s['heldout_plus005']:lines.append(f'| {name} | {r["anchor"]} | {r["G_first"]:.3f} | {fmt(r["G_actual"])} | {r["reason"] or ("명목 목표 거절: "+str(r["nominal_reason"]) if not r["nominal_executed"] else "없음")} |')
    lines+=['','여기서 미학습은 +0.005rad를 초기 교란 조건으로 수집하지 않았다는 뜻이다. +0.01rad 복구 궤적의 중간 상태가 비슷한 q5 값을 지날 수 있으므로, local case를 완전히 새로운 관절값의 일반화로 해석하지 않는다. 평가 RGB/실행 기록은 학습에 재사용하지 않았다.', '', '명목 목표의 Teacher 오차와 경로 편향, 개별 거절 및 모든 gain은 `q5_gains.json`에 보존했다. 명목 첫 목표 오차에서 시각 0은 초기 대기를 제거한 시작 정답을 사용하고 나머지는 원본 D10의 해당 시각 정답을 사용한다.',
        '', '공통 12개 조건의 실제 G 중앙값은 B1 18.97 → R1 2.08, R2 2.42로 감소했다. 그러나 두 모델의 중앙값과 모든 +0.005rad 사례의 G는 여전히 1보다 크다. 이는 증폭 완화이며 안정적인 교란 수축을 달성했다는 뜻은 아니다. R1의 일부 국소 수축도 전체 파지 복구 성공으로 해석하지 않는다.',
        '', '## 후속 수정 판단','',
        '이번 두 비율에서는 복구 target의 학습은 좋아졌지만 정상 행동 보존과 폐루프 성공을 함께 얻지 못했다. 우선순위는 정상 행동을 유지하면서 복구를 학습하는 방법의 비교다. 예를 들어 B1에서 시작하는 학습과 동일한 정상/복구 비율의 처음부터 학습을 분리 비교할 수 있다. 이는 이번 결과로 검증된 해결책이 아니며 아직 실행하지 않았다. 동시에 짧은 교정 목표를 포함한 H=16 전체 Chunk와 정상 목표의 관계를 점검할 필요가 있다. 현재 결과만으로 모델 구조나 데이터 충돌 중 하나를 단일 원인으로 확정하지 않는다.',
        '', '## 검증과 산출물','',f'- 원본 참조 {integrity["source_files_unchanged"]}개 SHA-256 일치. B1 checkpoint·기존 CLIP cache·24개 Recovery 라벨 불변.',
        '- 모델 구조, 정규화, Loss, H/K 및 실행 제한 일치. 정확한 그룹 비율과 미래 교정 target 포함 조건 검사.',
        f'- 실시간 CLIP 변경 0개. 본 비교 Full rollout {integrity["full_rollouts"]}회, 별도 시간 지연 오류 재실행 {integrity["separately_reported_infrastructure_retries"]}회, q5 local case {integrity["local_q5_cases"]}개.',
        '- 캐시의 실제 상태·미래 Action·Mask·관측 시각을 원본 시연과 비교했다. `tests/vla` 테스트 64개 통과. 테스트 결과는 `tests.log`, 무결성 확인은 `integrity.json`에 보존한다.',
        '- 영상은 Gazebo 외부 관찰 카메라의 WebM이며 전체 디코딩을 검증했다. 각 모델 정상 첫 실행의 영상은 `evaluation/<모델>/<모델>_S0.webm`에 있다.',
        '- 학습 비교는 단일 seed, 폐루프 정상 3회/교란 1회, local case 각 1회인 파일럿이다. 반복 시연과 학습 샘플링을 평가한 결과이지 다양한 작업의 일반화 성능 검증은 아니다.',
        '- 초기 구현 점검용 실행은 `excluded_rng_setup_attempt/`에 별도로 보존하고 결과에서 제외했다. CPU/CUDA 난수 격리를 강화해 재시작했으며, 공통 로그 step 1~1000의 지표는 재실행과 동일했다. 초기 CUDA 학습이 달라졌다고 주장하지 않는다.',
        '', '재현 코드는 `r_prepare.py`, `r_train.py`, `r_evaluate.py`, `r_analyze.py`, `r_integrity.py`, `r_report.py`; 설정은 `configs/vla/r_series.yaml`이다. 원본 feature cache를 참조하여 중복 저장하지 않는다. 기존 출력 폴더를 덮어쓰지 않으므로 새 실험은 출력 경로를 별도로 지정해야 한다.','']
    (ROOT/'experiments/vla/R_SERIES_RESULTS.md').write_text('\n'.join(lines))
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for ax,key,title in zip(axes[:2],['normal_arm_mae_rad','correction_target_arm_mae_rad'],['Normal Teacher arm MAE (rad)','Actual correction-target MAE (rad)']):
        ax.bar(names,[metrics[n][key] for n in names]);ax.set_title(title);ax.set_ylim(bottom=0)
    for i,name in enumerate(names):
        rr=gains['common_executable_rows'][name]
        if rr:axes[2].scatter([i]*len(rr),[r['G_actual'] for r in rr])
    axes[2].set_xticks(range(len(names)),names);axes[2].set_yscale('log');axes[2].axhline(1,color='gray',ls='--');axes[2].set_title('Actual G, common executable cases');fig.tight_layout();fig.savefig(BASE/'comparison.png',dpi=160);plt.close(fig)
    print('REPORT GENERATED')
if __name__=='__main__':main()
