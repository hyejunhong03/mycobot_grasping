# M2 구현·비교 결과 — 2026-11-17

**Frozen CLIP ViT-B/32 + ACT의 Global/Patch 경로 구현과 과적합 검증은 완료했다.
폐루프 성공은 두 모델 모두 0/3이므로 M2 최종 완료 및 M3 진행은 보류한다.**
구조와 실행 방법은 [M2 구현 문서](M2.md), 설정은 [m2.yaml](../../configs/vla/m2.yaml)에 있다.

## 통제된 최종 비교

M1의 6개 episode(S0/S1/S2 각각 2개), 유효 관측 1,928개를 사용했다.
Global/Patch는 같은 특징 원본, 정규화 통계, shared layer 초기값, batch 64,
3,000 update, optimizer/LR/KL 설정을 사용했다. **모든 minibatch index 순서의 SHA-256이
두 실행에서 같았고 posterior sampling seed도 같았다.** 시각 projection 크기는 다르다.

| 지표 | Global | Patch |
| --- | ---: | ---: |
| 시각 토큰 | 1×256 | 49×256 |
| ACT trainable 파라미터 | 5,600,327 | 5,665,863 |
| 선택 checkpoint | 3,000 step | 3,000 step |
| `z=0` arm MAE | **0.004441rad** | 0.005948rad |
| arm 절대 오차 p95 | 0.011917rad | 0.018797rad |
| arm 최대 절대 오차 | **0.392611rad** | **0.395638rad** |
| g MAE | 0.002609 | 0.003803 |
| g 최대 절대 오차 | 0.079191 | 0.104560 |
| 임시 offline 평균 오차 기준 | 통과 | 통과 |
| 학습 wall time | 57.3초 | 90.6초 |
| 동일 시작 폐루프 full success | **0/3** | **0/3** |

모두 학습셋 과적합 오차이며 독립 validation/test 수치가 아니다. 평균 오차는 낮지만
최대 오차가 상당하다. 예를 들어 S2_01의 학습 관측 index 19, horizon index 15에서
세 번째 팔 관절의 오차가 두 모델 모두 약 0.39rad였다. 첫 미래 목표의 최대 팔 오차도
Global 0.0361rad, Patch 0.0549rad로 남았다. 이 수치는 보존한 예측을 다시 계산한 값이다.

M1.5에서 Patch가 공간 위치 회귀에 유리했던 결과가 M2의 행동 예측·폐루프 성공으로
자동 전이되지는 않았다. 이번 작은 데이터·단일 seed 비교만으로 Global이 더 우수한
최종 정책이라고 결론내리지 않는다.

## 폐루프 결과와 중단 원인

| 모델 | 장면 | 활성 실행 시간 | 예측 chunk 수 | 중단 원인 |
| --- | --- | ---: | ---: | --- |
| Global | S0 | 7.441초 | 25 | measured_state_range |
| Global | S1 | 2.532초 | 9 | acceleration_limit |
| Global | S2 | 36.072초 | 113 | stale_image |
| Patch | S0 | 2.032초 | 8 | acceleration_limit |
| Patch | S1 | 3.222초 | 11 | acceleration_limit |
| Patch | S2 | 20.928초 | 66 | velocity_limit |

여섯 실행 모두 target attach와 성공적인 lift/place가 없었다. 저장된 cube 시계열과
attach/detach 기록으로 재확인했다. `measured_state_range`의 Global S0에서는 측정된
gripper g가 최대 1.085758이었다. 모델의 gripper 명령은 sigmoid로 [0,1]이지만 실제 상태가
범위를 벗어난 것이며, 이를 작은 수치 잡음으로 간주해 허용 범위를 넓히지 않았다.
접촉·결합 관절의 영향 등 물리 원인은 별도 진단이 필요하며 현재 기록만으로 단정하지 않는다.

가속도·속도·이미지 age 제한도 두 경로에 동일하게 적용했다. 초과 목표는 전송하지 않았으며
관절 명령 clipping, IK 보정, 정답 궤적 replay로 대체하지 않았다. 전송된 controller goal은
모두 성공 상태/코드로 끝났다. 전체 episode 실패는 위 정책 출력·측정 상태·관측 신선도
검사에서 발생한 것이므로 controller 자체의 거절과 구분한다.

측정한 CLIP+ACT 추론 구간 p95는 Global 각 장면 8.61~10.11ms,
Patch 8.79~11.67ms였다. 이는 입력 resize·ROS 대기·실행을 포함한 전체 제어 지연이 아니다.
Global S2의 stale image는 실제 100ms 관측 age 검사가 동작한 결과이며,
빠른 신경망 추론만으로 관측 전달 지연을 없앨 수 없음을 보여준다.

## 검사 결과

- 단위 테스트 **32개 통과**: 두 경로 shape·gradient, padding의 posterior/loss 영향 차단,
  `z=0` 결정성, eval의 GT action 거절, joint/time/visual-mode/실제 camera mount 불일치 거절.
- CLIP 이미지·텍스트 encoder 및 정규화 buffer의 **400개 state tensor 변경 0개**.
  Cache 추출 때와 두 폐루프 실행의 값·dtype·shape 해시가 모두 일치했다.
- 학습 캐시·checkpoint 해시와 source episode 순서를 확인하고 offline MAE를 독립 재계산했다.
- 최종 여섯 rollout의 원본 JointState/controller 메시지 **129,015개**를 signals와 전수 대조했다.
- 각 rollout의 첫 실제 RGB와 기록된 q/g를 체크포인트에 다시 입력했을 때,
  기록된 16×7 예측과의 최대 차이는 **0**이었다. 실제 입력 전처리와 모델 경로가 일치했다.
- 관측 기준의 절대 목표 시각, 선택 index, 전송한 양쪽 controller의 결과를 검사했다.
- 실제 Gazebo URDF의 camera mount가 체크포인트 설정과 일치했다.

GT 물체 상태는 장면 배치와 독립 평가에만 사용했다. 정책 입력은 RGB·언어·actual q/g이며
episode ID, 시간, phase, 물체 좌표는 사용하지 않는다. 원본 M1 및 M1.5 자료는 수정하지 않았다.

## 최초 실행의 보존

통제 비교 이전의 최초 학습·실행도 삭제하지 않았다. 최초 두 모델은 같은 seed와 학습량을
사용했지만 시각 projection 초기화의 난수 소비량 차이 때문에 minibatch 순서까지 동일하지는
않았다. 이를 발견해 sampler generator와 posterior 난수를 분리한 후 위 비교를 다시 실행했다.
학습량·loss·동작 제한은 그대로 유지했다. 첫 결과 중 더 좋은 값을 최종 표에 골라 넣지 않았다.

최초 Global arm MAE=0.004612rad, Patch=0.005692rad이며 둘 다 폐루프 0/3이었다.
최초 데이터는 `artifacts/m2_global`, `m2_patch`, `m2_rollout_global`, `m2_rollout_patch`에 있다.
최종 통제 실험은 각각 `_matched` 접미사의 별도 폴더다. 총 4개 학습 실행과 12개
폐루프 episode를 보존했으며, 최종 비교는 마지막 통제된 두 모델의 여섯 실행만 사용한다.

## 다음 작업

현재 Go/No-go는 **M2 디버깅 계속, M3 보류**다. 추가 연구의 우선순위는 다음과 같다.

1. 초기 접근 구간의 큰 horizon 오차와 목표 간 속도·가속도 변화, 자체 실행 중의 상태 이탈을
   구분해 진단한다. 평균 loss 감소만으로 완료 판정하지 않는다.
2. Gripper 명령·측정값·접촉 상태를 대조하여 실제 g 범위 초과 원인을 확인한다.
3. 움직임이 끝난 뒤 새 관측을 얻는 buffer의 신선도·전달 지연을 점검한다.
   기존 age/물리 제한을 완화해서 통과시키지 않는다.
4. 수정한 학습/실행 방법도 Global/Patch에 동일하게 적용하고 동일 시작 rollout을 재검증한다.

작은 train-only 과적합에서 실패했으므로 일반화 성공률이나 언어 grounding 성능은 주장하지 않는다.
M1.5 probe 결과만으로 최종 시각 경로를 선택하지 않고 ACT 폐루프 증거를 더 확보한다.

## 근거 파일

- [요약 JSON](m2_results.json), [독립 감사 JSON](artifacts/m2_audit_matched/report.json)
- [학습 캐시 계약·CLIP 해시](artifacts/m2_cache/cache.json)
- [Global 최종 학습 결과](artifacts/m2_global_matched/result.json), [Patch 최종 학습 결과](artifacts/m2_patch_matched/result.json)
- [Global rollout](artifacts/m2_rollout_global_matched/progress.json), [Patch rollout](artifacts/m2_rollout_patch_matched/progress.json)
- [모델·실행 문서](M2.md), [독립 감사 코드](m2_audit.py)

실험별 `source_snapshot/`에 실행 당시 소스를 보존한다. Checkpoint와 raw data는 Git 제외
`artifacts/` 아래에 있으므로 소스 커밋과 별개로 백업해야 한다.

## 후속 진단

2026-11-17에 재학습 없이 [D1–D4 진단](M2_DIAGNOSTICS_RESULTS.md)을 수행했다.
기존 체크포인트와 이 문서의 rollout 결과는 그대로 보존했다.

실행기 수정 후 같은 체크포인트로 수행한 별도 결과는
[실행기 수정·재검증 보고서](M2_EXECUTION_FIX_RESULTS.md)에 정리했다.

headless Patch S0의 70초 실행에 대한 [D5-1~4 분석](M2_D5_RESULTS.md)을 추가했다.
이는 기존 가중치의 로그 분석이며 재학습이나 추가 정책 실행 결과가 아니다.

그 후 같은 체크포인트로 [E0/E1 실행 주기 비교](M2_E0_E1_RESULTS.md)를 각 1회 수행했다.
E1은 두 번째 목표를 수행했으나 16.699초에 명령 제한 위반으로 중단됐고, 파지는 성공하지 못했다.

[D6 Teacher-conditioned / closed-loop 하강 예측 비교](M2_D6_RESULTS.md)는 저장된 입력만
재추론한 결과다. Teacher Descend TCP 오차는 평균 1.330mm였지만, E0/E1 방문 상태에서는
전체 16개 미래 목표에도 큐브 20mm 이내 목표가 없었다. 초기 이탈의 원인 분리는 남아 있다.

후속 [D7 입력 민감도·최초 오류 누적 분석](M2_D7_RESULTS.md)에서는 RGB/q-g 교차 입력을
비교하고 최초 2초의 목표·실제 상태를 추적했다. q/g 교체의 출력 변화가 컸고, 작은 초기
목표 오차가 반복 실행에서 커지는 양상이 확인됐다. 인공 입력이므로 인과 기여율은 주장하지 않는다.

[D8–D10 추가 진단](M2_D8_D10_RESULTS.md)은 30개 M1 에피소드의 초기 대기 모호성,
팔/그리퍼 분리 입력, 148개 실제 Gazebo 자세·영상 조건을 평가했다. 초기 대기 라벨 정리와
특정 관절 방향의 복구 취약성 개선을 분리할 근거가 확보됐으며, 재학습은 아직 수행하지 않았다.
