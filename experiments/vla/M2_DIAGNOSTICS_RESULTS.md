# M2 재학습 전 D1–D4 진단 결과 — 2026-11-17

**네 가지 진단을 수행했다. 다음 우선순위는 실행 경계·관측 처리·그리퍼 상태 문제를 수정하고 같은 체크포인트로 재검증하는 것이다. M2 완료 또는 M3 진행을 승인하는 결과는 아니다.**

Global/Patch를 재학습하지 않았고, 모델 가중치·카메라 설정·기존 실행 제한값을 변경하지 않았다. 실험은 Gazebo 전용 ROS domain 121에서 수행했으며 종료 후 해당 시뮬레이터를 정리했다.

## 범위와 공통 조건

- D1·D4: M2 matched 모델의 학습에 사용한 M1 6개 episode(`S0_00/01`, `S1_00/01`, `S2_00/01`), 1,928개 관측. 전체 M1 30개나 held-out 일반화 평가가 아니다.
- D2: matched Global/Patch의 기존 S0/S1/S2 rollout 6회 전체. 총 232개 예측 Chunk 중 227개 실행, 5개 명령 제출 전 거절.
- D3: 새 정책 없는 시뮬레이션 6회. 정지 카메라 70초, Teacher 그리퍼 1회, 저장된 Global S0 그리퍼만 2회, 같은 명령의 팔+그리퍼 2회.
- 팔 속도 2 rad/s, 그리퍼 구동축 속도 1 rad/s, 가속도 각각 10 rad/s². 실제 g 허용 범위 `[-0.0001,1.0001]`, 명령 g는 `[0,1]`. 이미지 최대 age 0.1초.
- H=16, dt=0.1초, 실행 K=2, lead=0.1초. 목표 시간은 관측 시각 기준 절대 시간을 유지하고 header는 dispatch+0.02초.
- 실제 속도는 원본 rosbag의 JointState.velocity를 읽었다. 0 또는 위치 차분으로 대체하지 않았다. g는 오차 보고에서 정규화 단위, 속도·가속도 검사에서는 구동축 rad 단위다.

## D1 — Teacher 상태에서 예측 행동 실행 가능성

기록된 `t_decision`에 추가 계산 지연이 없다고 가정한 조건과, 실제 rollout에서 측정한 추가 simulation 지연을 더한 조건을 분리했다. 각 dispatch에 이용 가능한 마지막 실제 관절 상태·속도로 기존 `ChunkGate.select`와 `validate_motion`을 적용했다. 관측 정렬 상태와 실행 직전 상태는 구별한다. 선택된 K=2에 padding이 포함되면 분모에서 제외한다.

| 추가 지연 조건 | 유효 관측 | Teacher 거절 | Global 거절 | Patch 거절 |
|---|---:|---:|---:|---:|
| 0 ms | 1916 | 0 (0.000%) | 0 (0.000%) | 0 (0.000%) |
| 공통 32 ms | 1914 | 6 (0.313%) | 9 (0.470%) | 4 (0.209%) |

공통 32ms의 거절은 모두 lift phase의 가속도 검사다(해당 phase 181개 중 Teacher 6, Global 9, Patch 4). Teacher 목표도 거절되므로 이 비율을 모델 고유 결함으로 해석할 수 없다. 지연에 따라 선택되는 horizon index가 바뀌므로 거절률이 지연에 단조 증가하지도 않는다.

| 모델별 지연 민감도 | 추가 simulation 지연 | 유효 관측 | Teacher 거절 | 정책 거절 |
|---|---:|---:|---:|---:|
| global median | 30.0 ms | 1915 | 12 | 14 |
| global p95 | 33.0 ms | 1914 | 6 | 9 |
| patch median | 32.0 ms | 1914 | 6 | 4 |
| patch p95 | 35.8 ms | 1914 | 7 | 5 |

공통 32ms 조건의 선택된 첫 K=2 오차(Teacher desired와 비교):

| 모델 | Arm MAE(rad) | Arm 최대(rad) | g MAE | g 최대 |
|---|---:|---:|---:|---:|
| global | 0.002570 | 0.086403 | 0.002674 | 0.055730 |
| patch | 0.003643 | 0.090257 | 0.003848 | 0.052496 |

Phase별 결과(공통 32ms, 관측 시점의 마지막 Teacher 요청 phase로 분류):

| Phase | N | Teacher 거절 | Global 거절 | Patch 거절 | Global arm MAE | Patch arm MAE |
|---|---:|---:|---:|---:|---:|---:|
| approach | 339 | 0 | 0 | 0 | 0.003254 | 0.004743 |
| before_teacher | 17 | 0 | 0 | 0 | 0.001045 | 0.003584 |
| clear1 | 52 | 0 | 0 | 0 | 0.005254 | 0.011916 |
| clear2 | 103 | 0 | 0 | 0 | 0.002223 | 0.002953 |
| close | 125 | 0 | 0 | 0 | 0.001969 | 0.003823 |
| descend | 180 | 0 | 0 | 0 | 0.002253 | 0.002804 |
| lift | 181 | 6 | 9 | 4 | 0.003499 | 0.004323 |
| lower | 214 | 0 | 0 | 0 | 0.002113 | 0.003304 |
| move | 233 | 0 | 0 | 0 | 0.002652 | 0.003083 |
| open | 91 | 0 | 0 | 0 | 0.001298 | 0.003140 |
| release | 90 | 0 | 0 | 0 | 0.003409 | 0.003853 |
| retreat | 190 | 0 | 0 | 0 | 0.001797 | 0.001957 |
| terminal_hold | 99 | 0 | 0 | 0 | 0.001770 | 0.001877 |

Phase별 g/최대 오차와 모든 위반의 관절·시각·크기는 `d1.json` 및 조건별 `d1_*.jsonl`에 기록했다. 별도 FK 검사에서 Teacher/Global/Patch의 유효 목표 각각 30,137개 모두 기존 gripper-base workspace 범위 안이었다. 이 workspace 검사는 충돌 검사가 아니다.

**판단:** Teacher 상태에서는 기본 실행 가능성이 높다. 이것이 폐루프에서 방문하는 상태의 실행 가능성이나 파지 성공을 보장하지는 않는다.

## D2 — 연속 Chunk와 실행 경계

raw bag의 `learned_chunk` 또는 `policy_abort` 바로 앞 JointState로 검사를 재현했다. 기존 validator의 첫 거절 사유와 새 분석의 결과가 **232/232개에서 일치**했다. header는 직접 저장된 Goal이 아니라 당시 소스의 `post_inference_sim+0.02`로 복원한 예정 시각이다. 실행된 Goal의 controller reference 변화 시각도 50Hz 신호에서 별도로 추정했다(0.02초 해상도, 1e-5rad 변화 기준). 이 값은 내부 controller 시작 시각의 정밀 계측값은 아니다.

| 실행 | 거절 원인 | 전체 위반 항목 | 진입 경계 | 선택 Chunk 내부 | 실제 상태 범위 |
|---|---|---:|---:|---:|---:|
| global_S0 | measured_state_range | 9 | 4 | 4 | 1 |
| global_S1 | acceleration_limit | 1 | 1 | 0 | 0 |
| global_S2 | stale_image | 0 | 0 | 0 | 0 |
| patch_S0 | acceleration_limit | 1 | 1 | 0 | 0 |
| patch_S1 | acceleration_limit | 2 | 2 | 0 | 0 |
| patch_S2 | velocity_limit | 3 | 2 | 1 | 0 |

총 16개 위반 항목을 모두 보존했다. 이는 실패 횟수가 아니라 관절×목표점×제약별 항목 수이며, 일부는 첫 거절 이후 실제로 실행되지 않은 명령의 추가 위반이다.

- Global S1: 이전 마지막 목표부터 새 header까지 84ms 공백, 첫 목표까지 83ms. joint index 3의 실제 속도 0.0978 rad/s에서 요구 평균 속도 0.9397 rad/s로 바뀌어 가속도 10.1429 rad/s²가 된다.
- Patch S0: 동일 관절의 경계 가속도 10.4417 rad/s². Patch S1: joint index 0/5가 각각 -10.2963/-10.4755 rad/s².
- Patch S2: 새 Chunk의 같은 미래 시각 g 목표가 이전 예측보다 약 0.297 증가한다. 그리퍼 경계 속도 2.6208 rad/s, 가속도 26.6181 rad/s². 내부 다음 점에서도 -25.4537 rad/s²가 계산된다.
- Global S0: 실제 g=1.08507로 범위를 벗어났고, 같은 시각의 새 예측에도 경계 속도·가속도 위반이 있다. 같은 미래 시각의 팔 목표 수정은 최대 약 0.373rad다.
- **232개 예측 각각의 H=16 내부 목표끼리만** 고정 dt=0.1초로 검사하면 내부 속도·가속도 위반은 0건이다. 위 표의 “선택 Chunk 내부” 가속도는 실제 상태에서 첫 목표로 진입한 속도와 다음 구간 속도의 차이를 포함하므로 이 결과와 모순되지 않는다.
- Global S2의 마지막 Chunk는 controller 성공이다. 그 다음 관측에서 난 stale_image가 기존 코드의 `records[-1]`에 붙어 있었으므로 카메라 오류를 그 Chunk의 실행 실패로 잘못 세지 않았다. 원본 파일은 수정하지 않았다.

**판단:** 원인은 한 가지가 아니다. 초기 3개 가속도 중단은 정지·재시작과 짧은 첫 구간의 영향이 크다. 후반 Global S0/Patch S2에는 큰 정책 목표 수정 또는 실제 상태 이탈도 함께 존재한다. 경계 검사가 통과하도록 제한을 완화하는 방식은 권하지 않는다.

## D3 — Gripper와 RGB 독립 재생

정책과 CLIP을 호출하지 않았다. 저장된 승인 목표 및 Chunk 내부 시간 간격을 재생하고, 각 transaction마다 현재 실제 상태와 새 header를 사용했다. 원래의 Chunk 사이 wall time을 그대로 강제하지 않은 제어 실험이다. Teacher의 dense desired gripper를 재생할 때는 M1의 기존 수치 오차 투영만 사용했고, 별도 파일에 그 크기를 기록했다. 실제 상태는 보정하지 않았다. 범위 초과를 계속 감시해 발견 즉시 Goal을 취소했다.

| 조건 | 실행 시간(sim s) | 실제 g 최소–최대 | 범위 초과 | Camera 최대 age(ms) | 100ms 초과 probe/전체 |
|---|---:|---|---|---:|---:|
| 정지·카메라 | 70.000 | 1.000000–1.000071 | 없음 | 146.0 | 23/7682 |
| Teacher gripper | 32.567 | 0.460977–1.000071 | 없음 | 202.0 | 2/3390 |
| 저장 gripper 1 | 7.159 | 0.994965–1.000071 | 없음 | 85.0 | 0/744 |
| 저장 gripper 2 | 7.136 | 0.994965–1.000071 | 없음 | 167.0 | 9/727 |
| 저장 arm+gripper 1 | 6.995 | 0.996539–1.001717 | 재현 | 82.0 | 0/727 |
| 저장 arm+gripper 2 | 7.118 | 0.996539–1.001717 | 재현 | 185.0 | 1/723 |

**그리퍼:** gripper-only 2회는 정상이지만 arm+gripper 2회 모두 24번째 명령 중 같은 관절 자세에서 g=1.000911로 처음 초과했다. 취소까지 관측된 최대값은 1.001717이고, 두 controller 모두 취소 상태(status 5)를 확인했다. 즉시 취소했으므로 기존 rollout의 최대 g≈1.08576와 크기 자체를 비교하면 안 된다. 같은 저장 그리퍼 명령이 팔 동작에 따라 다른 실제 상태를 만드는 현상을 재현했다. 접촉/기구 결합/시뮬레이터 제어 중 어느 메커니즘인지는 접촉 센서·추가 기구 실험 없이 단정하지 않는다.

**카메라:** 인위적 지연 주입 없이, 정책 없는 정지 상태에서도 age>100ms를 재현했다. Probe 수는 clock callback에서 관찰한 횟수이며 독립 실패 episode 수가 아니다. 각 구간과 RGB header/receipt/wall timestamp는 `camera_diagnostic.json`, 원본 `frames.csv`, `camera_age_probes.npy`에 보존했다.

기존 Global S2 중단 시각은 621.018s, 당시 마지막 처리된 RGB header는 620.802s여서 age=216ms였다. 뒤이어 header 620.869s 프레임이 receipt 621.018s(149ms 지연)에 들어오고, 620.937/621.002s 프레임도 연달아 처리됐다. 이는 관측 수신·callback 갱신 지연과 일치한다. 원본 receipt는 마지막 처리된 simulation clock 값이므로 정확한 전송 시각은 아니며, Gazebo 렌더링·DDS·callback·기록 I/O 중 단일 원인까지 확정하지는 못했다. 기존 대기 조건은 “이전보다 새 프레임”만 확인하므로 오래된 프레임도 선택한 뒤 즉시 stale 판정을 받을 수 있다.

![Policy-free gripper and camera traces](artifacts/m2_diagnostics_20261117/d3_traces.png)

## D4 — posterior와 z=0

같은 Teacher 관측과 정답 action/mask로 posterior를 구하되 모델은 eval 상태를 유지했다. z=0, posterior 평균 μ, posterior 16회 표본을 비교했다. 실제 정책 API에는 GT를 전달하지 않았다. 진단용 decoder의 z=0 출력은 기존 predict와 최대 차이 0으로 일치했고, 모델 텐서 변경도 0개다. posterior에 정답 미래 행동을 주는 것은 진단용 oracle 조건이므로 실행 가능한 정책 성능으로 주장하지 않는다.

| 모델·조건 | Arm MAE(rad) | Arm 최대(rad) | g MAE | g 최대 |
|---|---:|---:|---:|---:|
| global z0 | 0.00444137 | 0.392611 | 0.00260900 | 0.079191 |
| global posterior_mean | 0.00444123 | 0.392615 | 0.00260897 | 0.079191 |
| global posterior 16표본 평균 | 0.00457502 | 0.393873 | 0.00262673 | 0.082357 |
| patch z0 | 0.00594780 | 0.395638 | 0.00380300 | 0.104560 |
| patch posterior_mean | 0.00594749 | 0.395584 | 0.00380338 | 0.104562 |
| patch posterior 16표본 평균 | 0.00579986 | 0.401123 | 0.00341858 | 0.103197 |

표본 행의 최대 오차는 **표본별 최대 오차의 평균**이며, worst draw는 Global arm 0.40913rad/g 0.08489, Patch arm 0.41538rad/g 0.10908이다. 모두 valid horizon 전체의 수치이며 D1의 실행 K 오차와 분모가 다르다.

Gripper 이벤트는 Teacher desired의 close/release/open 변화를 각각 중간값 50% crossing으로 정의했다. 해당 crossing이 포함되는 예측 창 272개에서 첫 방향성 crossing을 비교했다. 예측 창이 겹치므로 272개의 독립 episode가 아니며, 물리적 attach/detach 시간 오차도 아니다. crossing 미검출은 시간 MAE에서 제외하고 별도 분모로 보고한다.

| 모델·조건 | Crossing 미검출/272 | 검출 창 시간 MAE(ms) | 최대 시간 오차(ms) |
|---|---:|---:|---:|
| global z0 | 17 | 49.785 | 249.384 |
| global posterior_mean | 17 | 49.788 | 249.415 |
| global posterior 16표본 평균 | 17.38 | 52.215 | 270.980 |
| patch z0 | 15 | 73.500 | 229.942 |
| patch posterior_mean | 15 | 73.508 | 229.940 |
| patch posterior 16표본 평균 | 14.25 | 67.299 | 226.423 |

**판단:** μ와 z=0의 차이는 매우 작다(arm MAE 차이 Global 약 1.38e-7rad, Patch 약 3.14e-7rad). KL은 각각 약 1.42e-5/1.49e-5로 posterior가 표준정규 prior에 매우 가깝다. Posterior 표본은 Global arm MAE를 약 3.01% 악화시키지만 Patch에서는 arm 약 2.49%, g 약 10.11% 개선한다. 따라서 “posterior 효과가 전혀 없다”고 결론내리지는 않는다. 다만 이 차이만으로 Chunk 경계 중단·정지 카메라 지연·정책 없는 그리퍼 초과를 설명할 수는 없다.

학습 때의 decoder padding mask 유무도 z=0/μ에서 별도 비교했다. Global z=0 arm MAE는 mask 적용 시 0.00443708, Patch는 0.00594614로 작은 차이다. Posterior 표본의 주 비교는 deployment와 같은 no-query-mask 조건으로 잠재변수 효과를 분리했다. Scene별 paired 차이와 scene-cluster bootstrap 구간은 `d4_paired_effects.json`에 있다. 독립 scene이 3개뿐인 학습 데이터이므로 일반화 유의성 검정으로 해석하지 않는다.

## 다음 수정의 우선순위

1. **실행과 로그:** Goal header/acceptance/시작 상태를 직접 저장하고, 관측 실패가 이전 성공 Chunk에 붙는 로깅을 수정한다. Chunk 종료를 기다린 뒤 새 목표로 진입하는 현재 방식의 공백·초기 속도 연결을 설계하고, 제한값을 유지한 채 저장 명령으로 검증한다.
2. **관측:** 새 프레임뿐 아니라 신선도도 만족하는 관측을 제한된 시간 안에 기다리도록 검토한다. 기다리는 동안 hold와 timeout 동작을 명시하고 callback/기록 I/O 지연을 별도로 계측한다. 오래된 이미지를 허용하는 해결책은 사용하지 않는다.
3. **그리퍼:** 이번에 재현된 24번째 명령과 자세를 고정 회귀 사례로 삼고, 실제 범위 감시·취소를 유지하면서 팔 이동/접촉/그리퍼 제어를 분리 계측한다.
4. 위 수정 후 **기존 matched 체크포인트로** S0/S1/S2를 다시 실행한다. 이후 남은 예측 오차·불연속에 대해 학습 손실이나 KL 설정을 비교한다. 현재 결과만으로 Global/Patch의 일반화 우열을 결정하지 않는다.

## 검증과 산출물

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest tests/vla -q`: **37 passed**. 새 진단 테스트 5개는 경계/내부 위반 열거, 실제 초기 속도, gripper 물리 단위, 측정 tolerance와 명령 한계 분리, 이벤트 crossing을 검증한다.
- 원본 M2 모델·rollout manifest 및 사용한 M1 데이터 1,916개 파일 검사: 해시 불일치 0. Feature cache와 두 checkpoint의 실행 전후 SHA-256도 일치한다.
- 진단 프로그램: `m2_diagnose_offline.py`, `m2_diagnose_live.py`, `m2_diagnostic_common.py`, `m2_diagnostic_supplement.py`, `m2_diagnostic_finalize.py`, `vla/diagnostics.py`.
- 세부 결과: [`artifacts/m2_diagnostics_20261117/`](artifacts/m2_diagnostics_20261117/) 안에 D1 조건별 전체 기록, D2 모든 위반 CSV/JSON 및 각 Chunk 상세, D3 새 rosbag·RGB·시계열, D4 조건별 예측 NPZ/오차·이벤트·paired 효과, 입력/출력 해시와 소스 snapshot.
- 재학습·기존 실행 코드 수정·커밋은 수행하지 않았다.

재현 시 ROS 환경을 source하고 별도 출력 폴더를 사용한다. D4는 GPU가 필요하고, D3는 `launch_m0.sh`로 같은 카메라/position controller의 격리 Gazebo를 실행해야 한다. 기본 진단 순서는 offline → live → supplement → finalize이다. Supplement/finalize는 각각 `--output <동일 진단 폴더>`를 받는다. Live 출력은 `<진단 폴더>/d3_live`로 지정한다. 기존 sealed 결과를 덮어쓰지 않는다.
