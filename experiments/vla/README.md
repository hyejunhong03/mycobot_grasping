# CLIP–ACT VLA M0: 환경과 실행 계약

M1의 [전체 시연 기록·레이블·재생 검증](M1.md)은 완료했다.
[M1.5 CLIP 공간 정보 Probe](M1_5.md)도 완료했다.
[M1.5 결과](M1_5_RESULTS.md)를 바탕으로 [M2 Global/Patch ACT](M2.md)를 구현·비교했다.
[M2 결과](M2_RESULTS.md): 과적합 평균 오차 검사는 통과했으나 두 모델 모두 폐루프 0/3으로,
M2 최종 완료와 M3 진행은 보류한다.
[재학습 전 D1–D4 진단](M2_DIAGNOSTICS_RESULTS.md)을 완료했다. Chunk 실행 경계,
정책 없이 재현되는 카메라 지연과 팔 이동 중 그리퍼 범위 초과를 조사했다.
후속 [실행기 수정·재검증 결과](M2_EXECUTION_FIX_RESULTS.md)에 원인 분리와 변경 사항을 정리했다.
[D5 Patch 정체·파지 실패 분석](M2_D5_RESULTS.md)은 headless S0의 70초 로그를
Teacher와 비교한 결과다. 추가 학습 없이 접근 경로 이탈, 부분 닫힘, 첫 실행 목표의 정체를 확인했다.
[동일 체크포인트 E0/E1 실행 주기 비교](M2_E0_E1_RESULTS.md)에서는 E1의 두 번째 목표
실행을 확인했지만 파지 거리는 개선되지 않았고, 다음 그리퍼 명령의 제한 위반으로 중단됐다.
[D6 Teacher/폐루프 하강 예측 비교](M2_D6_RESULTS.md)에서는 정상 Teacher 관측의 하강은
재현하지만 E0/E1 방문 상태의 전체 16개 미래 목표에도 파지 위치가 없음을 확인했다.
[D7 RGB·q/g 교차 입력과 최초 2초 분석](M2_D7_RESULTS.md)에서는 관측된 q/g 변화에 대한
큰 출력 민감도와 초기 목표 오차의 누적, 실제 공간 경로 이탈을 확인했다.
[D8–D10 대기 모호성·팔/그리퍼 분리·실제 교란 검증](M2_D8_D10_RESULTS.md)에서는
초기 대기의 미래 라벨 충돌과 q5의 작은 실제 편차를 증폭하는 국소 실행 실패를 확인했다.

카메라 view는 [camera.yaml](../../configs/vla/camera.yaml)로 설정한다. 현재 VLA 실행
스크립트에는 사용자 요청에 따른 반시계 90도 view가 적용되어 있다. 아래 기존 M0 측정은
변경 전 기본 `camera_rpy="0 -1.5708 0"`에서 얻은 결과다.

연구계획서 v3의 M0를 위한 Gazebo 감사 도구다. 7D 수동 명령, 제어기 메시지,
시간 처리, 오류 취소, 기존 IK Teacher의 수집 속도를 확인한다.
CLIP–ACT 학습과 조밀한 데이터 기록/재생은 다음 마일스톤인 M1 이후 범위다.

## 재현

저장소 루트에서 빌드한다. ROS 2 Humble/Gazebo Classic 11 및 기존 저장소의
의존성에 더해 Python의 numpy, PyYAML, OpenCV를 사용한다.

```bash
cd /home/hhj/mycobot_grasping
source /opt/ros/humble/setup.bash
colcon build --packages-select mycobot_280_gazebo mycobot_description --symlink-install
python3 -m unittest discover -s tests/vla -v
```

터미널 1에서 전용 시뮬레이터를 시작한다.

```bash
bash experiments/vla/launch_m0.sh
```

터미널 2에서 검사를 실행한다. 출력 경로는 아직 존재하지 않는 디렉터리여야 한다.

```bash
bash experiments/vla/run_m0.sh --output experiments/vla/artifacts/my_m0_run --episodes 20
```

두 스크립트는 `ROS_DOMAIN_ID=121`, `ROS_LOCALHOST_ONLY=1`,
`GAZEBO_MASTER_URI=http://127.0.0.1:11355`를 함께 사용한다.
GUI·기존 Grounding·Depth를 끈 전용 시뮬레이션이며 로봇 하드웨어 실행용이 아니다.
동시에 다른 제어 노드를 이 도메인에서 실행하지 않는다.

마지막 검사는 `/reset_simulation`을 호출한다. 검사가 끝나면 터미널 1에서
Ctrl-C로 Gazebo를 종료하고, 다음 실행 전에 새로 시작한다. 설치된
gazebo_ros2_control은 clock 역행 후 제어 갱신을 즉시 회복하지 않았다.
따라서 현재 계약은 **목표 취소 → 실행 금지 상태 유지 → Gazebo 재시작**이다.
평소 episode 초기화는 clock을 되돌리지 않고 home/open → 큐브 재배치 →
Observation Pose 순서로 수행한다.

## 확정한 인터페이스

- [m0.yaml](../../configs/vla/m0.yaml): 관절 순서·한계, 그리퍼 매핑, H/K/Δt.
- [topic_map.yaml](../../configs/vla/topic_map.yaml): 입력·레이블·평가 전용 토픽과 필드.
- [contracts.py](../../vla/contracts.py): 비정상 출력, 지연, 이미지 누락, episode/clock 검증.
- [ros_executor.py](../../vla/ros_executor.py): 팔/그리퍼 동시 요청 및 실패 시 취소.

행동은 `H×7 = [q1…q6 (rad), g]`, `g=0`은 닫힘, `g=1`은 열림이다.
`q_drive=-0.74+0.89*g`를 `[1,1,-1,-1,-1,1]`에 곱해 6개 그리퍼 관절로 보낸다.
개구폭이 g에 선형이라는 뜻은 아니다. 수치 오차 때문에 실제 g가 약 1.0000005까지
관측되어 측정값에는 1e-4 허용 오차를 두었다. 명령의 [0,1] 범위는 엄격하며
범위 밖 명령을 자동으로 자르지 않는다.

현대식 `/controller_state`의 `reference.positions`는 학습 목표 후보,
`feedback.positions`와 `/joint_states`는 실제 상태다. 기존 `/state`에서는
`desired.positions` / `actual.positions`를 사용해야 한다. 두 필드를 바꿔 쓰지 않는다.

RGB는 640×480 rgb8이고 black square pad → bicubic 224×224까지 시각 확인한다.
CLIP 정규화와 가중치 로딩은 이 감사에 포함되지 않는다. CameraInfo와 실제 URDF를
보존하여 이후 카메라 위치·intrinsics를 추적할 수 있게 했다.

## 시간과 실패 처리

Simulation time은 이미지·상태·궤적의 기준이고 monotonic wall time은 지연 및
watchdog 기준이다. H=16, K=2, Δt=0.1초로 정의한다. 지연된 Chunk에서
`t_obs+(k+1)*Δt > now+0.1`인 앞의 K개만 선택한다. 시각을 앞으로 다시 붙이지 않는다.
남은 목표가 없으면 새 목표를 보내지 않고 재관측해야 한다.

미래 header.stamp만 지정하면 첫 목표를 향한 보간이 시작 시각 전에 일어났다.
현재 위치를 `time_from_start=0`에 명시한 hold anchor를 추가해 해결했다.
팔과 그리퍼에는 동일한 header와 목표 시각을 사용한다. 위치만 지정하며 모든
Chunk 지점에 속도 0을 강제로 넣지 않는다. header=0은 즉시 시작,
과거 header라도 남은 지점이 미래이면 실행 가능한지 별도로 검사한다.

한쪽 거절·watchdog·clock 역행 시 수락된 목표를 취소하고 종료 결과를 확인한다.
clock 역행은 epoch를 증가시키며 새로운 관측과 Chunk도 재시작 전까지 거절한다.
기존 Teacher/home/look/gripper 도구도 결과 status와 error_code를 확인하도록 고쳤다.

속도·가속도 검사는 샘플 목표 사이의 차분 검사다. 연속 보간 궤적의 동역학,
충돌, 임의 물체 배치의 안전성을 보장하는 실행기는 아니다. M0는 기본 큐브 장면과
작은 수동 변위로 제한한다. 이후 VLA 폐루프에는 관측 버퍼, 정지/재관측 상태기계,
추종 오차 감시, 연속 궤적 검증을 연결해야 한다.

## 검증과 산출물

단위 테스트는 그리퍼 round-trip, NaN·한계 위반, 첫 목표 도달 가능성,
150/300ms 지연, 빈 Chunk, RGB 누락/재사용, clock/episode 불일치,
ROS timestamp/anchor, 결과 실패 및 timeout을 검사한다. 실시간 감사는
7D 목표, header=0/미래/과거, 지연 Chunk, 부분 수락, watchdog, clock reset을 검사한다.

`artifacts/<실행명>/`은 Git에서 제외한다.

| 파일 | 내용 |
| --- | --- |
| `report.json` | 버전·토픽·실측 주기·결과·20회 통계·소스 해시 |
| `parameters.json`, `robot.urdf`, `source.diff` | 실제 실행 설정과 모델 |
| `*_rgb.png`, `*_rgb_224.png` | 원본/전처리 후 화면 확인 |
| `*_actions.jsonl` | Teacher 요청 전체 목표·수락 UUID·결과·sim/wall 시각 |
| `ep*_teacher.log` | Teacher 실행 로그 |
| `ep*_object.npy` | 평가 전용 `[sim_s,x,y,z,vx,vy,vz]` 배열 |

`MYCOBOT_ACTION_TRACE` 환경변수를 지정한 기존 동작 도구도 같은 JSONL을 쓴다.
request/accepted/result 시각과 요청 header를 기록하며, 실제 첫 운동 시각을
별도로 추정한 값은 아니다. M1에서는 연속 controller state 및 attach/detach 사건을
추가로 수집해야 한다.

Teacher 성공은 정상 종료, 초기 높이보다 3cm 이상 상승을 0.5초 유지,
종료 후 마지막 1초 동안 place 중심 오차 <2cm, 바닥 높이 오차 <5mm,
선속도 <1cm/s를 모두 만족해야 한다. 현재 20회는 **같은 큐브·같은 위치 반복**이며
기존 grasp_attach를 사용한다. VLA 성능이나 다양한 장면의 일반화 성공률이 아니다.
episode 길이는 Teacher 프로세스 시작부터 종료까지, reset 시간은 home/open부터
Observation Pose 정착까지의 wall time이다. 성공 평가용 1.2초 tail은 별도로 기다린다.

실측 결과와 실행별 범위는 [m0_results.json](m0_results.json)에 보존한다.

## B0–B3 데이터 수정 실험

초기 대기 제거와 복구 시연 추가를 분리하는 설정은 [b_series.yaml](../../configs/vla/b_series.yaml)에 있습니다. `b1_rephase.py`는 원본 M1을 보존한 별도 시간 정렬 데이터를 만들고, `b_recovery.py`는 실제 교란 자세에서 새 IK Teacher 시연을 수집합니다. `b_train.py`와 `b_evaluate.py`는 기존 정규화의 B0–B3 비교 후 입력 정규화만 바꾸는 후속 실험을 지원합니다. 학습 중인 정책의 실행 경로에는 IK를 추가하지 않습니다.

검증은 `b_integrity.py`, 분석은 `b_analyze.py`, 최종 보고서는 `b_report.py`로 생성합니다. 결과는 `artifacts/b_series_20261118/`에 저장됩니다. 완료 여부는 해당 폴더의 로그와 `pipeline_complete.json`으로 구분합니다.

완료된 비교 결과와 후속 수정 우선순위는 [B_SERIES_RESULTS.md](B_SERIES_RESULTS.md)에 정리했습니다. 복구 Teacher 24개는 성공했으나, 정책의 22회 평가에서 Full Success는 0회였습니다.

## R1–R2 Balanced Recovery Sampling

기존 정상 6개와 복구 24개 시연을 재사용하며, 미래 실행 목표에 실제 교정 행동이 포함된 관측을 별도 그룹으로 분류합니다. [r_series.yaml](../../configs/vla/r_series.yaml)의 정상/교정/복구 이후 비율을 배치 누적 기준으로 유지합니다. R1(50/30/20)과 R2(70/20/10)는 각각 3,000 update를 학습했고 B1과 같은 폐루프 및 q5 국소 교란 평가를 완료했습니다.

[R_SERIES_RESULTS.md](R_SERIES_RESULTS.md)에 정상 재현 손실과 복구 오차 감소, 실행 제한 위반을 함께 보고합니다. R1의 정상 행동 보존 기준 미충족으로 R3(6,000 update)는 보류했습니다. 본 비교 12회와 별도 시간 지연 오류 재실행 1회에서 파지 성공은 없었습니다. 산출물과 Gazebo 외부 카메라 WebM은 `artifacts/r_series_20261118/`에 있습니다.

`r_prepare.py` → `r_train.py` → `r_evaluate.py` → `r_analyze.py` 순서로 실행하며, `r_integrity.py`는 원본·체크포인트·평가 계약을 검증하고 `r_report.py`는 보고서와 비교 그림을 생성합니다. 기존 산출물 폴더에 학습·평가를 덮어쓰지 않습니다. `r_retry.py`는 이번 R2 교란 실행의 시간 지연 오류를 따로 재현한 일회성 반복입니다.

## F0/F1 B1 fine-tuning (진행 중)

사용자 계획서에 따라 B1에서 새 AdamW, 고정 LR 1e-5로 F0(정상만)와 F1(70/20/10)을 각각 2,000회 학습했습니다. 체크포인트는 `artifacts/f_series_20261118/models/{F0,F1}/step_{500,1000,2000}.pt`입니다. B1 가중치 및 초기 z=0 출력 일치를 확인했습니다. 두 조건 모두 저장 시점에서 정상 보존 기준을 통과하지 못해, 2,000회 가중치를 채택하지 않고 진단 목적으로 평가합니다. 선택 기준과 결과는 `selection.json`에 있습니다.

장시간 작업은 사용자가 로컬에서 다음 명령으로 이어 실행합니다.

```bash
cd ~/mycobot_grasping
bash experiments/vla/run_f_remaining.sh
```

이 스크립트는 추가 K2 오프라인 평가 → 실제 ±0.005rad q5 국소 평가 → 모델별 정상 S0 3회 및 초기 q5 +0.005rad 1회 → 기본 분석 순서입니다. 완료된 모델별 평가를 SHA/CLIP 무결성 확인 후 건너뛰며, 미완료 기록은 `interrupted/`로 보관하고 해당 모델을 다시 평가합니다. 학습을 다시 하지 않습니다. 정상 첫 실행의 외부 관찰 카메라 영상은 WebM입니다. 동일 실행기와 안전 제한을 유지합니다.

현재 B1/F0 국소 각 12개 완료, F1 국소 7개에서 로컬 실행 인계를 위해 중단했습니다. 전체 폐루프와 그리퍼 접촉/상태 및 이벤트 상세 분석, 최종 무결성 보고는 아직 완료되지 않았습니다. 기존 `f_pipeline.py`를 다시 실행하지 말고 위 이어 실행 스크립트를 사용합니다.

F-series 로컬 평가 완료 후 결과는 [F_SERIES_RESULTS.md](F_SERIES_RESULTS.md)에 정리했습니다. 12회 전체 실행 및 36개 국소 평가를 검증했으며 Full Success는 0회입니다. F1은 정상 접근 정체, B1/F0는 접촉 후 gripper actual range 중단으로 구분합니다.


## W1: 실제 실행 horizon 가중 (2단계)

목적은 index 1·2의 정확도 향상이 실제 접근/파지에 도움이 되는지 검증하는 것입니다. B1과 동일 정상 6개, 초기화 seed, 배치 순서, LR schedule, 3,000 update를 사용하며 B1 fine-tuning이 아닙니다. Loss의 arm/gripper reconstruction에 index 1·2=4, 나머지=1을 적용하고 `sum(mask*weight)`로 정규화합니다. KL=10 및 gripper 상대 가중치는 유지합니다. 제안 가중치이며 최적값으로 검증되지 않았습니다.

```bash
cd ~/mycobot_grasping
bash experiments/vla/run_w1_train.sh
```

학습 후 같은 관측의 B1/F0/W1 오프라인 비교를 자동 실행합니다. `artifacts/w1_series_20261118/comparison.json`에 첫 관측별 TCP, K2/H16 및 대체 index 2·3 오차를 저장합니다. B1과의 minibatch SHA 일치를 검사하고 고정 마지막 3,000회 가중치를 평가합니다. 파일 이름 `best.pt`는 기존 로더 호환을 위한 이름이며 평균 MAE로 선택한 체크포인트가 아닙니다. F0는 추가 2,000회 학습된 참고군이므로 W1과 학습량이 같은 통제군은 아닙니다.

이 스크립트는 시뮬레이션·그리퍼 한계 변경·W2 학습을 하지 않습니다. 오프라인 개선은 파지 성공의 증명이 아닙니다. 실제 경로 유지와 파지는 후속 폐루프에서 확인하고, measured_state_range 및 접촉 상태는 별도의 3단계 진단 대상으로 유지합니다. S1 장면 평가 여부는 사용자 표현 확인 후 정합니다. 기존 출력이 있으면 덮어쓰지 않습니다.

## G1–G4 Gripper 독립 진단

```bash
cd ~/mycobot_grasping
bash experiments/vla/run_gripper_independent.sh
```

G1 정지+OPEN(15초), G2 B1/F0 팔 이동+OPEN+큐브 없음, G3 같은 팔 목표+OPEN+큐브 있음, G4 B1/F0 저장 팔/그리퍼 목표 재생의 7조건을 각 1회 수행합니다. 큐브 없음은 workspace 밖 x=0.6m로 옮기는 방식입니다. 재학습/정책 추론/한계 완화는 없습니다. 기존 정규화 상태 watchdog을 그대로 두므로 최초 중단 이후 물리 상태는 관측되지 않습니다.

기존 W1 평가의 normal_00 제출 목표를 사용합니다. chunk 안의 시간 간격은 유지하되 현재 시각과 실측 anchor로 재생하므로 원래 정책 실행의 inter-chunk 간격이나 폐루프 관측을 정확히 재현하는 것은 아닙니다. G2/G3/G4 간 같은 replay 방식을 사용합니다. 비교군이 모두 접촉 시점까지 도달했는지 먼저 확인해야 합니다.

산출물은 `artifacts/gripper_independent_20261118/`입니다. 각 조건의 `joint_controller_trace.jsonl`에 전체 JointState 위치/속도와 arm/gripper controller의 관절 이름 및 Desired/Actual 위치/속도를 저장합니다. `limits_and_mapping.json`, `robot.urdf`, `contacts.json`, `commands.json`, `diagnostic_result.json`과 `analysis.json`에서 command g 범위와 각 URDF 물리 한계를 분리합니다. 엄밀한 초과와 1e-4rad 초과 시각을 함께 보고하며 후자는 진단 통계이고 새 안전 임계값이 아닙니다.

사전 확인된 실제 URDF: drive `gripper_controller`의 lower=-0.74, upper=0.15rad이며 command CLOSED/OPEN과 동일합니다. 나머지 연동 관절은 ±부호에 따라 [-0.8,0.2] 또는 [-0.2,0.8]rad입니다. 따라서 이 모델에서 drive g>1은 단순히 별도 OPEN 기준을 넘은 것뿐 아니라 명목 URDF 상한 초과이기도 합니다. 실행 때 다시 로드된 URDF로 확인합니다. 이번 스크립트는 ROS 원시 기록을 저장하며 별도 영상 녹화는 하지 않습니다.

G1~G4 완료 분석: [GRIPPER_DIAGNOSTICS_RESULTS.md](GRIPPER_DIAGNOSTICS_RESULTS.md). Active 재생과 watchdog이 꺼진 terminal hold를 분리했습니다. G3/G4 B1 접촉 후 초과 및 G4 F0 유지 구간 초과를 확인했으며, 유지 구간까지 감시하는 후속 검증은 아직 필요합니다.

## G5–G8 그리퍼 추가 진단

```bash
cd ~/mycobot_grasping
bash experiments/vla/run_gripper_followup.sh
```

G5는 기존 7조건을 재생하되 마지막 제어 목표에 동일 자세의 2초 유지점을 추가하여 기존 executor watchdog/취소와 상세 기록이 유지되게 합니다. Collector의 별도 terminal hold는 0초입니다. 이전 실험의 무감시 hold와 제어 목표가 정확히 동일한 것은 아니며, 이번 baseline과 margin 조건은 같은 방식으로 비교합니다.

G6는 실행 시 받은 robot_description의 관절 한계·mimic 태그·ros2_control interface를 저장하고 `gz sdf -p` 변환 결과와 비교합니다. 변환 SDF는 엔진 내부 실제 모델 상태 덤프가 아닙니다. 현재 확인된 6개 position command interface는 각각 직접 제어되며 mimic 태그는 없습니다. Controller YAML/Xacro 사본도 저장합니다. 정적 구조 확인만으로 접촉 초과의 근본 원인을 확정하지 않습니다.

G7은 OPEN 목표만 0.005rad 안쪽(0.145rad)으로 둔 정지·팔 이동 조건 5개, G8은 같은 여유 조건의 B1/F0 저장 목표 재생 2개입니다. G8은 original g를 `g' = g * (1 - 0.005/0.89)`로 변환하여 CLOSED를 보존하면서 OPEN endpoint를 줄이는 명시적 명령 개입입니다. 측정값 clipping이나 기존 매핑/정규화/URDF 한계 수정이 아닙니다. 실제 변환 후 targets와 원본 파일 해시를 기록합니다. 모든 margin은 단일 pilot 값이며 최적값이 아닙니다.

총 14회 시뮬레이션과 G6 정적 점검을 수행합니다. 원본 G1~G4 결과를 보존하고 `artifacts/gripper_followup_20261118/`에 저장합니다. 학습이나 정책 추론, 영상 녹화는 없고 ROS 원시 기록과 관절/접촉 JSONL을 저장합니다. 완료 후 baseline/margin의 접촉 여부·유지 구간·범위 초과를 함께 비교해야 합니다. 접촉을 회피해서 초과가 사라진 결과와 같은 접촉에서 물리 여유가 확보된 결과를 구분합니다.

G5~G8 완료 보고서: [GRIPPER_FOLLOWUP_RESULTS.md](GRIPPER_FOLLOWUP_RESULTS.md). 14조건 완료, baseline 및 0.005rad margin의 접촉 조건 각 4/4가 범위 초과로 취소됐습니다. margin 조건은 채택하지 않았고 물리/제어 경로 원인 조사가 남아 있습니다.

P3-A 완료: [GRIPPER_P3A_RESULTS.md](GRIPPER_P3A_RESULTS.md). open_loop_control true/false 각각 6회, 동일 3조건에서 범위 초과. 기존 센서의 접촉 wrench 비영 값과 연동 편차를 확인했으며, false를 해결책으로 채택하지 않았습니다. P3-B/C/D는 미실행입니다.

## P3 일괄 로컬 실행

```bash
cd ~/mycobot_grasping
bash experiments/vla/run_p3_bundle.sh
```

설정: `configs/vla/p3_bundle.yaml`. A의 완료된 true/false 결과는 출처 해시와 함께 재사용합니다. 새 baseline 및 B/C/D는 각각 독립 Gazebo에서 같은 G2/G3/G4 × B1/F0 6회씩 실행합니다(최대 신규 24회). PID나 여유 조건을 다음 실험에 누적하지 않습니다.

- B: gripper_control=position_pid. 기존 kp=0.05, ki=0, kd=0.002를 고정합니다. 설치 플러그인의 PID 적용 범위와 팔 추종도 점검할 필요가 있으며, 정상 초기 자세/작은 이동 추종 실패 시 접촉을 건너뜁니다. 임의 재튜닝은 하지 않습니다.
- C: 손가락 표면 contact_min_depth=0.0001m(0.1mm)만 변경. 충돌 형상·마찰·kp/kd·관절 제한은 유지합니다. 파일럿 값으로 최적값이 아닙니다.
- D: ros2_control의 5개 follower에 mimic=gripper_controller와 기존 부호 multiplier를 넣어 플러그인 command coupling을 사용합니다. URDF kinematic mimic tag나 물리적 closed-loop constraint는 추가하지 않습니다. 실제 연동각이 보존되는지는 결과로 평가합니다.

각 시뮬레이션에서 작은 비접촉 gripper 움직임(.98→1)을 먼저 검사합니다. 기존 안전 범위/속도 검사는 유지하고 추가적인 setup 추종 기준(arm 0.005rad, g 0.02)을 사용합니다. 이는 파지 성공 기준이 아닙니다. setup 실패는 명시적으로 기록하고 해당 접촉 실험을 건너뜁니다. baseline 실패 시 B/C/D 접촉 비교 자체를 건너뜁니다. 개별 B/C/D 실패는 다른 독립 조건을 막지 않습니다.

결과는 `artifacts/p3_bundle_20261119/status.json`, `summary.json` 및 조건별 원시 로그에 저장합니다. 완료 상태가 기록된 조건은 재실행하지 않습니다. 상태 기록 없는 미완료 디렉터리는 덮어쓰지 않고 중단합니다. 중단된 조건을 성공/무초과 사례로 집계하지 않습니다. 접촉 wrench·실측 effort·관절 상태를 기록하나 effort를 관절 반력으로 동일시하지 않습니다. 모든 실행은 attach 유지 및 기존 watchdog을 사용하며, 학습·정책 교체·한계 완화·측정값 clipping은 하지 않습니다.

### P3 B/D 수정 재실행

`bash experiments/vla/run_p3_bd.sh`는 B와 D를 순차 실행하고 마지막에 합산 summary를 출력한다. 기존 실패 결과는 보존하며 `artifacts/p3_bd_YYYYMMDD_HHMMSS/`에 새 결과를 저장한다. 각 조건은 무접촉 사전 점검을 통과해야 G2/G3/G4 × B1/F0 6회로 진행한다. 실패해도 다음 조건을 실행하며 설정 실패를 파지 실패로 집계하지 않는다.

B: gazebo_ros2_control 0.4.10의 `position_control_method_`는 GazeboSystem 단위다. Gripper PID를 활성화하면 같은 시스템의 Position 팔도 PID 경로로 선택되므로, position 팔 + position_pid gripper 조합에서는 URDF의 ros2_control 시스템을 6+6으로 분리한다. 팔 PID나 그리퍼 gain은 추가/변경하지 않는다. 당시 위반 관절을 복원할 수 없으므로 기존 B 로그의 정확한 위반 수치까지 이 소스로 입증한 것은 아니다. 사전 점검의 목표·실측 q/g·팔 한계·예외를 실행 전에 저장한다.

D: 플러그인이 follower의 command/state 이름에 `_mimic`을 붙이는 계약에 맞춰 controller joints와 전송 goal 이름을 변경한다. 여섯 관절의 목표 값과 순서는 유지하며 plugin이 follower 목표를 drive 값에서 복사한다. 계측에서는 suffix만 물리 관절 이름으로 복원하고 측정값은 변경하지 않는다. raw ROS bag에는 원래 transport 이름이 남는다. 기계적 구속 실험이 아닌 software mimic 실험이다. 정책 실행 기본값과 물리 한계는 유지한다.

공식 버전 소스: https://github.com/ros-controls/gazebo_ros2_control/blob/0.4.10/gazebo_ros2_control/src/gazebo_system.cpp

검증: 실제 xacro 생성 및 controller YAML/goal 이름 일치(B/D/default), Python 문법과 shell 문법 확인. 실제 동작/추종 성공은 재실행 결과로 판단한다.


## E1/E2/E3 학습량·시각 위치 보조 손실·상태 의존 비교

구현 및 실행 방법은 [E_SERIES.md](E_SERIES.md)에 정리했다. C0와 같은 46개 데이터로 E1 24,000 update, E2 위치 보조 손실, E3 상태 토큰 마스킹/노이즈를 독립 비교한다. 실제 학습·평가 결과는 `artifacts/e_series_20261123/REPORT.md`에 누적한다. 준비 완료와 성능 검증 완료를 구분한다.
