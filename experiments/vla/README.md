# CLIP–ACT VLA M0: 환경과 실행 계약

다음 단계: [M1 전체 시연 기록·레이블·재생](M1.md).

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
