# P1/P2 확인 및 P3-A 준비

## P1: 현재 명령 적용 경로

로컬 설치 버전은 gazebo_ros2_control 0.4.10, joint_trajectory_controller 2.53.1이다. 실제 URDF는 6개 gripper position command interface, pos PID 파라미터 없음, mimic 태그 없음이다. 설치 패키지와 같은 upstream tag를 확인했으며, Debian 배포 바이너리가 해당 소스와 비트 단위로 동일함을 검증한 것은 아니다.

[GazeboSystem 0.4.10 소스](https://raw.githubusercontent.com/ros-controls/gazebo_ros2_control/0.4.10/gazebo_ros2_control/src/gazebo_system.cpp)의 write에서 POSITION은 SetPosition(0, cmd, true)와 SetVelocity(0, 0.0)을 호출한다. POSITION_PID는 위치 오차로 PID 출력을 계산해 SetForce로 전달한다. 현재 position 경로의 위치 지정을 물리적 서보 힘 추종과 동일하게 해석하면 안 된다. 접촉 제약과 위치 지정의 단계별 상호작용이 오차를 만드는지는 physics-step 계측 없이는 확정하지 않는다.

[JTC 2.53.1 소스](https://raw.githubusercontent.com/ros-controls/ros2_controllers/2.53.1/joint_trajectory_controller/src/joint_trajectory_controller.cpp)에서 open_loop_control은 trajectory 시작 전 기준을 last_commanded_state와 state_current 중 선택하는 데 사용된다. position interface에서는 desired positions를 command interface로 전달한다. false 설정만으로 position 명령이 힘 기반 PID로 바뀌지 않는다. 따라서 P3-A가 개선되지 않아도 피드백 제어 일반이 효과 없다는 결론은 아니다.

## P2: 기존 14조건 재분석

산출물: `artifacts/gripper_physics_20261119/P2_existing.json`.

각 관절에 대해 `q_actual[j] - multiplier[j] * q_actual[drive]`를 계산하고, 첫 기록 접촉 전후의 최대 절대 편차를 비교했다. 별도로 controller Desired/Actual 오차를 저장했다. B1 OPEN 접촉 조건 G5_G3_B1의 접촉 후 최대 연동 편차는 약 0.02567rad, B1 정책 목표 G5_G4_B1은 약 0.02145rad였다. 명령에 동일 부호·비율을 주는 것과 실제 접촉 시 그 관계가 유지되는 것은 다르다. 단일 drive 기반 패드 기하 추정의 한계도 고려해야 한다.

기존 접촉 로그에는 collision pair, position, depth가 있었지만 wrench가 저장되지 않았다. 현재 양쪽 pad contact ROS 메시지에는 total_wrench/wrenches 필드가 있어 신규 진단에서는 이를 기록한다. 값이 실제로 유효하고 비영인지 결과에서 확인해야 하며, 접촉 법선힘/반력의 부호·좌표계 확인 전에 스칼라 힘으로 단정하지 않는다. JointState effort는 구동 effort 관측이며 별도의 joint reaction wrench 센서값이 아니다. 관절 반력의 직접 계측은 이번 구현 범위 밖이다.

## P3-A: 단일 변수 비교

```bash
cd ~/mycobot_grasping
bash experiments/vla/run_gripper_p3a.sh
```

독립 Gazebo 두 세션에서 `gripper_trajectory_controller.open_loop_control=true/false`를 비교한다. 각 세션에서 G2/G3/G4 × B1/F0 = 6회, 총 12회다. 같은 원본 목표, margin=0, 동일 controller·물리·매핑·안전 제한, 같은 2초 감시 hold를 사용한다. 실행 중 parameter 조회 및 실제 생성 controller YAML을 저장하고, 두 YAML의 변경이 해당 boolean 하나뿐인지 assert한다. default launch 동작은 true로 유지한다.

접촉 메시지의 wrench/normal 및 JointState effort 기록을 두 조건 모두에 추가했다. 별도 force/effort 제어 전환이나 충돌 제거는 없다. 결과는 `artifacts/gripper_physics_20261119/P3A_true`와 `P3A_false`에 저장한다. 저장된 목표 재생은 원래 폐루프 inter-chunk 지연을 그대로 재현하지 않는다.

## 이후 P3-B/C/D

A 결과를 먼저 확인한다. B는 현재 구현의 position/position_pid 차이를 점검하되 PID 계수까지 변수가 되므로 임의 전환하지 않는다. C는 collision/contact 설정 중 단일 수치를 정해 비교하며 충돌 제거를 하지 않는다. D는 실제 연동 편차를 근거로 명령/제약 구현을 검토하되 데이터 계약·모델 의미를 바꾸는 변경을 먼저 도입하지 않는다. B/C/D는 아직 구현·실행하지 않았고 P3 전체 완료로 보고하지 않는다.
