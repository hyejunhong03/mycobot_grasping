# M2 실행기 수정·재검증 — 2026-11-17

**실행기 수정과 검증을 완료했다. Teacher 대조 실험과 학습 정책의 전체 과제 성공 여부는 별도로 평가한다. M2 완료를 선언하는 보고서는 아니다.**

Frozen CLIP–ACT 구조·가중치·학습 데이터·카메라·기존 관절 범위/속도/가속도 제한을 유지했다. 기존 기록은 덮어쓰지 않았고 새 실험은 `artifacts/m2_execution_fix/`에 보존했다. 재학습이나 커밋은 하지 않았다.

## 반영한 수정

1. **관측과 현재 피드백 분리:** RGB는 새 프레임이면서 age≤100ms이고 관절 보간이 가능한 경우에만 사용한다. 추론이 끝난 뒤에도 age를 다시 검사해 만료 예측을 버린다. 제어 프로세스에서 depth=1의 최신 관절/RGB 구독을 사용하고 dispatch 직전 age≤20ms를 검사한다. 관측/피드백은 각각 wall 0.5/0.25초 이내에 준비되지 않으면 중단한다.

2. **동작 중 추론:** 별도 프로세스에서 기존 CLIP–ACT를 실행하고 ROS callback은 계속 처리한다. 단일 요청만 허용하며 응답 ID를 검사한다. RGB 전송 후 기존 HWC 기반 CHW 메모리 배치를 복원해 실시간 경로와 같은 연산 경로를 유지했다. 동일 M1 프레임에서 Global/Patch 출력 차이는 각각 0이었다(각 5회).

3. **Chunk 교체:** 기존 Goal의 완료를 기다리지 않고 다음 관측·추론을 준비한다. K=2는 한 Goal의 미래 목표 수이고 두 점 실행 완료 전에 교체할 수 있다. 최대 재준비 주기는 0.2초, 이전 마지막 목표 0.12초 전 준비를 시작한다. header는 dispatch 시각으로 두어 기존 +20ms 대기를 제거했다. H=16, Δt=0.1초, 관측 기준 절대 목표 시각과 예측값은 유지한다. blending, 목표 clipping, 시간 재배치, 제한값 완화는 하지 않았다.

4. **실제 상태 감시·취소:** 실행 및 추론 대기 중에도 실제 범위와 controller 결과를 검사한다. 오류 시 두 controller와 늦게 수락되는 Goal까지 취소한다. 교체로 취소된 Goal과 예상하지 못한 중단을 구분한다. status=5의 정상 교체/종료는 모든 목표점 도달 성공을 의미하지 않는다.

5. **ROS 처리·기록:** active episode 동안 SingleThreadedExecutor에 노드를 한 번 등록해 재사용한다. 이전 `rclpy.spin_once(node)` 루프의 매 callback 등록·해제 비용을 제거했다. 관절 보간은 전체 배열을 매번 변환하지 않고 필요한 두 표본만 찾는다. 원본 관절·controller state·RGB 기록은 독립 ROS 프로세스로 분리해 제어/추론 부하가 기록 callback에 쌓이지 않도록 했다. 기록 오류는 부모에 전달하며 매 100ms 이내 주기로 확인한다. M1 수집기의 기본 기록 동작은 유지했다.

6. **실패 기록:** 관측 실패를 이전 성공 Chunk에 붙이지 않는다. 실패 단계·시각·관련 명령 index, 실제 state/velocity/header, Goal 수락 시각, 교체·취소 결과를 직접 저장한다. 손가락 접촉은 평가·원인 분석용으로 기록하고 정책 입력으로 사용하지 않는다.

## 그리퍼 초과 원인 분리

수정 전 Global S0의 승인된 24개 명령을 정책 없이 재생했다. 그리퍼 명령과 팔 궤적을 유지하고 큐브만 옮긴 대조 실험이다. 원래 inter-chunk wall time은 강제하지 않고 기존 진단과 같은 내부 시간 간격을 사용했다.

| 큐브 조건 | 실제 g 최대 | 범위 초과 | Pad 접촉 |
|---|---:|---|---|
| 기존 위치 | 1.001716849 | 재현·취소 | [['cube::link::collision', 'mycobot_280::gripper_left1::gripper_left1_collision']] |
| 제거 | 1.000070546 | 없음 | 없음 |

왼쪽 패드와 큐브 접촉 직후 실제 범위 초과가 발생했고, 큐브를 치우면 같은 명령이 정상 종료됐다. 이 사례의 직접적인 발생 조건은 **열린 손가락으로 큐브를 밀어 넣는 궤적과 접촉**이다. 이를 그리퍼 명령 단위 변환 오류로 볼 근거는 없다. 접촉 solver/position interface가 범위 초과를 만드는 세부 역학까지 독립적으로 규명한 것은 아니다. 충돌을 끄거나 실제 상태를 clamp하지 않았으며, 범위 초과 시 진행 중 Goal을 취소한다.

## 최종 Teacher 대조 실험

동일한 관측·현재 상태·시간·범위 검사와 streaming 실행기에 저장된 M1 desired 목표를 넣었다. 이 모드만 시연 시각과 정답 행동을 사용하며 정책 평가와 분리한다.

| Scene | 제출 Goal 쌍 | 전체 시연 | Lift 유지(s) | 최종 place 오차(mm) |
|---|---:|---|---:|---:|
| S0 | 223 | 성공 | 8.047 | 1.440 |
| S1 | 224 | 성공 | 8.075 | 0.171 |
| S2 | 221 | 성공 | 8.069 | 0.343 |

파지→들어 올리기→고정 위치로 이동→놓기→종료 자세 유지의 기존 평가 기준을 적용했다. 각 scene 1회인 실행기 회귀 검사이며 성공률의 통계적 보장은 아니다.

## 같은 체크포인트로 다시 실행한 결과

최종 비교는 `global_isolated/`, `patch_isolated/` 각 S0/S1/S2 1회다. 초기 자세·모델 가중치·명령·카메라·제약은 기존 matched 비교와 같다. 실행 주기와 상태/관측 처리 방식은 위와 같이 변경되었으므로 최초 실행과 동일한 궤적이나 동일한 Chunk 수를 기대하지 않는다.

| 모델/Scene | 기존 중단 | 새 실행 시간(s) | 새 종료 사유 | Lift 유지(s) | 전체 성공 |
|---|---|---:|---|---:|---|
| global/S0 | measured_state_range | 6.401 | measured_state_range | 0.000 | 실패 |
| global/S1 | acceleration_limit | 49.898 | velocity_limit | 6.091 | 실패 |
| global/S2 | stale_image | 70.136 | 70초 예산 도달 | 0.000 | 실패 |
| patch/S0 | acceleration_limit | 70.222 | 70초 예산 도달 | 0.000 | 실패 |
| patch/S1 | acceleration_limit | 70.153 | 70초 예산 도달 | 0.000 | 실패 |
| patch/S2 | velocity_limit | 20.123 | velocity_limit | 0.000 | 실패 |

각 모델의 전체 과제 성공률은 위 표의 물리적 평가 결과로 판단한다. 실행 오류가 없다는 사실과 파지·place 성공은 다르다. 종료 사유가 없는 70초 실행도 과제에 실패할 수 있다.

**남은 실패를 해석하는 범위:** 실제 범위 초과는 접촉과 함께 추적하며, 거절된 새 Chunk는 기존 제한으로 다시 계산한다. 초기 가속도 중단이 줄어도 모델이 올바른 접촉·그리퍼 전환·종료 행동을 예측한다는 뜻은 아니다. 아래 파일에 각 거절의 관절·목표 시각·속도/가속도를 보존했다.

Global S1은 lift와 place 조건은 충족했지만, 다음 gripper 목표가 실제 g≈0.504에서 0.895로 바뀌면서 143ms 구간에 2.435rad/s를 요구해 제한(1rad/s)으로 중단했다. 이 시점 새 Goal 시작은 이전 마지막 목표보다 110ms 앞이므로 해당 위반을 Chunk 공백만으로 설명할 수 없다. Controller 정상 종료 조건이 실패해 전체 과제 성공으로 세지 않았다.

## 시간·기록 품질과 독립 감사

| 실행 | 관측 age 최대(ms) | dispatch 관절 age 최대(ms) | Goal 시간 차이 중앙값(ms) | raw 기록 지연 p95(ms) | raw 관절 최대 간격(ms) |
|---|---:|---:|---:|---:|---:|
| teacher_isolated/S0 | 70.0 | 5.0 | -120.0 | 0.0 | 4.0 |
| teacher_isolated/S1 | 50.0 | 4.0 | -120.0 | 0.0 | 3.0 |
| teacher_isolated/S2 | 85.0 | 3.0 | -120.0 | 0.0 | 4.0 |
| global_isolated/S0 | 82.0 | 1.0 | -109.0 | 0.0 | 3.0 |
| global_isolated/S1 | 50.0 | 1.0 | -109.0 | 0.0 | 3.0 |
| global_isolated/S2 | 80.0 | 2.0 | -108.0 | 0.0 | 4.0 |
| patch_isolated/S0 | 49.0 | 1.0 | -86.0 | 0.0 | 4.0 |
| patch_isolated/S1 | 49.0 | 1.0 | -86.0 | 0.0 | 4.0 |
| patch_isolated/S2 | 80.0 | 1.0 | -85.0 | 0.0 | 4.0 |

Goal 시간 차이는 `새 header − 이전 마지막 목표 시각`이다. 음수는 목표 버퍼가 겹친다는 뜻이며 연속 가속도의 증명은 아니다. 전체 최종 실험에서 양수 공백 44회, 최대 249.0ms가 남았다. 신선한 관측 대기나 일시 지연에는 유한한 기존 목표가 끝난 뒤 hold할 수 있다. “모든 공백을 제거했다”고 주장하지 않는다.

raw 지연은 기록 callback 시각과 sensor header 차이이다. 물리적 실제 범위의 집계는 지연된 수신 시각이 아니라 **sensor header**로 active 구간을 선택했다. control에는 별도 프로세스의 최신 구독을 사용한다. raw bag ID는 기록 프로세스의 수신 순서이고 제어 callback 순서가 아니다. 제어 판단의 실제 state/velocity/header는 명령 로그에서 직접 읽는다. 독립 best-effort 구독 간 원본 프레임 불일치는 감사 JSON에 따로 집계한다. 모델에 실제 넣은 224×224 RGB는 `policy_rgb/`에 별도 lossless PNG와 SHA-256으로 보존해 모든 추론 입력의 무결성을 확인한다. 새 rollout은 실행 진단 자료이며 학습 데이터셋 편입을 승인하는 결과가 아니다.

- 최종 2346개 제출 Goal 쌍을 원래 `validate_motion`으로 재검사: 잘못된 목표 제출 0건. 절대 시각 재배치, lead 위반, 오래된 관측/dispatch 피드백, 일부 controller 수락, 예상 밖 controller 종료도 검사했다.
- 모든 episode 종료에서 진행 중 Goal의 취소 완료를 확인했다. 취소 요청 뒤 늦게 수락되는 Goal 처리와 일부 거절은 단위 테스트로도 검사했다.
- 최종 코드의 추가 거절 규칙은 취소 status=5라도 controller error_code가 0이 아니면 실패로 처리한다. Teacher/Global 시작 후 추가된 방어 검사로, 해당 실행의 모든 제출 결과가 이미 error_code=0임을 독립 감사에서 확인했다. 실행 당시 소스와 최종 소스는 각각 보존한다.
- CLIP state hash 실행 전후 일치. 두 정책 checkpoint 파일 SHA-256도 기존 matched 결과와 일치. M1 30개 episode의 steps/signals/metadata 90개 파일, 학습 캐시, 기존 모델 구조·제약·카메라 소스도 이전 기록과 대조했다. 별도 프로세스 출력 동일성 검사는 Global/Patch 각각 최대 차이 0.
- 테스트: `source /opt/ros/humble/setup.bash` 후 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest tests/vla -q` → **55 passed**.

## 산출물과 재현

- 구현: `experiments/vla/m2_runtime.py`, `vla/ros_stream.py`, `vla/inference_worker.py`, `vla/remote_recording.py`, `vla/runtime.py`, `configs/vla/m2_execution.yaml`; 진입점은 기존 `m2_rollout.py`다.
- 검증: `m2_contact_probe.py`, `m2_worker_check.py`, `m2_execution_audit.py` 및 `tests/vla/test_runtime.py`, `test_ros_stream.py`, `test_inference_worker.py`, `test_remote_recording.py`.
- 상세 감사: [`artifacts/m2_execution_fix/execution_audit_isolated.json`](artifacts/m2_execution_fix/execution_audit_isolated.json). 각 episode에 raw bag, RGB, dense signals, observation/command 기록, contact, 독립 평가를 저장했다.
- 최종 데이터는 `teacher_isolated`, `global_isolated`, `patch_isolated`이다. `teacher_stream_*`, `teacher_guarded`, `*_stream`, `*_process`, `teacher_persistent`, `global_final`, `patch_final` 등 중간 검증은 별도 보존했고 최종 성능에 합산하지 않았다. 중간 일부는 startup 오류/수정 검증 실패/의도적 중단으로 불완전하다.
- 중간 과정에서 신선도 검사만 추가하면 오래된 피드백 큐 대기 때문에 공백이 커졌고, 동일 프로세스 추론 스레드는 ROS 처리와 경쟁했다. 이를 최신 구독 분리·추론 프로세스 분리·executor 재사용으로 보완한 것이 최종 버전이다.

```bash
cd ~/mycobot_grasping
# 별도 터미널: bash experiments/vla/launch_m0.sh
source /opt/ros/humble/setup.bash
source install/local_setup.bash
export ROS_DOMAIN_ID=121 ROS_LOCALHOST_ONLY=1
export GAZEBO_MASTER_URI=http://127.0.0.1:11355
export HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python3 experiments/vla/m2_rollout.py \
  --checkpoint experiments/vla/artifacts/m2_global_matched/best.pt \
  --output experiments/vla/artifacts/my_new_global_execution
```

출력은 새 폴더를 지정한다. Patch는 checkpoint 경로를 바꾸고, Teacher 대조는 `--teacher`를 추가한다. `--execution-mode sequential`은 새 관측·범위 감시를 유지한 순차 대조이며 수정 전 코드 전체 재현이 아니다. 제한 검사는 sampled 목표의 범위·속도·가속도와 gripper-base workspace 검사이며 충돌 회피나 하드웨어 동역학 보장을 제공하지 않는다.

다음 연구 작업은 실행기 검증과 분리하여, 첫 K 행동의 진행 정체·그리퍼 전환의 큰 예측 변경·place/종료 행동을 분석하는 것이다. 이번 결과만으로 CLIP 연결이나 ACT 구조 자체가 잘못됐다고 결론내릴 수는 없다.
