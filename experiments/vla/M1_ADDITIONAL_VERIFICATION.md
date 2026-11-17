# M1 추가 궤적 검증 — 2026-11-17

**최종 판정: 사진의 5단계 기준 모두 통과.** 기존 S0/S1/S2에 새로운 R4/R5를 추가해
서로 다른 명목 관절 궤적 5개와 성공한 Replay 9회를 확보했다.
기존 학습용 Teacher 30개는 유지하며, 추가 Teacher 2개는 `verification_only`로 분리했다.

## 실제 실행 결과

| 항목 | R4 | R5 |
| --- | ---: | ---: |
| 큐브 초기 위치 (world m) | (0.18, -0.015) | (0.15, 0.04) |
| Teacher / Replay | 모두 성공 | 모두 성공 |
| 기존 궤적 및 앞서 추가한 궤적과의 최소 분리량 | 0.080498 rad | 0.117066 rad |
| 목표 자세의 최대 DOWN 방향 오차 | 0.0562° | 0.0572° |
| Teacher RGB / 학습 형식 관측 수 | 568 / 323 | 568 / 324 |
| 관측 제외율 | 0.920% | 0.613% |
| Teacher 상승 유지 | 8.114초 | 8.062초 |
| Replay 상승 유지 | 8.118초 | 8.060초 |
| Teacher 종료 시점 place 중심 오차 | 0.038mm | 0.232mm |
| Replay 종료 시점 place 중심 오차 | 0.042mm | 0.244mm |
| 종료 자세 유지 | 각각 2초 | 각각 2초 |

카메라는 `wrist_rgb_ccw90_z20_v3`, IK는 기존 `finger_direction=DOWN`을 유지했다.
실제 관측 자세에서 R4/R5 큐브의 빨간 영역은 각각 2,087/2,085픽셀로 확인되어
기존 가시성 검사를 통과했다. 고정 place 위치 `(0.05, 0.17) m`, 기록 주기,
데이터 제외율 및 재생 허용 오차도 변경하지 않았다. 추가 시도는 Teacher 2회와 Replay
2회이며 실패·재시도는 없었다.

## 명령 목표점 시퀀스 비교

각 Teacher의 실제 action 요청 12개(팔 8개·그리퍼 4개)를 같은 controller/phase 순서로
비교했다. 각 요청은 단일 목표점이다. 아래 수치는 **팔 목표점 전체에서 두 시퀀스의
관절별 절대 차이 중 최댓값**이다. 단순 파일 이름·시간 차이·그리퍼 값 차이로 구분하지 않았다.

| 새 궤적 | S0 대비 | S1 대비 | S2 대비 | R4 대비 |
| --- | ---: | ---: | ---: | ---: |
| R4 | 0.080498 | 0.144212 | 0.266481 | — |
| R5 | 0.303049 | 0.239343 | 0.117066 | 0.383547 |

단위는 rad이며 모든 비교가 추가 검증의 분리 조건 `>0.02 rad`를 만족했다.
그룹 허용 오차 0.0001 / 0.001 / 0.005 / 0.01에서도 모두 **5개 그룹**이었다.
S0_00~S0_04의 반복은 계속 하나로 계산한다. 같은 S0 반복을 신규 경로로 넣는 음성 검증도
실행했으며 차이 0으로 정상 거절됐다.

## 재생 추종 검증

저장된 조밀한 Desired를 기존 Replay Executor로 실행했다. 재생 목표 생성에 IK나
물체 정답 좌표를 사용하지 않았으며, 물체 좌표는 초기 배치와 성공 평가에만 사용했다.

| 최대 오차 | R4 | R5 | 기존 통과 기준 |
| --- | ---: | ---: | ---: |
| Arm reference (rad) | 0.000603 | 0.000383 | <0.03 |
| Arm actual (rad) | 0.000358 | 0.000505 | <0.05 |
| Gripper (정규화 g) | 0.000115 | 0.000071 | <0.05 |
| Attach/Detach 시각 (초) | 0.001 | 0.008 | <0.3 |

두 실행 모두 대상 cube의 부착→상승→해제 순서와 controller 성공 결과를 확인했다.
마지막 1초의 place 중심·높이 오차, 물체 속도, 종료 관절 안정성도 기존 기준을 통과했다.
평가는 `grasp_attach` 기반 Gazebo 결과이며 실물 파지 성능을 의미하지 않는다.

## 다섯 단계 최종 판정과 보존

| 단계 | 결과 |
| --- | --- |
| 1. SHA-256 | 기존 30개 manifest 해시 재대조, 원본 파일 23,349개 변경 없음. 추가 기록 파일 2,490개 초기 봉인 해시 일치 |
| 2. 구조 | 기존 30개 통과 증거 유지, 추가 2개 RGB 1,136장·관측 647개 전수 검사 통과 |
| 3. Desired/Actual | 기존 30개 통과 증거 유지, 추가 2개 원본 관절/controller 메시지 전수 대조와 독립 보간 통과 |
| 4. Replay | 기존 7회와 신규 2회 원본 신호 재검사 통과, 서로 다른 궤적 5개 |
| 5. Teacher | 기존 30개 통과 증거 유지, 신규 2개의 파지·lift·place·종료 유지 통과 |

기존 2·3·5단계는 앞선 독립 감사의 결과를 재사용했다. 이번 실행 전후 기존 데이터 전체의
파일 목록과 내용 해시가 일치함을 확인했다. 1단계 해시와 9회 Replay는 다시 검사했다.
추가 데이터의 manifest는 수집 완료 후 최초로 만들고, 이후 읽기 전용으로 대조했다.
실행 중 동결한 소스 58개도 스냅샷과 실행 후 파일이 모두 일치했다.

기존 `manifest.csv`, 학습 통계와 30개 episode는 수정하지 않았다. 새 자료는
`artifacts/m1_additional_z20/`에 있으며 학습용 manifest나 정규화 통계에 합치지 않았다.
추가 궤적 검증은 일반화 평가용 validation/test 데이터 확장을 의미하지 않는다.
기존 30개는 여전히 한 위치군의 smoke/overfit 학습 데이터다.

전체 단위 테스트 21개가 통과했고, 검증용으로 실행한 시뮬레이터는 정상 종료했다.
M1 완료 조건은 충족했으며 계획의 다음 단계인 M1.5 CLIP 공간 정보 probe로 진행할 수 있다.

## 근거와 재현

- [종합 검증 JSON](artifacts/m1_additional_verification_20261117/report.json)
- [추가 수집 진행 기록](artifacts/m1_additional_z20/progress.json)
- [추가 기록 manifest](artifacts/m1_additional_z20/manifest.csv)
- [전체 추가 파일 해시](artifacts/m1_additional_z20/file_sha256.json)
- [동결 소스 검사](artifacts/m1_additional_verification_20261117/source_integrity.json)
- [R4 목표점 비교](artifacts/m1_additional_z20/episodes/R4_00/distinctness.json), [R5 목표점 비교](artifacts/m1_additional_z20/episodes/R5_00/distinctness.json)
- [추가 장면 설정](../../configs/vla/m1_additional.yaml), [수집 코드](m1_additional.py), [검증 코드](verify_m1_additional.py)
- [추가 검증 전 감사 기록](M1_VERIFICATION.md)

기존 봉인 자료를 재검사하는 명령이다. 출력 폴더는 새 경로를 지정한다.

```bash
source /opt/ros/humble/setup.bash
source install/local_setup.bash
python3 experiments/vla/verify_m1_additional.py \
  --baseline experiments/vla/artifacts/m1_z20 \
  --baseline-report experiments/vla/artifacts/m1_verification_20261117/report.json \
  --baseline-files experiments/vla/artifacts/m1_additional_baseline_files_20261117.json \
  --supplement experiments/vla/artifacts/m1_additional_z20 \
  --output experiments/vla/artifacts/m1_additional_verification_repeat
```

`--seal`은 새 수집 결과에 최초 manifest를 만들 때만 사용한다. 기존 해시 기준을
재생성하면 원래 파일과의 비교가 아니므로, 이미 봉인된 자료에는 허용하지 않는다.
