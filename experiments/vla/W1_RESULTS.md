# W1: 실행 목표 가중 결과

**오프라인과 실제 첫 목표 정확도는 개선됐지만, 정상 폐루프 접근·파지 성능은 개선되지 않았다. W1 채택 및 W2 확대는 보류한다.**

W1은 B1과 동일 정상 6개, 무작위 초기화 seed, 3000 update, minibatch 순서와 LR schedule을 사용했다. reconstruction의 index 1·2만 4배로 가중하고 valid 가중치 합으로 정규화했다. KL·그리퍼 상대 가중치, Frozen CLIP과 실행 제한은 유지했다. F0는 B1 추가 학습 2000회의 참고군이다.

## 정상 관측 오프라인

| 모델 | 첫 TCP 평균 mm | K2 arm MAE rad | K2 TCP p95/max mm |
|---|---:|---:|---|
| B1 | 1.070 | 0.003434 | 2.530/5.956 |
| F0 | 1.569 | 0.002900 | 1.974/4.489 |
| W1 | 0.715 | 0.003020 | 2.058/8.738 |

학습에 사용한 동일 관측의 재현 지표이다. B1 대비 W1 첫 TCP 약 33%, K2 arm 약 12% 개선. 반면 K2 max, gripper MAE와 H16 arm MAE는 악화됐다. 평균 개선만으로 성공을 주장하지 않는다.

## 정상 S0 폐루프 (3회 중앙값)

| 모델 | 첫 제출 TCP mm | 최초 5mm 이탈 s | 최초 10mm 이탈 s | 최소 TCP–cube mm | 성공 |
|---|---:|---:|---:|---:|---|
| B1 | 1.098 | 0.971 | 1.473 | 45.66 | 0/3 |
| F0 | 1.703 | 0.890 | 1.472 | 35.82 | 0/3 |
| W1 | 0.736 | 0.901 | 1.281 | 119.88 | 0/3 |

경로 이탈은 Teacher 파지 전 경로의 최근접 거리로 판단한 공간 이탈이며 같은 시각의 Teacher 위치 오차가 아니다. 첫 목표 개선이 지속적인 폐루프 경로 유지로 이어지지 않았다. 최소 거리는 중단 시점까지의 기록이며 실패 이후의 반사실적 성공 여부는 알 수 없다.

| 모델 | 조건/반복 | 최소 거리 mm | 첫 접촉 s | 종료 이유 | Attach/Lift/Place |
|---|---|---:|---|---|---|
| B1 | normal/1 | 46.57 | 8.523 | measured_state_range | False/False/False |
| B1 | normal/2 | 45.04 | 8.901999999999994 | measured_state_range | False/False/False |
| B1 | normal/3 | 45.66 | 8.489000000000004 | measured_state_range | False/False/False |
| B1 | q5_plus005/1 | 219.61 | None | acceleration_limit | False/False/False |
| F0 | normal/1 | 35.82 | 6.51900000000002 | measured_state_range | False/False/False |
| F0 | normal/2 | 35.93 | 6.644999999999982 | measured_state_range | False/False/False |
| F0 | normal/3 | 35.29 | 6.602000000000004 | measured_state_range | False/False/False |
| F0 | q5_plus005/1 | 218.93 | None | velocity_limit | False/False/False |
| W1 | normal/1 | 119.98 | None | velocity_limit | False/False/False |
| W1 | normal/2 | 119.88 | None | velocity_limit | False/False/False |
| W1 | normal/3 | 116.25 | None | velocity_limit | False/False/False |
| W1 | q5_plus005/1 | 220.48 | None | acceleration_limit | False/False/False |

## 중단 원인 분리

1. B1/F0 정상 6회: 한쪽 손가락 접촉 이후 measured_state_range. 정책 명령 범위와 URDF/연동 관절의 물리 실측 범위를 조사하는 3단계 대상이다. 접촉은 양쪽 패드 파지 또는 Attach를 의미하지 않는다.
2. W1 정상 3회: 큐브 접촉 기록 없이 16.19~17.09초에 validation 단계 velocity_limit. 마지막 요청은 전송되지 않았다. 제한을 넘긴 축은 팔이 아니라 그리퍼 drive다.

| W1 반복 | 현재 g | 다음 K2 g | 최대 gripper 속도 rad/s | 최대 gripper 가속도 rad/s² |
|---|---:|---|---:|---:|
| 1 | 0.692134 | [0.9568015933036804, 0.9672085046768188] | 2.103 | 20.105 |
| 2 | 0.692118 | [0.9562538862228394, 0.9669500589370728] | 2.080 | 19.852 |
| 3 | 0.632866 | [0.8578028678894043, 0.8772906064987183] | 1.185 | 10.111 |

기존 gripper 제한은 속도 1rad/s, 가속도 10rad/s²다. 재계산한 마지막 후보는 가속도도 초과하지만 검사 순서상 velocity_limit가 먼저 보고됐다. 허용 범위 안의 g 목표라도 짧은 시간에 도달하려 하면 속도 제한을 위반한다. 이는 접촉 후 실제 g>1 문제와 다른 현상이다.

3. 초기 q5 +0.005rad에서는 B1/W1이 acceleration_limit, F0가 velocity_limit로 약 0.34~0.35초에 중단됐다. W1은 팔 q3/q4의 가속도 위반이며 정상 실행의 그리퍼 속도 문제와 구별한다.

## 다음 판단

W2를 바로 추가하기보다 3단계 G1~G4 그리퍼 독립 진단을 진행한다. B1/F0의 접촉 후 actual 범위 문제를 우선 조사하고 W1의 전송 전 gripper 목표 변화량/시간 계약도 별도 분석한다. 실제 범위 문제만 해결해도 W1의 접근 경로 손실과 명령 속도 초과가 자동으로 해결되는 것은 아니다. 정상 입력에서의 한 번 예측 정확도가 개선됐다는 것과 자신이 만든 상태에서 계속 성공하는 능력을 구분한다.

이번 결과는 단일 seed·정상 3회/교란 1회의 파일럿이며 W1의 4배 가중 조건에 관한 결과다. 모든 horizon 가중 방식이 무효라는 결론은 아니다. W2 학습, 제한 완화, clipping, 모델 교체는 하지 않았다.

검증: 비교 checkpoint 해시 및 실행 metadata 일치, 평가 CLIP 변경 0개, 외부 카메라 WebM 3개 해시/전체 decode 통과. 원시 기록은 artifacts/w1_series_20261118/evaluation/, 파생 감사는 closed_loop_audit.json에 있다.
