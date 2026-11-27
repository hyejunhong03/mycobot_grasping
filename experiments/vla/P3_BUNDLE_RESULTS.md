# P3 묶음 실험 검토 (2026-11-19)

기준과 C는 각각 6회 평가했다. B/D는 평가 전 중단됐다. A는 이전 결과 재사용이다.

| 조건 | 기준 종료 | C 종료 | 기준 최대 g | C 최대 g |
|---|---|---|---:|---:|
| G2_B1 | 완료 | 완료 | 1.000070542 | 1.000070545 |
| G2_F0 | 완료 | 완료 | 1.000070561 | 1.000070505 |
| G3_B1 | invalidated | invalidated | 1.000100098 | 1.000100098 |
| G3_F0 | 완료 | 완료 | 1.000070546 | 1.000070545 |
| G4_B1 | invalidated | invalidated | 1.000313239 | 1.005669434 |
| G4_F0 | invalidated | invalidated | 1.000754682 | 1.000754877 |

## 해석

A의 기존 true/false 비교와 이번 기준/C에서 모두 G3_B1, G4_B1, G4_F0가 measured_state_range로 중단됐다. C의 minDepth 변경만으로 문제를 해결하지 못했다. 변환 SDF에서 6개 min_depth가 0→0.0001 m로 변경되고 controller YAML은 동일함을 확인했다. 변환 SDF는 실행 엔진 상태 덤프가 아니다.

B는 go_home 프로세스 정상 종료 후 사전 점검에서 joint_limit 예외로 중단됐다. 현재 팔 상태를 hold 목표로 복사한 뒤 팔 6개 목표의 범위 검사에서 거부됐다. 당시 상태 수치를 저장하지 못했으므로 어느 관절이 얼마나 벗어났는지와 PID의 직접 인과는 확정할 수 없다. PID 파지 성능을 평가한 결과가 아니다.

D는 follower 5개의 position command interface가 존재하지 않아 기존 6관절 controller 활성화가 거부됐다. go_home 목표도 거부됐다. Launch initialization timeout의 직접 원인은 interface 구성 불일치다. 준비한 mimic 진단 구현의 결함이며 연동 방식의 성능 실패로 해석하지 않는다.

## 검증과 후속 작업

12개 평가의 원본 명령 SHA-256, 기준/C 동일 명령 출처, 마지막 2초 유지 목표를 검증했다. 6개 fault 모두 취소 확인이 참이다. 조건별 단일 파일럿이다. 진단의 정상 종료는 Full Grasp Success를 뜻하지 않는다.

B는 초기 q/g와 한계 위반 관절을 저장하고 팔 제어 방식 변경 여부를 확인해야 한다. D는 실제 제공 interface에 맞춰 controller와 명령 송신 구성을 함께 수정하고 무접촉 점검부터 재검증해야 한다. 기존 묶음 명령 그대로의 재실행은 해결책이 아니다. 한계 완화, 측정 clipping, collision 제거 또는 PID gain 변경은 수행하지 않았다.

원시 결과와 초기 실패 로그는 artifacts/p3_bundle_20261119에 보존했다. review.json에 수치 및 검증 결과를 저장했다.
