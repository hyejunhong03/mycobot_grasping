# M1 5단계 재검증 — 2026-11-17

> 후속 결과: R4/R5의 Teacher·Replay 추가 검증이 완료되어 최종 다섯 단계가 모두 통과했다.
> [최종 추가 검증 보고서](M1_ADDITIONAL_VERIFICATION.md)를 참고한다. 아래는 추가 실행 전의 감사 기록이다.

**판정: 1·2·3·5단계 통과, 4단계의 서로 다른 궤적 수 부족으로 최종 완료 보류.**
사용자가 제시한 사진의 기준을 `artifacts/m1_z20`의 확정된 Teacher 30개와
기존 시뮬레이터 Replay 7회 기록에 적용했다. 이번 검증에서 새로 Gazebo를 실행하지는 않았다.
카메라는 확정된 `wrist_rgb_ccw90_z20_v3`이다.

| 단계 | 확인 내용 | 결과 |
| --- | --- | --- |
| 1. 실제 파일 / SHA-256 | 기존 manifest의 steps, signals, metadata, raw bag, RGB 시퀀스 해시와 30개 episode를 비교 | 30/30 통과 |
| 2. steps.npz 구조 | 원본 RGB 17,104장 디코딩, 실제 로더로 학습 관측 9,689개 검사, shape·mask·시각·프레임 연결 확인 | 30/30 통과 |
| 3. Desired / Actual 시계열 | 원본 bag의 관절 이름·순서·시각·값 대조, 관측 actual 및 미래 desired를 독립적으로 보간하여 저장 레이블과 비교 | 30/30 통과 |
| 4. Replay | 기존 7회 기록의 원본 신호·오차·사건·성공 재검증, 명령 궤적 중복 확인 | 7/7 재생 정상, 서로 다른 궤적 3/5로 미충족 |
| 5. Teacher 성공 | 대상 cube의 부착→상승→해제, 고정 위치 내려놓기, 물체·로봇 안정성, 종료 유지 확인 | 30/30 통과 |

## 데이터 구조와 시간축

`steps.npz`의 RGB는 `frame_index`로 외부 PNG를 참조한다. 로더가 반환하는 영상은
`uint8 [3,224,224]`, 관측은 q6+g1, 행동은 `[N,16,7]`, mask는 bool `[N,16]`이다.
모든 로더 샘플의 입력 항목을 검사했으며 평가용 물체 정답과 goal ID는 반환되지 않는다.

관측 영상의 header·수신 시각이 decision 이후로 넘어가지 않는지, 영상 재사용·시간 역행이
없는지, 미래 목표가 영상 시각 기준 0.1~1.6초인지, episode 경계 이후가 mask 처리되는지
확인했다. 실제 상태 보간에는 decision까지 수신된 관절 신호만 사용했다.

Teacher 원본 메시지는 JointState 1,143,680개, arm controller 57,192개,
gripper controller 57,192개를 전수 대조했다. actual 재구성 최대 오차는 0,
desired는 4.44e-16으로 부동소수점 계산 수준이다. 관절 순서 오류와 신호 시간 역행은 없었다.

## Replay의 미충족 항목

재생한 episode는 S0_00~S0_04, S1_00, S2_00이다. 각 Teacher의 12개 action 목표점
벡터를 비교하면 S0 5개의 값이 완전히 같아 하나의 명목 궤적에 해당한다.
총 세 그룹이며, 그룹 허용 오차를 0.0001 / 0.001 / 0.005 / 0.01로 바꿔도 동일하다.
수신 시각과 실제 추종의 작은 차이를 별도 궤적으로 세지 않았다.

기존 7회 Replay 자체는 모두 정상이다. 원본 JointState 283,685개, arm controller
14,184개, gripper controller 14,185개를 재검사했다. Teacher 대비 최대 오차는
arm reference 0.000523rad, arm actual 0.000757rad, 정규화 gripper 0.000117,
부착·해제 시각 0.038초로 기존 통과 기준 이내다.

사진의 기준을 완료하려면 **기존 세 경로와 구별되는 목표 궤적 두 개를 추가로 기록하고
각각 재생하여 동일한 성공·오차 기준을 통과**해야 한다. 현재 30개를 다시 수집할 필요는 없다.
추가 기록은 기존 데이터와 분리해 검증 증거로 보존하면 된다.

## Teacher 성공과 적용 범위

30개 모두 목표 cube 부착, 3cm 이상 상승을 0.5초 이상 유지, 고정 위치 내려놓기,
종료 자세 2초 유지를 통과했다. 실제 최소 상승 유지 시간은 8.07초이고,
episode 종료 시점의 최대 place 중심 오차는 0.167mm였다.
마지막 1초 전체에 대해 중심 오차 <2cm, 높이 오차 <5mm, 물체 속도 <1cm/s,
관절·gripper 변동 <0.003도 확인했다. 이전 outcome의 성공 플래그를 그대로 사용하지 않고
물체 시계열, 부착·해제 사건, controller 결과에서 다시 판정했다.

이는 `grasp_attach`를 사용하는 시뮬레이터 Teacher 검증이다. 학습된 VLA의 성능이나
실물 파지 성능을 의미하지 않는다. 세 장면은 하나의 가까운 위치군이며 30개 모두
smoke/overfit 학습용 train 데이터다. 독립 validation/test 일반화 검증은 포함하지 않는다.

## 재현 및 무결성 범위

- [검증 코드](verify_m1.py), [검증기 테스트](../../tests/vla/test_m1_verification.py)
- [episode별 상세 JSON](artifacts/m1_verification_20261117/report.json)
- [실행 당시 검증 코드 보관본](artifacts/m1_verification_20261117/verify_m1.py)

검증기는 데이터와 기존 manifest를 읽기만 한다. 기존 해시를 새 값으로 덮어쓰지 않았다.
검증 전후 manifest SHA-256은 다음과 같이 동일하다.

```text
113afe8c2f3a221a9b09f89d70d0ac236871908fd5e5febb201b71d5f16a7f24
```

SHA-256 비교는 기존 manifest가 해시를 제공하는 다섯 종류에 한정된다. 별도 평가 파일과
frames.csv, teacher action 로그 등은 내용·일관성 검사를 수행했지만 독립적인 기존 해시와
대조한 것은 아니다. RGB는 전수 디코딩·시퀀스 해시 검사이며 이번 검증에서 raw bag의
모든 RGB 메시지와 픽셀을 전수 비교한 것은 아니다.

다음 명령으로 재실행할 수 있다. 출력 폴더는 새 경로여야 한다.

```bash
source /opt/ros/humble/setup.bash
python3 experiments/vla/verify_m1.py experiments/vla/artifacts/m1_z20 \
  --output experiments/vla/artifacts/m1_verification_repeat
python3 -m unittest discover -s tests/vla -p test_m1_verification.py -v
```

검증기 테스트 3개가 통과했다: 파일 변조 검출과 기준 해시 보존, 반복 궤적 중복 처리,
독립 보간과 시간 역행 검출. 원본 수집의 완료 기록은 보존하되, 현재 M1 최종 판정은
이 문서의 다섯 단계 기준을 따른다.
