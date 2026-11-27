# M1.5 CLIP 공간 정보 Probe 결과 — 2026-11-17

**M1.5 실험과 무결성 검증을 완료했다. Patch는 정한 초기 정확도·큰 오차 기준을 만족했다.**
Global은 Pixel MAE가 추가 검증 구간이고 큰 오차 비율 기준을 충족하지 못했다.
M2에서는 Global 기준 모델을 비교 대상으로 보존하면서 Patch 입력을 조기에 비교할 근거가 확보됐다.
이번 결과로 ACT 폐루프 파지 성공을 판단하지 않는다.

## 정량 평가

원본 640×480 좌표에서, 학습하지 않은 16개 위치의 96개 이미지로 평가했다.
Pixel MAE는 `(abs(du)+abs(dv))/2`의 평균이다. 큰 오차는 Euclidean 중심점 거리 >15px이다.

| 지표 | Global | Patch | 기준 |
| --- | ---: | ---: | --- |
| Held-out Pixel MAE | 9.2488px | **2.6756px** | ≤5px 우수, >5~10px 추가 검증 |
| 평균 중심점 거리 | 14.6216px | 4.1624px | 보조 지표 |
| >15px 샘플 | 42/96 | **0/96** | 비율 ≤5% |
| 큰 오차 비율 | 43.75% | **0%** | Global 미충족 / Patch 충족 |
| 물체 폭 대비 상대 오차 평균 | 28.45% | 8.29% | 임계값 미설정 |
| 상대 오차 중앙값 | 26.57% | 7.20% | 함께 보고 |
| 상대 오차 p95 | 52.40% | 18.35% | 함께 보고 |

**Patch의 MAE 개선율은 71.07%**로 사용자 기준 20% 이상을 만족했다.
학습 데이터의 평균 위치만 예측하는 기준선은 MAE 31.0816px였다.
데이터 split 누출 0건, Frozen CLIP state 변경 0건, 누락·비유한 예측 0건이다.
단위 테스트 25개와 저장된 예측값의 독립 수치 재계산을 통과했다.

![원본 좌표에서 정답 중심→예측 중심 오차, 동일 축](artifacts/m15_probe_z20/heldout_errors_full.png)

## 데이터 구성과 분리

- 카메라: M1에서 확정한 `wrist_rgb_ccw90_z20_v3`; 로봇은 고정 Observation Pose 유지.
- World x=0.155~0.205m의 10점 × y=-0.015~0.055m의 8점, 총 80개 위치.
- 각 위치마다 빨강·파랑 × 큐브 20·25·30mm, 총 480개 이미지.
- 인접 2×2 위치를 하나의 family로 묶어 총 20개 구역을 만들고,
  학습 12구역/48위치/288장, validation 4구역/16위치/96장, test 4구역/16위치/96장으로 분리.
- 분할 seed=20261117. 위치 및 모든 색상·크기 변형은 같은 split에 속한다.
  동일 위치·family·이미지 해시의 split 간 교집합은 없다.

수집 전에 모든 위치와 크기의 접근·파지·상승 목표를 `finger_direction=DOWN`으로
계산하여 IK 오차 <2mm를 확인했다. 이는 IK 도달 가능성 검사이며 새 위치에서의 파지
실행 성공 검사는 아니다. 물체는 정적 진단 대상으로 배치했고 한 번에 하나만 보이도록 했다.

원본 RGB, square-pad→bicubic 224 입력, 평가용 mask를 모두 저장했다. 정답은 물체 색과
빈 배경의 차이로 얻은 연결 영역의 bounding box 중심이며 CLIP에는 RGB만 입력했다.
모든 box를 카메라 TF·intrinsics와 3D 큐브 모서리 투영으로 교차 검사했다.
최대 box 경계 차이는 1.625px로 사전 기준 4px 이내였으며, 측정 물체 폭은 39~74px였다.
라벨은 이 렌더링·영상 측정 정밀도 안에서 해석한다.

![위치 구역 단위 분할](artifacts/m15_probe_z20/position_splits.png)

## 특징과 Probe 계약

모델은 [OpenAI CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32)의
revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`을 사용했다.
Transformers `CLIPVisionModelWithProjection`의 Global projection과 마지막 hidden state를
사용했으며, 표현 구분은 [공식 API 문서](https://huggingface.co/docs/transformers/v4.56.2/model_doc/clip)를 따랐다.

| 표현 | 실제 추출·변환 | 선형 head 파라미터 |
| --- | --- | ---: |
| Global | CLS의 post-layernorm·projection 이후 512D, L2 정규화 | 1,026 |
| Patch | Transformer 12층 출력, post-layernorm 이전, CLS 제외 49×768. 각 토큰 L2 정규화 후 공간 순서대로 펼쳐 √49로 나눔 | 75,266 |

Patch는 입력의 학습된 위치 임베딩이 반영된 hidden state이며 공간 순서를 보존했다.
둘 다 같은 RGB 전처리와 CLIP mean/std를 한 번만 적용했다. 실제 특징 shape도 검사했다.
CLIP vision encoder는 float32, eval, requires_grad=False로 고정했다. 특징 추출 전후
이름별 dtype·shape·값 해시를 비교했으며 state tensor 200개가 모두 동일했다.
Probe는 저장한 특징으로만 학습하므로 CLIP optimizer나 역전파 경로가 없다.

두 표현 모두 train-only centering과 intercept를 가진 선형 ridge 회귀를 사용했다.
작은 MLP는 이번 실험에 포함하지 않았다. 규제 계수 후보는 사전에
`[1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1, 10, 100]`으로 고정했다.

| 모델 | validation 선택 alpha | validation MAE |
| --- | ---: | ---: |
| Global | 1e-4 | 6.7845px |
| Patch | 1e-6 | 4.0518px |

두 head를 저장하고 해시와 선택 내역을 먼저 봉인한 뒤 test를 한 번 평가했다.
Test 결과로 계층·규제 계수·전처리·위치 배치를 다시 조정하지 않았다.
이후 감사는 저장된 예측값의 수치 재계산으로, 재학습이나 새 모델의 test 평가가 아니다.
특징 수와 선형 head 용량이 다르므로 이 결과를 동일 파라미터 수에서의 인코더 우열로 해석하지 않는다.

## 조건별 관찰

| 조건 | Global MAE | Patch MAE |
| --- | ---: | ---: |
| 빨강 | 9.2304px | 2.5911px |
| 파랑 | 9.2673px | 2.7600px |
| 20mm | 9.5055px | 3.0717px |
| 25mm | 8.7554px | 2.1811px |
| 30mm | 9.4856px | 2.7739px |

Patch의 네 위치 구간 MAE는 2.11~3.51px였고 모든 구간에서 >15px 오차는 없었다.
측정된 물체 폭 구간별 전체 수치도 상세 JSON에 저장했다.
색상 두 종류가 학습에 모두 포함되므로 이 비교는 새로운 색상에 대한 일반화 실험이 아니다.

같은 색상·크기의 서로 다른 test 위치 720쌍에서 Global cosine similarity 중앙값은
0.9867(범위 0.8976~0.9988)이었다. 중심점 거리와 `1-cosine`의 Spearman 상관은 0.1266이다.
이는 보조 진단이며, 높은 cosine 유사도만으로 공간 정보가 없다고 결론내리지 않는다.

## 완료 판정과 한계

M1.5의 목적이었던 **Global 유지 또는 Patch 조기 비교 판단**을 위한 근거를 확보했다.
M2에서는 Global의 큰 오차 문제를 기록한 상태로 Patch 입력의 ACT 학습을 조기에 비교한다.
실험 결과는 제한된 위치 범위, 고정 배경·시야, 단일 큐브에 대한 선형 probe의 성능이다.
Test는 16개 위치지만 독립 분할 단위는 4개 공간 구역뿐이며, 96장의 변형 이미지는
서로 상관되어 있다. 환경 일반화·보지 못한 색상·물리적 파지·폐루프 VLA 성능은 검증하지 않았다.
5·10·15px 기준과 상대 오차를 물리적 파지 허용 오차로 환산하지 않는다.

기존 M1의 30개 학습 episode와 추가 Replay 자료는 수정하지 않았다. M1.5 이미지도
M1 행동 학습 데이터에 합치지 않았다. 수집용 Gazebo는 정상 종료했다. 자동 커밋은 하지 않았다.

## 파일과 재현

- [요약 JSON](m15_results.json), [확정 기준](M1_5.md), [프로토콜 설정](../../configs/vla/m1_5.yaml)
- [수집 코드](m15_collect.py), [특징·학습·평가 코드](m15_probe.py), [그림 재생성](m15_figures.py)
- [데이터 manifest](artifacts/m15_z20/samples.jsonl), [수집 당시 프로토콜](artifacts/m15_z20/protocol.json)
- [상세 평가 결과](artifacts/m15_probe_z20/report.json), [독립 감사](artifacts/m15_probe_z20/independent_audit.json)
- [테스트 전 선택 봉인](artifacts/m15_probe_z20/selection_locked_before_test.json)
- [CLIP 해시·버전·환경](artifacts/m15_probe_z20/feature_integrity.json)
- [테스트 예측](artifacts/m15_probe_z20/test_predictions.json), [유사도 진단](artifacts/m15_probe_z20/similarity_summary.json)

원본·특징·checkpoint는 `artifacts/` 아래 Git 제외 자료이므로 별도로 보관한다.
실행 당시 소스 복사본은 각 결과 폴더의 `source_snapshot/`에 있다.
아래 명령의 출력 경로는 새 경로여야 한다. 재현 실행은 이미 열린 test를 이용한
재현 검증이며 새로운 독립 test 실험으로 세지 않는다.

```bash
# 이미지 수집: experiments/vla/launch_m0.sh로 별도 Gazebo 실행 후
source /opt/ros/humble/setup.bash
source install/local_setup.bash
export ROS_DOMAIN_ID=121 ROS_LOCALHOST_ONLY=1
export GAZEBO_MASTER_URI=http://127.0.0.1:11355
python3 experiments/vla/m15_collect.py --output experiments/vla/artifacts/m15_repeat

# 사전 확보한 동일 revision의 모델을 사용
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1
python3 experiments/vla/m15_probe.py \
  --data experiments/vla/artifacts/m15_repeat \
  --output experiments/vla/artifacts/m15_probe_repeat
```
