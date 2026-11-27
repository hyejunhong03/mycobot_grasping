# P0: 고정 평가 세트(V/T)와 V 기준선

## 평가 세트 (`artifacts/protocol_20261125/`)
- 후보 84곳(반경 0.150–0.228 m, 방위각 −20°~80°, Poisson 12 mm 간격) + S0 대조를 Teacher로 1회씩 검증했다. 84곳 모두 full_success.
- 제외 4곳: 화면 밖 3곳, 이미지 가장자리(16 px 이내) 1곳. 모두 반경이 작고 방위각이 큰 구석(이미지 아래쪽 가장자리)이다.
- V 20곳(모델 선택·단계 관문), T 40곳(최종 보고 1회), 예비 20곳. `V.json`/`T.json`에 sha256을 기록했다. `p_eval.py`는 T를 `--final-test` 없이 돌리지 않는다.

## V 기준선 (K16, 조건당 1회)
대상: E4_s42/43/44(`e4_combined_20261124`, step 24000), 모듈식 기준선(같은 46 에피소드 첫 관측 CLIP patch → ridge xy(λ=0.001, LOPO MAE 3.1/4.0 mm) → Teacher `pick:=예측`).
"학습 영역"은 M3 격자(x 0.15–0.195, y ±0.03) ± 8 mm에 드는 V 6곳이다.

| 모델 | V 성공 | 학습 영역 안 (6) | 밖 (14) | 실패 사유 |
|---|---:|---:|---:|---|
| E4_s42 | 6 | 5 | 1 (V07) | velocity 7, acceleration 3, measured_state 3, 실행 완료 후 실패 1 |
| E4_s43 | 4 | 4 | 0 | velocity 7, acceleration 4, 실행 완료 후 실패 5 |
| E4_s44 | 3 | 2 | 1 (V17) | velocity 8, measured_state 6, acceleration 1, 실행 완료 후 실패 2 |
| 모듈식 | **8** | **6** | 2 (V07, V17) | 전부 grasp_failed(엉뚱한 곳 집기) |

- 학습 영역 밖 성공은 영역 바로 옆(V07, V17, 방위각 −12°~−2°)뿐이다. 방위각 19° 이상 12곳은 네 모델 모두 0이다.
- 모듈식 기준선의 예측 오차는 중앙값 94 mm, 10 mm 이내 7/20이다. 회귀도 학습 영역 밖으로 외삽하지 못한다.
- 학습 영역 안에서도 E4는 seed별 5/4/2이고 모듈식은 6/6이다. 같은 데이터에서 end-to-end 정책이 아직 기준선보다 낮다.

### 위치 반응 (그리퍼가 처음 닫힐 때의 j1, 닫지 못하면 마지막 j1)
- Teacher가 필요한 j1이 6–32°(학습 영역)일 때는 정책 j1이 Teacher와 대략 ±3–6° 안에서 따라간다.
- 필요한 j1이 36°를 넘으면 따라가지 않는다. s42는 9–36°에 머물고 방위각이 커질수록 오히려 작아진다. s44는 7–31°에 머문다. s43은 불규칙하다(일부 90°대는 속도 제한 직전 상태).
- 영역 밖 실패의 대부분이 velocity_limit/acceleration_limit이다. 분포 밖 이미지에서 정책이 실행 불가능한 청크를 낸다.

## 해석
- 지금 정책과 기준선 모두 "학습 데이터가 덮은 영역 + 수 mm" 안에서만 동작한다. 넓은 영역 일반화의 병목은 먼저 데이터 범위다 → P1(D150/D400을 V/T와 같은 영역에서 수집).
- 학습 영역 안에서도 E4 < 모듈식이므로, P1 이후에도 같은 데이터로 학습한 모듈식 기준선과 계속 비교한다.

## 한계
- 위치당 1회, V 20곳. "학습 영역" 경계(±8 mm)는 보고용 구분이다.
- j1 비교는 그리퍼 닫힘 시점의 근사다. 정식 지표는 `protocol_metrics.py`(작성 예정)로 낸다.

## 디스크 정리 (2026-11-25, 사용자 승인)
- 삭제(약 1.3 GB): 초반 진단·영상·롤아웃 폴더 23개. `m0_final`, `m0_final_contract_v3`, `m0_verified`, `m15_*`, `m1_verification_20261117`, `m1_additional_verification_20261117`, `m2_d5`~`m2_d10`, `m2_e0_e1_patch`, `m2_audit_matched`, `m2_patch_observer_headless`, `m2_patch_video`, `m2_rollout_*`, `m2_global`, `m2_global_matched`, `teacher_observer_*`. 결과는 기존 md 문서에 남아 있다. `m1_verified`, `m1_z20`, `m2_patch*`, `m2_cache`, `m1_additional_z20`, `f_series_20261118`은 유지.
- 압축: artifacts 아래 `receipts.jsonl` 782개를 gzip(`receipts.jsonl.gz`). 무손실이며 `gunzip`으로 복원한다. 현재 코드는 이 파일을 읽지 않는다.
- 여유 공간 15 GB → 23 GB.
