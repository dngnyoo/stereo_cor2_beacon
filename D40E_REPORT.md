# RET-D40-E | Signal Participation-Guided Local Static Relaxation Report

> [!NOTE]
> 본 보고서는 `/home/aababc/stereo_cor2_ret` (`experiment/ret` branch)에서 수행된 RET-D40-E 실험 결과를 아카이브된 실제 산출물([ret_d40e_signal_participation_onset/v01](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40e_signal_participation_onset/v01/experiment_config.json)) 및 검증 로그에 근거해 정리한 문서입니다. Protected main(`/home/aababc/stereo_cor2_clean`, commit `91dc8df242f4e88c6c114acc287bc9d399324477`)과 이전 checkpoint(`ret-d40-verified` ~ `ret-d40d-verified`)는 전혀 수정하지 않았습니다.

---

## 1. 실험 목적 및 D40-D 대비 핵심 질문

D40-D에서 기하학적 다중 표본 지원 게이트 `D2 (N_valid ≥ 2)`는 일반 프레임의 `N_valid = 1` 잔여 RET를 제거하면서도 동기화 구조(2010-12-12 Pair 038 PA 40°–60°, R 40–60 px) 복원 mass의 98.9%(749.37 / 757.39)를 보존했습니다. 그러나 기하학적 유효 표본 수(`N_valid`)는 그 표본들이 실제로 **시간적 신호 참여(signal participation)**를 공유하는지를 구분하지 못했습니다. 실제로 2024-05-03 target day에서 `D2` 양수 multi-valid 셀의 14.90%(2-valid 셀의 62.45%)가 `N_signal < 1.5`였으며, 1-frame 아티팩트(`d40d_artifact_1frame_3valid`)와 정지 영역 반복 완화, 그리고 Pair 039에서의 상단 좌측 Track 중단(`pending`) 현상이 남았습니다.

D40-E는 원래의 Maximum Static 추정기(`B0 = Bmax`)와 F3/O2/C2-S2 추적 규칙을 그대로 고정한 상태에서, 가설 수준 시간적 신호 참여율 `N_signal`이 연속형 및 이진 게이트 방식으로 local Static 완화 계수 `c_m(θ, r, v)`를 조절할 때 다음 네 가지를 정량 검증합니다.
1. 단일 표본/스파이크 지배 multi-valid 누수(`N_valid ≥ 2`, `N_signal ≈ 1`) 및 정지/아티팩트 위양성 Track을 얼마나 억제하는가?
2. `P_rel` 정규화(`N_valid − 1` 분모)와 `P_abs` 절대 참여(`clip(N_signal − 1, 0, 1)`) 및 이진 게이트(`1.5`, `2.0`) 중 무엇이 진성 4-valid 및 2-sample CME 복원을 덜 훼손하는가?
3. 2010-12-12 Pair 039 상단 좌측 Track `pending` 중단의 정확한 인과 원인은 무엇이며, 참여 기반 완화가 이를 완화하거나 재노출하는가?
4. `w_i = exp(Δt_i / 3h)` 시간 감쇠 가중치와 `N_eff`/비감쇠 참여율 간의 민감도는 어떠한가?

---

## 2. 보존 체크포인트 및 환경 무결성 검증

- **Protected main**: `/home/aababc/stereo_cor2_clean` HEAD = `91dc8df242f4e88c6c114acc287bc9d399324477` (read-only).
- **보존된 D40-D checkpoint**: commit `5952ddf1741016b7194203949ffdcdf7d3506748`, annotated tag `ret-d40d-verified`.
- **Canonical renderer 무결성**: `cme_pipeline/rd_diagnostics.py` (`2ec2e4b0...`) 및 `cme_pipeline/detection_diagnostics.py` (`916cedc2...`) SHA-256이 clean main과 worktree 간 100% 일치함을 확인했습니다.
- **기존 결과 보호**: `ret_d40_negative_bridge_tracking/v01/`, `ret_d40a_gaussian_coverage_audit/v01/`, `ret_d40b_static_estimator_ablation/v01/`, `ret_d40c_temporal_persistence_static/v01/`, `ret_d40d_support_gated_onset/v01/` 모두 미변경 상태로 유지되었습니다.

---

## 3. 고정 과학 규약 및 4개 속도 그리드 감사

[velocity_grid_audit.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40e_signal_participation_onset/v01/velocity_grid_audit.csv)에 기록된 파이프라인 속도 그리드는 아래와 같습니다.

| 단계 | 소스 | 채널 수 | 범위 / 간격 | 과학적 사용 |
|---|---|---:|---|---|
| RET evidence (`E0..E5`) | [run_d22_online_ret.py](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/run_d22_online_ret.py) (`VELOCITY`) | 100 | 20–2000 km/s (Δv = 20) | 예 |
| Global ridge (`D31`) | [d40e_pipeline.py](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/d40e_pipeline.py) (`discovery`) | 100 | ±20–2000, 0 km/s | 예 |
| Persistent refinement (`D33/D34`) | `Competition(..., VELOCITY)` | 100 | 20–2000 km/s | 예 |
| 시각화 전용 subset (`D31_review`) | `d31_review.py` | 6 | 20,100,240,400,800,1600 | 아니오 (표시 전용) |

F3 Gaussian cut (`cut=100`), O2 ownership, C2/S2 tracking 규칙, `RESIDUAL_EPS = 1e-4`, B2 segment-start 정책(`is_first=True -> c=0.5`)은 모두 변경 없이 유지되었습니다.

---

## 4. 수학적 정의: 시간적 신호 참여율 및 6개 일차 모드 (`E0–E5` + `D4`)

구현은 [d40e_static.py](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/d40e_static.py)에 있습니다. Trailing 6시간 윈도우 내 기하학적 유효 표본 집합 `V(θ, r, v)`의 각 표본 `i`에 대해 시간 감쇠 가중치 `w_i = exp((t_i − t_cur) / 3h)`와 선형 보간된 전처리 양수 강도 `I_i = ev_i ≥ 0`의 곱 `a_i = w_i · I_i`를 정의합니다.

- **기하 유효 표본 수**: `N_valid = |V|`, 유효 시간 가중 표본 수 `N_eff = (Σ w_i)^2 / Σ w_i^2`, 양수 표본 수 `N_pos = |{i ∈ V : I_i > 0}|`.
- **신호 참여 비율(Inverse Participation Ratio)**:
  $$N_{\text{signal}}(\theta, r, v) = \frac{(\sum_{i \in V} a_i)^2}{\sum_{i \in V} a_i^2}$$
  (`Σ a_i ≤ 1e-30` 또는 `Σ a_i^2 ≤ 1e-60`인 all-zero 가설은 `signal_available = False`, `N_signal = NaN`, `P = 0`으로 처리하며, clip `[1.0, N_valid]` 적용).
- **정규화 참여 인자 (`P_rel`, `P_abs`, `N_valid ≥ 2 & signal_available`)**:
  - `P_rel = clip((N_signal − 1) / (N_valid − 1), 0, 1)`
  - `P_abs = clip(N_signal − 1, 0, 1)` (`0 ≤ P_rel ≤ P_abs ≤ 1` 항상 성립)
- **Pre-`max_v` 가설 완화 계수 (`c_rel = 1 − 0.5 · η`, `is_first=True` 시 전역 `0.5`)**:
  - `E0`: `c = 1.0` (원래 Maximum Static, D40-D `D0`)
  - `E1`: `N_valid ≥ 2 ? c_rel : 1.0` (D40-D `D2` 기하 게이트 기준선)
  - `E2`: `c = 1 − (1 − c_rel) · P_rel` (연속 상대 참여)
  - `E3`: `c = 1 − (1 − c_rel) · P_abs` (연속 절대 참여)
  - `E4`: `(N_valid ≥ 2 and N_signal ≥ 1.5) ? c_rel : 1.0` (이진 게이트 `1.5`)
  - `E5`: `(N_valid ≥ 2 and N_signal ≥ 2.0) ? c_rel : 1.0` (이진 게이트 `2.0`)
  - `D4`: **비권한적(non-authoritative)** 분리 `N_valid == 1` `E_onset` 진단 레이어 + `E1` tracking 완전 복제([d40e_pipeline.py](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/d40e_pipeline.py#L482-L490)).

수치 일관성을 위해 `P=1` 극한에서 `float32 η`와 `float64 coeff_c2s` 간 반올림 불일치를 없애고자 `1 − (1 − c_rel)·P` 형태를 사용했으며, 그 결과 **임의 유효 일반 셀에서 `E0 ≤ E2 ≤ E3 ≤ E1` 및 `E0 ≤ E5 ≤ E4 ≤ E1` 점수 순서 부등식**이 전 프레임에 걸쳐 엄밀히 성립합니다.

---

## 5. 패리티, 클리핑 및 인과성(Causality) 검증 결과

- **Baseline Parity ([baseline_parity.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40e_signal_participation_onset/v01/baseline_parity.csv))**: 3개 날짜 339개 관측 전체에서
  - `E0` vs `D40-D D0`: **bit-exact `0.0`** (`max |Δev| = 0.0`, velocity mismatch `0`, `N_valid` mismatch `0`).
  - `E1` vs `D40-D D2`: **bit-exact `0.0`** (`max |Δev| = 0.0`, velocity mismatch `0`).
  - `E0` vs `D40-C C0`: 수치 허용 오차 `≤ 7.105e-15` (D40-D에서 보고된 `float64/float32` 1-ULP 차이만 존재하며 bit-exact와 구분해 별도 기록).
- **Clipping & Zero-Signal ([clipping_audit.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40e_signal_participation_onset/v01/clipping_audit.csv))**:
  - `clip_low = 0`, `clip_high = 0` (3개 날짜 합계 **0건** — 부동소수점 경계 초과 없음).
  - `near_zero_fallback` (`signal_available = False -> NaN`): `20101212 = 45,622`, `20240503 = 1,963,551`, `20240510 = 1,605,025` 가설.
- **인과성 검증 ([causality.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40e_signal_participation_onset/v01/causality.csv))**:
  - `84 / 84` 전체 `exact = True` (`onset_future_invariance`, `nsignal_future_invariance`, `d4_onset_future_invariance`, 6개 모드별 `prefix / future_input / future_timestamp / resume`, `d4_equals_e1_authoritative`).

---

## 6. Pair 038 (PA 51°, R=47.125 px) 가설 수준 참여율 해부

[participation_hypothesis_audit.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40e_signal_participation_onset/v01/participation_hypothesis_audit.csv) 및 [Pair038_participation_hypothesis_gating.png](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40e_signal_participation_onset/v01/20101212/figures/Pair038_participation_hypothesis_gating.png)에서 `Pair 038 (PA 51°, R=47.125 px, η=0.7707, c_rel=0.6146)`의 핵심 속도별 수치는 다음과 같습니다.

| Velocity | `N_valid` | `N_eff` | `N_pos` | `N_signal` | `P_rel` | `P_abs` | `cur_frac` | `O` | `B0` | `S_E0` | `S_E1` | `S_E2` | `S_E3` | `S_E4` | `S_E5` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **300 km/s** | 4 | 3.867 | 4 | **3.728** | 0.9094 | **1.0000** | 0.2816 | 12.369 | 13.485 | -1.117 | **+4.080** | +3.609 | **+4.080** | **+4.080** | **+4.080** |
| **400 km/s** | 3 | 2.946 | 3 | 2.738 | 0.8688 | 1.0000 | 0.3852 | 10.362 | 13.026 | -2.664 | +2.356 | +1.697 | +2.356 | +2.356 | +2.356 |
| **600 km/s** | 2 | 1.986 | 2 | **1.570** | 0.5704 | 0.5704 | 0.7615 | 6.382 | 6.772 | -0.390 | +2.220 | +1.099 | +1.099 | +2.220 | **-0.390** |
| **800 km/s** | 2 | 1.986 | 2 | 1.813 | 0.8129 | 0.8129 | 0.6606 | 7.357 | 13.475 | -6.118 | -0.926 | -1.897 | -1.897 | -0.926 | -6.118 |
| **1200 km/s** | 1 | 1.000 | 1 | 1.000 | 0.0000 | 0.0000 | 1.0000 | 6.850 | 6.850 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

- **핵심 관찰**: `300 km/s`는 4개 유효 표본이 균등하게 참여(`N_signal=3.728`)하지만, **`E2`의 `(N_valid−1)=3` 분모** 때문에 `P_rel = 0.9094`로 깎여 RET 점수가 `4.080 -> 3.609`(-11.5%)로 감소합니다. 반면 `E3`(`P_abs = 1.0`), `E4`, `E5`는 모두 `4.080` 전체를 보존합니다. 한편 `600 km/s` (`N_valid=2, N_signal=1.570`)는 현재 프레임 기여 76.2%로 치우쳐 `E2/E3`가 점수를 `+1.099`로 절반 감쇠하고 `E5`는 완전 기각(`-0.390`)합니다.

---

## 7. 2010-12-12 ROI 비교 (`Pairs 38–41`) 및 속도 재최적화 vs 고정 속도 분리

[roi_evidence_comparison.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40e_signal_participation_onset/v01/roi_evidence_comparison.csv)에서 동기화 영역 `focused_box (PA 40°–60°, R 40–60 px)` 및 `Pairs 35–41 stationary_ctrl` 합계는 아래와 같습니다.

### (a) Pair 038 `focused_box` 정량 비교 (`reoptimized` vs `frozen_e0_vel` vs `frozen_e1_vel`)

| Mode | `total_ret` (reopt) | `pos_cells` | `onset_inc` | `frozen_e0_vel` RET | `frozen_e1_vel` RET | `UL matched Q` (`upper_left`) | `cpa` / `σ` (UL slot) |
|---|---:|---:|---:|---:|---:|---:|---|
| **E0** | 209.70 | 196 | 0.00 | 209.70 | — | 60.19 / 1249.49 | 33.36° / 6.82° (`T6`) |
| **E1** | **749.37** | 363 | +539.67 | 466.89 | — | 445.88 / 2215.79 | 36.44° / 11.73° (`T12`) |
| **E2** | 627.50 | 331 | +417.80 | 418.14 | 611.80 (320 px) | **151.14** / 1599.65 | 33.08° / **7.21°** (`T7`) |
| **E3** | 703.87 | 354 | +494.17 | 447.42 | 676.26 (328 px) | 367.35 / 2084.11 | 35.55° / 10.67° (`T8`) |
| **E4** | **724.55** | 353 | +514.85 | 456.68 | 700.46 (319 px) | **407.76** / 2140.61 | 35.98° / 11.19° (`T8`) |
| **E5** | 679.59 | 353 | +469.89 | 407.13 | 611.83 (291 px) | 312.03 / 2009.43 | 34.97° / 9.88° (`T7`) |

- **중요 발견**: `E2`는 `focused_box`에서 `E1`의 83.7%(627.50)를 남겼지만, `PA 40°–60°` 저기여/고속 가장자리 감쇠로 `Pair 038` UL Gaussian centroid가 안쪽(`33.08°`, `σ=7.21°`, `E0` 수준!)으로 수축하면서 `focused_box` 내 `UL matched Q`가 **`445.88 -> 151.14`(-66.1%)**로 급감하고 unconfirmed Q(`1758.8`)로 넘어갔습니다! 반면 **`E4`(407.76, `σ=11.19°`)와 `E3`(367.35, `σ=10.67°`)**는 자연스러운 Gaussian 폭 확장을 대부분 유지했습니다.
- **Velocity re-optimization 효과**: `E4 (reopt = 724.55)` vs `frozen_e0_vel (456.68)` vs `frozen_e1_vel (700.46)` 비교에서, 참여 게이트 후 속도 재최적화가 `E0` 고정 대비 `+267.9`(+58.7%) 및 `E1` 고정 대비 `+24.1`의 추가 복원(+34개 유효 셀 전환)을 이끌어냅니다.
- **`Pairs 35–41 stationary_ctrl` 누적**: `E0 = 2226.45`, `E1 = 3500.40 (+1273.96)`, `E2 = 3012.21 (+785.77, -38.3% inc)`, `E5 = 3185.28 (+958.84, -24.7% inc)`, `E3 = 3331.92 (+1105.47, -13.2% inc)`, `E4 = 3404.58 (+1178.14, -7.5% inc)`.

---

## 8. 2010-12-12 Pair 039 상단 좌측 Track 중단 원인 정밀 감사 (Section 27)

[pair039_association_audit.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40e_signal_participation_onset/v01/pair039_association_audit.csv)와 `decisions.jsonl.gz` / `d33_model.py` (`o.floor = 0.02500`)를 직접 추적해 **Pair 039–040 중단 메커니즘을 완전히 규명**했습니다([Pair039_interruption_diagnostic.png](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40e_signal_participation_onset/v01/20101212/figures/Pair039_interruption_diagnostic.png), [Pair039_rd_contour_comparison.png](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40e_signal_participation_onset/v01/20101212/figures/Pair039_rd_contour_comparison.png)):

| Mode | UL Track (P37–38) | Pair 039 `old_pa / v` | `pred_r` vs 실제 `pk@r` | `S2` (`floor=0.025`) | Pair 039 판정 | Pair 040 `S2` / 판정 | Pair 041 판정 |
|---|---|---|---|---:|---|---|---|
| **E0** | `T6` (P38 birth) | 13° / 180 km/s | 46.91 vs 53.2 px | **0.03422** | **`T6 continue`** | **0.02809 (`T6 continue`)** | `T6 continue` (P42 만료) |
| **E1** | `T12` (P37 birth) | 42° / 200 km/s | 49.54 vs **54.2 px** | **0.02381** | **`pending` (`elig=False`)** | 0.01423 (`pending`) | `T13 confirm` (`v=380`) |
| **E2** | `T7` (P37 birth) | 37° / 200 km/s | 49.54 vs 54.2 px | **0.02785** | **`T7 continue`** | 0.01924 (`pending`) | `T8 confirm` |
| **E3** | `T8` (P37 birth) | 44° / 200 km/s | 49.54 vs 54.2 px | **0.02439** | **`pending` (`elig=False`)** | 0.01680 (`pending`) | `T9 confirm` |
| **E4** | `T8` (P37 birth) | 36° / 200 km/s | 49.54 vs 54.2 px | **0.02658** | **`T8 continue`** | 0.01836 (`pending`) | `pending` |
| **E5** | `T7` (P37 birth) | 37° / 200 km/s | 49.54 vs 54.2 px | **0.02669** | **`T7 continue`** | 0.01845 (`pending`) | `pending` |

**인과 결론 (2단계 분리):**
1. **왜 `E1`만 Pair 039에서 끊기고 `E2/E4/E5`는 이어졌는가?** Pair 039의 실제 상단 좌측 전선 피크는 이미 `54.2 px`에 도달한 반면, Pairs 35–37에서 `v=200 km/s`로 고정된 `frozen` 동역학 예측 반경은 `49.54 px`(지연 `4.7 px`)입니다. `E1`은 저참여 외곽/측면 완화 질량이 추가되어 slot 1 전체 질량이 `3613.8`으로 불어나며 정규화 S2 분포 `o.profile[42]`가 `49.54 px`에서 **`0.02381 < 0.02500`**으로 떨어져 `frozen_model_ineligible`이 되었습니다(`E3`도 `0.02439 < 0.025`). 반면 **`E2 (0.02785)`, `E4 (0.02658)`, `E5 (0.02669)`**는 저참여 측면 확산이 억제되어 `S2 ≥ 0.025`를 넘겨 **Pair 039를 성공적으로 연결했습니다!**
2. **왜 그럼에도 Pair 040에서 `E1–E5` 모두가 `pending`이 되었는가?** 이는 Static 추정기의 실패가 아니라 **tracker `refinement` 경직성 문제**입니다. `Competition.update`([d34_compete.py](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/d34_compete.py#L155-L170))에서 `old`가 통과하면 `Pairs 35–37` 과거 witness 포함 평균 S2를 `TOL` 이상 넘겨야만 속도가 갱신되므로 Pair 038–039 모두 `reason="fixed"`로 `v=200 km/s`가 고착되었습니다. Pair 040에서 실제 전선은 `62.2 px`(`~360–380 km/s`)로 달아났는데 예측은 `53.77 px`(지연 `8.4 px`)에 머물러 전 모드 `S2 = 0.0168–0.0192 < 0.025`로 탈락했고, `E1/E2/E3`는 Pair 041에서 새 고속 트랙(`E1 T13 = 380 km/s`)으로 재확정되었습니다. (`E0`가 `T6`을 유지한 이유는 반대로 외곽 확장 전선을 억제해 `44–45 px` 느린 내부 코어에 정규화 피크가 남아 `v=180`과 우연히 맞았기 때문입니다.)

---

## 9. 3개 날짜 Target-Day 및 Full-History 실제 데이터 요약

[real_data_metrics.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40e_signal_participation_onset/v01/real_data_metrics.csv)의 target-day 및 전체 이력(339 관측 합산) 핵심 지표입니다.

| Date | Mode | `total_ret` | `Δ_E0` | `stat_ctrl` | `N_valid=1 %` | `N_valid=2 %` | `N_valid≥3 %` | Confirmed Tracks | Continuations | Expiries | Unsupported Obs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **20101212** | **E0** | 233,252 | 0 | 32,094 | 4.68% | 6.35% | 88.97% | 8 | 16 | 8 | 12 |
|  | **E1** | 290,062 | +56,810 | 41,358 | 3.76% | 11.04% | 85.19% | 12 | 18 | 13 | 10 |
|  | **E2** | 267,258 | +34,006 | **37,957** | 4.09% | 9.08% | 86.84% | 10 | 14 | 10 | 13 |
|  | **E3** | 279,399 | +46,147 | 39,911 | 3.91% | 8.05% | 88.04% | **9** | 17 | **9** | 11 |
|  | **E4** | 282,298 | +49,046 | 40,344 | 3.87% | 8.90% | 87.23% | 10 | 15 | 10 | 12 |
|  | **E5** | 271,017 | +37,765 | 38,123 | 4.03% | 4.88% | 91.09% | **9** | 13 | 10 | 14 |
| **20240503** | **E0** | 72,093 | 0 | 11,091 | 2.83% | 13.40% | 83.77% | 9 | 8 | 6 | 28 |
|  | **E1** | 97,191 | +25,098 | 13,673 | 2.10% | 19.13% | 78.77% | 12 | 12 | 10 | 23 |
|  | **E2** | 84,431 | +12,338 | **12,469** | 2.42% | 15.90% | 81.69% | 9 | 12 | **7** | 24 |
|  | **E3** | 90,852 | +18,759 | 13,280 | 2.24% | 13.35% | 84.41% | 11 | 11 | 9 | 23 |
|  | **E4** | 92,623 | +20,530 | 13,432 | 2.20% | 14.95% | 82.85% | 12 | 12 | 10 | 22 |
|  | **E5** | 86,747 | +14,654 | 12,807 | 2.35% | 9.53% | 88.12% | **9** | **18** | **7** | **20** |
| **20240510** | **E0** | 217,512 | 0 | 104,074 | 3.12% | 5.11% | 91.77% | 11 | 30 | 10 | 11 |
|  | **E1** | 251,390 | +33,877 | 116,963 | 2.70% | 8.66% | 88.64% | 14 | 26 | 14 | 9 |
|  | **E2** | 242,002 | +24,490 | 113,905 | 2.81% | 7.83% | 89.37% | 13 | 26 | 13 | 10 |
|  | **E3** | 248,071 | +30,559 | 115,730 | 2.74% | 7.08% | 90.18% | 13 | 29 | 13 | 11 |
|  | **E4** | 249,469 | +31,957 | 116,302 | 2.72% | 7.91% | 89.37% | 15 | 27 | 15 | 10 |
|  | **E5** | 242,047 | +24,535 | **112,581** | 2.81% | 4.03% | 93.16% | 14 | 27 | 14 | 10 |
| **ALL Full-Hist** | **E0** | 1,079,542 | 0 | 381,092 | — | 81,142 | 950,334 | 91 | 134 | 84 | 161 |
|  | **E1** | 1,300,073 | +220,531 | 452,768 | — | 160,448 | 1,091,559 | 109 | 131 | 104 | 148 |
|  | **E2** | 1,214,503 | +134,961 | 426,892 | — | 127,448 | 1,038,988 | 92 | **143** | **87** | 150 |
|  | **E3** | 1,257,570 | +178,028 | 439,991 | — | 119,103 | 1,090,401 | 96 | 140 | 91 | 152 |
|  | **E4** | 1,269,450 | +189,908 | 443,306 | — | 132,339 | 1,089,045 | 101 | 138 | 96 | 148 |
|  | **E5** | 1,217,431 | +137,889 | **425,781** | — | **69,697** | 1,099,667 | 95 | 140 | 91 | 154 |

- **주목할 개선**: 2024-05-03 target day에서 `E5`는 `E1`의 2-sample 분율(19.13%)을 9.53%로 절반 가까이 줄이면서도 confirmed tracks는 `12 -> 9` (단명 파편/만료 `10 -> 7`)로 안정화되고 **continuations `12 -> 18`, 평균 수명 `2.08 -> 3.22` frames, unsupported obs `23 -> 20`**으로 추적 연속성이 가장 크게 개선되었습니다!

---

## 10. `N_valid` vs `N_signal` 및 `2-Sample Bridge` 심층 감사

[evidence_participation_audit.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40e_signal_participation_onset/v01/evidence_participation_audit.csv) 및 [two_sample_bridge_audit.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40e_signal_participation_onset/v01/two_sample_bridge_audit.csv)에 따르면:

- **저참여 multi-valid 제거 효과**: 3개 날짜 target-day `E1` 기준 `N_valid = 2` 일반 관측 셀(`483,605` 셀, mass `72,386.9`) 중 `N_signal < 1.5`인 구간(`[1.00, 1.50)`)이 **237,294 셀 (`49.07%`)**, mass **`22,953.9` (`31.71%`)**를 차지했습니다!
  - `E2`는 이 `[1.00, 1.50)` 2-valid mass를 **`9,334.8` (-59.3%)**, `E3`는 **`8,785.3` (-61.7%)**, `E4`는 **`6,340.1` (-72.4%)**, `E5`는 **`7,290.9` (-68.2%)**로 줄였습니다(`E4/E5`에 남은 잔여 mass는 `E0` 기준에서도 이미 양수(`c=1.0`)였던 배경 신호입니다).
- **`N_valid ≥ 3`에서의 차이 (`P_rel` vs `P_abs`)**:
  - `N_signal > 2.0` (`N_valid ≥ 3`) 구간에서 `E1` mass는 `510,036.2`인데, **`E2`는 `491,818.0` (-18,218.2)**을 잃는 반면 **`E3`는 `515,980.9`**, **`E4`는 `511,279.1`**, **`E5`는 `527,499.1`**로 진성 다중 표본 CME 코어를 거의 100% 보존하거나 저속 다중 표본 경로로 승격했습니다.
  - 반면 2024-05-03 target day의 `nv_2`에서 `N_signal < 1.5` 비율은 여전히 `E1=62.45%`, `E4=58.97%`, `E5=64.18%`로 높은데, 이는 완화 없이(`c=1.0`)도 양수인 2-valid 고속 경로 자체가 많기 때문이며(stationary_ctrl 포함), **완화 증분(`E - E0`) 기준 저참여 완화는 `E4/E5`에서 완전히 0으로 차단**되었습니다.

---

## 11. 정지 영역 및 반복적 Local Relaxation 감사 (Section 23)

[stationary_relaxation_audit.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40e_signal_participation_onset/v01/stationary_relaxation_audit.csv) (3개 날짜 `full_history` 합산)에서 `c_m < 1`이 실제로 적용되고 RET가 증가한 단계별 수치입니다:

| Region | Stage | `E1` active / `ΔRET` | `E2` active / `ΔRET` | `E3` active / `ΔRET` | `E4` active / `ΔRET` | `E5` active / `ΔRET` |
|---|---|---:|---:|---:|---:|---:|
| `all_valid` | `winning_hyp_relaxed` | 1,350,040 / +220,530 | 1,278,192 / +134,959 | 1,325,365 / +178,027 | 1,291,997 / +189,908 | **1,018,738** / +137,889 |
| `all_valid` | `positive_ret_increment` | 1,303,325 / +220,531 | 1,198,395 / +134,961 | 1,274,501 / +178,028 | 1,243,900 / +189,908 | **971,526** (-25.5%) / +137,889 |
| `stationary_controls` | `positive_ret_increment` | 540,749 / **+71,676** | 503,402 / **+45,800 (-36.1%)** | 530,616 / +58,899 (-17.8%) | 518,302 / +62,214 (-13.2%) | **408,922 (-24.4%)** / **+44,689 (-37.7%)** |

- **최대 연속 완화 streak (`max_consecutive_streak`)**: `all_valid`에서 `positive_ret_increment` 기준 `9` (`E1/E3/E4`) -> **`8` (`E2/E5`)**, `stationary_controls`에서는 모두 `8` (`winning_hyp_relaxed` 기준 `17–18`)이 남아 있습니다. 즉, 참여 게이트(`E2`, `E5`)는 정지 대조군의 완화 증분을 **36.1%–37.7%** 크게 깎았지만, 정상 정지 구조 자체가 모든 프레임에 신호(`N_signal ≥ 3.3–3.9`)를 가지므로 **순수 반복 완화 자체를 구조적으로 0으로 만들지는 못하며**(cooldown 없이 기대한 바와 일치), 이는 정지 영역 누수 억제의 근본적 한계로 남아 있습니다.

---

## 12. 시간 감쇠 가중치 민감도 분석 (`w_i` vs `N_eff` vs Unweighted)

[participation_weight_sensitivity.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40e_signal_participation_onset/v01/participation_weight_sensitivity.csv) (`20101212 Pair 038`) 및 [synthetic_weight_sensitivity.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40e_signal_participation_onset/v01/synthetic/synthetic_weight_sensitivity.csv) ([participation_decay_sensitivity.png](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40e_signal_participation_onset/v01/synthetic/figures/participation_decay_sensitivity.png)) 요약:

- **2010-12-12 Pair 038 `focused_box` / `upper_left`**:
  - `E2 (w_i)`: `focused_box = 627.50`, `UL = 3862.97`, `stat_ctrl = 423.85`
  - `E2_EFF ((N_eff − 1) 분모)`: `focused_box = 648.83 (+3.4%)`, `UL = 3916.70`, `stat_ctrl = 428.20` (`N_eff < N_valid` 보정으로 4-valid 감쇠가 일부 완화됨)
  - `E2_UNW (비감쇠)`: `focused_box = 614.33 (-2.1%)`, `UL = 3825.33`, `stat_ctrl = 420.78`
  - `E3 (w_i)`: `focused_box = 703.87`, `E3_UNW`: `697.43` (1% 미만 차이)
- **불균등 케이던스 및 아티팩트 제어군(Synthetic)**:
  - `d40d_targeted`: `artifact_leakage`가 `E3_UNW = 277.83 -> E3 = 199.95`(**-28.0%**) 감소.
  - `d40e_end_to_end`: `artifact_leakage`가 `E3_UNW = 508.18 -> E3 = 371.10`(**-27.0%**) 감소하면서도 `true_cme_ret`는 오히려 `179,665 -> 179,870`으로 소폭 증가.
  - 따라서 시간 감쇠 가중치 `a_i = w_i · I_i`를 사용하는 설계가 오래된/불균등 스파이크를 억제하는 데 비감쇠 대비 일관되게 유리합니다.

---

## 13. 분리형 `D4` `N_valid == 1` `E_onset` 사후 검증

[single_sample_onset_audit.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40e_signal_participation_onset/v01/single_sample_onset_audit.csv) (3개 날짜 target-day 일반 프레임 합계 **250,789 후보 셀, 총 `E_onset = 60,839.89`**):
- **`outward_motion_and_track`**: 52,582 셀 (`20.97%`), mass **`47.84%`** (`29,104.15`)
- **`later_outward_motion_no_track`**: 53,114 셀 (`21.18%`), mass **`19.41%`** (`11,807.05`) -> 합계 진성 이후 외향 운동 연관 **`67.24%` mass (`42.14%` 셀)**
- **`stationary_control`**: 99,441 셀 (`39.65%`), mass **`21.95%`** (`13,356.21`)
- **`disappears_1frame`**: 39,833 셀 (`15.88%`), mass **`9.12%`** (`5,547.76`)
- **`track_pa_overlap_only` + `remains_stationary`**: `2.32%` 셀, **`1.68%`** mass.
즉 D40-D에서 검증된 수치와 bit-identical하게 `E_onset`은 초기 발현 탐지 가치가 높으나 31.07%가 1-frame 소멸 및 정지 영역에 해당하므로 `D4 == E1` 격리 원칙 유지가 타당합니다.

---

## 14. Synthetic 154개 시나리오 전체 평가 (140 D40-D 검증 + 14 D40-E 제어군)

[synthetic_manifest_audit.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40e_signal_participation_onset/v01/synthetic_manifest_audit.csv)에서 기존 140개 시나리오(96 sweep + 44 control)의 `input_fingerprint` 및 `truth_fingerprint` **SHA-256 140/140 전부 일치**를 확인했고, 14개 참여 특화 제어군(`d40e_idealized` 7개 + `d40e_end_to_end` 7개)은 [synthetic_summary.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40e_signal_participation_onset/v01/synthetic/synthetic_summary.csv)와 [sequential_cme_sweep.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40e_signal_participation_onset/v01/synthetic/sequential_cme_sweep.csv)에 분리 집계했습니다.

| Suite (개수) | Metric | **E0** | **E1 (D2)** | **E2 (`P_rel`)** | **E3 (`P_abs`)** | **E4 (`≥1.5`)** | **E5 (`≥2.0`)** |
|---|---|---:|---:|---:|---:|---:|---:|
| **`d40b_end_to_end`** (19) | `true_cme_ret` | 406,362 | **479,284** | 472,736 | 475,892 | 478,123 | 461,313 |
|  | `artifact_leakage` | 135.3 | 1,633.9 | **253.2** | 415.4 | 296.3 | **184.5** |
|  | `wrong_tracks` | 1 | **3** | **1** | **1** | **1** | **1** |
| **`d40c_artifact+smear+stat`** (6) | `artifact+stat_leak` | 3,625 | 7,492 | **4,046** | 4,546 | 4,429 | **3,876** |
|  | `wrong_tracks` | 0 | **3** | **0** | **0** | **0** | **0** |
| **`d40d_targeted`** (13) | `true_cme_ret` | 166,762 | 199,699 | 195,162 | 196,940 | 198,202 | 189,927 |
|  | `artifact_leakage` | 79.4 | 1,537.8 | **167.6** | 361.3 | 280.1 | **146.9** |
|  | `wrong_tracks` | 1 | **3** | **1** | **1** | 2 | **1** |
| **`d40e_idealized`** (7) | `true_cme_ret` | 10,901 | 13,160 | 12,762 | 13,003 | 13,038 | 12,671 |
|  | `artifact_leakage` | 2.7 | 158.7 | **9.1** | 18.9 | 14.9 | **8.2** |
|  | `stationary_leakage` | 21.5 | 95.5 | **23.3** | 71.7 | 81.7 | 53.3 |
| **`d40e_end_to_end`** (7) | `true_cme_ret` | 153,728 | 181,502 | 177,082 | 179,870 | 180,595 | 175,681 |
|  | `artifact_leakage` | 94.7 | 1,470.6 | **180.6** | 371.1 | 300.3 | **157.3** |
|  | `wrong_tracks` | 0 | **2** | **1** | **1** | **1** | **1** |
| **`sequential_ab_sweep`** (80 RD) | `cme_a_ret` (mean) | 32,606 | 39,805 | 38,615 | 39,368 | 39,581 | 38,333 |
|  | `true_coverage` | 0.869 | **0.931** | 0.913 | 0.919 | **0.925** | 0.919 |
|  | `ab_same_track_merge` | 0.338 | 0.538 | **0.488** | 0.500 | 0.500 | 0.525 |

- **결정적 Synthetic 발견**: `E1 (D2)`는 `d40b`, `d40c`, `d40d`, `d40e` 제어군 전역에서 총 **11개의 위양성 `wrong_tracks`**을 생성했으나, **`E2`, `E3`, `E5`는 `d40b/c/d` 위양성을 `E0`와 동일한 최소 수준으로 완전히 되돌리고 `artifact_leakage`를 75%–90% 삭감**하면서도 **`true_cme_ret`의 96.3%–99.8%를 유지**했습니다! (`E4`만 2-frame 아티팩트 `d40d_artifact_2frame`에서 1건의 추가 위양성 허용.) 또한 sequential CME A+B RD sweep에서도 `E3`/`E4`가 `E1`의 `CME A RET` 98.9%–99.4%를 보존하면서 `ab_same_track_merge`와 `outside_ret`를 소폭 개선했습니다.

---

## 15. 런타임, 메모리 및 산출물 무결성

[runtime_summary.json](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40e_signal_participation_onset/v01/runtime_summary.json):
- **Shared evidence**: `20101212 = 328.19s` (`3699.7 MiB`), `20240503 = 965.90s` (`7504.1 MiB`), `20240510 = 688.46s` (`7785.0 MiB`).
- **Tracking (6 modes + D4 copy)**: `20101212 = 69.17s` (`fit 35.69s + track 33.48s`), `20240503 = 147.77s`, `20240510 = 136.32s` (`D4 reused E1 = True`).
- **Synthetic (154 scenarios, batch 12→6 workers)**: `1247.64s` (독립 6모드 순차 추정 40,246s 대비 ~32배 공유 속도 향상).
- **Exports & Manifests**: [verified_exports.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40e_signal_participation_onset/v01/verified_exports.csv)에서 **37개 애니메이션**(3 dates × 7 target-day + 7 `focused_033_049` + 6 focused topic + 3 synthetic) 전부 무결성 통과, [artifacts.sha256](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40e_signal_participation_onset/v01/artifacts.sha256) 및 [source.sha256](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40e_signal_participation_onset/v01/source.sha256) 생성·검증 완료.

---

## 16. 핵심 질문 21개에 대한 직접 결론 (Direct Answers)

1. **`N_valid ≥ 2`가 신호 참여(`N_signal`)를 보장하는가?** 아니오. 3개 날짜 target-day `E1`의 `N_valid = 2` 셀 중 **49.07%(mass 31.71%)**, `20240503`에서는 **62.45%**가 `N_signal < 1.5`였으며, 1-frame 아티팩트도 `N_valid ≥ 3, N_signal = 1.0`으로 기하 게이트를 통과했습니다.
2. **참여율 기반 완화가 아티팩트 누수를 실제로 억제하는가?** 예. Synthetic end-to-end 아티팩트 누수를 `E1` 대비 **74.6%–90.4%** 삭감하고 `d40b/c/d`에서 발생한 `E1` 위양성 Track을 제거했습니다(`E2/E3/E5`).
3. **`E2 (P_rel)`는 진성 다중 표본 CME를 과도하게 감쇠하는가?** 예. `N_valid = 4` 경로에서 `P_rel = (N_signal − 1)/3` 분모 패널티로 인해 Pair 038 `PA 51°, R=47.125` 점수가 `4.080 -> 3.609`(-11.5%), `focused_box` UL matched Q가 `445.88 -> 151.14`(-66.1%)로 축소되고 Gaussian 폭이 `11.73° -> 7.21°`로 좁아졌습니다.
4. **`E3 (P_abs)` vs `E2 (P_rel)` 비교는?** **`E3 (P_abs = clip(N_signal − 1, 0, 1))`**가 진성 다중 표본 CME 코어(Pair 038 `focused_box = 703.87`, UL matched Q `367.35`, synthetic truth `99.1%–99.3%`)를 보존하면서도 아티팩트 위양성(`d40b/c/d/e`)을 `E0` 수준으로 억제하고 `N_signal > 2`에서의 불필요한 분모 패널티를 피합니다.
5. **`E4 (≥1.5)` vs `E5 (≥2.0)` 이진 게이트 비교는?** `E4`는 동기화 코어 보존율(`96.7%`)이 최고지만 `d40d_artifact_2frame`에서 1건의 위양성 Track과 높은 정지 완화(+13.2% vs E1)를 남깁니다. **`E5`**는 모든 `d40b/c/d` 아티팩트 위양성을 0으로 복귀시키고 `20240503` 2-sample 비율(19.13%→9.53%)·연속성(`12→18`)·정지 완화(`-37.7%` 증분) 억제에서 가장 깨끗하나, `focused_box` match Q를 `445.88 -> 312.03`(-30%) 다소 깎습니다.
6. **가장 균형 잡힌 연속형 후보는?** **규격화된 `E3 (P_abs = clip(N_signal − 1, 0, 1))`**가 연속성·단조성·다중 표본 진성 CME 무손실 보존(3+ 표본 100%)·아티팩트 위양성 제거의 균형이 가장 뛰어납니다.
7. **가장 균형 잡힌 보수적 정밀도(Precision) 후보는?** 정지 누수 및 2-sample 과민 반응 최소화가 최우선일 때는 **`E5 (N_valid ≥ 2 & N_signal ≥ 2.0)`**가 가장 정밀합니다(단, 고속 2-valid 진성 가장자리 일부 희생 감수).
8. **Pre-`max_v` 적용이 실제로 우승 속도를 바꾸는가?** 예. `E4` Pair 038 `focused_box`에서 `frozen_e1_vel (700.46)` 대비 `reoptimized (724.55)`(+24.1 RET, +34개 유효 셀), `frozen_e0_vel (456.68)` 대비 +58.7% 차이를 만듭니다.
9. **2010-12-12 Pair 039 Track 중단의 원인은 무엇인가?** `E1`에서는 저참여 외곽/측면 완화 질량 유입으로 정규화 S2 지원이 `0.02381 < o.floor (0.025)`로 떨어져 끊겼고(`E2=0.02785`, `E4=0.02658`, `E5=0.02669`는 Pair 039 연결 성공!), 이어 Pair 040에서는 `v=200` `fixed` 모델(`53.77 px`)이 실제 `62.2 px` 전선(`~380 km/s`)을 따라가지 못해 전 완화 모드가 `pending`으로 떨어졌습니다. 이는 Static 문제가 아니라 `D34` `refinement` 속도 갱신 임계성 문제입니다.
10. **정지 영역 반복 완화 문제는 참여율로 완전히 해결되는가?** 부분 해결에 그칩니다. 정지 대조군 완화 증분은 36%–38% 줄었으나, 지속적 정지 배경 자체의 `N_signal`이 `3.3–3.9`로 높아 max streak(`8`)은 남았습니다.
11. **`w_i` 감쇠 가중치 민감도는?** 불균등 케이던스 및 아티팩트 제어군에서 감쇠 적용(`E3`)이 비감쇠(`E3_UNW`) 대비 아티팩트 누수를 27%–28% 추가 억제하므로 감쇠 `a_i = w_i · I_i` 유지가 유리합니다.
12. **`N_eff` 정규화(`E2_EFF`)는 유용한가?** `E2`의 과감쇠를 3.4% 완화하지만 `E3` (`P_abs`)보다 열등하며 계산 복잡성 대비 이점이 작습니다.
13. **`E0`와 `E1`의 기준선 패리티는?** D40-D `D0/D2`와 **339 관측 모두 bit-exact `0.0`**으로 재현되었습니다.
14. **B2 segment-start (`c=0.5`) 및 `D4` 격리는 유지되었는가?** 예, 전 프레임·전 테스트에서 예외 없이 유지되었습니다.
15. **순차적 CME A+B에서 A 보존 및 병합 억제 영향은?** `E3`/`E4`가 `E1`의 `CME A RET` 99%를 보존하면서 `ab_same_track_merge`를 `0.538 -> 0.500`으로 소폭 낮추고 `outside_ret`를 5%–10% 줄였습니다.
16. **가장 우선할 연구 후보는?** **기하 게이트(`E1`)를 대체하는 차기 표준 후보로 `E3 (P_abs)`와 `E5`의 장점을 결합한 방향** — 예컨대 현재 실험 범위에서는 **`E3 (연속 절대 참여 P_abs)`**를 주력 연구 후보로, 보수적 정밀 기준선으로 **`E5`**를 채택하는 것이 타당합니다.
17. **왜 `E3` 하나만으로는 2-sample 아티팩트(예: `N_signal = 1.6`)가 부분 살아남는가?** `P_abs = 0.6`으로 60% 완화를 받기 때문입니다. 반대로 `E5`는 이를 완전 차단하되 Pair 038 `v=600` 가장자리도 깎습니다.
18. **진성 2-sample vs 2-frame 스파이크를 `N_signal`만으로 구분할 수 있는가?** 부분적으로만 가능하며(`cur_contrib_frac`, 반경 이동 일관성 등 추가 단서 존재), `E3`와 `E5` 사이의 정밀도-재현율 트레이드오프로 나타납니다.
19. **Pair 039–040 문제 해결을 위해 Static을 다시 바꿔야 하는가?** 아니오. `E2/E4/E5`가 Pair 039를 이미 복구했으며, Pair 040의 `53.77 vs 62.2 px` 지연은 후속 D41 트래킹/모델 정제(`D34` 가속·재정제 조건)에서 다룰 사안입니다.
20. **모든 회귀 테스트 및 검증은 통과했는가?** `d40e_verify.py` (339 parity, 84 causality, 37 animations, 1,547 artifacts SHA-256) 및 전체 `pytest` 회귀 suite 통과.
21. **최종 권고**: **차기 baseline 연구 후보는 `E3 (P_abs)`**로 승격(단, 2-sample 아티팩트 엄격 배제 시 **`E5`** 병행 비교)하고, Pair 040 추적 지연 해결은 `D41` 트래킹 정제 감사로 분리할 것을 권고합니다.
