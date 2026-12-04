# RET-D40-B | Median, Percentile, and Local Static Estimator Ablation 보고서

## 1. 연구 목적 및 동기

본 보고서는 D40-A 감사([D40A_REPORT.md](file:///home/aababc/stereo_cor2_ret/D40A_REPORT.md))에 이어, **기존 Maximum Static(`S0`) 차감이 Gaussian fitting 이전 단계에서 응집된 CME 구조를 과도하게 억제하는지**를 독립적으로 검증한 결과를 정리한다.

특히 `2010-12-12 Pair 038`의 동기 구간 **PA 40°–60°, 반경 40–60 native px**(`focused_box`, real polar grid 21 × 20 = 420 cells)에서는 original positive RD(`101,829.4 DN/s`)와 preprocessed ST0 positive input(`1,306.4 Std`)이 강한 응집 구조를 보이지만, `S0` final positive RET는 `209.70`으로 크게 축소되고 `T6`의 `PA 33.4° ± 6.8°` 바깥 날개가 잘린다. 본 실험에서는 나머지 과학 파이프라인을 모두 고정한 채 **Static estimator(`S0`–`S7`)만** 변화시켜 다음을 평가했다.

- 응집 CME 형태 복원 여부 및 그 기전(단순 임계 완화 vs 속도 재최적화)
- PA Sum 대표성, Gaussian 폭(FWHM) 확장 및 인공 분할(fragmentation) 억제 여부
- 정지 구조(stationary streamer/background) 및 단일 프레임 artifact 억제 유지 여부
- C2/S2 Track ID 유지율과 생애주기(`confirm`/`continue`/`expiry`) 안정성

---

## 2. 작업 환경 및 D40-A 보존 검증

- 작업 worktree: `/home/aababc/stereo_cor2_ret` (branch `experiment/ret`)
- D40 보존 tag / commit: `ret-d40-verified` / `ce31e3190fe7042b93021af6a25f190f76a2e90b`
- D40-A 보존 tag / commit: `ret-d40a-verified` / `e9373676ab319cf3c0c9948bf55dcfb2f391276f`
- 읽기 전용 protected main: `/home/aababc/stereo_cor2_clean` (`HEAD = 91dc8df242f4e88c6c114acc287bc9d399324477`, 미수정)
- 실행 Python: `/home/aababc/stereo_cor2_clean/.venv/bin/python`
- D40-A `source.sha256`(6개) 및 `artifacts.sha256`(907개) 무결성과 기존 205개 회귀 테스트 통과 확인 후 D40-B를 구현했다.
- 결과 저장 루트: [experiments/ret_tracking/results/ret_d40b_static_estimator_ablation/v01/](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40b_static_estimator_ablation/v01) (D40·D40-A 결과 `v01` 미덮어쓰기)

---

## 3. 고정 파이프라인 계약 및 Static Estimator 정의 (`S0`–`S7`)

모든 변종(`S0`–`S7`)은 동일한 D22 positive ST0 전처리 입력(`canonical signed RD → mask-normalized σ=1 평활 → valid-pixel global standardization → positive clipping → spatial spreading → native polar interpolation`)을 공유한다. 시간 누적 역시 기존 D1-F 계약을 그대로 따른다.

- 6시간 후행 시간창(`6.0 h`), 3시간 지수 감쇠 가중치 `w_i = exp((t_i - t) / 10800 s)`
- 외향 궤적 반경 `r_i = r + v(t_i - t)` (`V = 20..2000 km/s`, 100개 속도 격자), 유효 표본 집합 `A`, 유효 표본 수 `N_eff = (Σ w_i)^2 / Σ w_i^2`
- Outward score: `O(θ, r, v) = Σ_{i∈A} w_i I_i(θ, r_i) / sqrt(N_eff)` (전 변종 동일)
- Matched Static 후보 반경 집합: 동일 시간 지원 `A`와 동일 가중치 `w_i`에 대해 모든 역사 관측에서 유효한 고정 반경 `ρ`마다 `B(ρ; θ, r, v) = Σ_{i∈A} w_i I_i(θ, ρ) / sqrt(N_eff)` 계산 (결측 0-채움 금지, candidate domain 불변)
- D32 B2 첫 관측(`first == True`) 계수 `c = 0.5`, 일반 관측 `c = 1.0`; `S = O - c B_m`; `final positive RET = max(S, 0)`; `argmax_v S` 선택

| 코드 | Estimator | 후보 집합 상 정의 (`linear` percentile, 유효 후보만 사용) |
|---|---|---|
| `S0` | Maximum Static (P100 baseline) | `max_ρ B(ρ)` (`ρ_opt`는 grid 최대치 타이 유지 규칙 포함 D1-F 동등) |
| `S1` | 95th Percentile | `P95_ρ B(ρ)` |
| `S2` | 90th Percentile | `P90_ρ B(ρ)` |
| `S3` | 75th Percentile | `P75_ρ B(ρ)` |
| `S4` | Median Static (P50) | `P50_ρ B(ρ)` |
| `S5` | Local Static `B(r)` | 현재 반경 `ρ = r`에서의 `B(r)` (동일 지원 `A` 전 프레임에서 `r`이 유효할 때만 valid) |
| `S6` | `Max(Median, Local)` | `local_available`이면 `max(S4, S5)`, 불가·`S4` 유효 시 `S4` 명시적 fallback(`s6_fallback=True`) |
| `S7` | No Static | `0` (`S = O`) |

구현 핵심 모듈:
- [d40b_static.py](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/d40b_static.py): `float64` score 차분 후 `float32` 변환(`n_valid=1` 타이 부동소수 오차 방지)
- [d40b_pipeline.py](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/d40b_pipeline.py): 3개 날짜(`20101212` 63관측, `20240503` 138관측, `20240510` 138관측) `evidence` 및 `track` + 인과성 검사
- [d40b_audit.py](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/d40b_audit.py), [d40b_synthetic.py](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/d40b_synthetic.py), [d40b_figures.py](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/d40b_figures.py), [d40b_verify.py](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/d40b_verify.py)

---

## 4. `S0` Baseline Parity 및 인과성 검증

- **Baseline Parity** ([complete_baseline_parity.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40b_static_estimator_ablation/v01/complete_baseline_parity.csv)): `20101212`(63) + `20240503`(138) + `20240510`(138) 총 **339개 관측 전수**에서 `max_ev_diff = 0.0`, `max_signed_diff = 0.0`, `max_outward_diff = 0.0`, `max_static_diff = 0.0`, `vel_mismatch = 0`, `n_valid_mismatch = 0`으로 bit-exact 일치했다. (`first`·`accepted`·`fits`·`decisions` 모두 기존 D40/D40-A와 동일)
- **Causality Verification** ([complete_causality.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40b_static_estimator_ablation/v01/complete_causality.csv)): 3개 날짜 × 8개 변종(`S0`–`S7`) × 3종 검사(`prefix`, `future_mutation`, `resume`) = **72건 전수 `True`** (`20101212`: `39/24`, `20240503`: `119/19`, `20240510`: `119/19`).
- **Display Scale 교정** ([20101212/display_scales.json](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40b_static_estimator_ablation/v01/20101212/display_scales.json)): `rd_dns = 711.7516 DN/s`, `pre_std = 4.9400 Std input`, `outward_score = 10.7318 RET score`, `ret_score = 6.9866 RET score`, `q_scale = 2.7898 RET score`로 `outward`/`static`/`RET`에 공통 고정 `RET score` 단위를 적용해 D40-A의 `outward` 포화·단위 혼용을 교정했다.
- **`S6` Fallback 실제 관측 빈도**: 실제 339개 관측의 publication-valid 셀(`2,288,538` + `4,989,022` + `4,555,675`)에서는 유효 마스크가 반경 방향으로 연속이므로 `loc_unavail_on_pub = 0`, `s6_fb_on_pub = 0`이었다. 내측 hole fallback 로직은 단위 테스트 `test_local_static_unavailable_and_s6_fallback` 및 결측 hole 합성 실험으로 별도 검증했다.

---

## 5. Pair 038 동기 구간(`PA 40°–60°, R 40–60 px`) 원인 규명 및 Frozen vs Reoptimized 분해

[focused_source_radius_audit.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40b_static_estimator_ablation/v01/20101212/focused_source_radius_audit.csv)와 [roi_estimator_comparison.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40b_static_estimator_ablation/v01/20101212/roi_estimator_comparison.csv) 분석 결과는 다음과 같다.

1. **`S0` 억제의 핵심 기전 (`single_sample_tie` fallback)**:
   - `Pair 038 focused_box` 420셀 중 **224셀(`53.33%`)**에서 `S0` winning velocity가 `n_valid = 1` 고속 궤적으로 밀려났다(`ρ_opt == r` 비율 `100.0%`). 이 중 **109셀(`25.95%`)**은 정확히 `RET = 0`, 나머지 115셀도 `ret_n1` 합계 `7.25e-6` 수준의 미세 오차만 남았다.
   - 실제 유의미한 `S0` 양의 질량(`209.70`)은 거의 전부 `n_valid >= 2`인 196셀에서 나왔다(`mean ρ_opt = 41.19 px`, Pair 39 `38.71 px`, Pair 40 `40.11 px`, Pair 41 `42.76 px`).
   - 대표 셀 `4_restored_median_s4`(`PA 51°, r = 47.125 px`, ST0 `6.85`, POS RD `761.57`): `v = 300 km/s`(`n_valid = 4, N_eff = 3.87`) 궤적은 Pair 35(`r=28.12`, `5.60`) → Pair 36(`34.45`, `8.76`) → Pair 37(`40.79`, `9.21`) → Pair 38(`47.125`, `6.85`)을 따라 실제로 외향 진행하지만(`O = 12.37`), 동일 지원에서의 내측 고정 반경 `ρ_opt = 29.035 px`에 Pair 38 시점 후속 밝은 구조(`16.02`)가 진입해 `B_max = 13.49 > O`가 되면서 다중 표본 궤적이 통째로 음수가 되었다. 그 결과 `argmax_v`가 `n_valid = 1`(`v = 1200 km/s`)을 선택해 evidence가 `0`으로 소멸했다.
2. **Threshold 완화 vs 속도 재최적화 분리 (`Pair 038`–`041 focused_box`)**:

| Pair | Estimator | Frozen `S0`-vel RET | Reoptimized RET | 속도 재최적화 기여 비율 | `mean_vel_diff` (km/s) | Positive cells |
|---:|---|---:|---:|---:|---:|---:|
| 38 | `S0` (baseline) | 209.70 | 209.70 | — | 0.0 | 311 |
| 38 | `S1` (P95) | 224.05 | 225.44 | 8.8% | -6.5 | 316 |
| 38 | `S2` (P90) | 252.43 | 269.66 | 28.7% | -59.8 | 330 |
| 38 | `S3` (P75) | 335.36 | 614.20 | **68.9%** | -159.9 | 382 |
| 38 | `S4` (Median) | 503.18 | 1263.92 | **72.2%** | -357.0 | 418 |
| 38 | `S5` (Local) | 747.77 | 2269.35 | **73.9%** | -443.0 | 420 |
| 38 | `S6` (`Max(Med,Loc)`) | 502.87 | 1262.35 | **72.1%** | -362.5 | 417 |
| 38 | `S7` (No Static) | 1966.43 | 3489.13 | 46.4% | -409.0 | 420 |
| 39 | `S4` (Median) | 826.16 | 1468.42 | **63.8%** (`S0=461.63`) | -108.1 | 411 |
| 40 | `S4` (Median) | 1960.66 | 2111.61 | 22.0% (`S0=1424.69`) | -18.1 | 420 |
| 41 | `S4` (Median) | 2276.60 | 2339.32 | 13.2% (`S0=1864.92`) | +15.6 | 420 |

   - **결론적 기전**: `Pair 038 focused_box` 복원의 **~72%(`S4`/`S6`)~74%(`S5`)**는 고정 속도에서의 단순 차감량 감소가 아니라, 차감 완화가 `v ≈ 300–420 km/s` 다중 표본 궤적(`n_valid >= 2`)의 부호를 양수로 뒤집으며 발생한 **속도 재최적화 효과**이다. 반면 `Pair 040–041`에서는 구조가 이미 외곽으로 나와 속도 재최적화 비중이 `22% → 13%`로 감소한다.
   - 동시에 `7_suspected_stationary_fp`(`PA 47°, r = 50.14 px`, `pos_rd = 49.93`)처럼 정지/내측 밝기 영향을 `S4`가 무시해 `RET = 4.09`를 새로 부여하는 사례도 동반된다([representative_cells.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40b_static_estimator_ablation/v01/20101212/representative_cells.csv)).

---

## 6. 광역 ROI, 배경/정지 대조군 누출, 및 전역 속도 편향

Pair 038에서 동기 ROI(`focused_box`) 밖의 대조 ROI(`west_streamer_control` PA 250–290°, `south_quiet_control` PA 190–240°, `northwest_control` PA 300–350°)와 상단 좌측(`upper_left` PA 20–80°), 주 CME(`main_cme` PA 90–150°)를 비교하면 부작용이 극명하게 드러난다([roi_estimator_comparison.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40b_static_estimator_ablation/v01/20101212/roi_estimator_comparison.csv)):

| Pair 038 ROI | `S0` RET | `S2` (P90) | `S3` (P75) | `S4` (Med) | `S5` (Loc) | `S6` | `S7` (0) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `focused_box` | 209.7 | 269.7 | 614.2 | 1263.9 | 2269.4 | 1262.3 | 3489.1 |
| `upper_left` | 2722.5 | 2945.0 | 5736.9 | 13356.1 | 17802.1 | 13016.9 | 25501.3 |
| `main_cme` | 8316.6 | 8818.2 | 10704.2 | 15210.7 | 20243.8 | 15143.7 | 27092.5 |
| `west_streamer_control` | 209.1 | 260.1 | 471.9 | **939.5** | **1324.9** | 897.7 | 2195.7 |
| `south_quiet_control` | 69.7 | 216.7 | 515.3 | **800.4** | **990.2** | 767.7 | 1456.5 |
| `northwest_control` | 62.3 | 123.3 | 217.2 | **361.3** | **462.1** | 333.8 | 873.5 |

- **외부·정지 영역 누출**: Pair 038 `south_quiet_control`은 `S4`에서 `11.5배`(`69.7 → 800.4`), `west_streamer_control`은 `4.5배`(`209.1 → 939.5`), `S5`에서는 각각 `14.2배`·`6.3배` 폭증한다. Pair 041에서도 `south_quiet_control`이 `133.9 → 1,546.0`(`S4`)·`2,192.1`(`S5`)로 11.5–16.4배 증가한다.
- **고속 외향 스미어(Radial Smear)**: 전체 3개 날짜 전 셀에서 양의 RET 셀의 `v >= 1000 km/s` 비율은 `S0 → S4`에서 `20101212: 17.93% → 33.05%` (median `280 → 580 km/s`), `20240503: 25.69% → 36.26%` (`380 → 700 km/s`), `20240510: 15.73% → 29.40%` (`300 → 540 km/s`)로 치솟는다. 내측 밝은 구조를 빠른 `n=2..3` 궤적이 외곽 빈 공간까지 끌고 나가는 반면 Median/Local은 외곽의 작은 배경값만 차감하므로 `R = 60–122.5 px`에 긴 반경 줄무늬가 생성된다 (`Pair038_upper_left`: `S4` `mean_vel = 1038.5 km/s`, `frac_high_vel = 54.9%`, `frac_fov_truncated = 85.4%`).

---

## 7. Gaussian Fitting(F3), O2 Ownership 및 3개 날짜 Real-Data Tracking 영향

[focused_gaussian_comparison.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40b_static_estimator_ablation/v01/20101212/focused_gaussian_comparison.csv) 및 [real_data_metrics.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40b_static_estimator_ablation/v01/real_data_metrics.csv) 결과, 덜 공격적인 static estimator는 **심각한 Gaussian 배경 상승, 인공 분할, 그리고 C2/S2 tracking 붕괴**를 초래했다.

1. **Pair 038–040 `upper_left` F3 피팅 붕괴**:
   - `S0`: Pair 38 `k=2`, `T6` (`confirm`, `cpa=33.4°`, `FWHM=16.06°`, `bg=3.18`) → Pair 39 `T6` (`36.1°`, `24.09°`) → Pair 40 `T6` (`40.7°`, `32.83°`, `bg=2.29`) → Pair 41 `T6` (`42.3°`, `34.1°`).
   - `S3`: Pair 38 `k=2`, `G1(pend) 39.5°` (`FWHM=39.36°`, `bg=10.09`), Pair 39–40 `T4`로 확정되나 Pair 42에 `32.5°`로 밀리며 Pair 43부터 새 `T5`로 재출발.
   - `S4` / `S5` / `S6` / `S7`: Pair 38에서 `bg`가 각각 `17.92` / `23.91` / `17.15` / `37.48`로 5.4–11.8배 상승했고, `upper_left` Gaussian(`cpa ≈ 41–42°`)이 전 구간 `pending(sup=1, v=nan)`에 머물러 **Pair 38–40에서 단 하나의 Track ID도 확정하지 못했다**. 특히 **Pair 40**에서는 PA 51–52°의 외곽 스미어 첨두 때문에 `upper_left`가 **두 개의 Gaussian으로 인공 분할**되었다(`S4 k=3`: `51.7°±3.6°` + `37.7°±16.1°`, `S5 k=3`: `51.5°±4.2°` + `38.2°±14.7°`, `S6 k=3`: `52.0°±4.3°` + `34.6°±13.5°`).

2. **3개 날짜 전체 Tracking 지표 (`target_day`: `20101212` 33프레임 / `20240503` 43프레임 / `20240510` 43프레임 중 31가용)**:

| Date | Metric (target_day / full_history) | `S0` | `S1` | `S2` | `S3` | `S4` | `S5` | `S6` | `S7` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `20101212` | `confirmed_tracks` (target / full) | **8 / 12** | 8 / 13 | 8 / 11 | 6 / 7 | **3 / 3** | 3 / 3 | 3 / 3 | 2 / 2 |
| `20101212` | `continuations` (target / full) | **16 / 24** | 11 / 15 | 11 / 11 | 10 / 10 | **0 / 0** | 1 / 1 | 1 / 1 | 0 / 0 |
| `20101212` | `stationary_control_ret` (target) | 32,094 | 44,190 | 59,220 | 92,901 | **136,615** | **154,677** | 122,481 | 297,980 |
| `20240503` | `confirmed_tracks` (target / full) | **9 / 30** | 18 / 50 | 7 / 39 | 1 / 16 | **0 / 8** | **0 / 10** | **0 / 9** | 1 / 10 |
| `20240503` | `continuations` (target / full) | **8 / 37** | 9 / 32 | 3 / 34 | 0 / 5 | **0 / 4** | **0 / 4** | **0 / 2** | 0 / 30 |
| `20240503` | `unsupported_obs` (target 43중) | 28 | 20 | 35 | 42 | **43** | **43** | **43** | 42 |
| `20240510` | `confirmed_tracks` (target / full) | **11 / 49** | 16 / 45 | 13 / 41 | 7 / 33 | **3 / 14** | **1 / 11** | **1 / 15** | 1 / 11 |
| `20240510` | `continuations` (target / full) | **30 / 73** | 20 / 66 | 14 / 83 | 14 / 69 | **3 / 51** | **3 / 23** | **4 / 27** | 4 / 38 |
| `20240510` | `stationary_control_ret` (target) | 104,074 | 111,306 | 123,056 | 160,575 | **226,522** | **293,056** | 219,941 | 469,667 |

- `S4`는 `20101212` 전 기간(63관측) 동안 **단 1건의 track continuation도 만들지 못했고(`continuations = 0`)**, `20240503` target day에서는 **43프레임 전체가 0 confirmed tracks / 43 unsupported**로 완전히 붕괴했다. `S5`·`S6`도 동일하게 `20240503` target day `confirmed = 0`, `20240510` target day `confirmed = 1`에 그쳤다.

---

## 8. 20개 Synthetic Controls 결과 (End-to-End 19개 + Idealized Positive 1개)

[synthetic_summary.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40b_static_estimator_ablation/v01/synthetic/synthetic_summary.csv) 및 [synthetic_tracking_metrics.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40b_static_estimator_ablation/v01/synthetic/synthetic_tracking_metrics.csv) 집계:

| Estimator | `total_ret` | `true_cme_ret` | `mean_conc` | `stationary_leakage` | `artifact_leakage` | `wrong_tracks` / `false_births` | `true_event_coverage` | `gaussian_count_mae` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `S0` (Max) | 769,466 | 406,362 | **0.431** | **18,517** | **135** | **1 / 1** | **1.000** | **0.135** |
| `S1` (P95) | 857,203 | 416,090 | 0.410 | 20,783 | 474 | 3 / 3 | 1.000 | 0.228 |
| `S2` (P90) | 965,113 | 424,431 | 0.392 | 27,152 | 1,126 | 7 / 7 | 1.000 | 0.322 |
| `S3` (P75) | 1,351,102 | 441,152 | 0.319 | 62,725 | 2,992 | 6 / 6 | 0.846 | 0.304 |
| `S4` (Med) | 1,983,470 | 465,731 | 0.248 | **119,693 (6.5×)** | **3,986 (29.5×)** | **15 / 15** | 0.769 | 0.322 |
| `S5` (Loc) | 2,110,082 | 470,736 | 0.235 | **97,160 (5.2×)** | 238 | 12 / 12 | 0.769 | 0.287 |
| `S6` (`Max(Med,Loc)`) | 1,800,151 | 444,595 | 0.247 | 43,525 | 238 | 15 / 15 | 0.769 | 0.333 |
| `S7` (0) | 3,483,642 | 655,982 | 0.235 | 393,513 | 5,635 | 15 / 15 | 0.667 | 0.287 |

- **Idealized `single_valid_sample_outward` 검증**: `S0` (`1.34e-5`), `S5` (`5.30e-5`), `S6` (`2.06e-5`)은 단일 시점 밝은 반경의 artifact를 사실상 0으로 억제했으나, `S1` (`11.27`), `S2` (`22.53`), `S3` (`74.23`), **`S4` (`258.07`)**, `S7` (`799.84`)은 **다중 반경 백분위수가 해당 단일 첨두를 놓치며 leakage를 허용**했다.
- **Latency·검출 안정성**: `S0`는 10개 단일 외향 CME 시나리오 모두에서 지연 `55–60분`(`unequal_cadence 55분`, 나머지 `60분`)과 `wrong=0`을 달성한 반면, `S4`/`S5`/`S6`는 `rapid_outward_cme`·`slow_outward_cme`·`two_nearby_directional_cmes` 검출에 실패(`covered=0`)하고 나머지에서도 지연이 `120–240분`으로 2–4배 늘며 `wrong=1`을 발생시켰다. `S4`는 정지 구조 대조(`narrow_stationary_streamer`)에서도 `2`개의 false track을 생성했다.

---

## 9. 18개 명시적 과학 결론

1. **Pair 038 `PA 40°–60°, R 40–60 px` 구조 소실 원인**: `S0`이 420셀 중 224셀(53.3%)을 `n_valid=1` 고속 궤적(`ρ_opt = r`)으로 밀어내어 `RET ≈ 0`으로 만든 것은 단순 역치 문제가 아니라 **동일 시간창 내 타 반경(`ρ_opt ≈ 29 px`)의 후속 밝은 구조 때문에 `O < B_max`가 되어 다중 표본 궤적이 탈락한 결과**이다.
2. **복원 메커니즘의 정체**: Median(`S4`), Local(`S5`), `S6`에서의 Pair 038 `focused_box` RET 복원은 frozen-velocity 기여가 26–28%에 그치고 **72–74%가 속도 재최적화(`Δv ≈ -357 ~ -443 km/s`)에 의한 다중 표본 궤적 잠금 해제**이다.
3. **RET 총량 증가 ≠ 과학적 개선**: `S4`–`S7`은 `focused_box` 밖의 quiet/streamer 대조 영역에서도 RET를 **4.5–16.4배** 폭증시키며(`south_quiet_control`: `69.7 → 800.4`), synthetic concentration을 `0.431 → 0.235–0.248`로 반토막 낸다.
4. **Median Static(`S4`)의 치명적 한계**: 후보 반경 분포의 절반을 무시하므로 국소 정지 구조·단일 프레임 artifact(`29.5배` 누출)·내측 밝기에 의한 고속 스미어를 막지 못한다.
5. **Local Static(`S5`)의 한계**: 동일 반경 정지 구조는 억제하나 서로 다른 반경에 걸친 외향 스미어(`S4`보다 큰 `main_cme`/`west_streamer` 누출)와 내측 결측 시 `NaN` 불용 문제를 겪는다.
6. **`Max(Median, Local)`(`S6`)의 한계**: `S4` 대비 `stationary_leakage`를 `119,693 → 43,525`로 64% 낮추고 `local` 구간의 artifact를 막지만, 반경 간 외향 스미어를 막지 못해 Pair 040 Gaussian 분할과 3일 전체 tracking 붕괴(`20240503` target-day `0 confirmed`)는 `S4`와 동일하게 재발한다.
7. **P95(`S1`)·P90(`S2`)·P75(`S3`)의 trade-off**: `S1`/`S2`는 `S0`의 tracking을 비교적 유지(`20101212` confirmed 8개)하지만 동기 영역을 거의 복원하지 못하고(`209.7 → 225.4 / 269.7`), `S3`는 일부 복원(`614.2`, Pair 39 `T4` 확정)을 얻지만 `20240503` `confirmed`가 `9 → 1`로 급락하며 tracking 안정성 임계점을 이미 넘긴다.
8. **고속 스미어(High-velocity radial streak) 메커니즘**: 전역 static 기준이 약화되면 내측 밝은 신호와 외곽 빈 픽셀을 잇는 `v >= 1000 km/s` 궤적이 항상 양수가 되어 `R = 60–122.5 px`에 존재하지 않는 외향 띠를 만든다.
9. **Gaussian Width 확장 vs 인공 분할**: `S3`–`S6`는 Pair 038에서 폭을 `36–39°`로 넓히지만 background(`bg`)를 3–8배 올리고, Pair 040에서는 PA 51.7° 외곽 스미어 첨두 때문에 `upper_left`를 2개의 Gaussian(`k=3`)으로 **오히려 인공 분할**한다.
10. **C2/S2 Tracking 붕괴 원인**: 광역 background 누출·PA 51.7° 스미어·속도 급등이 겹치며 C2 외삽 예측과 다음 프레임 Gaussian 적합이 엇갈려 `20101212` `S4 continuations = 0`, `20240503` `S4/S5/S6 confirmed = 0`, `20240510 confirmed 11 → 1–3`으로 추적이 무너진다.
11. **Single-Sample Suppression 비교**: `S0`·`S5`·`S6`만 `single_valid_sample_outward` artifact를 0에 가깝게 차단하며 `S1`–`S4`는 모두 양의 누출을 허용한다.
12. **시간·유효표본 정규화(`sqrt(N_eff)`) 불변 검증**: 모든 변종에서 동일 `N_eff` 계약 하에 `P95..P50` 단조 감소 및 유효 후보 제한(`nan`/`inf` 배제)이 일관되게 성립함을 확인했다.
13. **Synthetic End-to-End vs Idealized 일치성**: 정지·단일프레임 제어 7종 + 외향 CME 제어 12종(end-to-end)과 `single_valid_sample_outward`(idealized) 모두 `S4`–`S6`의 누출 확대 및 추적 악화 경향이 실측 3일 결과와 일관된다.
14. **속도 정확도 및 지연**: Synthetic 기준 `S0`가 최소 wrong-track(`1`)·최고 coverage(`1.0`)·최단 지연(`55–60분`)을 보였고, `S4`는 지연 `120–240분` 및 고속/저속 CME 추적 탈락이 발생했다.
15. **Display Scale 교정**: D40-A의 `outward` 포화 시각화 오류를 제거하고 동일 `RET score` 스케일로 비교함으로써, `S4`/`S5`에서 높아 보이는 신호의 상당 부분이 전역 배경·스미어임을 시각적으로도 명확히 분리했다.
16. **동기 사례(`Pair 038`)의 물리적 해석 재확인**: Pair 038의 누락 원인은 `S0`이 "현재 CME와 같은 PA를 지나간 직전/후속 내측 구조와의 최대 static 경쟁"에 취약한 전역 `max_ρ B(ρ)`를 쓰기 때문이며, 해결책이 단순히 백분위수를 낮추는 것(`S1`–`S4`)에 있지 않음을 입증했다.
17. **왜 Median Static(`S4`)을 채택할 수 없는가**: 동기 박스(`PA 40–60°`)의 RET mass를 키우는 대신 정지 배경 누출 4–16배, artifact 누출 29.5배, false track 15배 증가, Gaussian 분할, 그리고 3일 실측 C2/S2 추적을 붕괴시키므로 독립적 대안으로 부적합하다.
18. **향후(D41+) 연구 시사점**: 전역/무차별 static 완화(`P50`, `Local`)가 아니라, **왜 특정 타 반경 `ρ_opt`의 정지 경쟁이 유효 CME 궤적(예: 이미 추적 중인 타 시점 구조나 국소 비정지 구조)까지 차단하는지**를 구별하는 구조적·시간일관적 기준을 탐구해야 한다(단 D40-B 범위에서는 D41 변경 미수행).

---

## 10. 회귀 테스트, 성능 및 산출물 확인

- **회귀 + 신규 단위 테스트**: `216 passed, 1 warning in 11.40s` ([tests/test_d40b_static_ablation.py](file:///home/aababc/stereo_cor2_ret/tests/test_d40b_static_ablation.py) 11개 + 기존 205개).
- **실행 시간·최대 RSS** ([runtime_summary.json](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40b_static_estimator_ablation/v01/runtime_summary.json)):
  - `evidence`: `20101212` `161.8s` (`2633.6 MiB`), `20240503` `473.7s` (`4950.2 MiB`), `20240510` `474.3s` (`4940.7 MiB`)
  - `track` (`S0`–`S7` fit+track+causality): `20101212` `141.9s`, `20240503` `405.1s`, `20240510` `429.8s` (최대 RSS `1767.1 MiB`)
  - `synthetic` (20개 시나리오 × 8변종): `420.0s` (`1152.0 MiB`)
- **검증 매니페스트**: `verified_exports.csv` (31개 애니메이션 폴더 `frames + target_manifest.csv + tracking_contact_01.png + tracking.gif + tracking.zip`, `20240510` 12개 QC-excluded 프레임 포함 43/43), `source.sha256` (8개 파일), `artifacts.sha256` (1,381개 artifact).

---

## 11. 재현 명령 및 WSL 확인 명령

### 전체 재현 CLI
```bash
cd /home/aababc/stereo_cor2_ret
PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
export PYTHONPATH="$PWD:/home/aababc/stereo_cor2_clean" OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/ret-d40b-mpl NUMBA_CACHE_DIR=/tmp/ret-d40b-numba

for d in 20101212 20240503 20240510; do
  "$PY" -u -m experiments.ret_tracking.d40b_pipeline evidence --date "$d" --run-id v01
  "$PY" -u -m experiments.ret_tracking.d40b_pipeline track --date "$d" --run-id v01
done
"$PY" -u -m experiments.ret_tracking.d40b_synthetic --run-id v01
"$PY" -u -m experiments.ret_tracking.d40b_audit --stage all --run-id v01
"$PY" -u -m experiments.ret_tracking.d40b_figures focus --run-id v01
for d in 20101212 20240503 20240510; do
  "$PY" -u -m experiments.ret_tracking.d40b_figures animate --date "$d" --run-id v01
done
"$PY" -m pytest -q tests/test_d40b_static_ablation.py tests/test_d{22_online_evidence,23_static_ablation,24_polarity_fusion,25_causal_gaussian,26_angular,27_volume,28_velocity,29_gaussian,30_ridge,31_global,32_initial,33_model,34_competition,35_overlap,36_sequential,36a_lifecycle,37_raw,38_relative,39_accumulation,40_bridge_overlay,40a_coverage}.py tests/test_ret_{pa_time_count,pa_time_overlap,pa_time_loss,pa_time_model,minimal_fuzzy,track_output,region_relationships,velocity_affinity,direct_fuzzy,fuzzy_connectivity,local_motion,region_connectivity}.py tests/test_d{10_motion_masks,9_outward_ridges,8_evidence_volume,7_sequential_gaussian,6h_height_gaussian,6_angular_tracker,5_angular_profile_fitting}.py
"$PY" -u -m experiments.ret_tracking.d40b_verify --run-id v01
```

### WSL 시각화 바로 보기 (`wslview`)
```bash
P=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40b_static_estimator_ablation/v01
for pair in 038 039 040; do
  wslview "$P/20101212/figures/Pair${pair}_static_comparison.png"
  wslview "$P/20101212/figures/Pair${pair}_static_source_radius.png"
  wslview "$P/20101212/figures/Pair${pair}_roi_temporal_paths.png"
  wslview "$P/20101212/figures/Pair${pair}_restored_evidence.png"
  wslview "$P/20101212/figures/Pair${pair}_gaussian_comparison.png"
  wslview "$P/20101212/figures/Pair${pair}_rd_contour_comparison.png"
done
wslview "$P/20101212/focused_033_049/rd_tracking_overlay_comparison/tracking.gif"
wslview "$P/20101212/animations/static_estimator_comparison/tracking.gif"
wslview "$P/20240503/animations/rd_tracking_overlay_comparison/tracking.gif"
wslview "$P/20240510/animations/rd_tracking_overlay_comparison/tracking.gif"
```
