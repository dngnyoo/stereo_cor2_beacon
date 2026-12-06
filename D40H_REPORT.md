# RET-D40-H — Static 차감 전 결합 극성 운동 가설 경쟁 보고서

## 1. 실험 목적 및 과학적 계약 고정
본 실험(**RET-D40-H**)은 D40-G에서 확인한 후행 양/음(`P`/`N`) 및 시계열 대응(`C`) 증거의 시공간 일관성을 바탕으로, **각 극성을 독립적으로 Maximum Static 차감 후 결합(`J1`/`J2`)하던 한계를 넘어, Static 차감 이전에 물리적 샘플 단위로 정렬된 결합 운동 가설(`O_J`)을 구축하고 이와 일관되게 정의된 결합 정지 가설(`B_J`)과 직접 경쟁**시키는 대안을 검증하였다.

- **보존 및 계약 준수**:
  - Protected main (`/home/aababc/stereo_cor2_clean`)은 읽기 전용으로 유지되었으며 `HEAD`는 `91dc8df242f4e88c6c114acc287bc9d399324477`로 변경 없음이 확인되었다.
  - D40-G 검증 체크포인트는 `ad80259367d1b2a8f3a527a2f670d77f2625f190f` (태그 `ret-d40g-verified`)로 로컬 보존되었다.
  - 정규 exposure-normalized signed RD(`DN/s`), D22 극성 대칭 전처리(`P`, `N`, `|z|`), `(101, 360)` polar grid, `6 h` 후행 causal window, `3 h` 지수 감쇠(`sqrt(N_eff)`), 속도 격자 `20..2000 km/s (step 20)`, B2 segment-start `c=0.5`, `F3(cut=100) -> O2 -> C2/S2` 추적 체계는 변경 없이 고정하였다. D40-E 완화 계수나 D40-F 분할 Static은 주 추정기에 사용하지 않았다.
- **작업 및 산출물 루트**: [`experiments/ret_tracking/results/ret_d40h_joint_polarity_competition/v01/`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40h_joint_polarity_competition/v01/)

---

## 2. Stage 1 — 수학적 정합성, 정지 기각(`S1`/`S2`/`S3`) 및 Pair 038 분석

### 2.1 Sample-Wise 물리적 정렬 및 결측 구분
([`d40h_joint.py`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/d40h_joint.py), [`joint_sample_alignment_audit.csv`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40h_joint_polarity_competition/v01/joint_sample_alignment_audit.csv))

- 각 가설 `(t, θ, r, v)`의 window 내 관측 `i`에 대해 실제 UTC 및 유효 RD chain 직전 프레임 `prev_idx[i]`를 사용해 다음 좌표를 산출한다:
  - `r_i^P = r + v (t_i - t)`
  - `r_i^N = r_i^P - v (t_i - t_prev_i)`
- RD chain 단절(`Pair 033` 등), occulter 하단(`r_n < 22 px`), 또는 마스크 무효(`polar_valid=False`)는 **관측된 `0.0`과 엄격히 구분**되어 `ok=False / NaN`으로 처리된다.
- Pair 038 (`PA=51°, R=47.125 px, v=300 km/s`): Pair `033`은 chain 단절 및 occulter 밖, Pair `034–035`는 `r_n = 15.44, 21.78 < 22 px`로 `ok_n_strict=False`이며, Pair `036–038`에서만 `(p_i, n_i)`가 동시에 유효하다(`(8.763, 2.341)`, `(9.212, 2.531)`, `(6.850, 2.879)`).

![Viz A Sample-wise Alignment](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40h_joint_polarity_competition/v01/20101212/figures/viz_a_samplewise_alignment.png)

### 2.2 Pair 038 (`PA=51°, R=47.125`)의 G0(`H0`) 기각 원인과 D40-H 회복 기전
([`pair038_joint_hypothesis_audit.csv`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40h_joint_polarity_competition/v01/pair038_joint_hypothesis_audit.csv), [`viz_b_joint_competition_vs_static.png`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40h_joint_polarity_competition/v01/20101212/figures/viz_b_joint_competition_vs_static.png))

- **`G0`(`P`-only) 기각 원인 (Section 13)**: `PA=51°, R=47.125, v=300 km/s`에서 `G0`의 운동 궤적(`Pairs 035–038`, `[28.12, 47.12] px`)은 `O_P = 12.3689`를 얻지만, 정지 가설 `B_P`가 `ρ* ≈ 29.1 px` (`Pairs 35..38 P = 5.874, 3.134, 5.517, 15.996`)에서 **`13.4627`**(연속 격자상 `13.4854`)에 도달해 `O_P`를 제압했다. 즉 `Pair 038`의 내측 반경(`~29 px`)에 후속 CME B의 강한 `+RD (15.996)`가 출현하며 `Pair 035`의 잔여 밝기와 합산되어 CME A의 외향 가설을 억압했다.
- **D40-H의 회복 기전**:
  1. `PN`/`PC` 결합 가설은 Pair `035` (`r_n=21.78 < 22`)를 제외하고 `Pairs 036–038` (`r_min^P = 34.45 px`)에서 움직이는 `P`와 후행 `-RD`(`N=2.341, 2.531, 2.879`)를 동시 결합해 `O_J = 8.048` (`PN_mean`), `6.860` (`PN_geo`), `3.903` (`PN_min` @300, `4.110` @320)을 형성한다.
  2. `S2`(`δ = v Δt`) 및 독립 반경 `S3_exact` 모두 동일 지점 `v = 300–320 km/s`에서 **`signed = +2.776 / +2.887 / +1.916`** (`S2` `mean/geo/min`) 및 **`+2.668 / +2.887 / +1.916`** (`S3_exact`)로 **자연 회복(`c=1.0`, 완화 계수 없음)** 된다. Pair 038 내측의 신생 CME B는 아직 해당 고정 간격의 정지 음극(`N`) 짝을 형성하지 않았기 때문에 `B_S2(5.272)`뿐 아니라 `B_S3(5.380)`도 `O_J(8.048)`를 넘지 못한다.

![Viz B Joint Competition vs Static](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40h_joint_polarity_competition/v01/20101212/figures/viz_b_joint_competition_vs_static.png)

### 2.3 Null 모델 비교 (`S1`, `S2`, `S3`), Fusion 순서, 및 Strict vs Fallback
([`singleton_joint_audit.csv`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40h_joint_polarity_competition/v01/singleton_joint_audit.csv), [`joint_static_null_audit.csv`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40h_joint_polarity_competition/v01/joint_static_null_audit.csv), [`fusion_order_comparison.csv`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40h_joint_polarity_competition/v01/fusion_order_comparison.csv), [`matched_support_audit.csv`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40h_joint_polarity_competition/v01/matched_support_audit.csv))

| 점검 항목 | `S1` (co-located) | `S2` (fixed-sep `δ_v`) | `S3_exact` / `S3_sep` | 비고 / 결론 |
| --- | --- | --- | --- | --- |
| 고립 1-프레임 singleton (`\|A\|=1`) | **실패 (`+2.975 / +5.950 / +5.955`)** | **완전 0 (`0.000`)** | **완전 0 (`0.000`)** | `S1`은 `ρ_P=ρ_N` 강제로 `δ≠0` singleton 누출 |
| Pair 038 (`PA=51°, R=47.125`) | `v=1180 km/s` 오류 스파이크 (`+6.26`) | **`v=300–320 km/s` 회복 (`+2.78/+2.89/+1.92`)** | **`v=300–320 km/s` 회복 (`+2.67/+2.89/+1.92`)** | `S3_sep == (B_P+B_N)/2` 오차 `<= 1.78e-15` 검증 |
| `adv_01` 역극성 고정 피크 | **`8,336.9`** (`PN_mean_S1`) | **`2.0`** (`PN_min_S2`), `20.1` (`PN_mean_S2`) | **`6.6`** (`PN_mean_S3sep`) | `S1` 전면 실패, `S2`/`S3sep` 강력 기각 |

- **Fusion 순서 (`fusion_order_comparison.csv`)**: `mean`에서는 선형성에 의해 sample-wise와 궤적 누적-후 결합이 수치 오차(`<= 1.78e-15`) 이내에서 일치하나, 비선형 `min`/`geo`는 궤적 누적-후 결합 시(`Jensen/Cauchy-Schwarz`) 과대추정된다. 실제로 서로 무관한 `t=5` `-` 아티팩트와 `t=8` `+` 아티팩트가 배치된 `adv_06`에서 **sample-wise `geo`는 `-0.444`로 기각**하지만, **누적-후 `geo`는 `+0.298`로 허위 누출**한다.
- **Strict vs Fallback (`matched_support_audit.csv`, Pair 038)**: `strict`(`36,000` 셀)의 `focused_box_ret`은 **`455.7–523.9`**(전체 `4,239–6,341`)인 반면, `fallback`(`36,326` 셀)은 **`153.4–289.3`**(전체 `5,241–11,599`)으로 **focused box 회복이 오히려 2–3배 감소하고 배경 잡음/정지 누출이 2배 급증**했다. 이는 `fallback`이 `r_n < 22` 내측 프레임(`Pair 035`)을 `P`-only로 복원시키면서 `r ≈ 29` 정지 경쟁을 다시 초래하기 때문이다.

---

## 3. Stage 2 — 30개 합성 시나리오 & 96개 순차 CME A+B Sweep 평가
([`synthetic_summary.csv`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40h_joint_polarity_competition/v01/synthetic_summary.csv), [`stationary_control_audit.csv`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40h_joint_polarity_competition/v01/stationary_control_audit.csv), [`candidate_selection.csv`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40h_joint_polarity_competition/v01/candidate_selection.csv), [`sequential_cme_sweep.csv`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40h_joint_polarity_competition/v01/sequential_cme_sweep.csv), [`velocity_agreement_audit.csv`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40h_joint_polarity_competition/v01/velocity_agreement_audit.csv))

### 3.1 30개 합성 시나리오(`22` D40-G + `8` D40-H Adversarial) 결과 및 Stage 3 후보 선정

| 후보 모드 | Singleton `=0` | Control 통과 | CME 평균 RET | CME Cov | 속도 오차 (km/s) | 정지 누출 합 | 아티팩트 누출 | `phys_16` 내향 누출 | Wrong / Frag / Merge | Stage 3 선정 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`H0` (`G0` 기준)** | Yes | Yes | 52,560.1 | 1.000 | 60.3 | 67,231.9 | 268.6 | 1,747.9 | 2 / 3 / 2 | **Baseline** |
| **`PN_min_S2`** | **Yes** | **Yes** | 32,494.2 | 0.929 | **26.8** | **29,522.3** | **138.5** | **604.3** | **1 / 4 / 1** | **Selected (#1)** |
| **`PN_mean_S3sep`** | **Yes** | **Yes** | **36,681.2** | 0.929 | **25.2** | **27,280.7** | **147.5** | **299.9** | 3 / 3 / 0 | **Selected (#2)** |
| **`PC_min_S2`** | **Yes** | **Yes** | 32,253.8 | 0.929 | **25.4** | **29,801.0** | **132.4** | **607.7** | **1 / 3 / 1** | **Selected (#3)** |
| `PC_mean_S3sep` | Yes | Yes | 36,138.5 | 0.893 | 24.1 | 28,121.2 | 166.1 | 305.9 | 3 / 3 / 0 | No (rank #4) |
| `PN_geo_S2` | Yes | Yes | 37,847.2 | 0.929 | 22.3 | 39,499.0 | 222.1 | 1,181.5 | 5 / 3 / 0 | No (higher stat/wrong) |
| `PC_geo_S2` | Yes | Yes | 37,028.0 | 0.964 | 22.5 | 39,320.6 | 225.9 | 1,218.7 | 7 / 3 / 1 | No (higher stat/wrong) |
| `PN_mean_S2` | Yes | **Fail** | 37,758.2 | 0.893 | 25.0 | 68,480.3 | 403.4 | **23,488.6** | 6 / 4 / 0 | Rejected (`adv_03` + inward) |
| `PC_mean_S2` | Yes | **Fail** | 36,983.3 | 0.893 | 27.0 | 68,905.4 | 406.9 | **24,109.4** | 8 / 4 / 0 | Rejected (`adv_03` + inward) |
| `PN_mean_S2_fb` | Yes | **Fail** | 52,531.3 | 0.964 | 35.5 | 111,194.0 | 465.0 | 23,861.4 | 13 / 4 / 0 | Rejected (`fallback` leak) |
| `PN_mean_S1` | **Fail** | **Fail** | 43,245.7 | 0.929 | 76.3 | 122,033.7 | 351.0 | 22,747.6 | 10 / 3 / 0 | Rejected (`S1` leak) |

- **결정적 발견 (`mean + S2` vs `min + S2` vs `mean + S3_sep`)**:
  - `PN_mean_S2` 및 `PC_mean_S2`는 교대 정지 두 피크(`adv_03`: `5,395.8 / 5,393.9`)와 내향 이동(`phys_16`: `22,003.7 / 22,596.2` stationary, `23,488.6 / 24,109.4` total)에서 심각하게 누출하였다. `0.5*(P+N)` 선형 평균은 한쪽 극성이 0이어도 절반의 점수를 부여하기 때문이다.
  - 반면 **`min` 연산자(`PN_min_S2`, `PC_min_S2`)**는 매 샘플에서 `P`와 `N`(또는 `C`)이 모두 양수일 때만 생존해 `adv_03` (`9.2 / 6.6`)과 `phys_16` (`604.3 / 607.7`) 및 4종 정지 적대적 제어 합계(`13.78 / 20.75` vs `H0 = 6,801.28`)를 압도적으로 기각하며, **`PN_mean_S3sep`**는 `S3_sep = 0.5*(B_P + B_N)`의 독립 반경 정지 기준을 통해 `phys_16` 내향 누출을 `299.9`까지 낮추었다.
  - 모든 선정 후보의 D40-E SHA-256 입력/정답 fingerprint 대조는 `100%` bit-exact 일치하였다.
- **속도 합의(`velocity_agreement_audit.csv`, 이동 CME 9종 평균)**: matched support에서 `v_cand`는 `G1`(`N`-only)과 `8.1–25.6 km/s` 차이, common support에서 `H0`와 `-1.1..+13.5 km/s` 차이를 보이며 CME 속도 오차를 `60.3 km/s (H0)` -> **`25.2–26.8 km/s`**로 2배 이상 개선하였다 (`PN_mean_S1`은 `+239.5 km/s` 편향).

![Viz D Synthetic Failure Mechanisms](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40h_joint_polarity_competition/v01/synthetic/figures/viz_d_synthetic_failure_mechanisms.png)

### 3.2 96개 순차 CME A+B Sweep (`80 end_to_end_RD` + `16 idealized_positive`)
- **`80 end_to_end_RD` 물리적 RD sweep 결과**:
  - Track 합병(`ab_same_track_merge`)은 `H0 (0.400)`, `E3 (0.500)`, `E5 (0.525)` 대비 **`PN_min_S2 (0.312)`, `PC_min_S2 (0.288)`, `PN_mean_S3sep (0.275)`로 낮아졌고**, `fragmentation` 역시 `0.312 (H0)` -> **`0.225`**, `wrong_tracks`도 **`0.000`**(vs `E0 0.350`, `E3 0.362`)으로 개선되었다.
  - 반면 평균 `cme_a_ret` / `cme_a_coverage`는 `H0` (`32,605.8 / 0.496`), `E3` (`39,368.4 / 0.481`)보다 낮은 `20,939.3–22,599.4 / 0.366–0.373`이었다. 이는 `B/A = 2.0, 4.0`에서 내측에 폭발적으로 등장한 CME B의 강한 `+RD`가 CME A 바로 뒤의 `-RD` 반사(negative wake)와 **선형 RD(`I_t - I_{t-1}`) 단계에서 물리적으로 상쇄 중첩**되어 CME A의 후행 `N`을 약화시키기 때문이다.
- **`16 idealized_positive` ablation**: `N=0`으로 설정된 순수 양극 전용 이상 입력에서는 `min` 기반 `PN_min_S2` / `PC_min_S2`가 구조적으로 `0.000`을 출력하여, 본 방법이 **물리적 `-RD` 존재를 필수 전제로 함**을 명확히 확인하였다 (`PN_mean_S3sep`은 `cme_a_ret = 4,951.3`, `cov = 0.359`).

---

## 4. Stage 3 — 전체 339 관측 실제 데이터 평가, Parity & 인과성 검증

### 4.1 Baseline Parity (`339/339`) 및 인과성(`108/108`) 검증
([`baseline_parity.csv`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40h_joint_polarity_competition/v01/baseline_parity.csv), [`causality.csv`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40h_joint_polarity_competition/v01/causality.csv))

- **`H0 == E0 == F0 == G0` Parity (`339` 프레임 전체: `20101212` 63 + `20240503` 138 + `20240510` 138)**:
  - `max_abs_ev_diff_g0 = 0.0`, `max_abs_ev_diff_e0 = 7.11e-15`, `max_abs_ev_diff_f0 = 9.09e-13`, `pa_sum_max_diff = 7.11e-15`, `max_fit_param_diff = 0.0`, `vel_idx_exact = True`, `keep_exact = True`, `track_ids_exact = True`, `objects_len_exact = True`. (`float64` `pa_time_sum` 적산 계약 엄밀 준수 확인.)
- **인과성(`causality.csv`, `108/108` exact=True)**:
  - `H0`, `PN_min_S2`, `PN_mean_S3sep`, `PC_min_S2` 모두에 대해 3일 전체에서 `prefix`, `tracker_future_input`, `tracker_future_timestamp`, `resume`, `online_state_immutability`, `delayed_reconstruction_separation`, `vis_independence`, `ret_no_future_negative_or_input_leakage`, `ret_deterministic_tie` 전 항목 `exact=True` 통과.

### 4.2 3개 타겟일 정량 성능 및 `P`/`N`/`C` 귀속 비교
([`real_data_metrics.csv`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40h_joint_polarity_competition/v01/real_data_metrics.csv), [`gaussian_comparison.csv`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40h_joint_polarity_competition/v01/gaussian_comparison.csv))

| 날짜 (`target_day`) | 모드 | Frames | Total RET | Single-Sample RET (%) | Stationary Ctrl RET | Confirmed Tracks | Births | Conts | Cont/Birth | Focused Box RET (`20101212`) | UL Unique Track IDs (`P33–45`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `20101212` | **`H0` (`G0`)** | 33 | 233,252.1 | 10,919.1 (4.7%) | 32,094.4 | 8 | 8 | 16 | 2.000 | 8,573.6 | 3 |
| `20101212` | **`PN_min_S2`** | 33 | 99,588.3 | **0.0 (0.0%)** | **14,129.8** | 11 | 11 | 13 | 1.182 | 5,747.5 | **2** |
| `20101212` | **`PN_mean_S3sep`** | 33 | 95,579.0 | **0.0 (0.0%)** | **10,573.4** | 6 | 6 | **19** | **3.167** | 7,850.1 | **2** |
| `20101212` | **`PC_min_S2`** | 33 | 101,827.6 | **0.0 (0.0%)** | **14,413.2** | 11 | 10 | 13 | 1.300 | 5,647.4 | **2** |
| `20101212` | `D40G_J1_mean_fb` | 33 | 186,748.2 | 18,119.5 (9.7%) | 27,171.6 | 7 | 7 | 11 | 1.571 | 9,165.0 | 3 |
| `20101212` | `D40E_E3` | 33 | 279,398.6 | 10,919.1 (3.9%) | 39,910.9 | 9 | 9 | 17 | 1.889 | 10,399.1 | 3 |
| `20240503` | **`H0` (`G0`)** | 43 | 72,092.9 | 2,039.6 (2.8%) | 3,181.1 | 9 | 9 | 8 | 0.889 | — | — |
| `20240503` | **`PN_min_S2`** | 43 | 28,465.1 | **0.0 (0.0%)** | **2,164.8** | **4** | 4 | **0** | **0.000** | — | — |
| `20240503` | **`PN_mean_S3sep`** | 43 | 20,015.0 | **0.0 (0.0%)** | **1,595.0** | 4 | 4 | 5 | **1.250** | — | — |
| `20240503` | **`PC_min_S2`** | 43 | 29,815.6 | **0.0 (0.0%)** | **2,145.9** | 5 | 5 | 5 | **1.000** | — | — |
| `20240510` | **`H0` (`G0`)** | 31 | 217,512.3 | 6,789.7 (3.1%) | 59,298.7 | 11 | 11 | 30 | 2.727 | — | — |
| `20240510` | **`PN_min_S2`** | 31 | 71,406.7 | **0.0 (0.0%)** | **15,744.9** | 10 | 10 | 21 | 2.100 | — | — |
| `20240510` | **`PN_mean_S3sep`** | 31 | 56,430.2 | **0.0 (0.0%)** | **10,352.8** | 8 | 8 | 21 | **2.625** | — | — |
| `20240510` | **`PC_min_S2`** | 31 | 70,657.4 | **0.0 (0.0%)** | **16,147.6** | 11 | 11 | 20 | 1.818 | — | — |

### 4.3 `20101212` Pair 038–040 Gaussian 소유권(`Q`), Track 연속성 및 F3 판별력 감사
([`viz_c_pair038_ret_and_gaussians.png`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40h_joint_polarity_competition/v01/20101212/figures/viz_c_pair038_ret_and_gaussians.png), [`cross_date_stage3_summary.png`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40h_joint_polarity_competition/v01/20101212/figures/cross_date_stage3_summary.png))

- **Focused Box Gaussian Q 및 Track 연속성**:
  - `H0` Pair 038 상단 좌측 컴포넌트(`cpa=33.36°, sigma=6.82°, track_id=6`): `focused_box_q = 60.19` (`PA 40°–60°` 누락).
  - **`PN_min_S2`** Pair 038(`cpa=38.58°, sigma=7.71°, track_id=4`): **`focused_box_q = 363.23` (6.0배)**, Pair 039(`track_id=4`): **`216.55`** (`track 4` 유지).
  - **`PC_min_S2`** Pair 038(`cpa=38.63°, track_id=4`): **`focused_box_q = 330.22`**, Pair 039(`track_id=4`): `192.26`, Pair 040(`cpa=42.73°, sigma=10.50°, track_id=4`): **`848.58`**, **Pair `038->039->040`까지 `track 4` 단절 없이 일관 유지!** (`D40-E E3`에서는 Pair 039/040의 upper-left가 `track_id=0`으로 미확정 상태였다).
  - Pairs `033–045` 전체에서 upper-left confirmed Track ID 분절 수는 `H0` `3개` -> **`PN_min_S2` / `PN_mean_S3sep` / `PC_min_S2` 모두 `2개`**로 감소하였다.
- **Section 18 — F3 진폭 감소 vs 각도 판별력(Background Ratio)**:
  - D40-H 3개 후보의 `PA Sum` 전체 진폭은 정지 배경 제거로 인해 감소(`101.8k vs H0 233.3k`)하나, Pair `038–040`의 `pa_sum_bg_ratio`는 `0.008–0.033` (vs `H0 0.011–0.014`)으로 매우 낮아 **대비(SNR)가 유지**되며, 오히려 `k_total=4` (`PN_min_S2`/`PC_min_S2`)로 PA `38°`, `81°`, `110°` 구조를 배경 잡음에 파묻히지 않고 분리해 냈다. 반면 `D40-E E3`은 `total_ret = 279,398.6`으로 부풀려 `stationary_ctrl_ret`도 `+24%` (`39,910.9`) 증가시켰다.
- **한계 (`20240503` 취약점)**:
  - `20240503`는 약하고 확산적인 CME가 지배적이어서 엄격한 `min(P, N)`을 쓰는 **`PN_min_S2`는 `continuations = 0` (`cont_over_birth = 0.000`, `confirmed_tracks = 4`)로 연속성이 크게 떨어졌다**. 반면 3-프레임 `C`를 결합한 `PC_min_S2` (`5` births / `5` conts, `1.000`)와 `PN_mean_S3sep` (`4` tracks / `5` conts, `1.250`)은 `20240503` 연속성을 부분적으로 유지했으나 여전히 `H0` (`9` tracks)보다 적은 트랙을 확정하였다.

![Viz C Pair 038 RET & Gaussians](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40h_joint_polarity_competition/v01/20101212/figures/viz_c_pair038_ret_and_gaussians.png)

---

## 5. Section 24 핵심 질문 17개에 대한 직접 결론

1. **Static 차감 전 정렬 결합 가설(`O_J`)이 정지 경쟁 전 물리적 신호를 개선하는가?**
   -> 예. Pair 038 (`PA=51°, R=47.125, v=300–320 km/s`)에서 외향 `+RD`와 후행 `-RD`가 궤적상으로만 공변하며 `O_J = 8.048 (mean) / 6.860 (geo) / 4.110 (min)`을 형성한다.
2. **D40-G post-Static 결합 대비 pre-Static 결합 + matched joint Static의 차이는?**
   -> `D40-G J1_mean_fb`는 `single_sample_ret` `43,224` (`9.7%–11.1%`)와 `stationary_ctrl_ret = 27,172 (20101212)`를 남긴 반면, D40-H strict 후보는 `single_sample_ret = 0.0`, 3일 총 `stationary_ctrl_ret`을 `94,574 (H0)` 대비 **`22,521–32,707` (3–4배 감소)** 로 줄이면서 Pair 038–040 `focused_box_q` 및 upper-left track 연속성을 더 cleanly 회복했다.
3. **결합 연산자(`mean`, `min`, `geo`) 중 무엇이 가장 물리적이며 허위 양성 위험이 적은가?**
   -> **`min` (`PN_min_S2`, `PC_min_S2`)** 이 `adv_03` (`9.2 / 6.6`), `phys_16_inward` (`604.3 / 607.7`), 정지 적대적 제어(`13.8 / 20.8`)에서 허위 양성이 가장 적다. `mean + S2`는 한쪽 극성 `0`을 허용해 교대 정지(`5,396`) 및 내향(`23,489`)에서 실패한다. `geo + S2`는 이동 CME 회복(`37,847`)과 속도 정확도(`22.3 km/s`)는 가장 좋으나 정지/오류 트랙(`wrong=5..7`)이 `min`(`wrong=1`)보다 높다.
4. **이음(fusion) 순서를 궤적 누적-후(`J(sum P, sum N)`)가 아닌 sample-wise(`sum J(p_i, n_i)`)로 해야 하는 이유는?**
   -> `adv_06`에서 증명되듯 비선형 `min`/`geo`는 서로 다른 프레임에 발생한 우발적 `+`/`-` 아티팩트를 누적-후 결합 시(`D_S2 = +0.298`) 잘못 허용하나, sample-wise `geo` (`D_S2 = -0.444`)와 `min` (`-0.367`)은 물리적 동시 공존을 요구해 즉각 기각한다.
5. **대칭 전처리(`P`, `N`, `C`) 중 `N`과 `C`의 장단점은?**
   -> 2-프레임 차분 `N` (`PN_min_S2`)은 1-프레임 빠른 반응성을 갖는 반면, 3-프레임 중첩 `C` (`PC_min_S2`)는 Pair 038–040 Track 4 연속성과 `20240503` Track 5개 유지를 보여주지만 chain 단절 시 1스텝 더 민감하다.
6. **매칭된 정지 가설 `S1`, `S2`, `S3`는 어떻게 동작하는가?**
   -> `S1`(co-located)은 `δ ≠ 0` `|A|=1` singleton 및 `adv_01`/`adv_02` 역극성 고정 피크에서 완전히 붕괴한다. **`S2`(fixed separation `δ_v`)** 와 **`S3_exact`/`S3_sep`** 만이 `|A|=1` singleton을 정확히 `0`으로 소거하고, `PN_min_S2` 및 `PN_mean_S3sep` 형태로 정지 제어를 만족시킨다.
7. **`S1`, `S2`, `S3`는 고립 1-프레임 singleton, 고정 정지 피크, 교대 정지, 내향 이동을 기각하는가?**
   -> `S1` 기각 실패. `S2 + mean` 교대 정지/내향 기각 실패. **`S2 + min`과 `S3_sep + mean`은 `|A|=1` singleton (`0.0`), 1-프레임 아티팩트, 고정/분리 정지, 내향 이동을 모두 기각**(단 `PN_mean_S3sep`은 `adv_03` 교대 정지에서 `2,401` 일부 누출, `PN_min_S2`는 `9.2`로 완전 기각).
8. **Strict joint support vs unavailable fallback 차이는?**
   -> `strict`가 압도적으로 우월하다. `fallback`은 synthetic 정지 누출을 `111k–147k`(`wrong=7–13`)로 폭발시키고, Pair 038 `focused_box_ret`도 오히려 절반 이하(`153–289` vs `456–524`)로 떨어뜨린다.
9. **완화 계수(`E3`/`E5`)나 분할 Static(`D40-F`) 없이도 `2010-12-12 Pair 038 (PA 40°–60°, R 40–60 px)`를 회복하는가?**
   -> 예. 어떤 완화 계수도 없이 **`c=1.0` 정지 경쟁만으로** Pair 038 `(PA=51°, R=47.125)`에서 `+1.92..+2.89`를 복원하고, Pair 038–040 `focused_box_q` (`330–849`)와 upper-left confirmed Track (`track 4`)을 회복한다.
10. **이 회복이 순수 물리적 결합 + 매칭 정지 경쟁 때문인지, 정지 차감 약화 때문인지?**
    -> 순수 물리적 결합 경쟁 때문이다. 독립 반경을 허용하는 가장 보수적인 `S3_exact`에서도 동일하게 `+1.92..+2.89`가 회복되고, 실제 3일 `stationary_ctrl_ret`은 `H0` 대비 **3–4배 더 강하게** 억제되었다.
11. **순차 CME `A+B` 간섭에서 도움이 되는가, 혹은 한계가 있는가?**
    -> 양면성이 있다. Track 합병(`0.275–0.312` vs `H0 0.400`, `E3 0.500`), fragmentation(`0.225` vs `0.312`), wrong tracks(`0.000`)는 뚜렷이 개선되나, `B/A >= 2`에서 CME B의 강한 `+RD`가 CME A 바로 뒤의 `-RD` wake를 선형 RD에서 직접 상쇄하므로 `cme_a_ret` 절대량(`20.9k–22.6k` vs `H0 32.6k`)은 감소한다.
12. **Gaussian fit `F3 (cut=100)`, 소유권 `O2`, `Track C2/S2` 안정성을 해치지 않고 유지하는가?**
    -> 예. `20101212` (`ul_unique_confirmed_tids_33_45 = 2` vs `H0 3`, `PN_mean_S3sep` `cont_over_birth = 3.167` vs `2.000`)와 `20240510` (`cont_over_birth = 2.625`)에서 안정적이다. 단 약한 CME 날인 `20240503`에서는 `PN_min_S2`의 연속성(`0` cont) 저하가 관찰된다.
13. **속도 추정(`v*`)을 개선하는가?**
    -> 예. Stage 2 이동 CME 9종 평균 속도 오차를 `60.3 km/s (H0)` -> **`22.3–26.8 km/s`**로 절반 이하로 줄였으며 `G1`/`H0` 공통 지지 속도 합의도 유지한다.
14. **새 계수나 사후 보정 없는 순수 수학적 단순성을 유지하는가?**
    -> 예. 추가 완화 파라미터 `0`개, 고정 `c=1.0`, `H0 == E0 == F0 == G0` `0.0` parity 유지.
15. **인과성과 결정론적 재현성이 전체 파이프라인에서 입증되었는가?**
    -> 예. `causality.csv` **`108/108`** 행 `exact=True`, SHA-256 검증(`artifacts=955`, `source=7`) 및 애니메이션 export 검증(`24`건) 모두 통과하였다.
16. **가장 강한 후보의 한계 및 남은 공백은 무엇인가?**
    -> (i) `20240503`처럼 약하고 확산적인 CME에서는 `min(P, N)`이 희미한 `-RD` 꼬리 때문에 연속성(`0` cont)을 잃기 쉽다; (ii) 밀집 순차 CME(`B/A >= 2`)에서 `+RD_B`와 `-RD_A`의 선형 상쇄가 `-RD`를 지운다; (iii) 단일 극성만 존재하는 이상 데이터에서는 `min(P, N)`이 동작하지 않는다.
17. **최종 과학적 권고사항은?**
    -> **D40-H는 정지/아티팩트/단일샘플 기각과 Pair 038 회복·속도 정확도 면에서 매우 강력한 원리적 진전을 보였으나, `PN_min_S2`의 희미 CME(`20240503`) 연속성 저하 때문에 `H0` (`G0`) 기준선을 전면 대체할 단일 승자는 아직 아니며**, `PN_min_S2` (`정지/아티팩트 최적 기각`), `PC_min_S2` (`Pair 038-040 + 20240503 균형`), 및 `PN_mean_S3sep` (`최강 3일 정지억제 및 20101212/20240510 연속성`)을 **물리 기반 다중 후보 레퍼런스**로 채택하고, 추후 연구에서는 `-RD` 소멸이 일어나는 희미/중첩 구간에서의 약신호 처리만 별도로 검토할 것을 권고한다.

---

## 6. 검증 및 실행 시간 요약
- **Verification (`d40h_verify.py` + `sha256sum -c`)**:
  - `baseline_parity = 339`, `causality = 108 (exact=True)`, `exports = 24` (`20101212`: `33` frames × `5` topics + `focused_033_049` `17` × `5`; `20240503`: `43` × `5`; `20240510`: `43` × `5` incl. `12` QC-excluded; `synthetic`: `4` controls × `12`), `source.sha256 = 7`, `artifacts.sha256 = 955` — **전체 OK**.
- **실행 시간 ([`runtime_summary.json`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40h_joint_polarity_competition/v01/runtime_summary.json))**:
  - Stage 1: `757.7s` (4 workers)
  - Stage 2 (30 core + 96 sequential sweep): `2310.3s` (4 workers)
  - Stage 3 evidence computation: `20101212 = 158.9s`, `20240503 = 478.1s`, `20240510 = 484.1s` (합 `1121.1s`) + F3/tracking/parity/causality `297.2s` (4 workers)
  - Visualizations & animations (`20` real + `4` synthetic): `572.0s` (`145.5s` for 20 real anim suites)
- **전체 Pytest (`pytest -q tests/test_d[1-9]*.py`)**: **`263 passed, 1 warning, 3 subtests passed in 86.29s`** (`tests/test_d40h_joint_polarity_competition.py` `6`개 신규 회귀 테스트 포함 전체 통과).
