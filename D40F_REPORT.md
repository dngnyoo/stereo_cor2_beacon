# RET-D40-F 보고서: Segmented Maximum Static (구간 분할 최대 정적 차감)

**실험 식별자**: `RET-D40-F` (`experiments/ret_tracking/results/ret_d40f_segmented_maximum_static/v01`)  
**기준 저장소 상태**:
- Protected main (`/home/aababc/stereo_cor2_clean`): `91dc8df242f4e88c6c114acc287bc9d399324477` (clean, read-only 유지)
- Experiment branch (`/home/aababc/stereo_cor2_ret`, `experiment/ret`): 기준 보존 커밋 `835b4f39e13a648873592706a5d42122df4add4b` (`ret-d40e-verified`), 선행 태그 `ret-d40-verified` ~ `ret-d40e-verified` 모두 무손상 보존
- D40-F는 commit/push 없이 미커밋 작업본으로 검증 완료 (D41 미착수)

---

## 1. 핵심 요약 (Executive Summary)

1. **가설과 동기**: D40-B~E는 전역 최대 정적 차감(`F0 = E0 = D0 = C0`)의 순차 CME(A+B) 간섭을 해결하기 위해 국소 참신성(`η`), 기하 지지 게이트(`N_valid ≥ 2`), 신호 참여도(`N_signal`) 기반 완화 계수 `c ∈ [0.5, 1.0]`를 단계적으로 추가하여 `D40-E E3/E5`에 도달했다. D40-F는 별도 완화 계수를 도입하지 않고, 궤적 자체를 **고정 반경 구간(`F1..F4`)** 또는 **시간 관측 묶음(`F5..F7`)**으로 분할하여 각 구간 내부의 동일한 시간 지지 `A_k`와 반경 영역 `R_k`에서 독립적으로 Maximum Static을 계산·차감하는 구조적 단순화 대안이 유효한지 검증했다.
2. **핵심 발견 (이중성 확인 — 국소 성공 vs 전역 한계)**:
   - **국소 간섭 해결**: `2010-12-12 Pair 038 (PA 51°, R=47.125 px, v=300 km/s)`에서 `F0`는 후발 밝은 구조(`P038, r=29.035 px`) 때문에 `O=12.3689 < c·M=13.4854` (`S_A=-1.1165 → RET=0`)로 소실되었으나, `F3-B` (`+3.3289`), `F5-B` (`+3.4752`), `F6-A/B` (`+3.1447`) 모두 추가 완화 계수 없이 양수 복원에 성공했다. Pair 038 `focused_box` 합산 RET는 `F0 209.70` 대비 `F3-B 469.65 (+124%)`, `F6-A 474.59 (+126%)`, `F6-B 508.24 (+142%)`로 증가했고, upper-left Gaussian 폭 `σ`도 `6.82° → 11.95°–12.35°`로 자연 확장되었다.
   - **전역 성능 저하 및 구조적 결함**: 반면 궤적을 구간 분할하면 모든 비간섭/단독/광폭 CME에서도 각 구간의 유효 변위 레버암(`Δr`)이 짧아지고(`d_k = U_k - M_k` 급감) 반경 분할에서는 고속/희소 표본이 싱글톤(`|A_k|=1`, `d_k ≤ 0`)으로 붕괴한다. 그 결과 3개 날짜 target-day 전체 RET가 `F0` 대비 `F3-B -26%`(`20101212 -27%`, `20240510 -28%`), `F6-A -39%`(`20101212 -43%`, `20240510 -44%`), `F6-B -19%`로 크게 축소되었으며, archived `D40-E E3` (`20101212 279,399`, `20240503 90,852`, `20240510 248,071`) 대비 35~55% 열세였다.
   - **최종 권고**: **Segmented Maximum Static은 `D40-E E3/E5`를 대체할 주류 과학 베이스라인으로 채택할 수 없다.** 단, 순차 간섭 진단 도구 및 "`A` vs `B` 합산 부호 보존의 결정적 차이(`wrong_tracks`: `F6-A 8 vs F6-B 74`)"와 "분할 레버암 축소에 따른 광폭(`σ_r ≥ 8 px`)·고속(`≥ 900 km/s`) CME 소실 메커니즘"을 규명한 독립 비교 실험으로서 완결된 가치를 지닌다.

---

## 2. 수학적 정식화와 `F0` 동치성

외향 가설 `(pa, r, v)`의 유효 trailing 창(`≤ 6 h`) 내 표본 집합을 `A`, 가중치를 `w_t = exp(-Δt_t / τ)` (`τ = 3.0 h`), 유효 샘플 수 `N_eff = (Σ w_t)^2 / Σ w_t^2`, 공유 분모 `D = √N_eff`, 첫 프레임 계수 `c = 0.5` (`is_first=True`) 또는 `1.0` (`is_first=False`)라 하자.

- **전역 `F0`**:
  `O_full = (Σ_{t∈A} w_t I(t, r_t)) / D`,  `M_full = max_{ρ ∈ [r_min, r_max]} (Σ_{t∈A} w_t I(t, ρ)) / D`,  `S_F0 = O_full - c · M_full`
- **분할 `F1..F7`** (`A = ⊔_{k} A_k`, 각 그룹 `k`의 후보 반경 영역 `R_k`):
  `U_k = Σ_{t∈A_k} w_t I(t, r_t)`,  `M_k = max_{ρ ∈ R_k} Σ_{t∈A_k} w_t I(t, ρ)` (`t∈A_k` 모두 valid해야 함),  `d_k = U_k - c · M_k`
- **집계 방식 (`A` vs `B`)**:
  - **`A` (Signed Sum)**: `S_A = (Σ_k d_k) / D`,  `RET_A = max(0, S_A)`
  - **`B` (Positive-Part Sum)**: `S_B = (Σ_k max(0, d_k)) / D`,  `RET_B = S_B`

**수학적 성질**:
1. 단일 구간(`K=1` 또는 `n_valid ≤ m`인 `F7`)에서 `R_1 = [r_min, r_max]`이므로 `S_A ≡ S_F0` (정확한 일반화; unit test 검증 완료).
2. 보존 법칙 `Σ_k U_k ≡ U_total` (겹침 쌍 모드에서는 중복 프레임 가중치 `0.5`로 정확 보존).
3. `S_B ≥ max(0, S_A)` 항상 성립.
4. `R_k` 내부 싱글톤(`|A_k|=1`)에서 `r_s ∈ R_k`가 보장되면 (`native_plus_samples`, 시간 분할, `F0`) `M_k ≥ U_k → d_k ≤ 0`이므로 싱글톤 단독으로는 양수 score를 만들 수 없다. 반면 `native_interval` 반경 클리핑에서는 보간 양 끝점 중 차기 구간 점 `r_{j+1}`을 참조할 때 최대 `+0.636` (정적 `σ=4` 예시)의 미세 양수 잔차가 발생할 수 있음을 unit test로 규명했다.

---

## 3. 세대별/모드별 전체 정의 (15개 주요 모드 + 민감도 변형)

| 모드 | 분할 축 | 세부 정의 | 집계 |
|---|---|---|---|
| `F0` | Global (1구간) | `[22.0, 122.5]` 전 창 동일 지원 (`D40-E E0` 기준선) | `S_A` |
| `F1-A / F1-B` | Radial 2등분 | `[22.0, 72.25), [72.25, 122.5]` (`~50.25 px`) | `A / B` |
| `F2-A / F2-B` | Radial 3등분 | `[22.0, 55.5), [55.5, 89.0), [89.0, 122.5]` (`~33.50 px`) | `A / B` |
| `F3-A / F3-B` | Radial 5등분 | `[22.0, 42.1), [42.1, 62.2), [62.2, 82.3), [82.3, 102.4), [102.4, 122.5]` (`~20.10 px`) | `A / B` |
| `F4-A / F4-B` | Radial 10등분 | `10`개 등간격 (`~10.05 px`) | `A / B` |
| `F5-A / F5-B` | Temporal 2-obs | 현재 끝점 역순 `2`개씩 묶음 (앞쪽 잔여 `1`개 허용) | `A / B` |
| `F6-A / F6-B` | Temporal 3-obs | 현재 끝점 역순 `3`개씩 묶음 (앞쪽 잔여 `1..2`개) | `A / B` |
| `F7-A / F7-B` | Temporal 4-obs | 현재 끝점 역순 `4`개씩 묶음 | `A / B` |

추가 민감도 변형 (Stage 1 감사): `native_interval` vs `native_plus_samples` vs `traj_span`, 반경 경계 `+0.5` 오프셋, `oldest_first` vs `current_backward`, 겹치는 sliding pairs (`overlapping_pairs`), 구간별 독립 정규화 `D_k` vs 공유 `D`.

---

## 4. 속도 채널 격자 감사 및 D40-E 기준선 일관성

`velocity_grid_audit.csv`에 따라 **모든 단계가 동일한 100채널 `VELOCITY` 격자(`20..2000 km/s, dv=20 km/s`)**를 사용한다 (`RET evidence`, `D31 Global discovery`, `D33/D34 Persistent Competition`).

`baseline_parity.csv` (`339` 프레임 전체: `20101212` 63, `20240503` 138, `20240510` 138):
- `F0 vs D40-E E0`: `valid` 및 `publication_valid` 비트 단위 완전 일치, `vel_idx_exact = True` (`339/339` 불일치 0셀), `max_abs_ev_diff = 9.095e-13` (float64 순차/쌍별 합산 1-ULP 수준, 허용 한계 `1e-12` 이내), 유효 프레임 `pa_sum_max_diff ≤ 9.086e-13` (`20240510` 비채택 QC 프레임 12개는 D40-E가 `NaN` 기록), 모든 프레임에서 tracker `ids` 및 `keep` 마스크 100% 일치.

---

## 5. Stage 1 국소 진단: `2010-12-12 Pair 038 (PA 51°, R=47.125 px, v=300 km/s)`

`segment_partition_audit.csv`, `segment_score_decomposition.csv`, [Pair038_segmented_static_trajectory.png](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40f_segmented_maximum_static/v01/20101212/figures/Pair038_segmented_static_trajectory.png), [Pair038_segment_score_decomposition.png](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40f_segmented_maximum_static/v01/20101212/figures/Pair038_segment_score_decomposition.png):

| 모드 | 유효 표본 (`Pair 35..38`) | 그룹 수 (`n_singleton`) | `O_full` | `M_sum_norm` | `S_A` | `S_B` | 현재 끝점(`P38`) 기여 |
|---|---|---|---|---|---|---|---|
| `F0` | `35,36,37,38` (`4`) | `1 (0)` | `12.3689` | `13.4854` (`ρ=29.035`) | `-1.1165` | `0.0000` | `-1.1165` (패배) |
| `F1-B / F2-B / F7-B` | `[35..38]` | `1 (0)` | `12.3689` | `13.4854` | `-1.1165` | `0.0000` | `-1.1165` (패배) |
| `F3-B` | `g0:(35,36,37)`, `g1:(38)` | `2 (1)` | `12.3689` | `9.0700` | `+3.2990` | `+3.3289` | `g1` 싱글톤 `-0.0300 → 0` (전량 과거 `g0` 기여!) |
| `F5-B` | `g1:(35,36)`, `g0:(37,38)` | `2 (0)` | `12.3689` | `8.8937` | `+3.4752` | `+3.4752` | `g0:(37,38)` 자체 `+2.5951` (과거 `+0.8801`) |
| `F6-A / F6-B` | `g1:(35)`, `g0:(36,37,38)` | `2 (1)` | `12.3689` | `9.2242` | `+3.1447` | `+3.1447` | `g0:(36,37,38)` 자체 `+3.1447` (`g1` `0.0`) |

**핵심 기전**: Pair 038 정적 대조 셀(`PA=265°, R=44 px, v=300 km/s`)에서는 15개 전 모드 모두 `S_A ∈ [-0.254, -0.162]`, `S_B = 0.0000`으로 완전히 억제되었다.

---

## 6. Stage 1 싱글톤·영역·경계 민감도 감사

`singleton_group_audit.csv` 및 `partition_boundary_sensitivity.csv` (`2010-12-12 Pairs 038–041` 평균):
1. **싱글톤 영역 민감도**:
   - `native_interval`: `F3-B`에서 평균 `3,948.5`개, `F4-B`에서 **`13,693.3`개**의 `pos_all_singleton_cells` 발생 (경계 보간으로 인한 순수 싱글톤 양수 오탐).
   - `native_plus_samples`: 모든 반경 모드에서 `pos_all_singleton_cells = 0.00` (전면 제거), `F3-B` `stationary_ctrl_ret = 267.24 → 256.05`.
   - `traj_span`: `F3-A`에서 오히려 `stationary_ctrl_ret`가 `164.2 → 228.3`으로 증가하고 `max_abs_diff = 3.85`로 과민 변화.
2. **반경 경계 `+0.5` 이동 민감도**: 고정 반경 경계를 반 칸 이동하면 `F1-B` `upper_left_ret` `4619.6 → 3619.7 (-21.6%)`, `F2-B` `4069.5 → 3316.0 (-18.5%)`, `F3-B` `focused_box_ret` `919.6 → 718.1 (-21.9%)`로 급변한다. 즉 반경 분할은 물리적 기준이 아니라 임의 경계 위치에 민감하다.
3. **시간 방향 (`current_backward` vs `oldest_first`), 겹침 쌍, 정규화**:
   - `temporal_backward`는 현재 관측점을 최근 묶음에 포함해 정적 제어 누설이 더 낮다 (`F5-B 197.6 vs 242.4`, `F6-B 245.7 vs 263.4`, `F7-B 255.3 vs 284.4`).
   - `norm_per_segment_Dk`는 구간마다 분모 `D_k`를 줄여 `F5-B` 정적 제어 누설을 `197.6 → 315.5 (+60%)` 폭증시킨다 → 공유 `D = √N_eff`가 필수적이다.

---

## 7. Stage 1 합성 실험군 전체 검증 (총 187 시나리오: 기존 154 SHA-256 잠금 + D40-F 신규 33*개)

*(주: code spec 구성상 D40-E 잠금 154개 + 신규 D40-F 제어 33개 = 총 **187개** 시나리오 실행; `synthetic_manifest_audit.csv`로 154/154 SHA-256 일치 확인)*

`synthetic/synthetic_summary.csv` & `stationary_control_audit.csv` & [stationary_and_artifact_controls.png](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40f_segmented_maximum_static/v01/synthetic/figures/stationary_and_artifact_controls.png):

| 모드 | `true_cme_ret` 평균 | Truth 집중도 | `stationary_leakage` 합계 | `artifact_leakage` 합계 | `radial_smear` 합계 | `wrong_tracks` 합계 | `fragmentation` 합계 | `incorrect_merges` 합계 | `stat_20_0000_ideal` |
|---|---|---|---|---|---|---|---|---|---|
| `F0` | `32,317.3` | `0.533` | `45,343.4` | `356.1` | `4.022M` | `33` | `28` | `40` | `0.00` |
| `F1-A / F1-B` | `27,461.8 / 28,542.0` | `0.601 / 0.528` | `28,541 / 30,882` | `105.9 / 105.9` | `2.35M / 3.61M` | `21 / 49` | `25 / 29` | `43 / 40` | `0.00` |
| `F2-A / F2-B` | `23,956.1 / 25,889.9` | `0.618 / 0.486` | `28,432 / 32,906` | `149.7 / 248.3` | `1.70M / 3.80M` | `18 / 72` | `29 / 26` | `41 / 32` | `0.00` |
| `F3-A / F3-B` | `18,051.5 / 21,163.2` | `0.627 / 0.460` | `24,593 / 33,803` | `73.7 / 321.2` | `1.15M / 3.51M` | `14 / 94` | `25 / 24` | `49 / 33` | `0.00` |
| `F4-A / F4-B` | `6,339.5 / 10,241.6` | `0.435 / 0.366` | `24,996 / 35,591` | `240.7 / 534.6` | `1.14M / 2.65M` | `92 / 181` | `43 / 21` | `24 / 13` | `0.00` |
| `F5-A / F5-B` | `14,901.6 / 16,615.6` | `0.627 / 0.460` | `38,959 / 45,721` | `300.0 / 485.5` | `1.21M / 3.11M` | `15 / 98` | `17 / 23` | `53 / 41` | `0.00` |
| `F6-A / F6-B` | `22,074.6 / 23,188.9` | `0.626 / 0.483` | `41,801 / 47,720` | `313.7 / 491.5` | `1.75M / 3.78M` | **`8` / `74`** | `27 / 31` | `52 / 40` | `0.00` |
| `F7-A / F7-B` | `25,412.1 / 26,175.0` | `0.600 / 0.496` | `43,796 / 46,225` | `319.2 / 420.6` | `2.32M / 3.97M` | `16 / 67` | `28 / 29` | `52 / 46` | `0.00` |

**핵심 대조 결과**:
1. **고정 위치 `(20, 0, 0, 0, 0)` 정적 대조 (`d40f_stat_20_0000_ideal`) & 단일 프레임 글린트 (`d40f_artifact_1frame_bright`)**: **15개 전 모드 모두 `0.00` 완전 억제!** 시간 분할이라도 동일 묶음 `A_k` 안에서 Maximum Static이 `20` 또는 글린트를 직접 포착하기 때문이다.
2. **계단 상승 정적 구조(`10→50`, `d40f_stat_10_50_step_ideal`) 및 교대 정적(`18,0,18,0`)**: `is_first=True` (`t=0`, `c=0.5`) 잔차는 `F0`와 시간 분할(`F5..F7`)에서 동일하며(`384.01`, `664.57`), 반경 분할(`F1..F3`)은 `t=0` 외삽 영역을 일부 깎아 더 낮았다(`224.17`, `387.69`).
3. **`A` vs `B`의 압도적 차이**: 모든 분할에서 `B`(`max(0, d_k)`)는 음의 비이동 구간 상쇄를 제거하여 `wrong_tracks`를 `A` 대비 **3~9배 폭증**시키고(`F6-B 74 vs F6-A 8`, `F3-B 94 vs F3-A 14`, `F5-B 98 vs F5-A 15`), 정적·아티팩트 누설 및 외곽 smear(`3.1M–3.8M`)도 크게 악화시킨다.

---

## 8. 순차 CME (A+B) 96개 Sweep 및 반경 두께·고속/단기 지지 Sweep

### 8.1 순차 CME (A+B) 96개 (`sequential_cme_sweep.csv`)
[sequential_cme_sweep_summary.png](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40f_segmented_maximum_static/v01/synthetic/figures/sequential_cme_sweep_summary.png):
- **전체 96개 평균 `cme_a_ret`**: `F0 29,122.0` vs 모든 분할 모드 감소(`F1-B 25,695.8`, `F3-B 20,277.8`, `F6-A 20,980.5`, `F6-B 21,986.2`, `F5-B 16,203.9`). 이유: 간섭 전/후 또는 간섭과 무관한 외곽 프레임에서도 구간 폭이 줄어 CME-A 자체의 `U_k - M_k`가 감소하기 때문이다.
- **가장 가혹한 `end_to_end_RD, B/A=4, same_pa` 조건**: `F0` 대비 `CME-A` 추적 커버리지(`cme_a_coverage`)는 `0.140 (F0) → 0.246 (F5-A, +75%), 0.206 (F3-A, +47%), 0.179 (F6-A)`로 개선되었으나, `B`-모드의 false birth 증가(`wrong_tracks`: `F6-A 5, F3-A 1 vs F3-B 72, F5-B 81, F6-B 64`)가 심각하다.

### 8.2 반경 두께 (`σ_r = 1..16 px`) 및 고속·단기 지지 (`Section 21–22`)
`radial_thickness_sweep.csv` & [radial_thickness_sweep.png](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40f_segmented_maximum_static/v01/synthetic/figures/radial_thickness_sweep.png):
- **광폭 moving CME (`σ_r = 16 px, amp=3.0`)**: `F0 11,030.0` 대비 `F1-B 6,991.9 (-37%)`, `F3-B 3,117.6 (-72%)`, `F6-B 2,128.0 (-81%)`, **`F5-B 1,158.3 (-89%)`**, **`F5-A 939.5 (-91%)`**. 2-프레임 변위(`~9.5 px/frame < σ_r=16 px`)가 전선 폭보다 좁아 정적 피크와 분리되지 못한다. 동일 조건의 **정적 `σ_r=16 px` (`d40f_thick_stat_s16`)**는 모든 모드에서 억제되었다 (`t=0` 외 잔차 0).
- **2D RD 광폭 CME (`d40f_thick_rd_extended`, `σ_r=8 px`)**: `F0 75,775.2` 대비 `F6-B 33,379.0 (-56%)`, `F3-B 29,991.6 (-60%)`, `F6-A 25,954.3 (-66%)`, `F5-B 15,881.4 (-79%)`.
- **고속 / 단기 지지 CME**:
  - `d40f_fov_truncated_1100kms`: `F0 2,122.1` vs `F6-B 1,667.3 (79%)`, `F6-A 1,657.4 (78%)` vs **`F3-B 103.0 (-95%!)`**, **`F3-A 10.4 (-99.5%!)`**. 반경 `~20 px` 구간폭을 넘는 고속 이동이 전 궤적을 싱글톤으로 붕괴시키기 때문이다.
  - `d40f_short_2valid_1000kms`: `F0 1,368.1` vs `F6-B 1,145.8` vs `F3-B 98.2 (-93%)`.
  - `d40f_short_1valid_cme`: 모든 15모드 `0.0` (`N_valid=1` 싱글톤은 항상 `M_k ≥ U_k`).

---

## 9. Stage 2 후보 선정 (`candidate_selection.csv`)

Stage 1 정량 기준(순수 정적 억제 `F0` 동등 이하, `Pair 038 focused_box ≥ 300`, `2010-12-12 main_cme ≥ 0.60 × F0`, 및 반경/시간 양대 계열 비교 가능성)에 따라 15개 모드 중 **`F0` + 3개 분할 후보**를 Stage 3 3-날짜 전체 검증 대상으로 확정했다:

1. **`F0` (기준선)**: Global Maximum Static (`= D40-E E0`)
2. **`F3-B` (반경 계열 대표)**: 5구간(`~20.1 px`) Positive — Pair 038 `469.65`, `main_cme 0.69×F0` (`F1/F2`는 Pair 038 미복원 `192/205`, `F3-A`는 `main_cme 0.44×F0`, `F4`는 `0.13–0.32×F0`로 탈락)
3. **`F6-A` (시간 Signed 대표)**: 3-관측 Signed `Σ d_k / D` — 합성 `wrong_tracks=8` 최소, 가장 깨끗한 정적/아티팩트 대조군, Pair 038 `474.59`, `main_cme 0.64×F0`
4. **`F6-B` (시간 Positive 대조 대표)**: 3-관측 Positive `Σ max(0,d_k) / D` — 동일 시간 분할에서 `B vs A` 직접 분리 대조, Pair 038 최고 `508.24`, 복원 모드 중 최고 `main_cme 0.84×F0` (`F5`는 `σ_r=16` `-89%` 소실, `F7`은 Pair 038 미복원 `253/263`으로 탈락)

---

## 10. Stage 3 3개 날짜 실데이터 결과 및 `D40-E E3/E5`, `D40-D D2`, `D40-B S2` 대조

`real_data_metrics.csv`, [summary_cross_date.png](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40f_segmented_maximum_static/v01/summary_cross_date.png):

### 10.1 3개 날짜 Target-Day 종합 비교
| 날짜 | 모드 | `total_ret` (`F0` 대비) | `stationary_ctrl_ret` | `mean_k` | `mean_σ (°)` | `confirmed_tracks` (`births / cont`) | `cont / birth` |
|---|---|---|---|---|---|---|---|
| `20101212` | `F0` | `233,252` (`1.00×`) | `32,094` | `2.18` | `14.90` | `8 (8 / 16)` | **`2.00`** |
| `20101212` | `F3-B` | `169,500` (`0.73×`) | `25,922` | `2.09` | `13.03` | `9 (9 / 16)` | `1.78` |
| `20101212` | `F6-A` | `132,422` (`0.57×`) | `20,771` | `2.15` | `14.57` | `11 (11 / 11)` | `1.00` |
| `20101212` | `F6-B` | `179,597` (`0.77×`) | `28,594` | `2.09` | `14.66` | `7 (7 / 13)` | `1.86` |
| `20101212` | `D40E_E3` | **`279,399`** (`1.20×`) | `39,911` | `2.21` | `12.52` | `9 (9 / 17)` | `1.89` |
| `20101212` | `D40E_E5` | `271,017` (`1.16×`) | `38,123` | `2.15` | `13.10` | `9 (9 / 13)` | `1.44` |
| `20240503` | `F0` | `72,093` (`1.00×`) | `3,181` | `1.23` | `14.62` | `9 (9 / 8)` | `0.89` |
| `20240503` | `F3-B` | `68,530` (`0.95×`) | `3,693` | `1.65` | `12.55` | `11 (11 / 13)` | `1.18` |
| `20240503` | `F6-A` | `54,596` (`0.76×`) | **`2,607`** | `1.19` | `15.99` | `7 (7 / 10)` | `1.43` |
| `20240503` | `F6-B` | `74,384` (`1.03×`) | `4,189` | `1.19` | `16.30` | `7 (7 / 7)` | `1.00` |
| `20240503` | `D40E_E3` | **`90,852`** (`1.26×`) | `4,084` | `1.44` | `12.25` | `11 (11 / 11)` | `1.00` |
| `20240503` | `D40E_E5` | `86,747` (`1.20×`) | `3,889` | `1.40` | `12.21` | `9 (9 / 18)` | **`2.00`** |
| `20240510` | `F0` | `217,512` (`1.00×`) | `59,299` | `2.45` | `13.54` | `11 (11 / 30)` | **`2.73`** |
| `20240510` | `F3-B` | `156,068` (`0.72×`) | `34,831` | `2.55` | `18.43` | `13 (13 / 29)` | `2.23` |
| `20240510` | `F6-A` | `121,226` (`0.56×`) | `31,864` | `2.16` | `17.65` | `12 (12 / 18)` | `1.50` |
| `20240510` | `F6-B` | `167,498` (`0.77×`) | `40,966` | `2.23` | `19.62` | `11 (11 / 13)` | `1.18` |
| `20240510` | `D40E_E3` | **`248,071`** (`1.14×`) | `66,123` | `2.55` | `13.64` | `13 (13 / 29)` | `2.23` |
| `20240510` | `D40E_E5` | `242,047` (`1.11×`) | `64,338` | `2.52` | `13.43` | `14 (14 / 27)` | `1.93` |

*(참고: `D40B_S2_Local`은 3일 전체 `355,246 / 280,573 / 286,632`로 과도한 팽창과 정적 누설 `59,220` 및 `20240503 cont/birth=0.43` 붕괴를 보인다.)*

---

## 11. `2010-12-12 Pairs 038–041` 집중 비교, Gaussian 분해 및 트랙 연속성

`roi_evidence_comparison.csv`, `gaussian_comparison.csv`, [Pair038_comparison.png](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40f_segmented_maximum_static/v01/20101212/figures/Pair038_comparison.png):

- **Pair 038 (`focused_box` & upper-left Gaussian)**:
  - `F0`: `focused_box = 209.70`, `main_cme = 8316.63`, `west_ctrl = 209.15`, `ul_cpa = 33.36°`, `ul_sigma = 6.82°`, `ul_Q = 1260.47`
  - `F3-B`: `focused_box = 469.65 (+124%)`, `main_cme = 5773.58 (-31%)`, `west_ctrl = 171.11 (-18%)`, `ul_cpa = 38.30°`, `ul_sigma = 11.95°`, `ul_Q = 1593.78` — 단, `F3-B RET` 영상에서 **`42.1, 62.2, 82.3 px` 반경 경계 줄무늬(vertical banding)**가 가시적으로 확인됨.
  - `F6-A`: `focused_box = 474.59 (+126%)`, `main_cme = 5312.67 (-36%)`, `west_ctrl = 81.28 (-61%)`, `ul_cpa = 41.69°`, `ul_sigma = 12.35°`, `ul_Q = 1262.96` (공간적으로 매끈함).
  - `F6-B`: `focused_box = 508.24 (+142%)`, `main_cme = 6957.89 (-16%)`, `west_ctrl = 111.72 (-47%)`, `ul_cpa = 42.06°`, `ul_sigma = 12.25°`, `ul_Q = 1380.10`.
  - `D40E_E3`: `focused_box = 703.87 (+236%)`, `main_cme = 9446.27 (+14%)`, `ul_cpa = 35.55°`, `ul_sigma = 10.67°`, `ul_Q = 2143.05`.
- **Pairs 038–041 `ul_Q` 추이와 트랙 연속성 (`ul_track_id`)**:
  - `Pair 38→41 ul_Q`: `F0 1260→2411→4182→5356`, `D40E_E3 2143→3411→5191→6815`, 반면 `F3-B 1594→2341→2550→2890 (-46% vs F0)`, `F6-A 1263→2088→2192→2291 (-57%)`, `F6-B 1380→2304→2653→2953 (-45%)`.
  - `Pairs 38,39,40,41 ul_track_id`: `F0 = [6,6,6,6]` (연속), `F3-B = [7,7,7,0]` (Pair 41 중단), `F6-A = [5,0,0,7]` (`D40E_E3 [8,0,0,9]`와 동일한 Pair 39–40 갭), `F6-B = [5,0,6,0]`. `sigma` 확장에 따른 중심 이동과 Pair 39–41 구간 `ul_Q` 축소가 복합 작용했다.

---

## 12. 속도 선택 귀인 감사 (`velocity_selection_audit.csv`)

`F0`의 최적 속도 `v_F0`를 고정한 상태(`frozen_v0`)와 분할 기준 하에서 재최적화한 상태(`opt`)를 3개 날짜 target 프레임 평균으로 분해했다:
- **`2010-12-12`** (`F0 = 7068.24/frame`): `F3-B`는 `frozen_v0 = 3811.20 (-3257.0)` → 재최적화 `5136.4 (+1325.2, 속도 변경 26,329셀)`; `F6-A`는 `3470.0 (-3598.3)` → `4012.8 (+542.8, 15,091셀)`; `F6-B`는 `4378.3 (-2690.0)` → `5442.3 (+1064.0, 21,800셀)`.
- **`2024-05-03`** (`F0 = 1676.58/frame`): `F3-B 822.8 → 1593.7 (+770.9, 30,555셀)`, `F6-A 1001.6 → 1269.7 (+268.1)`, `F6-B 1114.1 → 1729.9 (+615.8)`.
- **`2024-05-10`** (`F0 = 5058.43/frame`): `F3-B 2541.6 → 3629.5 (+1087.9)`, `F6-A 2301.2 → 2819.2 (+518.1)`, `F6-B 2834.8 → 3895.3 (+1060.5)`.
- 결론: 구간 분할 자체가 전체 진폭을 크게 깎고, 재최적화가 그 절반 이하만 부분 회복한다.

---

## 13. 반경 Smear 및 외곽 누설 감사 (`radial_smear_audit.csv`)

- **`2010-12-12 target` 외곽(`r ≥ 90 px`) 합계 (`outer_r90_ret / outer_r90_ctrl_ret`)**:
  `F0 = 71,871 / 8,875`, `F3-B = 48,717 / 7,794`, `F6-A = 37,423 / 6,189`, `F6-B = 56,543 / 9,499` (`F6-B`만 `F0` 대비 ctrl 외곽 +7% 소폭 상승), `D40E_E3 = 83,803 / 11,139`, `D40B_S2_Local = 121,780 / 20,994`.
- **`d40c_smear (stationary_radial_smear_edge)`**: `F0 = 12,867`, `F3-B = 8,618`, `F6-A = 10,267`, `F6-B = 12,712`.
- **`d40f_smear_edge_boundary_straddle`**: `F0 / F6-A / F6-B = 40.45`, `F3-B = 21.25`. 분할 자체가 비정상 radial smear를 추가로 팽창시키지는 않으나, `B` 집계는 저강도 외곽 양수 꼬리를 `A`보다 1.5–3배 많이 남긴다.

---

## 14. 인과성, 검증, 실행 비용 및 산출물 매니페스트

- **인과성 검증 (`causality.csv`)**: `3` 날짜 × `4` 모드 × `10` 항목 = **`120/120 exact=True`** (`prefix`, `future_input`, `future_timestamp`, `resume`, `deterministic_segment_construction`, `deterministic_static_max`, `deterministic_velocity_tie`, `online_state_immutability`, `delayed_reconstruction_separation`, `vis_independence`).
- **애니메이션·시각화 검증 (`verified_exports.csv`)**: **`29`개 애니메이션 패키지** 전체 프레임 수, 단조 Pair/UTC, `20240510` QC 12프레임, GIF/ZIP/contact sheet 무결성 검증 완료 (`20101212` 33프레임×5 + `focused_033_049` 17×5 + `focused_upper_left/main_cme` 17×2 + `focused_stationary_leakage` 33 + `20240503` 43×5 + `20240510` 43×5 + 합성 6종×12프레임).
- **성능·메모리 (`runtime_summary.json`, 15 GiB RAM 한계 준수)**: Stage 3 3-날짜 전체 실행 `632.3s`, 주 프로세스 peak RSS `2646.5 MiB` (`worker peak 2024.2 MiB`), Stage 1 synthetic 187 시나리오 worker peak RSS `584,028 KB` (`~570 MiB/worker`, 8 workers 기준 `< 5 GiB`).
- **무결성 매니페스트**: `source.sha256` (구현·테스트 **9개** 파일), `artifacts.sha256` (**1,072개** 산출물), 임시 캐시 `.d40f_tmp_cache` 삭제 완료.
- **회귀 테스트**: `pytest -q tests/test_d[1-9]*.py` → **`253 passed, 1 warning, 3 subtests passed`**.

---

## 15–21. 주요 산출물 인덱스

- [candidate_selection.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40f_segmented_maximum_static/v01/candidate_selection.csv)
- [segment_partition_audit.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40f_segmented_maximum_static/v01/segment_partition_audit.csv), [segment_score_decomposition.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40f_segmented_maximum_static/v01/segment_score_decomposition.csv), [pair038_velocity_audit.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40f_segmented_maximum_static/v01/pair038_velocity_audit.csv)
- [singleton_group_audit.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40f_segmented_maximum_static/v01/singleton_group_audit.csv), [partition_boundary_sensitivity.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40f_segmented_maximum_static/v01/partition_boundary_sensitivity.csv)
- [real_data_metrics.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40f_segmented_maximum_static/v01/real_data_metrics.csv), [roi_evidence_comparison.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40f_segmented_maximum_static/v01/roi_evidence_comparison.csv), [gaussian_comparison.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40f_segmented_maximum_static/v01/gaussian_comparison.csv)
- [stationary_control_audit.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40f_segmented_maximum_static/v01/stationary_control_audit.csv), [radial_thickness_sweep.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40f_segmented_maximum_static/v01/radial_thickness_sweep.csv), [radial_smear_audit.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40f_segmented_maximum_static/v01/radial_smear_audit.csv)
- [baseline_parity.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40f_segmented_maximum_static/v01/baseline_parity.csv), [causality.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40f_segmented_maximum_static/v01/causality.csv), [velocity_selection_audit.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40f_segmented_maximum_static/v01/velocity_selection_audit.csv)

---

## 22. 18개 핵심 질문에 대한 정량적 결론 (Section 28)

1. **원래 `F0`와 동치인가?** 1구간(`K=1` 및 `n_valid ≤ m`인 `F7`)에서 수학적·수치적으로 일치한다 (`339` 프레임 `F0==E0` `max_ev_diff ≤ 9.09e-13`, `vel_idx_exact=100%`).
2. **Pair 038 문제(`PA 51°, R=47.125`)를 완화 계수 없이 복원하는가?** 그렇다. `F3-B (+3.33)`, `F5-B (+3.48)`, `F6-A/B (+3.14)`가 `F0 (-1.12 → 0)`를 깨고 `focused_box`를 `+124% ~ +142%` 복원했다.
3. **고정 반경 분할(`F1..F4`) vs 시간 분할(`F5..F7`) 중 어느 쪽이 우월한가?** 둘 다 고유 결함이 있으나, `F3-B`는 반경 경계 줄무늬(artifact banding)와 고속 CME 93~95% 소실·+0.5 오프셋 민감도(`-22%`)를 보여 시간 `F6` 계열이 공간 균일성과 고속 지원 면에서 우월하다.
4. **Signed `A` vs Positive-only `B` 차이는?** `B`는 음의 구간 상쇄를 버려 `F6-B/F3-B`에서 합성 `wrong_tracks`를 `74/94` (`F6-A 8, F3-A 1` 대비 9~94배)로 폭증시키고 smear를 2~3배 키운다. 반면 `A`는 진폭 손실(`20101212 -43%`)이 가장 크다.
5. **싱글톤(`|A_k|=1`)의 영향은?** `native_interval` 반경 클리핑에서는 보간 경계 월경으로 `F4-B` 13,693셀(평균)의 순수 싱글톤 오탐이 발생하며, `native_plus_samples`는 이를 `0`으로 제거하지만 반경 5·10분할에서 고속 CME가 소실된다.
6. **반경 경계/시간 방향/겹침/정규화 민감도는?** 반경 `+0.5` 오프셋 시 `-19%~-22%` 변동; `temporal_backward`가 `oldest_first`보다 정적 누설 억제 우위; 구간별 `D_k` 정규화는 정적 누설 `+60%` 악화.
7. **`20, 0, 0, 0, 0` 정적 대조군에서 누설하는가?** 아니오 (`0.00` 전 모드 완전 억제). 분할은 동일 묶음 내 시간 창에서 Maximum Static을 유지하므로 Naive Temporal Median의 치명적 누설을 피한다.
8. **`10 → 50` 상승 계단·교대 정적·단일 글린트 대조 결과는?** 단일 글린트(`25.0`)는 15모드 모두 `0.00`. `10→50` 및 교대 정적의 `t=0 (c=0.5)` 누설은 `F0`와 시간 분할이 동일하고(`384/665`), 반경 분할은 `224/388`로 약간 작았다.
9. **순차 CME (A+B) 96개 Sweep에서 `CME-A`를 실제로 보존하는가?** `RD B/A=4 same_pa`에서 추적 커버리지(`0.140 → 0.246 F5-A`)는 올렸으나, 96개 전체 평균 `cme_a_ret`은 모든 분할 모드가 `F0 (29,122)`보다 낮다(`F3-B 20,278`, `F6-B 21,986`).
10. **두꺼운 반경 CME (`σ_r = 1..16 px`)가 소실되는가?** 크게 약화된다. `σ_r = 16 px` moving CME에서 `F0 11,030` 대비 `F5-B 1,158 (-89%)`, `F6-B 2,128 (-81%)`, `F3-B 3,118 (-72%)`.
11. **고속(`900–1100 km/s`) 및 단기 지지(`N_valid=2,3`)에서 안정적인가?** `F3-B`는 반경 구간 폭(`20.1 px`) 초과로 `-80%~-95%` 붕괴하고, `F6-A/B`는 `78%~84%`를 유지한다.
12. **`2010-12-12` `main_cme`를 해치지 않고 `upper_left`만 복원하는가?** 아니다. Pair 038에서 `main_cme`가 `F3-B -31%`, `F6-A -36%`, `F6-B -16%` 감소하며 target-day 전체로는 `-26%~-46%` 감소한다.
13. **`Pair 038–041` Gaussian `σ` 확장을 유도하는가?** 그렇다 (`6.82° → 11.95°–12.35°`). 그러나 Pair 40–41 `ul_Q`가 `F0` 대비 `-45%~-57%` 낮아 트랙이 `F3-B (P41 중단)` 또는 `F6-A/B (P39 중단)`에서 끊긴다.
14. **속도 선택 변경이 개선의 원인인가?** `F0` 속도 고정 대비 `opt` 전환은 절반 미만의 부분 회복만 일으키며, 핵심 손실은 분할 자체에 있다.
15. **3개 날짜 전체(`20101212`, `20240503`, `20240510`)에서 일반화되는가?** `20240503`에서만 `F3-B (cont/birth 1.18)`·`F6-A (1.43)`가 `F0 (0.89)`보다 continuation 비율이 높았을 뿐, 3일 총합 RET·연속성(`20101212`, `20240510`) 모두 `F0` 및 `D40-E E3/E5`에 미달한다.
16. **D40-E `E3/E5`, `D40-D D2`, `D40-B S2` 대비 우위인가?** 아니다. `D40-E E3/E5`는 Pair 038 복원(`704/680 > 470–508`)과 `main_cme` 보존(`9446 > 5313–6958`), 3개 날짜 총 RET(`279k/91k/248k`), 20240503 추적 연속성(`E5 2.00`) 모두 Segmented Static보다 우수하다.
17. **왜 알고리즘은 단순화되었는데 과학적으로 실패(한계 노출)했는가?** Global `F0`의 핵심 강점은 긴 시간-반경 경로(`Δr`)가 만들어내는 정적 최대값과의 분리 레버암이다. 참신성 조건 없이 일률 분할하면 간섭이 없는 정상 CME 구간까지 레버암이 쪼개져 자기 자신을 정적 차감으로 깎아내리기 때문이다.
18. **향후 연구(D40 시리즈) 방향은?** 전면 구간 분할 대신 `D40-E E3/E5`처럼 **기존 긴 Global Static 레버암을 비간섭 구간에서 온전히 유지**하되, 간섭/다중구조가 감지되는 국소 구간에만 선택적 처리를 적용하는 하이브리드(또는 D40-E 기준선 유지)가 타당하다.
