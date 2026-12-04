# RET-D40-D | 지지 표본 수 기반 국소 개시 완화 (Support-Gated Local Onset Preservation) 기술 보고서

## 1. 핵심 요약 (Executive Conclusion)

**RET-D40-D**는 `D40-C`의 `C2-S`(`D1`)가 2010-12-12 Pair 038 상단 좌측 CME를 성공적으로 복원하면서도 **단일 표본(`N_valid == 1`) RET, 정지 영역 누출, 일시적 아티팩트 누출, 반복 국소 완화, 순차 A/B 병합**을 증가시킨 문제를 해결하기 위해, 기존 Maximum Static 추정기(`B0`)·국소 신규도(`η`)·선형 완화(`c_rel = 1 - 0.5η`)·전처리·F3 가우시안 피팅·O2 소유권·C2/S2 추적을 일절 변경하지 않은 채 **적용 시점(`argmax_v` 직전)에서의 가설별 유효 표본 수(`N_valid`) 게이팅** 효과만을 고립 검증하였다.

* **핵심 작동 확인 (`D2: N_valid >= 2` vs `D3: N_valid >= 3`)**:
  * **Pair 038 문제 위치 (`PA 51°, R=47.125 px`)**에서 `D0`가 `v=300 km/s` (`N_valid=4, N_signal=3.73`)를 `-1.1165`로 억압하던 것을 `D1`·**`D2`·`D3` 모두 `+4.0801`**로 동일하게 복원하였다.
  * **Pair 038 `focused_box` (`PA 40°–60°, R=40–60 px`)**에서 `D1`(`757.39`) 대비 **`D2`는 `98.94%` (`749.37`)를 보존**하고 Pair 039에서도 `99.45%` (`711.57 / 715.51`)를 보존한 반면, `D3`는 `89.76%` (`679.83`)로 낮아지고 Pair 038에서 2-표본 전이 브리지가 탈락해 가우시안이 `k=3`으로 분할(`T10 σ=7.27°` 축소, 미확정 잔여 `P0 cpa=85.74°`)되었다.
* **정밀도 개선 (단일 표본 차단 및 세그먼트 시작 예외 보존)**:
  * 3개 관측일(`339` 관측 `full_history`, `119` 관측 `target_day`) 전체에서 `D2`·`D3`는 **일반(ordinary) 관측의 `N_valid == 1` RET를 `100.0%` 제거** (`D1`: `48,477.73` `full_history` / `23,828.82` `target_day` → `D2`/`D3`: `0.00`, `D0`와 동일)하면서도, **원래 세그먼트 시작(`first=True`) 절반-Static 예외는 정확히 `0.00` 오차로 보존**(`48,063.50` / `19,748.27`)하였다.
  * `d40b_end_to_end` 20개 합성 제어에서 **`D2`는 `D1`의 CME 복원량(`479,283.62` vs `479,284.01`, `99.9999%`)을 사실상 전부 유지하면서 `artifact_leakage`를 `-36.9%` (`2,587.87 → 1,633.88`) 줄였고**, 표적 제어 `d40d_artifact_1frame_1valid`에서 단일 표본 누출(`2,570.73 → 0.000093`)을 완전히 차단했으며, `d40d_cme_2supported`에서 `D1`이 얻은 CME RET(`1,949.25`)를 `D2`가 `100%` 보존한 반면 `D3`는 `D0` 수준(`1,126.60`)으로 붕괴하였다.
* **구조적 한계와 `D4`의 효용**:
  * **정지 누출·반복 완화 한계**: 정지 코로나 스트리머와 단계적 상승은 자체 궤적상 `v_opt`가 여러 프레임 유효 표본(`N_valid >= 2`)을 갖기 때문에, `D2`의 3일 `target_day` `stationary_control_ret` 감소는 `D1` 대비 `-1.03%` (`173,777.68 → 171,994.48`), `D3`는 `-4.83%` (`165,381.89`)에 그쳤다(`D0 = 147,258.84`).
  * **순차 A/B 병합 한계**: 동일 PA 96-시나리오 합성 스윕(`end_to_end_RD`)에서 `D2`는 `true_event_coverage = 0.93125`를 유지하고 `b_ret_initial`을 `401.12 → 133.44` (`-66.7%`)로 줄였으나, **`ab_same_track_merge = 0.5375`** (`D1`과 동일, `D0 = 0.3375`)로 병합을 해소하지 못하였다.
  * **`N_valid` vs `N_signal`**: 3개 관측일 전체 `N_valid >= 2` 셀의 **`14.90%` (`full_history D2`)가 `N_signal < 1.5`**로 여전히 단일 기여 샘플 지배 상태였다.
  * **`D4` (권위 상태=`D2` + 비권위 `N_valid == 1` `E_onset`)**: `D2`의 피팅·소유권·추적 결정을 `100%` 변경 없이 보존하면서, `250,789`개(총 질량 `60,839.89`) `E_onset` 후보 중 **총 질량의 `47.84%` (`29,104.15`)가 이후 추적되는 외향 운동(`outward_motion_and_track`)으로, `19.41%`가 비추적 외향 운동으로 발전**함을 보였다(나머지 `57.85%` 픽셀 / `32.76%` 질량은 1프레임 소멸 또는 정지 영역).
* **최종 권고**: **Authoritative 과학 기준선으로는 `D0` (`Original Maximum Static`)를 유지**하고, **`D2`와 `D4` 분리 아키텍처를 가장 방어 가능한 정밀도 우선 연구 후보로 보존**한다.

---

## 2. D40-C 보존 확인 (D40-C Preservation)

구현 시작 전 `D40-C` 산출물과 체크포인트의 무결성을 독립 검증하고 로컬 보존을 완료하였다.

* 작업 트리/브랜치: `/home/aababc/stereo_cor2_ret`, 브랜치 `experiment/ret`
* 보호된 `main`: `/home/aababc/stereo_cor2_clean` (`HEAD = 91dc8df242f4e88c6c114acc287bc9d399324477`, working tree clean, 변경 0건)
* 선행 검증 태그 및 커밋 SHA:
  * `ret-d40-verified`: `ce31e3190fe7042b93021af6a25f190f76a2e90b`
  * `ret-d40a-verified`: `e9373676ab319cf3c0c9948bf55dcfb2f391276f`
  * `ret-d40b-verified`: `07bab415b1b5dcd05e5f4963431c94928e9bda30`
  * **`ret-d40c-verified`**: **`d1193a17344338847e1fa9beceda5eb90bc8301a`** (원격 push 없음, 기존 태그 이동 없음)
* `D40-C` 사전 검증 기록: 회귀 테스트 `235 passed`, 339-관측 `C0` parity `0.0`, 87-행 causality `True`, `source.sha256` 및 `1,287`개 아티팩트(`artifacts.sha256`) SHA-256 `OK`.
* Canonical 렌더러 SHA-256 일치 확인:
  * `cme_pipeline/rd_diagnostics.py`: `2ec2e4b072f37338896a7efae14882eedd65b336abfb54d1c6f937c7f5325605`
  * `cme_pipeline/detection_diagnostics.py`: `916cedc2ac50140fcd18e145e8f08992b92cdf80b85fe86c9cdbc7ba02a8d536`

---

## 3. 속도 그리드 불일치 해소 (Velocity-Grid Discrepancy Resolution)

`D40C_REPORT.md` 3장 일부에 `20–1600 km/s (80개)`로 오기된 보고 문구와 실제 코드·아카이브 간 불일치를 [velocity_grid_audit.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40d_support_gated_onset/v01/velocity_grid_audit.csv)로 감사하였다.

| 단계 (Stage) | 실제 소스 | 채널 수 | 범위 / 간격 | 아카이브 일치 | 비고 |
|---|---|---:|---|---|---|
| `RET_evidence_D22_D23_D40B_D40C_D40D` | `run_d22_online_ret.py:VELOCITY` | **100** | `20.0–2000.0 km/s` (`20.0`) | `True` | `D40-C C0..C3-B` 실제 저장 `evidence.npz`와 완전 일치 |
| `Global_tracking_ridge_D31` | `d40d_pipeline.py:discovery(..., VELOCITY)` | **100** | `20.0–2000.0 km/s` (`20.0`) | `True` | `0` 및 `-VELOCITY` 포함 탐색 |
| `Persistent_model_refinement_D33_D34` | `d40d_pipeline.py:Competition(..., VELOCITY)` | **100** | `20.0–2000.0 km/s` (`20.0`) | `True` | D33–D34 고정 100채널 리파인 |
| `Plotting_only_subset_D31_review` | `d31_review.py:247` | 6 | `(20, 100, 240, 400, 800, 1600)` | `False` | 시각화 전용 서브셋이며 과학 연산 미사용 |

**결론**: 과학 파이프라인의 RET 증거 산출과 추적 전 단계는 일관되게 **100채널 `20–2000 km/s` (`20 km/s` 간격)**을 사용하였으며, `D40C_REPORT.md`의 `20–1600 / 80` 표기는 단순 문서 오기였다. `D40-D` 역시 동일한 100채널 `20–2000 km/s`를 사용한다.

---

## 4. 합성 시나리오 매니페스트 감사 (Synthetic Scenario Manifest Audit)

`D40-C` 보고서상 `96` vs `192` 표기 불일치를 해소하고 [synthetic_manifest_audit.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40d_support_gated_onset/v01/synthetic_manifest_audit.csv)에 **140개 전 시나리오**의 입력·정답 SHA-256 지문을 기록하였다.

1. **순차 CME A+B 스윕 (정확히 96개)**:
   * `b_over_a ∈ {0.5, 1.0, 2.0, 4.0}` (4) × `onset_sep ∈ {1, 2, 3, 4}` (4) × 다음 6개 조합:
     * `same_400_400` (`400/400 km/s`) × `{same_pa, partial_pa}` × `end_to_end_RD` (2)
     * `fast_b_360_720` (`360/720 km/s`) × `{same_pa, partial_pa}` × `end_to_end_RD` (2)
     * `slow_b_600_300` (`600/300 km/s`) × `same_pa` × `end_to_end_RD` (1)
     * `same_400_400` (`400/400 km/s`) × `same_pa` × `idealized_positive` (1)
   * 합계: `4 × 4 × 6 = 96`개. (`192`는 초기 설계 초안 기준 추정치였으며 실제 실행 매니페스트는 96개임.)
2. **`D40-C` 재사용 제어 시나리오 (31개)**: `d40b_end_to_end` (20개), `d40c_extra` / `seq` 대표 (11개).
3. **`D40-D` 표적 시간 지지 제어 시나리오 (13개, Section 19)**: `d40d_artifact_1frame_1valid`, `d40d_artifact_1frame_3valid`, `d40d_artifact_2frame`, `d40d_stationary_intermittent`, `d40d_stationary_sudden_step`, `d40d_stationary_persistent_noise`, `d40d_cme_inner_emergence`, `d40d_cme_2supported`, `d40d_cme_3supported`, `d40d_cme_fast_fov_truncated`, `d40d_cme_outer_weak_tail_inner_hist`, `d40d_cme_1missing_obs`, `d40d_cme_unequal_cadence`.

---

## 5. 기준선 지표 일관성 검증 (Baseline Metric Consistency)

`D40-B S0`, `D40-C C0/C2-S`, `D40-D D0/D1` 사이의 합성 지표 차이를 대조하였다([synthetic_summary.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40d_support_gated_onset/v01/synthetic/synthetic_summary.csv)).

* **`D40-C` vs `D40-D` 완전 일치**: 공통 9종류(`d40b_end_to_end`, `d40b_idealized_positive`, `d40c_artifact`, `d40c_crossing`, `d40c_diffuse`, `d40c_smear`, `d40c_stationary`, `same_event_substructure`, `sequential_ab`)에서 `C0 == D0` 및 `C2-S == D1`이 `total_ret`(`769,466.45` / `980,170.18`), `true_cme_ret`(`406,361.81` / `479,284.01`), `stationary_leakage`, `artifact_leakage`, `wrong_tracks`, `fragmentation`까지 소수점 끝자리까지 정확히 일치하였다.
* **`D40-B S0` vs `D40-C C0`/`D40-D D0` 차이의 원인 재확인**: `d40b_end_to_end`에서 `total_ret`(`769,466.451527`)과 `true_cme_ret`(`406,361.811081`)은 동일하나, `D40-B`는 `stationary_leakage=18,517.04` (가중 `st & ~tc`)과 `fragmentation=0` (`missing_historical_samples` 프레임 4에서 `available=True` 전달)을 사용한 반면, `D40-C/D`는 `ev[stationary]` (`22,358.75`)와 `available=bool(pub.any())=False` (`fragmentation=1`)를 사용하였다. 실측 339개 관측에서는 차이가 `0`이다.

---

## 6. D0 및 D1 아카이브 동등성 검증 (Exact D0/D1 Parity)

[baseline_parity.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40d_support_gated_onset/v01/baseline_parity.csv)를 통해 3개 관측일 총 `339`개(`20101212`: `63`, `20240503`: `138`, `20240510`: `138`) 전 관측에 대해 `D0 == D40-C C0 (== D23 S0)` 및 `D1 == D40-C C2-S`를 검증하였다.

* `d0_c0_vel_mis = 0` (전 339 관측, 픽셀 오차 0건)
* `d0_c0_nv_mis = 0` (전 339 관측)
* `d1_c2s_vel_mis = 0` (전 339 관측)
* 최대 증거 점수 절대 오차(`d0_c0_ev_diff`, `d1_c2s_ev_diff`):
  * `20101212` (`63`관측) 및 `20240510` (`138`관측): **`0.0` (bit-exact)**
  * `20240503` (`138`관측): `i=118 (Pair 119)`에서 IEEE-754 float64 1-ULP 반올림 차이 **`7.105427357601002e-15`** (`≤ 1e-12`, 속도·유효표본 불일치 0건). (`d40d_static.py`가 D1-F와 동일한 `float32 alpha` 가중치 및 `float64` 내적을 사용해 `237s–872s` 고속 벡터화 연산으로 사실상 완벽한 수치 동등성을 확보하였다.)

---

## 7. 지지 표본 게이트 국소 완화 구현 (Support-Gating Implementation)

[d40d_static.py](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/d40d_static.py)의 `select_d40d_velocity_map`에 각 외향 속도 가설 $v \in [20, 2000]\text{ km/s}$의 점수 선택(`argmax_v`) 직전 단계에서 적용되는 가설별 계수 $c_m(\theta, r, v)$를 구현하였다.

* **세그먼트 시작(`is_first=True`)**: $c_m = 0.5$ (기존 `B2` 세그먼트 시작 예외를 전 모드 동일 적용).
* **일반 관측(`is_first=False`)**: 국소 신규도 $\eta(\theta, r) \in [0, 1]$ 기반 $c_{\mathrm{rel}} = 1 - 0.5\,\eta$에 대해
  $$S_m(v) = O(v) - c_m(v)\, B_0(v), \qquad E_m = \max\Big(0,\;\max_{v:\,N_{\mathrm{valid}}(v)>0} S_m(v)\Big)$$
  * **`D0`**: $c_0(v) = 1.0$ (무조건 전체 Static 차감)
  * **`D1` (`C2-S`)**: $c_1(v) = c_{\mathrm{rel}}$ ($N_{\mathrm{valid}} \ge 1$ 전체에 게이트 없이 완화)
  * **`D2`**: $c_2(v) = c_{\mathrm{rel}}$ if $N_{\mathrm{valid}}(v) \ge 2$ else $1.0$
  * **`D3`**: $c_3(v) = c_{\mathrm{rel}}$ if $N_{\mathrm{valid}}(v) \ge 3$ else $1.0$
  * **`D4`**: Authoritative 출력(RET, F3 가우시안, O2 소유권, C2/S2 추적)은 `D2`와 **완전히 동일**하며, 별도로 `compute_d4_onset_field`가 비권위적 $E_{\mathrm{onset}}(\theta, r)$만을 기록한다.
* **단조 순서 불변량 (Ordinary Observations)**: 모든 유효 픽셀에서 $0 \le E_{\mathrm{D0}} \le E_{\mathrm{D3}} \le E_{\mathrm{D2}} \le E_{\mathrm{D1}}$가 339개 전 관측에서 성립하였다.

---

## 8. $N_{\mathrm{valid}}$ 대 $N_{\mathrm{signal}}$ 구분 (Distinction Between Geometric and Signal Support)

한 궤적에 속한 시간 표본 $t_j$의 감쇠 가중치 $w_j$와 강도 $I_j$에 대해 기여량 $a_j = w_j I_j$를 정의할 때, 기하학적 유효 표본 수 $N_{\mathrm{valid}}$와 별도로 **참여율(participation ratio)**
$$N_{\mathrm{signal}} = \frac{(\sum_j a_j)^2}{\sum_j a_j^2}, \qquad \mathrm{lfrac} = \frac{\max_j a_j}{\sum_j a_j}, \qquad \mathrm{cfrac} = \frac{a_{\mathrm{cur}}}{\sum_j a_j}$$
을 [evidence_participation_audit.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40d_support_gated_onset/v01/evidence_participation_audit.csv)로 집계하였다(단, **게이팅에는 미사용**, Section 41 준수).

* 3개 관측일 전체 `N_valid >= 2` 양성 셀(`all_pos` 중 `nv_2 + nv_3plus`)에서:
  * `full_history`: **`N_signal < 1.5` 비율**이 `D0 14.28%`, `D1 14.46%`, **`D2 14.90%`**, `D3 14.26%`; **최대 단일 기여 $\mathrm{lfrac} > 0.70$ 비율**이 `21.22%–22.06%`에 달하였다.
  * `target_day`: `N_signal < 1.5` 비율이 `D0 14.03%`, `D1 14.32%`, **`D2 14.88%`**, `D3 13.91%`.
  * 특히 `N_valid == 2` 구간만 분리하면 `20240503 target_day D2 nv_2`에서 **`62.45%`가 `N_signal < 1.5`**, `75.22%`가 `lfrac > 0.70`이었으며(`20101212`: `38.71%` / `55.66%`, `20240510`: `35.88%` / `54.52%`), 이는 2개의 기하학적 유효 표본이 있더라도 실질적으로는 **1개 프레임의 밝은 신호가 지배하는 궤적이 매우 빈번함**을 수치로 입증한다.
* 표적 합성 제어 `d40d_artifact_1frame_3valid`(반경 56 px에 1프레임 아티팩트를 두고 이전 프레임은 배경/0)에서 **`N_valid >= 3`임에도 `N_pos=1, N_signal=1.0`**으로 `D3`까지 `artifact_leakage = 653.00`이 통과하였다(`D0 = 36.87`, `D1 = 899.44`, `D2 = 760.99`).

---

## 9. Pair 038 대표 위치 속도-지지 정밀 분석 (PA 51°, R=47.125 px)

![Pair 038 Velocity Support Gating](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40d_support_gated_onset/v01/20101212/figures/Pair038_velocity_support_gating.png)

[hypothesis_support_audit.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40d_support_gated_onset/v01/hypothesis_support_audit.csv)에 기록된 `2010-12-12 Pair 038, PA 51°, R=47.125 native px` (`cur_sample = 6.8499`, `η = 0.77070`, `c_rel = 0.61465`)의 100개 속도 가설 분석 결과는 다음과 같다.

| 속도 구간 (km/s) | $N_{\mathrm{valid}}$ | $N_{\mathrm{eff}}$ | $N_{\mathrm{signal}}$ | $\mathrm{cur\_frac}$ | $O(v)$ | $B_0(v)$ | $\rho_{\mathrm{opt}}$ | $S_{\mathrm{D0}}$ | $S_{\mathrm{D1}}$ | $S_{\mathrm{D2}}$ | $S_{\mathrm{D3}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `20–120` | 6 | 5.56 | 1.69–2.05 | 0.746–0.613 | 3.89–4.74 | 4.29–6.68 | 45.0–34.5 | `-0.39..-1.94` | `+1.26..+0.63` | `+1.26..+0.63` | `+1.26..+0.63` |
| `140–280` | 4–5 | 3.87–4.74 | 2.25–3.92 | 0.565–0.283 | 5.14–11.12 | 8.87–12.37 | 32.3–29.0 | `-3.72..-1.25` | `-0.31..+3.52` | `-0.31..+3.52` | `-0.31..+3.52` |
| **`300` (우승)** | **4** | **3.867** | **3.728** | **0.2816** | **12.369** | **13.485** | **29.035** | **`-1.1165`** | **`+4.0801`** | **`+4.0801`** | **`+4.0801`** |
| `320–380` | 4 | 3.867 | 3.62–3.16 | 0.286–0.338 | 12.20–10.30 | 13.485 | 29.035 | `-1.29..-3.19` | `+3.91..+2.01` | `+3.91..+2.01` | `+3.91..+2.01` |
| `400–580` | 3 | 2.946 | 2.74–2.47 | 0.385–0.537 | 10.36–7.43 | 13.03–13.37 | 30.2–29.0 | `-2.66..-5.93` | `+2.36..-0.78` | `+2.36..-0.78` | `+2.36..-0.78` |
| `600` (2-표본 피크) | 2 | 1.986 | 1.570 | 0.7615 | 6.382 | 6.772 | 44.110 | `-0.3895` | `+2.2201` | `+2.2201` | **`-0.3895`** |
| `1200–2000` | 1 | 1.000 | 1.000 | 1.0000 | 6.850 | 6.850 | 47.125 | **`0.0` (D0 우승)** | **`+2.6396`** | **`0.0`** | **`0.0`** |

* **`300 km/s` 궤적의 실제 표본 구성**: 6-프레임 윈도우 내 유효 4개 샘플이 `[null, null, 5.6010, 8.7629, 9.2115, 6.8499]`, 시간 가중 기여분이 `[null, null, 3.3972, 6.2789, 7.7974, 6.8499]`로 **현재 프레임 단독 기여는 `28.16%`에 불과하며 최근 4프레임이 균등하게 참여(`N_signal = 3.728`)하는 진짜 다표본 CME 궤적**이다.
* 내측 반경 $\rho_{\mathrm{opt}}=29.035\text{ px}$의 강력한 후속 구조 때문에 $B_0(300)=13.485 > O(300)=12.369$가 되어 `D0`에서는 `-1.1165`로 억압되었고(대신 $S=0$인 $v \ge 1200$이 타이로 선택됨), `c_rel=0.61465` 완화가 `N_valid=4`에서도 허용된 **`D1`·`D2`·`D3` 모두 `300 km/s (+4.0801)`를 정확히 우승**시켰다.

---

## 10. 표적 ROI 복원 비교 (Focused ROI Restoration)

![Pair 038 Support-Gated RET](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40d_support_gated_onset/v01/20101212/figures/Pair038_support_gated_ret.png)

[roi_evidence_comparison.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40d_support_gated_onset/v01/roi_evidence_comparison.csv)에서 `2010-12-12 Pair 038–041` 주요 ROI 총 RET를 비교하였다.

| Pair | ROI | `D0` | `D1 (C2-S)` | `D2 (N>=2)` | `D2/D1` | `D3 (N>=3)` | `D3/D1` | `D2` vs `D3` 차이 원인 |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 38 | `focused_box` | 209.70 | 757.39 | **749.37** | **98.94%** | 679.83 | 89.76% | 2-표본 브리지 손실 (`69.54`) |
| 39 | `focused_box` | 461.63 | 715.51 | **711.57** | **99.45%** | 677.60 | 94.70% | 2-표본 구간(`33.97`) 탈락 |
| 40 | `focused_box` | 1,424.69 | 1,587.80 | **1,587.80** | **100.00%** | 1,580.49 | 99.54% | 대부분 `N_valid>=3` |
| 41 | `focused_box` | 1,864.92 | 2,031.06 | **2,031.06** | **100.00%** | 2,031.06 | 100.00% | 전부 `N_valid>=3` |
| 38 | `upper_left` | 2,722.49 | 4,235.52 | **4,217.93** | **99.58%** | 4,079.76 | 96.32% | 단표본 제거(`17.59`) vs 2표본(`138.17`) |
| 39 | `upper_left` | 4,120.95 | 5,489.79 | **5,481.70** | **99.85%** | 5,333.74 | 97.16% | 2표본(`147.96`) 탈락 |
| 38 | `south_quiet_control` | 69.70 | 110.48 | **109.69** | 99.29% | 109.41 | 99.04% | — |
| 39 | `south_quiet_control` | 34.83 | 135.71 | **109.14** | 80.42% | 103.82 | 76.50% | 단표본 노이즈(`26.57`) 차단 |
| 40 | `south_quiet_control` | 43.83 | 256.64 | **189.29** | 73.76% | 169.71 | 66.13% | 단표본 노이즈(`67.35`) 차단 |

* **속도 재최적화(`reoptimized`) vs `D0` 속도 고정(`frozen_d0_vel`)**: Pair 038 `focused_box`에서 `v_onset_increment_ret`는 `reoptimized` 시 `D1=547.69`, **`D2=539.67`**, `D3=470.13`이나, `frozen_d0_vel`로 고정하면 **`D1=416.04`, `D2=257.19`, `D3=201.16`**으로 급감한다. 즉 **`D2` 복원의 `52.3%` (`282.48 / 539.67`)는 `argmax_v` 직전에 완화를 적용해 `D0`의 오선택(high-velocity/1-sample tie)으로부터 다표본 CME 속도를 재발견했기에 가능했다.**

---

## 11. 단일 표본 누출 및 세그먼트 시작 예외 보존 (Single-Sample Leakage)

[real_data_metrics.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40d_support_gated_onset/v01/real_data_metrics.csv)에서 전 관측일의 `N_valid == 1` RET를 `segment_start (first=True)`와 `ordinary (first=False)`로 분해하였다.

| 범위 (3일 합계) | 항목 | `D0` | `D1` | `D2` | `D3` |
|---|---|---:|---:|---:|---:|
| `full_history` (`339`관측) | `single_sample_ret` | 48,063.61 | 96,541.36 | **48,063.60** | 48,063.61 |
| `full_history` (`339`관측) | `single_sample_seg_start_ret` | 48,063.50 | 48,063.50 | **48,063.50** | 48,063.50 |
| `full_history` (`339`관측) | `single_sample_ordinary_ret` | **0.00** | **48,477.73** | **0.00** | **0.00** |
| `target_day` (`119`관측) | `single_sample_ret` | 19,748.31 | 43,577.14 | **19,748.31** | 19,748.31 |
| `target_day` (`119`관측) | `single_sample_seg_start_ret` | 19,748.27 | 19,748.27 | **19,748.27** | 19,748.27 |
| `target_day` (`119`관측) | `single_sample_ordinary_ret` | **0.00** | **23,828.82** | **0.00** | **0.00** |

* **`D2`와 `D3`는 일반 관측의 단일 표본 추가 RET(`48,477.73` / `23,828.82`)를 `100.00%` 제거하여 `D0`와 완벽히 동등한 수준으로 환원**하면서, 동시에 **기존 `B2` 세그먼트 시작(`first=True`) 예외는 1원도 훼손 없이 그대로 유지**하였다.
* Pair 040 `south_quiet_control`에서 `D1`이 만든 단일 표본 `ret_n1 = 160.87`은 `D2`에서 `2.15e-6`으로 소멸하였다.

---

## 12. 다표본 복원 성과 (Multi-Sample Restoration)

![Pair 038 Participation](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40d_support_gated_onset/v01/20101212/figures/Pair038_evidence_participation.png)

* **3일 `target_day` `total_ret` 대비 `D0` 순증가(`v_onset_increment_ret`)**:
  * `D1`: `+128,182.60` (이 중 `23,828.82` = `18.59%`가 일반 관측 단일 표본)
  * **`D2`**: **`+115,785.30`** (`D1` 총 증가의 `90.33%`, 다표본 증가만 보면 `D2`의 다표본 RET `618,893.6`이 `D1` `607,462.0`보다 오히려 `+11,431.6` 크다 — 일부 경계 픽셀이 `N_valid=1`에서 탈락하며 `N_valid>=2` 차선 속도로 자연 이동)
  * **`D3`**: `+89,905.21` (`D1`의 `70.14%`, `nv_2` 증가분 완전 상실)
* **다표본 표적 합성 테스트 (`d40d_cme_*`)**:
  * `d40d_cme_2supported` (`2개` 프레임만 유효한 초기 CME): `D0 = 1,126.60`, `D1 = 1,949.25`, **`D2 = 1,949.25` (100% 복원)**, **`D3 = 1,126.60` (복원 전무)**.
  * `d40d_cme_3supported`: `D0 = 3,492.36`, `D1 = 4,974.01`, **`D2 = 4,974.01`**, `D3 = 4,169.07`.
  * `d40d_cme_fast_fov_truncated`: `D0 = 14,467.81`, `D1 = 22,177.54`, **`D2 = 21,213.98` (95.66%)**, `D3 = 18,804.89` (84.79%).
  * `d40d_cme_outer_weak_tail_inner_hist` 및 `d40d_cme_unequal_cadence`: `D2`가 `D1`의 **`true_cme_ret`를 `100.00%` 보존** (`37,383.40` 및 `43,435.21`).

---

## 13. 정지 영역 및 일시적 아티팩트 누출 분석 (Stationary & Transient Artifact Leakage)

1. **실측 정지 대조 영역 (`west_streamer_control`, `south_quiet_control`, `northwest_control`)**:
   * 3일 `target_day` 합계 `stationary_control_ret`: `D0 = 147,258.84`, `D1 = 173,777.68 (+26,518.84)`, **`D2 = 171,994.48 (+24,735.63, D1 증가분 대비 -6.7%)`**, **`D3 = 165,381.89 (+18,123.04, -31.7%)`**.
   * 정지 대조 영역 증가분의 상당 부분은 `N_valid >= 2` 궤적이 지배하기 때문에(`20240510` `target_day`는 `D0=104,073.88`, `D1=117,294.11`, `D2=116,963.28`, `D3=113,148.88`), 지지 표본 게이팅만으로는 정지 구조 내 2~3표본 이상 완화 누출을 근본 차단할 수 없다.
2. **`20240503` 일시적 아티팩트 섹터 (`target_day PA 190°–250°`)**:
   * `total RET`: `D0 = 4,908.78`, `D1 = 5,951.38`, **`D2 = 5,721.10`**, `D3 = 5,500.31`; 이 중 `n1`은 `D1 = 992.56 → D2/D3 = 570.10` (`D0` Pair 120 QC 후 세그먼트 시작과 정확 일치).
3. **합성 정지 및 아티팩트 제어 (`140` 시나리오)**:
   * `d40b_end_to_end` `artifact_leakage`: `D1 = 2,587.87 →` **`D2 = 1,633.88 (-36.9%)`** `→ D3 = 1,418.35 (-45.2%)` (`D0 = 135.32`).
   * `d40d_artifact_1frame_1valid`: `single_sample_ret`가 `D1 2,570.73 →` **`D2 0.000093`**으로 완벽 제거.
   * `d40d_artifact_2frame`: `artifact_leakage`가 `D1 1,130.00 →` **`D2 776.78 (-31.3%)`** `→ D3 650.12 (-42.5%)`.
   * `d40d_stationary_intermittent`: `stationary_leakage`가 `D1 1,868.63 → D2 1,480.61 (-20.8%) →` **`D3 328.21` (`D0=327.99` 수준)**.
   * `d40c_smear`: `D1 2,148.83 → D2 1,188.44 (-44.7%) → D3 992.82 (-53.8%)`, 반면 false birth(`1`)는 `D3=0`에서만 제거되고 `D2=1`은 잔존.

---

## 14. 반복적 국소 완화 감사 (Repeated Local Relaxation)

[repeated_relaxation_audit.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40d_support_gated_onset/v01/repeated_relaxation_audit.csv)의 4단계(`raw_novelty`, `winning_hyp_relaxed`, `actual_score_increase`, `positive_ret_increment`) 집계 중 `actual_score_increase`의 3일 합계는 다음과 같다.

| 범위 | 영역 | 지표 | `D1` | `D2` | `D3` | `D2` vs `D1` |
|---|---|---|---:|---:|---:|---:|
| `target_day` | `all_valid` | `active_cell_frames` | 577,950 | **539,314** | 434,714 | **-6.69%** |
| `target_day` | `all_valid` | `max_consecutive_streak` | 14 | **9** | 8 | **-5 frames (-35.7%)** |
| `target_day` | `all_valid` | `increment_mass_on_active` | 128,182.59 | **115,785.30** | 89,905.21 | **-9.67%** |
| `target_day` | `stationary_controls` | `active_cell_frames` | 231,617 | **218,538** | 174,530 | **-5.65%** |
| `full_history` | `stationary_controls` | `active_cell_frames` | 594,454 | **560,677** | 456,090 | **-5.68%** |
| `full_history` | `stationary_controls` | `max_repeats` / `streak` | 29 / 17 | **29 / 17** | 27 / 17 | 동일/거의 동일 |

**핵심 발견**: `D2`는 `target_day` 전체의 최대 연속 완화 길이를 `14 → 9`프레임으로 낮추고 활성 셀-프레임을 줄였지만, **정지 대조 구역(`stationary_controls`)에서는 `full_history` 기준 최대 `29`회 반복(`D1/D2`), 연속 `17`프레임(`D1/D2/D3`) 완화가 그대로 남았다**. 즉 `N_valid` 게이팅만으로는 정지 구조 위에서 반복적으로 `η > 0`이 재발화되는 문제를 차단하지 못한다.

---

## 15. 순차 CME A/B 합성 스윕 결과 (Sequential CME A/B Results)

![Sequential CME Sweep](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40d_support_gated_onset/v01/synthetic/figures/sequential_cme_sweep_summary.png)

[sequential_cme_sweep.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40d_support_gated_onset/v01/synthetic/sequential_cme_sweep.csv) 96개 시나리오 중 80개 `end_to_end_RD` 평균 및 16개 `idealized_positive` 평균:

| 입력 유형 | 모드 | `cme_a_ret` | `a_ret_at_b` | `a_ret_after_b` | `b_ret_initial` | `b_ret_later` | `true_event_cov` | `ab_merge` | `wrong_tracks` | `frag` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `end_to_end_RD` | `D0` | 32,605.83 | 2,808.53 | 24,058.03 | **0.11** | 23,119.79 | 0.86875 | **0.3375** | 0.3500 | 0.2500 |
| `end_to_end_RD` | `D1` | 39,805.37 | 3,710.11 | 28,766.32 | 401.12 | 25,596.11 | **0.93125** | 0.5375 | 0.3625 | 0.2375 |
| `end_to_end_RD` | **`D2`** | **39,805.37** | **3,710.11** | **28,766.32** | **133.44** | 25,596.11 | **0.93125** | **0.5375** | 0.3625 | **0.2250** |
| `end_to_end_RD` | `D3` | 38,440.34 | 3,424.98 | 28,601.78 | 80.24 | 25,407.99 | 0.91250 | 0.5375 | 0.3750 | 0.2625 |
| `idealized_positive` | `D0` | 11,702.60 | 994.14 | 9,141.91 | 0.00 | 20,218.04 | 0.93750 | 0.2500 | 0.0000 | 0.2500 |
| `idealized_positive` | **`D2`** | **17,599.11** | **1,326.68** | **14,159.01** | **132.23** | 22,248.95 | 0.93750 | 0.3125 | 0.1875 | 0.2500 |
| `idealized_positive` | `D3` | 16,583.71 | 1,226.78 | 13,542.41 | 77.37 | 21,924.35 | 0.93750 | 0.3125 | 0.1250 | 0.2500 |

* **CME A 보존과 CME B 초기 개시 억제**: **`D2`는 96개 시나리오 전체에서 `D1`의 CME A RET(`39,805.37`)와 `true_event_coverage` (`0.93125`, `D0 0.86875` 대비 향상, 특히 `B/A=4`에서도 `1.0` 유지)를 100% 보존**하면서, CME B가 처음 등장하는 프레임의 `b_ret_initial`만 `401.12 → 133.44` (`-66.7%`)로 낮추었다. `D3`는 A 복원량도 줄고(`38,440.34`) `B/A=4` 커버리지도 `0.875`로 떨어졌다.
* **병합(`ab_same_track_merge`)**: `D1`·`D2`·`D3` 모두 `end_to_end_RD`에서 **`0.5375`** (`same_pa` high `B/A`에서의 `PA` 가우시안 중복 병합)로 `D0`(`0.3375`) 대비 병합 증가를 해결하지 못하였다. 즉 **다표본 지지 게이팅은 `CME A` 보존과 `CME B` 1-프레임 개시 억제에는 효과적이나, F3 각도 병합 자체는 완화하지 못한다**.

---

## 16. 동일 이벤트 후행 밝은 코어 제어 결과 (Same-Event Trailing-Core Results)

`same_event_substructure` (단일 CME 후행 밝은 코어 포함 2건: `same_event_bright_trailing_core`, `same_event_two_substructures`) 합성 결과:
* `D0`: `total_ret = 149,853.85`, `true_cme_ret = 103,623.46`, `wrong_tracks = 1`, `true_event_coverage = 1.0`, `count_mae = 0.0`
* `D1`: `total_ret = 174,978.36`, **`true_cme_ret = 118,953.55`**, `single_sample_ret = 4,503.30`, **`wrong_tracks = 0`**, `true_event_coverage = 1.0`
* **`D2` (= `D4`)**: `total_ret = 174,971.92`, **`true_cme_ret = 118,953.55` (`D1`의 100.00% 보존)**, **`single_sample_ret = 4,482.58` (`D0`와 동일)**, **`wrong_tracks = 0`**, `true_event_coverage = 1.0`
* `D3`: `total_ret = 171,117.42`, `true_cme_ret = 116,329.30` (2-표본 전이 손실), `wrong_tracks = 0`, `true_event_coverage = 1.0`

애니메이션 [same_event_trailing_core/tracking.gif](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40d_support_gated_onset/v01/synthetic/animations/same_event_trailing_core/tracking.gif) 프레임 01–04에서도 `D2`가 `D1`의 선행-후행 2-lobe CME 형상을 1프레임 지연 없이 그대로 유지함을 확인하였다.

---

## 17. 가우시안 피팅 비교 (Gaussian Fitting Comparison)

![Pair 038 Gaussian Comparison](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40d_support_gated_onset/v01/20101212/figures/Pair038_gaussian_comparison.png)

[gaussian_comparison.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40d_support_gated_onset/v01/gaussian_comparison.csv)에 기록된 `Pair 038–041` 상단 좌측 가우시안 피팅(Slot 및 전체 `k_total`)은 `D2`와 `D3`의 결정적 차이를 드러낸다.

| Pair | 모드 | `k_total` | 상단 좌측 슬롯 | `track` / `state` | `cpa (°)` | `sigma (°)` | `FWHM (°)` | `owned_q` | `upper_left_q` | `focused_box_q` |
|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **38** | `D0` | 2 | 1 | `T6 / confirm` | 33.36 | 6.82 | 16.06 | 1,260.47 | 1,249.49 | 60.19 |
| **38** | `D1` | 2 | 1 | `T13 / confirm` | 36.61 | **11.96** | **28.17** | 2,325.52 | 2,244.66 | 463.49 |
| **38** | **`D2`** | **2** | 1 | `T12 / continue` | **36.44** | **11.73** | **27.61** | **2,288.02** | **2,215.79** | **445.88** |
| **38** | **`D3`** | **3 (분할)** | 1 (+P0) | `T10 / confirm` | 33.07 | **7.27 (축소)** | **17.13** | 1,700.25 | 1,674.31 | 159.56 |
| **39** | `D0` | 2 | 1 | `T6 / continue` | 36.08 | 10.23 | 24.09 | 2,410.96 | 2,366.85 | 285.27 |
| **39** | **`D2`** | 2 | 1 | `0 / pending` | 37.92 | **12.27** | **28.90** | 3,613.84 | 3,519.33 | 517.51 |
| **39** | `D3` | 2 | 1 | `T10 / continue` | 37.05 | 11.40 | 26.85 | 3,394.74 | 3,317.56 | 456.62 |
| **40** | `D0` | **3** | 1 | `T6 / continue` | 40.72 | 13.94 | 32.83 | 4,178.92 | 4,073.90 | 1,320.07 |
| **40** | **`D2`** | **2** | 0 | `0 / pending` | 42.18 | **14.74** | **34.72** | 5,478.08 | 5,326.75 | 1,398.73 |
| **41** | **`D2`** | 2 | 0 | `T13 / confirm` | 44.23 | **14.39** | **33.89** | 6,914.99 | 6,722.08 | 1,759.87 |

* **`D2`는 `D1`의 자연스러운 가우시안 폭 확장을 보존한다**: Pair 038에서 `D0 σ=6.82°` → `D1 σ=11.96°` → **`D2 σ=11.73°`** (`k=2`, `max_angular_overlap = 0.0165`), Pair 040에서도 `D0 k=3` 분할을 `k=2`로 통합하였다.
* **반면 `D3`는 Pair 038에서 가우시안 확장에 실패한다**: `D3`는 PA `50°–85°` 사이의 2-표본 브리지를 끊어 `cpa=85.74°`에 미확정 중개 가우시안(`P0`, `mass=4,547.52`, `max_angular_overlap=0.227`)을 추가 생성(`k=3`)하고 상단 좌측 슬롯(`T10`)을 `σ=7.27°`로 다시 좁혔다.

---

## 18. 가우시안 소유권 및 미설명 잔여 (Gaussian Ownership)

[roi_evidence_comparison.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40d_support_gated_onset/v01/roi_evidence_comparison.csv)에 집계된 `Pair 038–041` 상단 좌측(`upper_left` / `focused_box`) 소유권 귀속:

* **Pair 038 `focused_box`**:
  * `D0`: 확정 `T6` 귀속 `60.19` (`28.7%`), 미설명 `72.73` (`34.7%`), 미확정 `55.47`, 배경 `21.31`
  * **`D2`**: 확정 `T12` 귀속 **`445.88` (`59.5%`, `D0` 대비 `7.4배`)**, 미확정 `121.82` (`16.3%`), 배경 `35.20`, 미설명 `146.46` (`19.5%`)
  * `D3`: 확정 `T10` 귀속 **`159.56` (`23.5%`)**, 미확정 `P0`로 `352.02` (`51.8%`) 이탈!
* **Pair 038 `upper_left`**: `D2`는 `T12` 확정 소유 **`2,215.79`** (`D1 2,244.66`의 `98.7%`, `D0 1,249.49` 대비 `+77.3%`)를 확보한 반면, `D3`는 `1,674.31`로 감소하고 `unconfirmed_q = 1,858.53`이 급증하였다.

---

## 19. 전 일자 실측 추적 결과 (Full Real-Data Tracking)

![Pair 038 RD Contour Comparison](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40d_support_gated_onset/v01/20101212/figures/Pair038_rd_contour_comparison.png)

[real_data_metrics.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40d_support_gated_onset/v01/real_data_metrics.csv)의 3개 관측일 합계(및 `2010-12-12 Pair 036–046` 추적 계보)는 다음과 같다.

| 범위 (3일 합계) | 모드 | `confirmed_tracks` | `births` | `continuations` | `replacement_births` | `expiries` | `mean_gauss/obs` |
|---|---|---:|---:|---:|---:|---:|---:|
| `target_day` (119관측) | `D0` | 28 | 28 | 54 | 25 | 24 | 1.72 |
| `target_day` (119관측) | `D1` | 39 | 39 | 53 | 32 | 38 | 1.94 |
| `target_day` (119관측) | **`D2` (= `D4`)** | **38** | **38** | **56** | **32** | **37** | **1.92** |
| `target_day` (119관측) | `D3` | 37 | 37 | 53 | 31 | 36 | 1.91 |
| `full_history` (339관측) | `D0` | 91 | 91 | 134 | 80 | 84 | 1.73 |
| `full_history` (339관측) | `D1` | 113 | 113 | 139 | 89 | 108 | 1.89 |
| `full_history` (339관측) | **`D2` (= `D4`)** | **109** | **109** | **131** | **87** | **104** | **1.85** |
| `full_history` (339관측) | `D3` | 105 | 105 | 130 | 83 | 101 | 1.80 |

* **`2010-12-12` 상단 좌측 CME 추적 계보의 중요 관찰**:
  * `D2`는 `D0`/`D1`보다 1프레임 이른 **Pair 037에 `T12` (`support=3, v=200 km/s, σ=15.08°`)를 조기 확정**하고 Pair 038에서 연속(`continue`, `cpa=36.44°, σ=11.73°`) 유지하였다.
  * 그러나 Pair 039 (`cpa=37.92°` vs `D1` `37.98°`)에서 미세한 위치·폭 차이로 `T12` 연관이 끊겨 `pending` (`support=7→8`)으로 전환되었다가 **Pair 041에 `T13` (`support=3, v=380`)으로 재확정**되어 Pair 043–045 (`T13`, `v=360`)까지 이어졌다. 이는 단일 `D2`의 2-표본 게이트만으로는 가우시안-추적 연관의 미세 경계 진동을 완전히 없애지 못함을 보여준다.
  * 3일 전체 `synthetic_tracking_metrics.csv` (44개 비-스윕 합성 시나리오)에서도 `wrong_tracks`는 `D0 6 → D1 10 → D2 11 → D3 6`으로, **`D2`가 D1의 `d40c_smear`/`d40c_artifact`/`d40c_stationary` 오생성 트랙(`false_births = 1`)은 줄이지 못하였다**.

---

## 20. D4 분리 개시 증거 평가 (Separate D4 Onset Evidence)

![Pair 038 D4 Motion vs Onset](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40d_support_gated_onset/v01/20101212/figures/Pair038_motion_onset_separation.png)

* **Authoritative 상태 불변**: [d40d_pipeline.py](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/d40d_pipeline.py)와 [d40d_verify.py](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/d40d_verify.py)는 3개 관측일 `339`개 전 관측에서 **`D4 == D2` (RET, 가우시안, 소유권, C2/S2 트랙 결정·생애주기 `0.0` 오차)**임을 검증(`d4_equals_d2_authoritative: True`)하였다.
* **Pair 038–041 `E_onset` 크기 (`upper_left` / `focused_box`)**:
  * Pair 038 `focused_box`: `D2 RET = 749.37`, `D4 E_onset = 320.83` (`upper_left`: `4,217.93` vs `837.09`) — 내측 `R=28–34 px` 및 `focused_box` 외곽 신규 전선의 단일-표본 개시 신호를 가시화하면서도 추적기에는 혼입하지 않는다.
  * Pair 040 `south_quiet_control`: `D1`은 `ret_n1 = 160.87`을 직접 본선 RET에 섞었으나, `D4`는 `E_onset = 204.91`을 비권위 경고 레이어로 분리해 `D2` 본선(`ret_n1 = 2.15e-6`)을 오염시키지 않았다.

---

## 21. 사후 개시 추적 검증 (Retrospective Onset Outcomes)

[single_sample_onset_audit.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40d_support_gated_onset/v01/single_sample_onset_audit.csv)는 3개 관측일(`full_history`)에서 발생한 모든 $E_{\mathrm{onset}} > 0.01$ 단일 표본 개시 후보 **`250,789`개(총 질량 `60,839.89`)**를 이후 $+0.2\text{ h}\sim+6.0\text{ h}$ 창 내 외향 탐색 원뿔 및 `D2` 확정 트랙과 대조한 결과이다.

| 사후 결과 (`outcome`) | 후보 픽셀-프레임 | 비율 | `E_onset` 질량 | 질량 비중 | 개시 시점 `D2` 트랙 내 중복률 |
|---|---:|---:|---:|---:|---:|
| **`outward_motion_and_track`** (진짜 외향 운동 + 트랙 연결) | **52,582** | **20.97%** | **29,104.15** | **47.84%** | 28.89% |
| **`later_outward_motion_no_track`** (후속 다표본 외향 운동만 존재) | **53,114** | **21.18%** | **11,807.05** | **19.41%** | 6.39% |
| `track_pa_overlap_only` | 4,254 | 1.70% | 642.14 | 1.06% | 7.43% |
| `remains_stationary` | 1,565 | 0.62% | 382.57 | 0.63% | 1.02% |
| `disappears_1frame` | 39,833 | 15.88% | 5,547.76 | 9.12% | 3.47% |
| `stationary_control` (정지 대조 구역) | 99,441 | 39.65% | 13,356.21 | 21.95% | 2.59% |
| **전체 합계** | **250,789** | **100.00%** | **60,839.89** | **100.00%** | **9.12%** |

* 전체 후보의 **`42.15%` (`105,696`개)**, 그리고 전체 **`E_onset` 질량의 `67.24%` (`40,911.20`)**가 이후 독자적 다표본 외향 운동(`N_valid >= 2`, RET $> 10^{-4}$)으로 발전하며, 특히 **`47.84%`의 질량이 실제 확정 `D2` 트랙으로 진입**한다.
* 반대로 **픽셀 수 기준 `57.85%` (`32.76%` 질량)**는 정지 영역이거나 1프레임 만에 소멸한다. 이 양면성은 **`E_onset`을 추적기로 자동 승격시키지 않고 별도 진단 계층으로 분리(`D4`)한 설계가 과학적·공학적 모두 타당함**을 정량적으로 입증한다.

---

## 22. 회귀 테스트 및 인과성 검증 (Regression and Causality Verification)

* **인과성 검증 ([causality.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40d_support_gated_onset/v01/causality.csv))**: 3개 관측일 × 19개 검사 = 총 **`57/57 exact = True`**:
  * `onset_future_invariance` (`ALL`): 3일 모두 `True` (Pair 120 미래 입력·타임스탬프 교란 시 앞 프레임 $\eta$, $c_{\mathrm{rel}}$ 비트 일치)
  * `d4_onset_future_invariance` (`D4`): 3일 모두 `True`
  * `prefix` / `future_input` / `future_timestamp` / `resume` (`D0`–`D3` × 3일 = 48건): 전건 `True`
  * `d4_equals_d2_authoritative` (`D4`): 3일 전 프레임(`63`, `138`, `138`) `True`
* **애니메이션 export 무결성 ([verified_exports.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40d_support_gated_onset/v01/verified_exports.csv))**:
  * `20101212` (7종 `target-day` + 7종 `focused_033_049` + 3종 섹터 포커스), `20240503` (8종), `20240510` (7종, 12 QC 프레임 포함), `synthetic` (2종 × 12프레임) 총 **`34`개 애니메이션 세트** `GIF == ZIP == frames/ == target_manifest.csv` 및 `tracking_contact_01.png` 전수 통과.
* **단위/회귀 테스트**: `pytest -q tests/test_d[1-9]*.py` 실행 결과 **총 `240 passed, 3 subtests passed`** (`1 warning`, `D40-C` 기존 `235`개 + 신규 [test_d40d_support_gated_onset.py](file:///home/aababc/stereo_cor2_ret/tests/test_d40d_support_gated_onset.py) `5`개). (Section 35 전 항목 커버 및 완료 후 실행 확인.)
* **무결성 매니페스트**: [source.sha256](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40d_support_gated_onset/v01/source.sha256) 및 [artifacts.sha256](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40d_support_gated_onset/v01/artifacts.sha256) `sha256sum -c --quiet` 전수 통과.

---

## 23. 실행 시간 및 저장 용량 (Runtime and Storage)

[runtime_summary.json](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40d_support_gated_onset/v01/runtime_summary.json) 실측 결과:

| 단계 | 범위 / 프레임 | 총 소요 시간 | 주요 세부 / 피크 RSS |
|---|---|---:|---|
| Evidence `20101212` (공유 5모드) | 63프레임 | **237.43 s** | `kernel 178.55 s`, `vel_opt 14.52 s`, `RSS 1,982.2 MiB` |
| Evidence `20240503` (공유 5모드) | 138프레임 | **536.07 s** | `kernel 421.94 s`, `vel_opt 21.98 s`, `RSS 3,898.7 MiB` |
| Evidence `20240510` (공유 5모드) | 138프레임 | **872.37 s** | `kernel 692.04 s`, `vel_opt 39.97 s`, `RSS 3,912.2 MiB` |
| Tracking `20101212` (`D0..D4`+인과) | 63프레임 × 5모드 | **161.72 s** | `D0 16.86s`, `D1 13.65s`, `D2 14.33s`, `D3 13.77s`, `D4 reused_d2=True` |
| Tracking `20240503` (`D0..D4`+인과) | 138프레임 × 5모드 | **203.24 s** | `D0 17.79s`, `D1 17.60s`, `D2 17.21s`, `D3 17.25s`, `D4 reused_d2=True` |
| Tracking `20240510` (`D0..D4`+인과) | 138프레임 × 5모드 | **318.75 s** | `D0 28.30s`, `D1 25.06s`, `D2 22.83s`, `D3 21.44s`, `D4 reused_d2=True` |
| Synthetic (140 시나리오, 8워커) | 1,680프레임 × 5모드 | **857.83 s** | 단일코어 4모드 개별 환산 `22,793.2 s`, `RSS 587.6 MiB` |
| 저장 용량 (`v01` 전체) | 3일+합성+34애니메이션 | **2.3 GiB** | `ret_d40d_support_gated_onset/v01` |

* `20101212` Evidence는 `d40d_static.py`의 D1-F 호환 `float32` 벡터화 range-max 커널 덕분에 `237.43 s`(`3.77 s/frame` 공유 계산)로 `D40-C` 대비 약 4배 이상 고속화되었다.

---

## 24. 과학적 한계 (Scientific Limitations)

1. **`N_valid >= 2`의 정지·반복 완화 한계**: 기하학적 유효 표본 수만 체크하고 `B_0`가 정지 구조인지 여부나 과거 반복 횟수를 제한하지 않아, 정지 대조 영역의 다표본 누출(`171,994.48` vs `D0 147,258.84`)과 연속 완화(최대 17–29회)는 대부분 잔존한다.
2. **가상 다표본 지배(`N_valid >= 2`, `N_signal < 1.5`)**: `N_valid == 2`라도 1개 프레임에 지나치게 편중된(`62.45%` on `20240503`) 궤적이 많아, 2프레임 아티팩트(`d40d_artifact_2frame = 776.78`) 및 1프레임-3유효 아티팩트(`d40d_artifact_1frame_3valid = 760.99`)가 일부 통과한다.
3. **순차 동일 PA A/B 병합 지속**: `D2`가 `b_ret_initial`을 `66.7%` 줄여도 `B`가 성장하는 후반 프레임의 F3 1차원 PA 프로파일 중첩 때문에 `ab_same_track_merge = 0.5375`가 개선되지 않았다.
4. **`D2` vs `D1`의 미세 추적 연관 차이**: `20101212 Pair 039`에서 `D2`가 `T12`를 일시 `pending` 처리했다가 `Pair 041`에 `T13`으로 재확정하는 경계 민감도가 관찰되었다.

---

## 25. 권고되는 다음 단계 (Recommended Next Step)

1. **Authoritative 기준선 유지**: 현재 운용·보고의 권위 기준선은 **`D0` (Original Maximum Static)**를 그대로 유지한다.
2. **최선 연구 후보 보존**: `D2` (`N_valid >= 2` 가설 단위 국소 완화) + **`D4` (authoritative `D2` 운동 상태와 비권위 `N_valid == 1` `E_onset` 경고 필드의 엄격한 분리)** 아키텍처를 정밀도 우선(precision-first) 연구 후보로 보존한다. `D3` (`N_valid >= 3`)는 Pair 038 가우시안 분할·`σ` 축소 및 `d40d_cme_2supported` 실패로 인해 탈락시킨다.
3. **후속 연구(`D41` 이후 검토 과제)**: 이번 실험의 금지 범위를 넘어 향후 단계에서는 (i) `N_signal` 등 실질 신호 참여도와 `N_valid`의 결합 가능성, (ii) `D2` 경계 추적 민감도(`Pair 039 T12`) 원인 분석, (iii) 순차 동일 PA 이벤트의 반경-각도 분리(radial-angular decoupling) 전략을 독립 검증할 수 있다.

---

## 26. 21개 필수 과학 질문 명시적 답변 (Section 40)

1. **Were the reported D40-C velocity grids correct?**
   * **아니오(문서 오기).** 실제 `D40-C` RET·발견·리파인·아카이브 전 단계는 `20.0–2000.0 km/s` **100채널**(`20 km/s` 간격)이었으며, `20–1600 / 80`은 보고서 문구 오기였다(`d31_review.py:247`의 6채널은 플롯 전용).
2. **Which exact 96 sequential scenarios were previously executed?**
   * `b_over_a ∈ {0.5, 1, 2, 4}` × `onset_sep ∈ {1, 2, 3, 4}` × [`same_400_400`×`{same_pa, partial_pa}`×`RD`(32) + `fast_b_360_720`×`{same_pa, partial_pa}`×`RD`(32) + `slow_b_600_300`×`same_pa`×`RD`(16) + `same_400_400`×`same_pa`×`idealized_positive`(16)] = 정확히 **96개**이다.
3. **Are D0 and D1 identical to their archived references?**
   * **예.** 339개 전 관측에서 `vel_mis=0, nv_mis=0`, 최대 점수 차이는 `20101212`/`20240510` `0.0`, `20240503 Pair 119` 1-ULP `7.105e-15`로 아카이브 `C0`/`C2-S`와 동등하다.
4. **Does D2 preserve the Pair038 300 km/s hypothesis?**
   * **예.** `PA 51°, R=47.125 px`에서 `N_valid=4, N_signal=3.728`인 `v=300 km/s` 가설이 `+4.0801`로 `D1`과 정확히 동일하게 우승한다(`D0=-1.1165`).
5. **Does D3 preserve the same hypothesis?**
   * **예(단일 점에 한해).** `PA 51°, R=47.125 px`에서는 `N_valid=4 >= 3`이므로 동일하게 `+4.0801`을 보존한다. 그러나 인접 `N_valid=2` 경계 셀을 상실한다.
6. **How much of the C2-S focused ROI restoration survives?**
   * **Pair 038 `focused_box` 기준 `D2 = 98.94%` (`749.37 / 757.39`), Pair 039 `99.45%`, Pair 040–041 `100.00%`가 생존**한다. 반면 `D3`는 Pair 038 `89.76%` (`679.83`), Pair 039 `94.70%`로 저하된다.
7. **Does D2/D3 preserve natural Gaussian expansion?**
   * **`D2`는 예, `D3`는 아니오.** Pair 038에서 `D2`는 `k=2, σ=11.73°` (`FWHM=27.61°`)로 `D1 (σ=11.96°)`의 자연 확장을 보존하나, **`D3`는 `k=3`으로 재분할되며 `T10 σ=7.27°` (`FWHM=17.13°`)로 축소 실패**하였다.
8. **Does support gating remove the additional ordinary single-sample evidence?**
   * **예 (`100.00%` 제거).** 3개 관측일 전체 일반 관측 `single_sample_ordinary_ret`가 `D1 = 48,477.73` (`full_history`) / `23,828.82` (`target_day`)에서 **`D2`/`D3` 모두 `0.00`**이 되었다.
9. **Does the original segment-start exception remain intact?**
   * **예.** `single_sample_seg_start_ret`는 `full_history` `48,063.50`, `target_day` `19,748.27`로 `D0/D1/D2/D3` 모두 정확히 일치한다.
10. **Does support gating reduce stationary leakage?**
    * **부분적(소폭) 감소에 그침.** 3일 `target_day` `stationary_control_ret`는 `D1 173,777.68` → `D2 171,994.48 (-1.03%)` / `D3 165,381.89 (-4.83%)` (`D0 147,258.84`)로 대부분 다표본 완화 누출이 남았다.
11. **Does it reduce transient artifact leakage?**
    * **1-표본 아티팩트에는 극적으로 감소, 2+표본에는 한계.** 합성 `d40b_end_to_end` `-36.9%`(`D2`)/`-45.2%`(`D3`), `d40d_artifact_1frame_1valid` 단표본 완전 제거, `d40d_artifact_2frame` `-31.3%`(`D2`), 반면 `d40d_artifact_1frame_3valid`처럼 `N_valid>=3` 경로가 1개 아티팩트를 스치는 경우(`D2 760.99`, `D3 653.00`)는 완전히 막지 못한다.
12. **Does it reduce repeated local relaxation?**
    * **전체 활성 셀과 최대 연속 길이는 줄였으나 정지 영역 반복은 남음.** `target_day all_valid` 연속 최댓값 `14→9`(`D2`)/`8`(`D3`), 활성 셀-프레임 `-6.7%`/`-24.8%` 감소, 그러나 `stationary_controls full_history`의 최대 `29`회 반복 / `17`프레임 연속은 잔존한다.
13. **Do multi-valid-sample paths remain dominated by one actual signal sample?**
    * **예.** 3일 `full_history` 전체 `N_valid >= 2` 셀의 `14.26%–14.90%`가 `N_signal < 1.5`이며, `21.21%–22.06%`는 `lfrac > 0.70`이다(`20240503 D2 nv_2`에서는 `62.45%`가 `N_signal < 1.5`).
14. **Is $N_{\mathrm{signal}}$ informative for identifying those cases?**
    * **예.** 기하학적 `N_valid >= 3`과 실질 1프레임 신호(`N_pos=1, N_signal=1.0`, `d40d_artifact_1frame_3valid`)를 명확히 구별하며, `Pair 038 300 km/s` (`N_valid=4, N_signal=3.73`)와 `600 km/s` (`N_valid=2, N_signal=1.57`)를 정량적으로 분리한다.
15. **Does support gating retain sequential CME A/B event coverage?**
    * **`D2`는 완전 보존, `D3`는 소폭 하락.** 80개 `RD` 스윕에서 `D1 = D2 = 0.93125` (`D0 = 0.86875`, `B/A=4`에서도 `1.0`), `D3 = 0.91250`.
16. **Does it reduce incorrect A/B merging?**
    * **아니오.** `end_to_end_RD` `ab_same_track_merge`가 `D1=D2=D3=0.5375` (`D0=0.3375`)로 병합은 감소하지 않았다(단 `B` 초기 유입 `b_ret_initial`만 `D2` `-66.7%` 억제).
17. **Does it preserve the same-event trailing-core result?**
    * **예.** `D2`는 `same_event_substructure`에서 `D1`의 `true_cme_ret` (`118,953.55`)와 `wrong_tracks=0`, `coverage=1.0`을 `100.00%` 보존하면서 일반 단표본 유입을 제거한다.
18. **Does D4 preserve useful initial onset evidence?**
    * **예.** `D4`의 별도 `E_onset` 필드는 `Pair 038 focused_box` (`320.83`)와 `20240510` QC 복귀 직후 개시 등 초기 전선을 추적 오염 없이 보존한다.
19. **What fraction of D4 onset evidence later develops independently supported outward motion?**
    * 3일 전체 `250,789`개(총 질량 `60,839.89`) 후보 중 **후보 수 `42.15%` (`20.97%` 트랙연결 + `21.18%` 비추적 외향운동), 질량 기준 `67.24%` (`47.84%` 트랙연결 + `19.41%` 비추적 외향운동)**가 이후 독자적 다표본 외향 운동으로 발전한다.
20. **Does D4 preserve D2 authoritative state exactly?**
    * **예.** `d4_equals_d2_authoritative = True` (`339` 전 관측 및 `140` 전 합성 시나리오에서 `evidence`, `fits`, `decisions`, `track_lifecycle` 완전 일치).
21. **Which candidate provides the strongest defensible precision-first trade-off?**
    * **연구 후보 중에서는 `D2` + `D4` 분리 구성 (`D4`: authoritative `D2` motion + non-authoritative `N_valid == 1` `E_onset`), 운용·과학 기준선으로는 `D0` 유지를 권고한다.** `D2`는 `C2-S`의 Pair 038 복원과 가우시안 확장, 순차 A 보존을 `99–100%` 유지하면서 일반 관측 단표본 유입을 `100%` 제거한다. 다만 정지/반복 완화 및 A/B 병합 한계가 남아 있으므로 `D0`를 공식 기준선으로 유지한다.

---

## 27. 재현 명령어 및 WSL 확인 명령 (Reproduction & `wslview`)

### 전체 재현 명령

```bash
cd /home/aababc/stereo_cor2_ret
ENV="PYTHONPATH=$PWD:/home/aababc/stereo_cor2_clean OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/ret-d40d-mpl NUMBA_CACHE_DIR=/tmp/ret-d40d-numba"
PY="/home/aababc/stereo_cor2_clean/.venv/bin/python -u"

# 1. 실측 3일 Evidence & Tracking
for d in 20101212 20240503 20240510; do
  env $ENV $PY -m experiments.ret_tracking.d40d_pipeline evidence --date $d --run-id v01
  env $ENV $PY -m experiments.ret_tracking.d40d_pipeline track    --date $d --run-id v01
done

# 2. 합성 140 시나리오 및 정량 감사·시각화·애니메이션
env $ENV $PY -m experiments.ret_tracking.d40d_synthetic --run-id v01 --workers 8
env $ENV $PY -m experiments.ret_tracking.d40d_audit   --stage all --run-id v01
env $ENV $PY -m experiments.ret_tracking.d40d_figures focus     --run-id v01
env $ENV $PY -m experiments.ret_tracking.d40d_figures synthetic --run-id v01
for d in 20101212 20240503 20240510; do
  env $ENV $PY -m experiments.ret_tracking.d40d_figures animate --date $d --run-id v01
done

# 3. 검증·해시 매니페스트·전체 회귀 테스트
env $ENV $PY -m experiments.ret_tracking.d40d_verify --run-id v01
(cd experiments/ret_tracking/results/ret_d40d_support_gated_onset/v01 && sha256sum -c --quiet artifacts.sha256)
env $ENV /home/aababc/stereo_cor2_clean/.venv/bin/pytest -q tests/test_d[1-9]*.py
```

### WSL 그림 및 애니메이션 확인 (`wslview`)

```bash
cd /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40d_support_gated_onset/v01

# Pair 038 핵심 비교 정지 그림 (Visualization A-E)
wslview 20101212/figures/Pair038_velocity_support_gating.png
wslview 20101212/figures/Pair038_support_gated_ret.png
wslview 20101212/figures/Pair038_evidence_participation.png
wslview 20101212/figures/Pair038_gaussian_comparison.png
wslview 20101212/figures/Pair038_motion_onset_separation.png
wslview 20101212/figures/Pair038_rd_contour_comparison.png

# 20101212 Pair 033-049 포커스 및 타깃 데이 애니메이션
wslview 20101212/focused_033_049/support_gated_ret_comparison/tracking.gif
wslview 20101212/focused_033_049/rd_tracking_overlay_comparison/tracking.gif
wslview 20101212/focused_upper_left/tracking.gif
wslview 20101212/focused_stationary_leakage/tracking.gif

# 20240503 / 20240510 / 합성 애니메이션
wslview 20240503/focused_transient_artifact/tracking.gif
wslview 20240510/animations/motion_onset_separation/tracking.gif
wslview synthetic/figures/sequential_cme_sweep_summary.png
wslview synthetic/animations/sequential_ab/tracking.gif
wslview synthetic/animations/same_event_trailing_core/tracking.gif
```
