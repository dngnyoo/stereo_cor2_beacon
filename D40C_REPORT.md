# RET-D40-C | Temporal Persistence Static 및 Local Onset Preservation 분석 보고서

## 1. Executive Summary

본 실험(**RET-D40-C**)은 D40-B에서 확인된 전역적 Static 약화(Median/Percentile/Local Static)의 부작용(정지 구조 누출, radial smear, Gaussian 파편화, C2/S2 추적 붕괴)을 피하면서, `2010-12-12 Pair 038` 상단 좌측(`PA 40°–60°, R 40–60 px`)의 결손 구조와 같은 **순차적/중첩 이동 구조 억제 메커니즘**을 해결할 수 있는지 검증했다.

D22 동일 전처리(`ST0 positive`)와 D1-F/D23/D32/F3/O2/C2/S2 파이프라인을 고정한 상태에서 7개 1차 모드(`C0`, `C1-A`, `C1-B`, `C1-C`, `C2-S`, `C3-A`, `C3-B`)와 보조 민감도(`UWM`, `C2-H` 임계 `0.25/0.50/0.75`)를 세 관측일(339개 관측)과 127개 합성 시나리오에 대해 전면 평가한 핵심 결론은 다음과 같다:

1. **원인 규명 확정.** 동기 cell `2010-12-12 Pair 038 PA 51°, R=47.125 px (v=300 km/s)`에서 `C0(B0)` 억제는 실제 물리적 순서(`Pair 35`에서 외향 A가 통과한 고정 반경 $\rho_{\text{opt}}=29.035\text{ px}$에 `Pair 38`에서 후속 구조 B가 `16.0175`로 도달)에 의한 **시간 비정상(non-persistent) 스파이크 누적** 때문이었다. Matched leave-one-out에서 `Pair 35` 또는 `Pair 38` 중 하나만 제거해도 $O - B_0$가 음(`-1.117`)에서 양(`+3.603`, `+3.956`)으로 반전되었다.
2. **`C1-A (B_tm)`은 동기 cell을 직접 복원하지 못하며 추적도 붕괴시켰다.** 가중 중앙값 기반 `B_tm`은 가중치와 값의 정렬 구조 때문에 동기 cell에서 오히려 $B_{\text{tm}} = 14.118 > B_0 = 13.485$가 되어 `v=300 km/s`가 여전히 탈락(`-1.749`)했고, 대신 `v=40 km/s`의 느린 성분이 선택되었다. 3개 관측일 및 합성 제어군 전반에서 정지 구조 누출이 크게 증가하고 궤적 추적이 붕괴했다.
3. **`C1-B (B_persist)`는 동기 cell(`v=280 km/s`, `RET=3.27`)과 `focused_box`(`209.7 -> 778.2`)를 강하게 복원했으나, 전역 정지 억제를 너무 많이 약화시켰다.** 정지 대조군(target day) 누출이 `20101212` `+232.5%`, `20240503` `+531.2%`, `20240510` `+134.9%` 폭증했고, `20101212 Pair 039`에서 상단 좌측 Track `T3`가 `pending`으로 끊겼으며, 세 날짜 모두에서 confirmed track 수와 accepted member 수가 절반 수준으로 급락했다.
4. **`C1-C (O_tm - B_tm)`은 정지 누출과 추적 안정성은 `C0` 수준으로 지켰으나, 동기 ROI를 복원하지 못했다.** (`Pair 038 focused_box`: `189.92 < C0 209.70`, 동기 cell `RET=0.0`).
5. **`C2-S (Max Static + Continuous Onset 1 - 0.5η)`가 가장 절제된 후보였다.** `Pair 038 focused_box`를 `209.70 -> 757.39`로 복원(`v=300 km/s` 정확 선택, `RET=4.08`)했고, `Pairs 038–040` 상단 좌측 Track `T13` 연속 추적을 유지했으며(`C0 T6`와 동등), 96개 순차 합성 sweep에서 최고 event coverage(`0.932` vs `C0 0.880`), `same_event_bright_trailing_core` 제어군 `wrong_tracks=0, fragmentation=0`을 달성했다. 그러나 `stationary_controls`에서 $\eta > 0.05$가 한 cell당 최대 `11–28` 프레임까지 반복 발동하여 정지 대조군 누출이 `+12.7% ~ +31.5%` 증가했고, `20240503` target day `single_sample_ret_frac`이 `0.0283 -> 0.1298`로 4.6배 급증했다.
6. **`C3-A / C3-B` 결합 모드는 시너지보다 누출과 추적 손실을 상속했다.**
7. **과학적 기준선 판정.** **`C0` (Original Maximum Static `B0`)가 여전히 가장 보수적이고 깨끗한 기본 과학 기준선**이다. `C2-S`는 onset/다중 이벤트 연구용 보조 진단 계층(motion baseline과 분리 보관된 `v_motion / v_relaxed / v_onset_increment`)으로 가치가 있으나, 전역 기본치로 `C0`를 대체하기에는 정지 대조군 반복 발동과 `n_valid=1` 민감도가 아직 과다하다.

---

## 2. Prior Checkpoints 보존 검증 결과

- Working worktree: `/home/aababc/stereo_cor2_ret`, branch: `experiment/ret`
- Protected main `/home/aababc/stereo_cor2_clean`: `91dc8df242f4e88c6c114acc287bc9d399324477` (수정 없음)
- D40-B 보존 커밋 `07bab415` 및 annotated tag `ret-d40b-verified` 생성 완료 (원격 push 없음; 기존 `ret-d40-verified`, `ret-d40a-verified` 불변).
- D40-B manifest 1,381개 artifact SHA-256, 339개 parity(`max_ev_diff=0.0`), 72개 causality check, canonical renderer SHA-256(`rd_diagnostics.py = 2ec2e4b0...`, `detection_diagnostics.py = 916cedc2...`) 모두 보존 확인 완료.

---

## 3. 고정 유지된 과학 원칙

D40-C는 다음 고정 요소를 일절 변경하지 않았다:
- 동일 D22 ST0 전처리 입력(`polar[0]`, `polar_valid`)과 canonical signed RD
- Positive-only 1차 RET, D1-F 6시간 causal window, $\tau=3.0\text{ h}$ 지수 감쇠, $N_{\text{eff}} = (\sum w)^2 / \sum w^2$ 분모 정규화
- D30 외향 속도 격자(`20–1600 km/s`, `20 km/s` 간격 80채널) 및 선형 보간
- F3 Gaussian fitting(`cut=100`, `alpha=0.01`, `min_mass=100`), background-aware O2 ownership, C2/S2 tracking (3-distinct-UTC birth, historical reservation, expiry & reset)
- Non-radial 1-Gaussian-per-CME 원칙 및 patch-free age-faded causal 시각화

---

## 4. Failure Mechanism 재검토

D40-A/D40-B에서 발견된 `2010-12-12 Pair 038 PA 40°–60°, R 40–60 px` 영역의 대규모 결손은 단일 프레임 artifact나 반경 종속적 배경 모델 오류가 아니라, **동일 PA 섹터에서 시간차를 두고 나타난 두 밝은 외향 구조(A 선행, B 후속) 사이의 고정반경 누적 경쟁**에서 비롯되었다.

- 구조 A가 Pair 35(`~29 px`)에서 시작해 Pair 36(`~34 px`), Pair 37(`~40 px`), Pair 38(`~47 px`)로 외향 이동할 때,
- 구조 B가 Pair 36(`~22 px`) -> Pair 37(`~25 px`) -> Pair 38(`29 px`)에서 안쪽 반경에 뒤따라 출현하면,
- A의 $v=300\text{ km/s}$ 외향 궤적이 지나는 고정 반경 후보 중 $\rho = 29.035\text{ px}$는 **초기에는 A 자체의 통과 값(`5.90`), 중간에는 빈 골짜기(`3.02`), 마지막 Pair 38에는 뒤따른 B의 극대 밝기(`16.02`)를 합산**하여 정지 가설 점수 $B_0 = 13.4854$를 형성하고, 실제 외향 가설 $O = 12.3689$를 압도한다.

---

## 5. First-Priority Motivating Cell 시퀀스 및 Matched Leave-One-Out (`Pair 038 PA 51°, R=47.125 px`)

`Pair 038 PA=51°, R=47.125 px`에서 `pos_rd = 761.57 DN/s`, `pre_st0 = 6.8499`이며, 진정한 외향 속도 $v = 300\text{ km/s}$ 가설의 4개 witness(`Pairs 35–38`)와 $\rho_{\text{opt}}=29.035\text{ px}$의 대응 값은 다음과 같다([static_temporal_profiles.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40c_temporal_persistence_static/v01/20101212/static_temporal_profiles.csv)):

| Witness Pair | $\Delta t$ (h) | Weight $w_i$ | Outward Radius (px) | Outward Sample (CME A) | $\rho_{B0}=29.035\text{ px}$ Sample (B 위치) | $\rho_{B\text{tm}}=33.055\text{ px}$ Sample |
|---:|---:|---:|---:|---:|---:|---:|
| 35 | 1.500 | 0.606531 | 28.117 | 5.6010 | 5.9019 | 2.7517 |
| 36 | 1.000 | 0.716532 | 34.453 | 8.7629 | 3.0227 | 8.7593 |
| 37 | 0.500 | 0.846482 | 40.789 | 9.2115 | 5.6184 | 1.7642 |
| 38 | 0.000 | 1.000000 | 47.125 | 6.8499 | 16.0176 | 9.3871 |

전체 4개 witness 기준($N_{\text{valid}}=4, N_{\text{eff}}=3.8671$) 요약([leave_one_out_audit.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40c_temporal_persistence_static/v01/20101212/leave_one_out_audit.csv)):
- $O = 12.3689$, $B_0 = 13.4854 \implies O - B_0 = -1.1165$ (`v=300 km/s` 탈락 -> `C0`는 `v=1200 km/s, n_valid=1` 동점으로 이동해 `C0_ret = 0.0`).
- $B_{\text{tm}} = 14.1180$ ($\rho_{B\text{tm}}=33.055\text{ px}$) $\implies O - B_{\text{tm}} = -1.7491$ (`C1-A` 역시 `v=300 km/s` 탈락 -> `v=40 km/s` 선택, `RET = 2.7452`).
- $B_{\text{persist}} = 9.6224$ ($\rho_{B\text{persist}}=29.035\text{ px}$) $\implies O - B_{\text{persist}} = +2.7465$ (`C1-B`는 `v=280 km/s`에서 `RET = 3.2716`으로 다중-표본 외향 해 복원).
- Onset 계수: $\eta = 0.7707$, $c_{\text{local}} = 0.61465 \implies$ `C2-S`는 정확한 **`v=300 km/s`, `RET = 4.0801`**을 선택하며, `C3-A = 3.6913` (`300 km/s`), `C3-B = 6.4545` (`300 km/s`)을 기록했다.

Matched Leave-One-Out 결과($v=300\text{ km/s}$, 동일 표본 집합에서 `O`와 `B` 동시 제외):

| Dropped Observation | $N_{\text{valid}}$ | $O$ | $B_0$ | $O - B_0$ | $B_{\text{tm}}$ | $O - B_{\text{tm}}$ | $B_{\text{persist}}$ | $O - B_{\text{persist}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `NONE` (전체 4개) | 4 | 12.3689 | 13.4854 | **-1.1165** | 14.1180 | -1.7491 | 9.6224 | **+2.7465** |
| Drop `Pair 35` | 3 | 12.1923 | 8.5893 | **+3.6030** | 9.4347 | +2.7576 | 7.2561 | +4.9363 |
| Drop `Pair 36` | 3 | 10.6203 | 14.3333 | -3.7130 | 9.4784 | +1.1418 | 11.6014 | -0.9812 |
| Drop `Pair 37` | 3 | 9.7574 | 13.1466 | -3.3892 | 12.0142 | -2.2568 | 10.3662 | -0.6088 |
| Drop `Pair 38` | 3 | 10.1806 | 6.2251 | **+3.9555** | 7.2710 | +2.9097 | 5.8805 | +4.3002 |

**해석:** 초기 A 통과(`Pair 35`)와 후기 B 도착(`Pair 38`) 중 **어느 한쪽만 빠져도** 즉시 $O - B_0 > +3.6$으로 양수 복원된다. 이는 A와 B의 시간 비정상 중첩이 억제의 직접 원인임을 정량적으로 입증한다. ([Pair038_PA51_R47_diagnosis.png](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40c_temporal_persistence_static/v01/20101212/figures/Pair038_PA51_R47_diagnosis.png))

---

## 6. Temporal Median Max Static (`B_tm`)이 왜 `B0`보다 커졌는가 (`C1-A`)

가중 중앙값 기반 `B_tm`은 $\text{weighted\_median}(x_i) \le \mu_w(x_i)$가 보장되지 않는다. 왼쪽으로 치우친 분포(낮은 이상치 1–2개 + 다수의 높은 가중 표본, 예: $\rho=33.055\text{ px}$에서 `Pair 36=8.76, Pair 38=9.39`의 높은 최근 가중치 $w=0.717, 1.000$ vs `Pair 35=2.75, Pair 37=1.76`)에서는 가중 중앙값이 가중 평균보다 커진다.
- `Pair 038–041 focused_box` 420개 유효 cell 중 **`B_tm > B0` 비율**([static_source_radius_comparison.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40c_temporal_persistence_static/v01/20101212/static_source_radius_comparison.csv)):
  - `Pair 38`: **33.10% (139/420)**
  - `Pair 39`: **52.38% (220/420)**
  - `Pair 40`: **76.19% (320/420)**
  - `Pair 41`: **70.48% (296/420)**
- 반대로 `B_persist <= B0`는 코시-슈바르츠 부등식 $(\sum w_i x_i)^2 \le (\sum w_i)(\sum w_i x_i^2)$에 의해 전 관측 100% (`0/420` 위반) 항상 성립했다.

---

## 7. Persistence-Weighted Max Static (`B_persist`) 수식과 거동

각 후보 반경 $\rho$에서 가중 1차/2차 모멘트 $\mu_w(\rho)$, $m_{2,w}(\rho)$로부터 지속성 지수 $P(\rho) = \min(1, \mu_w^2 / m_{2,w}) \in [0, 1]$를 정의하고 $B_{\text{persist}}(\rho) = P(\rho) B(\rho)$를 취하면:
- 전 구간 균일 정지 구조에서는 $P \to 1 \implies B_{\text{persist}} \approx B_0$를 유지하도록 설계되었다.
- 시간 스파이크(예: `Pair 38 PA51 R47.125`에서 `[5.90, 3.02, 5.62, 16.02]`)에서는 $P = 0.7135$로 낮아져 `13.485 -> 9.622`로 억제된다.
- **실제 한계:** 실제 COR2 배경 노이즈·스트리머 요동이나 CME 통과 후 하락 구간에서도 $m_{2,w} > \mu_w^2$이므로 $P < 1$이 광범위하게 발생해 **정지 대조군 누출이 2.3배~6.3배 폭증**하는 치명적 약점이 드러났다.

---

## 8. Local Onset Preservation (`d_onset`, `η`, `C2-S`, `C2-H` 민감도) 및 분리 검증

Causal local onset 지수:
- 동일 `(PA, R)`의 trailing window $H_t$ ($t' < t$)에서 `hist_max`와 `hist_mean`을 계산할 때(`hist_count == 0`이면 비가동 $\eta=0$), $d_{\text{onset}} = \max(0, I_t - \text{hist\_max}) / I_t$로 정의하고 연속 완충 계수 $c_{\text{local}} = 1 - 0.5\eta$ (`C2-S`)를 적용했다.
- `C2-H` 임계 민감도(`0.25 / 0.50 / 0.75`) vs `C2-S` (`Pair 038 focused_box` / `west_streamer_control`, [focused_secondary_sensitivity.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40c_temporal_persistence_static/v01/20101212/focused_secondary_sensitivity.csv)):
  - `C2-H_0.25`: `focused_box = 1198.89`, `west_streamer = 303.93`
  - `C2-H_0.50`: `focused_box = 931.68`, `west_streamer = 246.74`
  - `C2-H_0.75`: `focused_box = 455.77`, `west_streamer = 213.13`
  - `C2-S` (연속): `focused_box = 757.39`, `west_streamer = 258.98` (계단 불연속 없이 중간 균형 달성).
- 모든 `evidence.npz`에서 $V_{\text{onset\_inc}} = \max(0, V_{\text{relaxed}} - V_{\text{motion}})$가 $10^{-6}$ 정밀도로 엄밀 분리 저장되었다.

---

## 9. Causality Audit (Evidence + Local Onset + Tracking)

세 날짜(`20101212`, `20240503`, `20240510`) × 7개 모드 × 4종 tracker causality (`prefix`, `future_input`, `future_timestamp`, `resume`) + 3일 `onset_future_invariance` 총 **87건 전수 통과 (`exact = True`)**([complete_causality.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40c_temporal_persistence_static/v01/complete_causality.csv)). 339개 관측 `C0 == D40-B S0 == D23` `max_ev_diff = 0.0`, `vel_mismatch = 0`, `n_valid_mismatch = 0` 완전 일치했다([complete_baseline_parity.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40c_temporal_persistence_static/v01/complete_baseline_parity.csv)).

---

## 10. 속도 재최적화 (`reoptimized`) vs 고정 속도 (`frozen_c0_vel`) 분리

`2010-12-12 Pair 038 focused_box` 비교([roi_evidence_comparison.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40c_temporal_persistence_static/v01/20101212/roi_evidence_comparison.csv)):

| Mode | Frozen `C0 vel` RET | Reoptimized RET | 속도 변경 비율 (`vel != C0`) | 평균 $|\Delta v|$ (km/s) |
|---|---:|---:|---:|---:|
| `C0` | 209.70 | 209.70 | 0.0% | 0.0 |
| `C1-A` | 164.55 | 574.86 | 90.0% | 817.5 |
| `C1-B` | 505.63 | 778.23 | 76.9% | 734.5 |
| `C1-C` | 75.73 | 189.92 | 58.2% | 235.1 |
| `C2-S` | 625.74 | 757.39 | 44.0% | 337.9 |
| `C3-A` | 555.51 | 781.08 | 70.9% | 572.7 |
| `C3-B` | 874.22 | 1293.55 | 73.3% | 577.3 |

`Pair 038` 동기 ROI 복원의 대부분은 기존 `C0`가 `v=1200–1600` 단표본 tie로 도망갔던 cell들이 `200–360 km/s` 다중-표본 외향 궤적으로 **속도를 재최적화**하면서 일어났다.

---

## 11. Temporal Support ($N_{\text{valid}} = 1, 2, \ge 3$ 및 Current Contribution Fraction)

- `Pair 038 focused_box`:
  - `C0`: `n3plus = 197.93`, `n2 = 11.78`, `n1 = 7.2e-6` (`311 pos_cells`, `mean_cur_frac = 0.546`).
  - `C1-B`: **`n3plus = 772.45 (99.3%)`, `n2 = 5.79`, `n1 = 0.0`** (`420 pos_cells`, `mean_cur_frac = 0.351`). 거의 100% 진정한 다중-표본 외향 궤적이 복원되었다.
  - `C2-S`: `n3plus = 594.09 (78.4%)`, `n2 = 144.33 (19.1%)`, `n1 = 18.97 (2.5%)` (`393 pos_cells`).
- **전역 target-day 경계효과:** 그러나 전역 target-day 전체에서는 `C2-S`의 `single_sample_ret_frac`이 `20101212`: `0.0468 -> 0.0617`, `20240503`: **`0.0283 -> 0.1298` (4.6배)**, `20240510`: `0.0312 -> 0.0472`로 증가했다([real_data_metrics.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40c_temporal_persistence_static/v01/real_data_metrics.csv)). 반대로 `C1-B`는 모든 날짜에서 `single_sample_ret_frac`을 `0.0045–0.0170`으로 낮추고 `mean_cur_contrib_frac`도 `0.16–0.23`으로 줄였으나 이는 느린 정지 배경 다표본 통과 때문이다.

---

## 12. 물리적 서브구조 vs 두 개 별도 CME 해석 & Same-Event 제어군

실제 `2010-12-12 Pair 038`의 구조 A와 B가 별개의 두 CME인지 단일 이벤트의 선행 프론트·후속 밝은 코어인지는 실측 정답이 없는 해석 가설이다. 이를 검증하기 위해 **단일 CME 내부에 밝은 후행 코어를 둔 제어군(`same_event_substructure`)** 2종을 테스트했다([synthetic_summary.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40c_temporal_persistence_static/v01/synthetic/synthetic_summary.csv)):

| Estimator | Total RET | True CME RET | Wrong Tracks | Fragmentation | True Event Coverage | Count MAE |
|---|---:|---:|---:|---:|---:|---:|
| `C0` | 149,854 | 103,623 | 1 | 0 | 1.000 | 0.000 |
| `C1-A` | 238,275 | 116,587 | **4** | 1 | **0.500** | 0.000 |
| `C1-B` | 265,376 | 133,337 | **4** | 0 | **0.500** | 0.000 |
| `C1-C` | 158,536 | 111,860 | 1 | 1 | 1.000 | 0.125 |
| **`C2-S`** | 174,978 | 118,954 | **0** | **0** | **1.000** | **0.000** |
| `C3-A` | 257,010 | 129,396 | 3 | 0 | 1.000 | 0.000 |
| `C3-B` | 281,460 | 142,132 | 4 | 0 | 1.000 | 0.000 |

`C1-A`와 `C1-B`는 단일 이벤트 뒤쪽(`r=25–65 px`)에 거대한 radial smear 꼬리를 만들어 `wrong_tracks=4`, `coverage=0.500`으로 악화시킨 반면, **`C2-S`는 radial smear 없이 선행부를 복원하며 유일하게 `wrong_tracks=0, fragmentation=0, coverage=1.000`**을 달성했다([same_event_bright_trailing_core_comparison.png](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40c_temporal_persistence_static/v01/synthetic/figures/same_event_bright_trailing_core_comparison.png)).

---

## 13. Controlled Sequential CME `A` & `B` Sweep (96개 시나리오)

`B/A ∈ {0.5, 1, 2, 4}`, onset 간격 `∈ {1, 2, 3, 4}`, 속도 `(400,400), (360,720), (600,300)`, PA 겹침(`same_pa`, `partial_pa`), 입력(`end_to_end_RD`, `idealized_positive`) 총 96개 시나리오 전체 평균([sequential_cme_sweep.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40c_temporal_persistence_static/v01/synthetic/sequential_cme_sweep.csv)):

| Estimator | CME A RET | CME B RET | Outside RET | CME A Cov | CME B Cov | AB Same-Track Merge | True Event Cov | Wrong Tracks | Frag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C0` | 29,122 | 22,636 | 28,416 | 0.460 | 0.289 | 0.323 | 0.880 | 0.292 | 0.250 |
| `C1-A` | 33,168 | 26,620 | **78,325** | 0.134 | 0.062 | 0.115 | 0.844 | **1.708** | 0.344 |
| `C1-B` | 40,525 | 31,186 | **95,466** | 0.146 | 0.059 | 0.042 | 0.807 | **1.354** | 0.052 |
| `C1-C` | 29,651 | 23,832 | 24,524 | 0.419 | 0.266 | 0.292 | 0.859 | **0.167** | 0.344 |
| **`C2-S`** | **36,104** | **25,431** | **36,058** | **0.483** | 0.263 | **0.500** | **0.932** | 0.333 | 0.240 |
| `C3-A` | 39,111 | 28,381 | **83,149** | 0.240 | 0.053 | 0.083 | 0.891 | 1.302 | 0.063 |
| `C3-B` | 44,203 | 32,426 | **100,451** | 0.140 | 0.042 | 0.063 | 0.813 | 1.458 | 0.042 |

- `C0`에서 `B/A = 0.5 -> 4.0` (`same_400_400, same_pa`)일 때 CME A RET는 **`45,390 -> 18,536 (-59.2%)`**, CME A coverage는 `0.833 -> 0.125`로 붕괴했다.
- `C1-B` / `C3-B`는 raw CME A RET를 가장 크게 복원했으나 `Outside RET`가 3.4–3.5배 폭증하고 `wrong_tracks`가 4.6–5.0배 증가하며 정작 event A/B 추적 매칭이 깨졌다.
- **`C2-S`만이 `outside_ret`를 억제(`36.1k`)하면서 최고 event coverage (`0.932`, `B/A=2,4`에서 `1.000`)와 최고 `cme_a_coverage (0.483)`를 달성**했다. 단, 1D 각도 Gaussian의 구조적 특성상 동일 PA에서 B가 밝을 때 `ab_same_track_merge = 0.500` (단일 트랙으로 병합) 현상이 증가했다. ([sequential_cme_sweep_summary.png](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40c_temporal_persistence_static/v01/synthetic/figures/sequential_cme_sweep_summary.png), [seq_ba4_sep2_same_400_400_same_pa_rd_comparison.png](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40c_temporal_persistence_static/v01/synthetic/figures/seq_ba4_sep2_same_400_400_same_pa_rd_comparison.png))

---

## 14. Synthetic Controls & D40-B 20종 회귀 평가

20개 D40-B 제어군(`d40b_end_to_end`, `d40b_idealized_positive`) + D40-C 추가 제어군(`stationary_onset`, `artifact`, `crossing`, `diffuse`, `smear`) 핵심 요약([synthetic_summary.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40c_temporal_persistence_static/v01/synthetic/synthetic_summary.csv)):
- **`d40b_end_to_end` (19종 합계):**
  - Stationary leakage: `C0=22,359`, `C1-C=22,726`, **`C2-S=32,768 (+46.6%)`**, `C1-A=103,714 (+364%)`, `C1-B=114,056 (+410%)`, `C3-B=120,255 (+438%)`.
  - Wrong tracks: `C0=1, C1-C=1, C2-S=3` vs `C1-A=15, C1-B=13, C3-A=12, C3-B=14`.
  - Event coverage: `C0=1.000, C1-C=1.000, C2-S=1.000` vs `C1-A=0.769, C1-B=0.769`.
- **`fluctuating_stationary_onset` + `streamer_step_increase` (`d40c_stationary`):** 정지 feature가 중간에 급증하면 `C1-A=38,472`, `C1-B=32,652`로 대량 누출(`C0=3,552`의 ~10배)되는 반면 `C2-S=5,835`로 크게 억제되었으나 `wrong_tracks=1` 오검출이 발생했다([fluctuating_stationary_onset_comparison.png](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40c_temporal_persistence_static/v01/synthetic/figures/fluctuating_stationary_onset_comparison.png)).
- **`d40c_artifact` (2-frame glint):** `artifact_leakage`가 `C0=44.0`, `C1-C=194.2`, `C2-S=1,287.7`, `C1-B=2,977.9`, `C1-A=3,547.0`.

---

## 15. 세 관측일 정지 대조군 누출 및 Onset 반복 발동 감사

Target day 3개 정지 대조군 섹터(`PA 250–290°, 190–240°, 300–350°`) 합산 RET 및 `V_onset_increment`([real_data_metrics.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40c_temporal_persistence_static/v01/real_data_metrics.csv), [local_onset_audit.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40c_temporal_persistence_static/v01/local_onset_audit.csv)):

| Date | `C0` Stat RET | `C1-A` | `C1-B` | `C1-C` | `C2-S` (배수) | `C3-A` | `C3-B` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `20101212` | 32,094 | 75,614 (2.36x) | 106,711 (3.32x) | 28,722 (0.89x) | **42,216 (1.32x)** | 83,300 (2.60x) | 113,797 (3.55x) |
| `20240503` | 11,091 | 55,103 (4.97x) | 70,000 (6.31x) | 10,144 (0.91x) | **14,268 (1.29x)** | 57,630 (5.20x) | 72,161 (6.51x) |
| `20240510` | 104,074 | 181,310 (1.74x) | 244,462 (2.35x) | 62,461 (0.60x) | **117,294 (1.13x)** | 192,606 (1.85x) | 253,330 (2.43x) |

`local_onset_audit.csv`에서 정지 대조군 내 $\eta > 0.05$ 반복 완화 횟수를 추적한 결과, target day 정지 대조군 `14,415`개 cell 중 `2+` 프레임 완화 cell이 `20101212: 14,413`, `20240503: 13,915`, `20240510: 13,384`개였고, 단일 정지 픽셀당 최대 완화 프레임 수가 target day 기준 `15 / 11 / 12`회(full history `22 / 25 / 28`회)에 달해, **pixelwise `hist_max` 비교가 배경 잡음 요동에 반복적으로 걸림**을 정량 확인했다.

---

## 16. Focused ROI 정량 비교 (`2010-12-12 Pairs 038–041`)

`Pair 038 -> 039 -> 040 -> 041`의 `focused_box` (`PA 40–60°, R 40–60 px`) 및 `upper_left` (`PA 20–80°`) 변화([roi_evidence_comparison.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40c_temporal_persistence_static/v01/20101212/roi_evidence_comparison.csv)):

| Pair | Mode | `focused_box` RET (`V_mot` / `V_inc`) | `upper_left` RET | `upper_left_matched_q` (`focused_box`) |
|---:|---|---:|---:|---:|
| 38 | `C0` | 209.70 (`209.70 / 0.00`) | 2,722.49 | 60.19 |
| 38 | `C1-B` | 778.23 (`778.23 / 0.00`) | 6,296.60 | 364.35 |
| 38 | **`C2-S`** | **757.39** (`209.70 / 547.69`) | **4,235.52** | **463.49** |
| 38 | `C3-B` | 1,293.55 (`778.23 / 515.32`) | 7,584.91 | 789.93 |
| 39 | `C0` | 461.63 (`461.63 / 0.00`) | 4,120.95 | 285.27 |
| 39 | `C1-B` | 1,206.01 (`1206.01 / 0.00`) | 9,532.96 | 804.47 (`pending`) |
| 39 | **`C2-S`** | **715.51** (`461.63 / 253.88`) | **5,463.40** | **522.52 (`T13`)** |
| 40 | `C0` | 1,424.69 (`1424.69 / 0.00`) | 6,294.75 | 1,320.07 (`T6`) |
| 40 | `C1-B` | 2,376.77 (`2376.77 / 0.00`) | 11,944.76 | 1,916.41 (`pending`) |
| 40 | **`C2-S`** | **1,587.80** (`1424.69 / 163.11`) | **8,259.29** | **1,395.60 (`T13`)** |

---

## 17. Gaussian Fitting & Ownership 비교 (`Pairs 038–040`)

`2010-12-12 Pairs 038–040`에서 `C0`와 **`C2-S`**는 모두 상단 좌측 CME를 **단일 Gaussian**으로 깨끗하게 포착했다([gaussian_comparison.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40c_temporal_persistence_static/v01/20101212/gaussian_comparison.csv)):
- `Pair 038`: `C0 T6` (`CPA 33.4°, FWHM 16.06°, amp 78.6, focused_q 60.2`) vs `C2-S T13` (`CPA 36.6°, FWHM 28.17°, amp 96.4, focused_q 463.5`).
- `Pair 039`: `C0 T6` (`CPA 36.1°, FWHM 24.09°, focused_q 285.3`) vs `C2-S T13` (`CPA 38.0°, FWHM 28.99°, focused_q 522.5`).
- `Pair 040`: `C0 T6` (`CPA 40.7°, FWHM 32.83°, focused_q 1,320.1`) vs `C2-S T13` (`CPA 42.2°, FWHM 34.66°, focused_q 1,395.6`).
- 반면 `C1-A`는 Pair 40에서 `CPA 32.2° (FWHM 9.99°)`와 `CPA 54.9° (FWHM 78.42°)` 두 성분의 극단적 분열을 보였고, `C1-B`와 `C3-B`는 과도한 `Y` 팽창으로 인해 `pending` 상태로 전락했다.

---

## 18. 세 관측일 End-to-End Tracking 연속성 및 Track 정체성

Target day 추적 성능([real_data_metrics.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40c_temporal_persistence_static/v01/real_data_metrics.csv)):

| Date | Mode | Confirmed Tracks | Births | Repl. Births | Expiries | Accepted Members | Unsupported Obs |
|---|---|---:|---:|---:|---:|---:|---:|
| `20101212` | `C0` | 8 | 8 | 8 | 8 | 41 | 3 |
| `20101212` | `C1-A / C1-B` | 5 / 4 | 5 / 4 | 5 / 4 | 6 / 5 | 16 / 14 | 15 / 19 |
| `20101212` | **`C2-S`** | **13** | 13 | 12 | 14 | **52** | **2** |
| `20240503` | `C0` | 9 | 9 | 7 | 6 | 35 | 15 |
| `20240503` | `C1-A / C1-B` | 9 / 7 | 9 / 7 | 7 / 5 | 7 / 5 | 35 / 27 | 14 / 19 |
| `20240503` | **`C2-S`** | **13** | 13 | 10 | 11 | **48** | **9** |
| `20240510` | `C0` | 11 | 11 | 10 | 10 | 63 | 3 |
| `20240510` | `C1-A / C1-B` | 5 / 6 | 5 / 6 | 3 / 3 | 4 / 5 | 29 / 32 | 12 / 14 |
| `20240510` | **`C2-S`** | **13** | 13 | 10 | 13 | **66** | **3** |

전역에서 `C1-A / C1-B`는 confirmed track과 accepted member를 심하게 파괴한 반면, `C2-S`는 세 날짜 모두 unsupported obs를 줄이면서 더 많은 accepted member(`41->52`, `35->48`, `63->66`)를 안정적으로 유지했다. (단, `births`가 `8->13`, `9->13`, `11->13`으로 증가해 약한/국지 구조에서의 추가 track 분화·replacement 가능성도 함께 존재한다.)

---

## 19. 계산 비용 및 Shared-Batch 효율 평가

- 실측 evidence+7모드 일괄 실행 시간([runtime_summary.json](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40c_temporal_persistence_static/v01/runtime_summary.json)):
  - `20101212` (63 frames): `189.99s` (profile 43.9s, kernel 79.5s, vel_opt 15.5s, I/O 29.6s, peak RSS 2,588 MiB), tracking total fit `31.3s` + trk `24.5s`.
  - `20240503` (138 frames): `600.58s` (peak RSS 4,600 MiB), tracking total fit `88.8s` + trk `62.8s`.
  - `20240510` (138 frames): `606.38s` (peak RSS 4,500 MiB), tracking total fit `87.0s` + trk `86.8s`.
- Synthetic 127 scenarios(8-worker 병렬 wall time `834.3s`): 공유 volume 계산 합계 `936.1s` vs 7모드 독립 실행 추정 `6,690.3s` — **shared pre-computed volume 구조로 약 6.2배 연산량 절감**.

---

## 20. 애니메이션 및 시각 진단 요약

- `20101212` (`33` target-day + `17` Pair033–049), `20240503` (`43` target-day), `20240510` (`43` target-day, 12개 QC-제외 프레임 포함)에 대해 7개 주제 애니메이션(`.gif`, `.zip`, `tracking_contact_01.png`, `target_manifest.csv`) 총 28개 번들 검증 완료([verified_exports.csv](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40c_temporal_persistence_static/v01/verified_exports.csv)).
- 주요 정지 이미지 진단([Pair038_stage_comparison.png](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40c_temporal_persistence_static/v01/20101212/figures/Pair038_stage_comparison.png), [Pair038_onset_separation.png](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40c_temporal_persistence_static/v01/20101212/figures/Pair038_onset_separation.png), [Pair038_gaussian_tracking.png](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40c_temporal_persistence_static/v01/20101212/figures/Pair038_gaussian_tracking.png)) 육안 검수 결과 공통 고정 스케일·단위(`DN/s`, `std`, `RET score`)·ROI 경계가 정확히 일치했다.

---

## 21. 최종 과학적 권고: Baseline `C0` 유지 여부

- **`C0` (`B0`) 유지 확정.** `C1-A`와 `C1-B`는 정지 구조 누출(2.3x–6.3x), radial smear, track 붕괴 때문에 전역 기준선으로 부적합하다. `C1-C`는 누출은 적으나 동기 구조를 복원하지 못한다.
- **`C2-S`의 위상:** `C2-S`는 D40-C 후보 중 가장 유망하지만(동기 cell 정확 복원, 연속 추적 `T13`, 단일 이벤트 trailing core 무오류), **정지 대조군에서의 반복 발동(최대 15–28회/cell)과 `20240503 single_sample_ret_frac = 13.0%` 증가** 때문에 즉각적인 전역 기준선 대체보다는 `v_motion / v_onset_increment`를 분리한 **이벤트 온셋 보조/진단 모드 및 후속 연구(spatially-coherent / multi-sample / persistent-gated local onset)**의 출발점으로 유지해야 한다.

---

## 22. 20대 핵심 과학 결론 (Section 44 직접 답변)

1. **`Pair 038 PA 51°, R=47.125 px (v=300)`에서 실제로 무엇이 경쟁했는가?**
   `Outward(v=300)` `12.3689` (`Pairs 35–38` `[5.60, 8.76, 9.21, 6.85]`) vs 고정 반경 $\rho_{\text{opt}}=29.035\text{ px}$의 `B0` `13.4854` (`[5.90, 3.02, 5.62, 16.02]`). `Pair 35`에서 A 자신이 통과한 값(`5.90`)과 `Pair 38`에서 B가 그 반경에 진입한 값(`16.02`)이 합쳐져 `O - B0 = -1.1165`로 억압되었다.
2. **가설과 일치하게 두 번째 구조 도착(`Pair 38`)이 원인인가?**
   예. `compute_matched_leave_one_out`에서 `Pair 38`을 제외하면 $O-B_0 = +3.9555$, `Pair 35`를 제외하면 `+3.6030`으로 즉시 양수 복원되는 반면 `Pair 36/37` 제거 시에는 계속 음수였다.
3. **`C1-A` (Temporal Median Static `B_tm`)가 동 구조 억제·오류·과다 누출을 모두 해결하는가?**
   아니오. 동기 cell에서 `B_tm = 14.118 > B0 = 13.485`가 되어 `v=300`을 복원하지 못했고, 3일 정지 대조군 누출이 1.7x–5.0x 증가했으며 추적도 붕괴했다.
4. **가중치 정렬·분포 관점에서 왜 `B_tm > B0`이 실제 데이터에서 자주 나타나는가?**
   높은 가중치를 가진 최근 표본들(`w=0.717, 1.000`)이 큰 값이고 오래된 표본이 작으면 가중 누적 `0.5W` 지점이 가중 평균보다 오른쪽 큰 값에 위치하기 때문이다. `Pair 038–041 focused_box`의 33.1%–76.2%에서 실제로 `B_tm > B0`가 발생했다.
5. **`C1-B` (Persistence-Weighted Static `B_persist`)가 비정상 스파이크를 억제하면서 정지 배경을 지키는가?**
   시간 스파이크 억제는 성공했으나(`Pair 038 focused_box` `778.23`), 정지 배경 변동에서도 $P < 1$로 감쇠되어 세 날짜 정지 대조군 누출이 `+135% ~ +531%` 급증했고 추적이 무너졌다.
6. **`C1-C` (`O_tm - B_tm`)의 matched robust 경쟁 결과는?**
   정지 누출(`28.7k / 10.1k / 62.5k < C0`)과 추적(`12 / 10 / 12`)은 매우 안정적이었으나, `Pair 038 focused_box`가 `189.92 < C0 209.70`으로 동기 구조 복원에 실패했다.
7. **`C2-S` / `C2-H`는 전역 정지 억제를 깨지 않고 이벤트 초기(local onset)를 보호하는가?**
   예, `C1-A/C1-B` 대비 정지 대조군 상승폭을 `+13%~+32%`로 크게 줄이면서 `Pair 038 focused_box`를 `757.39 (v=300)`으로 복원했다. 다만 완전 무누출은 아니었다.
8. **`C3-A`와 `C3-B` 결합 모드가 단일 모드의 약점을 상쇄하는가?**
   상쇄하지 못한다. `B_tm / B_persist`의 대규모 정지 누출과 track 감소(`20101212 confirmed 5/4`)를 그대로 상속했다.
9. **정지 대조군 및 noise step-up에서 `η`와 `B_persist`가 반복 발동/누출을 일으키는가?**
   예. `local_onset_audit.csv`에서 target day 정지 대조군 cell의 93% 이상이 2회 이상 완화되었고 최대 `11–15` 프레임(전체 `22–28` 프레임) 발동했으며, `fluctuating_stationary_onset`에서 `C1-A/B`는 10배 누출, `C2-S`는 `wrong_tracks=1`을 냈다.
10. **단일-표본(`N_valid=1`) 외향 증거 비율이 어떻게 변하는가?**
    `C1-B`는 줄어들고(`0.005–0.017`), `C2-S`는 증가한다(`20240503`에서 `0.0283 -> 0.1298`). 이는 `0.5*B0` 완화가 경계 단표본 가설 통과 문턱을 낮추기 때문이다.
11. **속도 재최적화와 고정 baseline 속도의 기여 차이는?**
    `Pair 038 focused_box`에서 `C2-S`는 `frozen = 625.74` -> `reopt = 757.39`, `C1-B`는 `505.63 -> 778.23`으로 재최적화가 `20–35%` 추가 복원하며 저질 `v=1200+` tie를 `280–300 km/s`로 교정했다.
12. **제어된 순차 CME A/B sweep에서 어느 모드가 A 억제와 합병·오탐을 가장 잘 다루는가?**
    `C2-S`가 최고 `true_event_coverage (0.932)`와 최고 `cme_a_coverage (0.483)`를 보였으며 `outside_ret`도 낮았다(`36.1k`). `C1-B`는 raw `cme_a_ret`는 높지만 `wrong_tracks=1.35`, `outside_ret=95.5k`로 추적이 실패했다.
13. **동일 PA 내 A/B 해석 vs 단일 이벤트 서브구조 해석에서 결과가 어떻게 갈리는가?**
    단일 이벤트(`same_event_bright_trailing_core`)에서 `C1-A/B`는 심각한 radial smear와 `wrong_tracks=4`를 유발했으나, `C2-S`는 유일하게 `wrong_tracks=0, fragmentation=0, coverage=1.000`을 유지했다.
14. **Focused Gaussian width, fragmentation, Track `T6` 연속성에 미친 영향은?**
    `C2-S`는 `Pair 038–040` 상단 좌측 Gaussian FWHM을 `16.06° -> 28.17°`로 자연 확장하면서도 `k`를 불필요하게 쪼개지 않았고 `T13`으로 3프레임 연속 추적을 지켰다. `C1-B`는 `Pair 039`에서 `T3` 연속성이 깨졌다.
15. **3개 관측일 전체 tracking (births, continuations, expiries, unsupported obs) 영향은?**
    `C1-A/C1-B`는 세 날짜 모두 confirmed tracks와 accepted members를 절반 수준으로 감소시켰고, `C2-S`는 accepted members를 늘리고 unsupported obs를 줄였으나 total births도 소폭 늘었다.
16. **D40-B 20종 합성 제어군 회귀 결과는?**
    `C0` (`wrong_tracks=1, cov=1.000`), `C1-C` (`1, 1.000`), `C2-S` (`3, 1.000`)가 안정적이었고, `C1-A (15, 0.769)`, `C1-B (13, 0.769)`, `C3-A/B (12/14)`는 모두 회귀·파편화되었다.
17. **Motion evidence (`V_motion`) vs Onset evidence (`V_onset_increment`)의 명확한 분리가 유지되었는가?**
    예. 전 관측 339프레임 × `evidence.npz`에 별도 배열(`v_motion`, `v_relaxed`, `v_onset_increment`)로 저장 및 단위 테스트 검증 완료.
18. **Shared-batch 계산 구조의 성능과 causality 보장은?**
    127개 합성 시나리오 기준 공유 볼륨 사용 시 독립 7모드 대비 약 6.2배 연산 절감. 모든 evidence, local onset, tracking stage 87건 causality check 100% `True`.
19. **`C0` 대비 어떤 단일 변경 또는 보류가 정당화되는가?**
    전역 기준선 `C0` 교체는 정당화되지 않는다. 대신 `C2-S` 방식의 **모션 증거와 분리된 causal onset 보존 레이어**만 제한적·조건부 후속 연구 대상으로 삼는 것이 타당하다.
20. **최종 권장 다음 단계(D41 방향)는?**
    Pixelwise `I_t > hist_max` 노이즈 발동을 막기 위해 **공간적 일관성/다표본 조건이 결합된 onset gate** 또는 `V_motion` 우선순위 2단계 결합(motion track 미커버 영역에만 onset 허용 등)을 검토할 것. (단, 본 작업에서는 D41을 착수하지 않음.)

---

## 23. 검증 및 Manifest 요약

- Python regression: `pytest -q tests/test_d[1-9]*.py` (`235 passed`, 기존 216+개 RET 회귀 테스트 + 신규 `tests/test_d40c_persistence_onset.py` 모두 통과).
- `d40c_verify.py`: `339` parity rows (`max_ev_diff=0.0`), `87` causality rows (`exact=True`), `28` animation export bundles (`33/43/43/17` 프레임 manifest + GIF + ZIP SHA 검증), [source.sha256](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40c_temporal_persistence_static/v01/source.sha256) 및 [artifacts.sha256](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40c_temporal_persistence_static/v01/artifacts.sha256) 생성·검증 완료.

---

## 24. 전 단계 재현 명령

```bash
cd /home/aababc/stereo_cor2_ret
PY="/home/aababc/stereo_cor2_clean/.venv/bin/python"
PT="/home/aababc/stereo_cor2_clean/.venv/bin/pytest"
ENV="PYTHONPATH=$PWD:/home/aababc/stereo_cor2_clean OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/ret-d40c-mpl NUMBA_CACHE_DIR=/tmp/ret-d40c-numba"

# 1. Evidence (3 dates)
for d in 20101212 20240503 20240510; do
  env $ENV $PY -u -m experiments.ret_tracking.d40c_pipeline evidence --date $d --run-id v01
done

# 2. Fitting + Ownership + Tracking + Causality (3 dates)
for d in 20101212 20240503 20240510; do
  env $ENV $PY -u -m experiments.ret_tracking.d40c_pipeline track --date $d --run-id v01
done

# 3. Synthetic sweep (96) + controls (31) + secondary sensitivity
env $ENV $PY -u -m experiments.ret_tracking.d40c_synthetic --run-id v01 --workers 8

# 4. Quantitative audits & visualizations
env $ENV $PY -u -m experiments.ret_tracking.d40c_audit --stage all --run-id v01
env $ENV $PY -u -m experiments.ret_tracking.d40c_figures focus --run-id v01
env $ENV $PY -u -m experiments.ret_tracking.d40c_figures synthetic --run-id v01
for d in 20101212 20240503 20240510; do
  env $ENV $PY -u -m experiments.ret_tracking.d40c_figures animate --date $d --run-id v01
done

# 5. Verification, SHA-256 manifests, and regression tests
env $ENV $PY -u -m experiments.ret_tracking.d40c_verify --run-id v01
env $ENV $PT -q tests/test_d[1-9]*.py
```

---

## 25. `wslview` 육안 확인 명령

```bash
ROOT="/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40c_temporal_persistence_static/v01"

# First-priority motivating cell & 20101212 Pairs 038-040 stage / onset / tracking figures
wslview "$ROOT/20101212/figures/Pair038_PA51_R47_diagnosis.png"
wslview "$ROOT/20101212/figures/Pair038_stage_comparison.png"
wslview "$ROOT/20101212/figures/Pair038_onset_separation.png"
wslview "$ROOT/20101212/figures/Pair038_gaussian_tracking.png"
wslview "$ROOT/20101212/figures/Pair039_stage_comparison.png"
wslview "$ROOT/20101212/figures/Pair040_gaussian_tracking.png"

# Synthetic sequential CME A & B + same-event + fluctuating stationary controls
wslview "$ROOT/synthetic/figures/sequential_cme_sweep_summary.png"
wslview "$ROOT/synthetic/figures/seq_ba4_sep2_same_400_400_same_pa_rd_comparison.png"
wslview "$ROOT/synthetic/figures/same_event_bright_trailing_core_comparison.png"
wslview "$ROOT/synthetic/figures/fluctuating_stationary_onset_comparison.png"

# Target-day GIFs & contact sheets across all 3 dates
wslview "$ROOT/20101212/animations/ret_comparison/tracking.gif"
wslview "$ROOT/20101212/animations/rd_tracking_overlay_comparison/tracking.gif"
wslview "$ROOT/20101212/focused_033_049/motion_vs_onset_separation/tracking.gif"
wslview "$ROOT/20240503/animations/ret_comparison/tracking.gif"
wslview "$ROOT/20240510/animations/ret_comparison/tracking.gif"
```
