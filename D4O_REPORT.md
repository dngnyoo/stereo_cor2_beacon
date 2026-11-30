# RET-D4-O | Overlap-weighted Gaussian grouping

## 실험 설계

두 H2 성분이 겹치는 곳에서만 reconstruction loss를 비교하면, 동일 CME의 angular peak와 이웃한 독립 구조를 구분할 수 있는지 평가했다. 2010-12-12 T7/T8/T9의 동일 CME 소속은 기존 연구의 working hypothesis다. T9의 낮은 속도를 separation 기준으로 사용하지 않았다. 20240503 및 20240510 대조군의 물리적 membership은 불확실로 기록했다.

실험 환경은 `experiment/ret`, HEAD `fdebb6719693cdcd7d5ebabe8d4c53ff3cfac46a`였다. Protected main `a56e40cf1257cc1b9405b6afaa928c0196bd449f`와 기존 RET 산출물을 읽었다. 별도 D4 실험 산출물은 확인되지 않았다. D2-J에 저장된 projection과 valid mask를 원본 분석 입력으로 사용했고, 저장된 3D positive outward volume의 velocity max와 일치함을 확인했다. 원본 ST0, D1-E2 best-static, D1-F1 6시간 trailing/τ=3시간, R0 조건이 적용된 자료다. D2-I seed ID 및 좌표를 그대로 사용했다.

### 공통 fitting domain과 competitor 통제

동일 pair의 separate 및 merged fit은 D2-J valid common ROI(기본 25°/16 px)와 관측된 zero-evidence cell을 공유한다. 원래 D2-J의 10°/8 px와 45°/28 px에 같은 fit을 평가해 domain 민감도를 확인했다. PA는 circular difference를 사용한다. D2-J 규칙에 따라 넓은 ROI와 겹치는 인접 후보의 25°/16 px ROI를 common domain에 합쳤다. 대상 외 후보의 D2-I fit은 두 가설에서 동일한 값으로 고정했다. 모든 고정 후보 합을 관측값에서 빼고 0에서 clip한 target을 기본 fitting/evaluation 입력으로 사용했다. 보조 평가에서는 fit을 고정한 상태로 뺄셈을 제거했다. 이 변환이 실제 관측을 물리적으로 분리한다는 가정은 하지 않았다.

별도 competitor가 없고 layout과 기본 domain이 일치한 실측 사례는 D2-J fit을 로드했다. 그 외에는 기존 D2-J `fit_layout`로 additive SSE를 최소화했다. H2는 `(A, θ₀, r₀, σθ, σr, b, c)`의 7개 parameter를 쓰며, circular PA 차이 `x`에서 중심선은 `r₀ + bx + cx²`다. 기존 [1.5°,120°], [1,60] px angular/radial width bounds, slope ±2, curvature ±0.04, PA/r 중심 seed 범위 +8°/4 px padding, max 250 evaluations/start, tolerance 10⁻⁸을 사용했다. Multi-seed layout은 seed 중심들과 그 평균을 기존 초기점으로 사용한다. 평가 loss별 refitting은 없다.

### Loss와 support

`P`를 pair target, `a=G_A`, `b=G_B`, `m=G_AB`, `W=min(a,b)`로 둔다. 같은 valid domain에서 `W`는 separate fit에서 한 번 계산된다. Shape control은 두 amplitude만 1로 바꾼 H2 shape의 min으로 가중치를 구하고, reconstruction에는 원래 amplitude를 유지했다.

| Loss | Separate | Merged | Normalization denominator |
| --- | --- | --- | --- |
| L0 | Σ(P−a−b)² | Σ(P−m)² | ΣP² |
| L1 | Σ[(P−a)²+(P−b)²] | Σ(P−m)² | ΣP² |
| L2 | ΣW[(P−a)²+(P−b)²] | ΣW(P−m)² | ΣWP² |
| L3 | ½ΣW[(P−a)²+(P−b)²] | ΣW(P−m)² | ΣWP² |
| L4 | ΣW(P−a−b)² | ΣW(P−m)² | ΣWP² |
| L5 | ½ΣW[abs(P−a)+abs(P−b)] | ΣW abs(P−m) | ΣWP |

Δ는 separate−merged다. 양수는 merge 선호, 음수는 separate 선호다. Float64 machine ε를 해당 합의 scale에 적용해 overlap 또는 normalization denominator가 수치적으로 무의미한 행을 `unsupported`로 기록했다. 이 계산은 merge threshold가 아니다. Gaussian tail에서 계산 가능하다는 사실도 물리적으로 충분한 overlap을 보장하지 않는다. `overlap_diagnostics.csv`에는 같은 valid domain의 ΣW, ΣW/Σmax(a,b), ΣW/Σa, ΣW/Σb가 있고, shape 행은 그에 해당하는 unit-peak 기반 값이다. L1 separate mean과 weighted loss의 mass당 값도 저장했다.

Coverage는 pair target의 fit ROI와 full valid domain, seed별 기존 10° × 5 px local ellipse에서 따로 측정했다. Ground-truth component arrays가 있는 synthetic case에는 그 evidence fraction으로 prediction을 배분해 truth별 recovery를 평가했다. 실측 diagnostic ownership은 full valid domain의 원본 projection 및 전체 후보를 입력으로, I1 normalized와 I3 residual-aware를 기존 patch sampler에 적용했다. Separate의 두 owner mask는 비교 시 union을 취했다. 원본 D2-J J0 masks의 T7/T8 outer, T9 trailing, 다른 track 영역과 겹치는 개수 및 observed patch leading radius를 기록했다. Reference mask agreement는 labeling accuracy가 아니다.

## 결과

**L2는 자동 CME grouping 기준으로 채택하기 어렵다.** T7/T8의 9개 공유 frame 모두에서 merge를 선호했지만, 독립 synthetic layout 5개 중 4개와 소속이 불확실한 2010년 이웃 비교 45개 중 43개에도 같은 선호를 보였다. L3로 평균을 내면 일부 판정이 개선되지만, 한 peak를 거의 전부 잃은 merged fit이 계속 이겼다.

### Synthetic controls와 separation sweep

기본 25°/16 px, amplitude weight, clipped subtraction 기준의 **merge 선호 수**다. 모든 case의 raw·normalized 손실과 분모는 CSV에 있다.

| 집합 | 비교 수 | L0 | L1 | L2 | L3 | L4 | L5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthetic same-CME layout | 5 | 0 | 5 | 4 | 4 | 1 | 4 |
| Synthetic independent layout | 5 | 0 | 5 | 4 | 3 | 0 | 3 |
| 2010 reference seed pairs | 24 | 0 | 24 | 18 | 17 | 1 | 15 |
| 2010 reference vs neighbors | 45 | 0 | 45 | 43 | 31 | 7 | 32 |
| 2010 grouping order, second stage | 21 | 0 | 21 | 21 | 21 | 0 | 20 |
| 2024 membership uncertain | 8 | 0 | 8 | 5 | 3 | 0 | 3 |
| Synthetic separation sweep, independent | 20 | 0 | 20 | 14 | 14 | 0 | 15 |

2024년 weighted loss에서 2개 비교가 unsupported였다. Sweep에서는 L2–L4에서 3개, L5에서 2개가 unsupported였다. Synthetic에서 `G-S10`은 two radially separated features를 하나의 outer/trailing layout으로 분류해 same-CME working hypothesis를 시험했다. 원본 D2-G의 separate 기대값은 spatial fitting 기준이었다.

- **Distant weak peak, G-S14.** L2 normalized Δ = +0.00658로 merge, L3 = −0.49318로 separate였다. Merged whole-domain normalized SSE는 0.06112, full valid absolute error 375.12였고 weak seed footprint의 evidence recovery는 사실상 0%였다. 전체 evidence recovery 약 82.8%가 weak peak 보존을 가렸다.
- **Outer plus trailing, H-outer_trailing.** L2/L3는 +0.59864/+0.24177로 merge였다. Merged outer truth evidence recovery는 98.9%, trailing truth는 3.35%였다. Trailing seed ellipse 내부는 약 0.00065%만 회수했다. 다른 outer/trailing synthetic인 G-S10은 L2부터 separate를 선호해 결과가 geometry와 intensity에 의존했다.
- **독립 구조와 valley.** H-neighbors 및 H-weak는 L2와 L3 모두 merge였다. H-weak의 true weak component mass는 2.63%만 회수했다. Deep valley G-S06에서도 L2가 이기고 한 seed는 거의 사라졌다. 정규화된 L3 Δ는 반올림 시 0.00000이므로 이 행의 수치상 부호는 사실상 미세하다.
- **Separation sweep.** 두 Gaussian의 angular/radial σ를 9°/4 px로 고정했다. Separate fit은 truth가 additive SSE를 정확히 0으로 만드는 해이므로 그대로 사용했고, merged에는 동일 H2 solver를 적용했다. 동일 amplitude에서 40–72°는 L2가 separate를 골랐지만, 96°와 120°에서는 merge 선호가 재등장했다. 120°의 W mass는 4.93×10⁻⁸, overlap IoU는 1.37×10⁻¹¹, raw L2 Δ는 7.05×10⁻²²인데 normalized Δ는 +0.500에 가까웠다. 이 비율에는 물리적으로 유의미한 support가 거의 없다. 약한 peak amplitude를 0.2배로 줄이면 4–96° 전 구간에서 L2와 L3가 merge였다. 150°에서는 두 amplitude 조건 모두 L2가 unsupported였다. L4는 supported 17개 모두 separate를 골랐다.

### 2010-12-12, Pair 36

아래는 같은 fit을 사용한 normalized Δ다. 0보다 크면 merged loss가 작다. T9/T10의 큰 값은 극히 작은 denominator와 함께 해석해야 한다.

| 비교 | L0 | L1 | L2 | L3 | L4 | L5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T7 vs T8 | −0.058 | +0.875 | +0.593 | +0.232 | −0.120 | +0.162 |
| T7 vs T9 | −0.074 | +0.891 | +0.571 | +0.208 | −0.149 | +0.152 |
| T8 vs T9 | −0.167 | +0.824 | −0.322 | −0.752 | −1.158 | −0.584 |
| T7 vs T10 | −0.046 | +0.954 | +0.234 | −0.383 | −0.766 | −0.148 |
| T8 vs T10 | −0.098 | +0.901 | +0.374 | −0.186 | −0.221 | −0.135 |
| T9 vs T10 | −0.227 | +0.773 | +3786.373 | +1891.941 | +3794.473 | +6745.838 |
| (T7,T8) vs T9 | −0.070 | +0.820 | +0.653 | +0.287 | −0.050 | +0.286 |
| (T7,T9) vs T8 | −0.087 | +0.855 | +0.637 | +0.234 | −0.128 | +0.158 |
| (T8,T9) vs T7 | −0.076 | +0.866 | +0.551 | +0.180 | −0.124 | +0.167 |

Pair 36 T7/T8의 (mass, IoU, F_A, F_B)는 (383.96, 0.05954, 0.08861, 0.15357), (T7,T8) vs T9는 (655.17, 0.08434, 0.09924, 0.35982)였다. T9/T10의 overlap mass는 약 0.00127이었다. 그 사례에서 merged whole-domain normalized SSE는 0.318, T10 local seed recovery는 사실상 0%였다.

T7/T8의 L2·L3 merge 선호는 Pair 34–42의 공유 관측 9/9에서 유지됐다. L4는 Pair 42에서만 merge였다. T9가 함께 관측된 Pair 36–42에서 outer=(T7,T8)와 T9의 최종 병합은 L2·L3 7/7, L4 0/7이었다. 다만 **L2의 두 단계 모두 merge**는 (7,8)부터 7/7, (7,9)부터 7/7, (8,9)부터 1/7이었다. L3는 각각 7/7, 7/7, 0/7이었다. Pair 36에서는 처음부터 T8/T9를 비교할 때 별개를 선호하고, 그 결합을 가정한 두 번째 비교에서는 전체 merge를 선호했다. 두 단계의 별도 pair target과 고정 competitor 때문에 이 비교는 greedy tracker 실행이 아니며, transitivity를 검증하는 반례다. Pair 43–44에서 빠진 seed는 생성하지 않았다.

### 실제 patch footprint와 coverage

Pair 36의 outer vs T9 comparison이다. 각 열의 분모는 D2-J J0 mask이며 normalized와 residual은 참조 mask 자체가 다르다.

| 배분 | 가설 | Outer retained | Trailing retained | 다른 owner patch 유입 | Leading radius |
| --- | --- | ---: | ---: | ---: | ---: |
| I1 normalized | Separate | 102/102 | 34/34 | 5 | 74.04 px |
| I1 normalized | Merged | 102/102 | 34/34 | 9 | 74.04 px |
| I3 residual-aware | Separate | 92/98 | 28/28 | 3 | 73.26 px |
| I3 residual-aware | Merged | 98/98 | 16/28 | 3 | 74.04 px |

Merged fit의 σθ/σr는 26.44°/10.16 px, separate outer의 28.81°/7.05 px 및 trailing의 12.09°/5.95 px보다 radial 방향으로 넓었다. Merged fit의 bound hit는 없었다. Merged common-domain normalized SSE 0.145, absolute error 3,307, explained mass 6,741, residual 1,655였다. T9 seed ellipse의 recovery는 36.2%였다. Leading radius가 보존돼도 내부 patch 손실을 가릴 수 있다. I1은 normalized responsibility의 forced allocation 때문에 위 사례에서 원래 footprint를 다 유지하면서 competitor 유입도 늘었다.

20240503 Pair 17의 (T2,T3)는 L2 separate, 같은 frame의 (T1,T3), (T2,T4)는 merge였다. Pair 137의 (T13,T14)도 L2 merge였지만 L3에서는 separate였다. 20240510 slow NE가 있는 Pair 132의 (T18,T19), Pair 137의 (T18,T21)은 weighted 비교 자체가 unsupported였다. Pair 137의 (T18,T20), (T21,T22)는 L2/L3 merge를 선호했다. 소속은 모두 uncertain으로 유지했다. Pair 134에는 관측 seed가 하나뿐이어서 이 pairwise 평가에 포함할 수 없었다.

### Sensitivity와 해석

Shape-only weighting에서 L2의 상태가 바뀐 경우는 실측 98개 중 1개, main synthetic 10개 중 0개, sweep 20개 중 1개였다. Unequal amplitude 120° sweep에서는 shape-only가 amplitude의 unsupported를 merge로 바꿨다. 약한 성분 보존이 회복되지 않았고, near-zero overlap에서 물리적으로 의미 없는 score를 더 자주 계산할 수도 있었다.

고정 competitor subtraction을 제거하면 실측 L2/L3 상태가 각각 7개 바뀌었다. 기본 fit을 유지한 채 10°/8 px로 평가하면 실측 L2가 1개 바뀌었고 45°/28 px에서는 바뀌지 않았다. 이 결과는 기존 fit에 대한 평가-domain sensitivity다. 다른 domain에서 fit을 새로 구한 것이 아니다. L2의 separate 항을 평균으로 바꾸는 L3는 독립 synthetic merge를 4/5 → 3/5, 이웃 실측 merge를 43/45 → 31/45로 줄였다. 산술적 count 차이가 결과 일부를 설명한다. L4는 L2와 반대로 모든 supported sweep 및 21개 whole-CME 2단계 비교에서 separate를 선호했다. Additive SSE 최적화가 목표인 기존 fit 및 Gaussian 모델 수의 표현력 차이가 반영된 결과다.

## 연구 질문에 대한 답

1. **Distant independence**는 overlap 제한만으로 판별되지 않았다. Equal-amplitude 96°·120°에서 merge 선호가 돌아왔고 unequal-amplitude 4–96°에서 이어졌다.
2. **T7/T8**은 L2와 L3 모두 관측 9/9에서 merge를 선호했다.
3. **Outer + trailing 단일 H2**도 L2/L3가 7/7에서 선호했지만 Pair 36 I3 trailing patch는 28개 중 16개만 유지했다.
4. **Sum → mean**은 일부 잘못된 merge를 제거했다. G-S14, Pair 36 T7/T10, T8/T10에서 선호가 뒤집혔다. H-neighbors와 H-weak는 계속 merge였다.
5. **Overlap-weighted additive SSE**의 판단은 크게 달랐다. L4는 Pair 36의 outer+trailing을 separate로 선택했다. 반면 2024 case 2개는 support 부족이어서 판단하지 않았다.
6. **Shape-only**는 unequal-amplitude 문제를 해결하지 못했다. 수치 support 및 magnitude를 바꿨지만 대규모 판정 개선은 없었다.
7. **Overlap 승리와 non-overlap 손실은 공존**했다. G-S14의 weak peak, H-outer_trailing의 trailing peak, 실측 Pair 36 I3에서 관찰됐다.
8. **Same-CME와 neighbor 구별**에 충분한 evidence가 없다. Synthetic에서 같은 CME와 독립 구조 양쪽 모두 L2 merge 4/5였다. 실측 이웃의 membership은 미확정이다.
9. **Frame과 순서에 대한 안정성**은 T7/T8의 반복된 비교에서 높았으나 세 구조의 pairwise order에서는 성립하지 않았다. Subtraction sensitivity도 남았다.
10. **자동 grouping 기준으로 채택할 근거가 부족**하다. Overlap은 두 모델이 어디서 경쟁하는지 보여 주는 diagnostic으로 쓸 수 있다. Fringe의 normalized score가 양수라는 이유로 merge를 적용할 수 없다.

## 실행 및 검증

최종 run `v02`는 총 128개 비교, 231개 신규 solver 호출을 완료했다. 5개 archived D2-J hypothesis fit과 sweep의 analytic separate fit 20개를 재사용했다. 기록상 모든 fit이 수렴했고 신규 fit 101개는 하나 이상의 parameter bound에 닿았다. 실행 wall 121.20 s, peak RSS 326.77 MiB였다. 별도로 D2-H/I/J 및 D4-O 선택 테스트 **25개가 통과**했다. `v01`은 patch scorer에 list 대신 ndarray를 넘겨야 하는 caller 오류로 중단됐고, 수정 후 새 경로 `v02`를 사용했다. 기존 실험이나 main 소스 변경은 없다. E1 pipeline 재실행, commit, push는 수행하지 않았다.

```bash
cd /home/aababc/stereo_cor2_ret
export PYTHONPATH=/home/aababc/stereo_cor2_clean:/home/aababc/stereo_cor2_ret
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/e1-mpl
p=/home/aababc/stereo_cor2_clean/.venv/bin/python
"$p" experiments/ret_tracking/run_d4o_overlap_grouping.py --run-id repro01
env -u PYTHONPATH "$p" -m pytest -q -p no:cacheprovider \
  tests/test_d4o_overlap_loss.py tests/test_d2h_curved_gaussian.py \
  tests/test_d2i_patch_ownership.py tests/test_d2j_whole_cme_h2.py
```

정량 결과는 `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d4_overlap_weighted_grouping/v02/`의 `pairwise_loss_comparison.csv`, `overlap_diagnostics.csv`, `synthetic_separation_sweep.csv`, `seed_coverage_diagnostics.csv`, `patch_ownership_diagnostics.csv`, `grouping_order_diagnostics.csv`에 있다. `fit_log.csv`는 layout별 파라미터와 bound 및 source, `runtime.json`은 자원 사용, `skipped_cases.csv`는 관측 seed 누락을 기록한다. `../logs/`에 실행 및 regression 로그가 있다. 133개 PNG를 검증된 `diagnostic_pngs.zip`에 묶었다. Overlap contours는 peak W의 10%와 50%를 표시하며 시각화 목적이다.

```bash
v=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d4_overlap_weighted_grouping/v02
wslview "$v/figures/synthetic_separation_sweep.png"
wslview "$v/figures/G-S14_distant_weak_loss.png"
wslview "$v/figures/20101212_p036_7_vs_8_models.png"
wslview "$v/figures/20101212_p036_7-8_vs_9_loss.png"
wslview "$v/figures/20101212_p036_7-8_vs_9_rd.png"
wslview "$v/figures/20240503_p017_2_vs_3_models.png"
wslview "$v/figures/20240510_p132_18_vs_19_rd.png"
explorer.exe "$(wslpath -w "$v")"
```
