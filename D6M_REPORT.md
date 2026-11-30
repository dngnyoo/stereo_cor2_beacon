# RET-D6-M | Peak-guided Angular Gaussian Model Selection

## 결론

**M1–M4 모두 정당화된 병합이 0건이었다.** Duplicate-area objective로 최종 후보가 줄어든 경우는 amplitude가 0이 된 성분을 제거한 결과였다. 20240503의 target-day 후보는 M0 223 → M4 205개로 줄었지만 B2는 18 observed instances였다. 2010-12-12의 representative dominant ID switch는 M0처럼 1회 남았고, M4는 reference outer patch 보존에서 더 나빴다.

## 입력과 후보 수 감사

RET `experiment/ret` HEAD `fdebb6719693cdcd7d5ebabe8d4c53ff3cfac46a`에서 실행했다. D4-O/A/F의 same-domain loss와 D5의 radial information loss, D6의 angular candidate/ownership 결과를 참조했다. 세 날짜의 기존 D6-B `angular_profiles.npy[:,1]`을 그대로 읽었다. QC와 validity는 기존 D6와 같다. M0는 기존 `angular_fit`을 그대로 실행해 날짜별 후보 parameter와 peak ID를 (10^{-8}) 수치 허용 범위에서 확인했다. M0 replay의 track history와 O1/O2 full/FWHM owner arrays도 archive와 일치했다.

| UTC date | Raw local maxima | Smoothed maxima | Prominence 통과 | Prominence+distance | 최종 validity 통과 = M0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20101212 | 1667 | 652 | 132 | 126 | 126 |
| 20240503 | 2325 | 915 | 232 | 223 | 223 |
| 20240510 | 1390 | 614 | 202 | 195 | 195 |

표는 target-day에서 D6 QC가 허용한 frame의 합이다. Peak prominence-only count는 거리 조건 없이 계산한 control이며, joint count는 SciPy `find_peaks`의 실제 적용 순서를 유지한다. D6의 frame-max normalization, mask-aware circular 2° smoothing, min separation 15°, relative prominence 0.10과 validity 조건을 바꾸지 않았다. PAs와 normalized/absolute strengths는 `peak_extraction_audit.csv`에 있다.

M0에서 모든 retained peak가 Gaussian 하나가 됐다. Archive B2 observed instances는 82/18/80이었다. 세 날의 최소 profile maxima는 모두 약 (2\times10^{-6})였는데도 해당 frame에서 각각 4/2/8개 peak가 유지됐다. 20101212 Pair 33에서는 max (4\times10^{-6})에서 3개가 유지됐다. 20240503 Pair 121은 absolute profile max 3.08에서도 11개가 유지됐다. D6-B와 B2는 후보 정의와 intensity admission이 달라 원인의 정량 분해는 불가능하다. 이번 통제에서 확인한 것은 **초기 peak count 자체가 이미 높았고**, model selection이 그 차이를 대체로 없애지 못했다는 점이다.

## 수학과 구현

각 (G_k=a_k\exp[-\operatorname{wrap}(\theta-\mu_k)^2/(2\sigma_k^2)])를 동일 full valid circular PA bins에서 평가했다. (S=\sum_kG_k), (E=\max_kG_k), (D=\sum(S-E)\Delta\theta)에서 uniform PA step은 1°다. M0는 원래 peak-wise SSE fit, M1은 Σ(P−S)², M2는 Σ|P−S|, M3는 Σ|P−S|+D, M4는 Σ|P−E|+D다. 비교에서 M1의 denominator는 ΣP², M2–M4는 ΣP이며 raw loss와 함께 저장했다.

M2–M4는 original SSE fit으로부터 전체 scene을 각 objective에 맞게 최적화했다. M1은 원래 SSE optimum을 시작 모델로 유지했다. Circular order의 인접 원래 peak 쌍마다 다른 성분을 고정하고 separate 두 개와 merged 하나를 각각 직접 fit했다. Separate 초기값에는 현재 fit과 원래 peak 위치, merged에는 원래 peaks, 기존 fitted centers/width, fixed additive background를 뺀 원래 positive profile에서 pair support로 가중한 circular centroid를 사용했다. 중심·폭을 평균으로 결정하지 않았다. D6 bounds (0\le a\le2\max(P)), (1.5°\le\sigma\le120°), 내부 중심 −180°–540°와 동일 tolerance (10^{-8})를 유지했다. Unit-box L-BFGS-B, exact analytic almost-everywhere gradient, start당 최대 250 iterations/evaluations를 사용했으며, final iterate 외에 가장 작은 feasible objective도 유지했다. Kink에는 sign=0 또는 deterministic max branch를 사용했다.

**Nested control**은 merged 해를 그대로 복사하고 amplitude 0인 성분을 하나 추가한다. 동일 bounds와 fixed competitors에서 그 separate 해의 (S,E,D)는 merged와 같다. 따라서 진정한 최적화에서 separate optimum이 merged보다 클 수 없다. 독립 start의 separate 최적화 결과와 이 nested copy 중 더 낮은 값을 공정한 separate 비교값으로 삼았다. 정규화된 엄격한 개선이 수치 tolerance (10^{-8})보다 클 때만 greedy merge를 받아 전체 scene을 같은 objective로 재최적화하도록 했다. 이 비교에서 어떤 merge도 조건을 충족하지 않았다. 좁은 모델에 대한 명시적 선호를 별도로 도입하지 않은 결과다. 무한정 늘리는 자동 component search로 해석하면 안 된다.

Exact zero-amplitude component는 track candidate에서 제거했지만, merge로 집계하지 않았다. Fitted centers/widths가 (10^{-8}) 이내로 겹치는지도 기록했으며, smallest-amplitude ranking으로 reject하는 heuristic은 없다. 각 original peak의 reconstructed value를 따로 기록했다. Original peak ID는 각 frame의 angular bin이며 temporal ID는 최종 Gaussian에서만 발급한다.

## 후보 선택 결과

| UTC date | M0 | M1 | M2 | M3 | M4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20101212 | 126 | 126 | 126 | 119 | 116 |
| 20240503 | 223 | 223 | 223 | 212 | 205 |
| 20240510 | 195 | 195 | 194 | 190 | 182 |

전체 실측 history에서 방법마다 1509개 pair proposal을 검사했다. Nested guard 전의 apparent wins는 M1/M2/M3/M4가 각각 1/1/141/209건, guard 후는 모두 0건이었다. 양의 nested normalized Δ 최대는 약 (2\times10^{-16})였다. 세 peak frame 57개에서 가능한 5개 circular partitions를 별도 최적화했다. 최소값을 준 nominal 2-component partition은 M3에서 2개, M4에서 4개였다. 예를 들어 20101212 Pair 58 M4의 local complete partition 값은 1069.28, greedy 3-component fit은 1083.57이었다. Complete search 자체도 finite start 결과다. 이 차이는 더 작은 physical model의 증거보다 **joint optimizer가 고차 공간에서 같은 해를 찾지 못했다는 증거**다. Greedy selection의 strict criterion을 사후 변경하지 않았다.

Target-day frame의 normalized SSE median은 M0/M1 0.05347, M2 0.05813, M3 0.06926, M4 0.07584였다. Additive normalized absolute error median은 각각 0.23714/0.23714/0.23019/0.25588/0.28445였다. Median raw duplicate mass는 164.59/164.59/170.20/97.59/77.38이었다. Duplicate 감소와 peak preservation은 별개였다. 20240503 Pair 124, PA 33°의 recovery는 M0 43.8%에서 M3/M4 4.0%/4.2%로 감소했다. Pair 100 PA 1°는 M0 100%에서 M4 34.9%였다. 이런 손실은 약한 독립 신호를 확실하게 보존한다는 주장과 맞지 않는다. 진짜 물리적 소속은 미확정이다.

### 대표 관측 및 synthetic

20101212 Pairs 34/35의 peak는 96°/118°, 90°/120°였고 모든 방법이 각 두 후보를 유지했다. Pair 36의 120° peak는 모든 방법이 한 Gaussian으로 유지했다. Pair 37은 33°/119°에 두 개, Pairs 42/43은 33°/50°/109°에 세 개, Pair 44는 51°/110°에 두 개였다. Pairs 33–44의 유일한 count 감소는 약한 Pair 33의 M3/M4 3 → 2였고 exact zero 제거였다.

D4/D5 synthetic 10개, 같은 PA의 G-S07, equal/unequal separation의 4/20/28/96/120°와 D6 temporal controls 9개를 사용했다. Methods 모두 same-CME spatial 5개에서 one-candidate·공통 dominant 4개, missed consolidation 1개였다. 원래부터 one-candidate인 결과가 유지된 것으로 엄격한 새 merge는 0건이다. Independent spatial 16개 중 seed들을 하나의 component에 배정한 진단은 모든 방법에서 7건이었다. 이 수치에는 Angular Sum이 애초에 동일 PA와 radial separation을 소거한 G-S07이 포함된다. Synthetic temporal에서는 방법마다 same-PA 동시 radial independence와 연속 독립 사건의 두 identity collision이 남았다. Duplicate penalty 때문에 독립 이웃이 새로 통합된 accepted proposal은 없으며, 1-D projection의 false grouping은 그대로다.

## D6 tracking replay

후보 실험을 종료한 뒤 original D6 tracking runner를 같은 angular gate/cost, Hungarian assignment, lifecycle, O1/O2와 full/FWHM으로 replay했다. Input injection으로 candidate arrays만 교체했다. D6 angular/ownership 구현은 수정하지 않았다.

| UTC date | M0 observed IDs | M1 | M2 | M3 | M4 | B2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 20101212 | 21 | 21 | 20 | 18 | 17 | 12 |
| 20240503 | 28 | 28 | 28 | 28 | 26 | 4 |
| 20240510 | 26 | 26 | 26 | 26 | 27 | 13 |

Representative combined reference에서 M0–M4 모두 dominant ID가 2개, switch 1회였다. Any-overlap ID는 M0/M1/M2 3개, M3/M4 4개다. O1 full outer/trailing 합계는 모두 406/256이었다. 그러나 dominant comparator patch 유입은 M0 60, M2 62, M3 73, M4 83개였다. FWHM에서는 이 dominant 유입이 0이었고 다음 trade-off가 생겼다.

| 방법 | O1 FWHM outer | O1 FWHM trailing | 최대 dominant outer-ref leading radius |
| --- | ---: | ---: | ---: |
| M0/M1 | 285/406 | 250/256 | 84.06 px |
| M2 | 284/406 | 252/256 | 94.73 px |
| M3 | 262/406 | 250/256 | 84.06 px |
| M4 | 266/406 | 250/256 | 94.73 px |

Leading radius는 해당 ID가 소유한 reference outer pixels에서 계산한 diagnostic maximum이다. 값이 더 크다고 동일 leading front를 안정적으로 추적한 것은 아니다. Ownership과 physical membership의 독립적인 truth는 없다. Track count 감소만으로 성능 개선을 주장할 수 없다.

## 연구 질문에 대한 답

1. **D6-B의 후보 과잉은 selection 이전부터 나타났다.** Relative normalization은 거의 0인 절대 profile에서도 peaks를 유지했고, D6는 그 peak 수만큼 Gaussian을 만들었다. B2와 admission 차이의 인과 분해는 이번 실험의 범위 밖이다.
2. **Smoothed → prominence → distance 이후의 수는** 20101212 652→132→126, 20240503 915→232→223, 20240510 614→202→195였다. 이 집계에서는 final validity filter가 추가 감소를 만들지 않았다.
3. **M0는 1 peak당 1 Gaussian이었다.** 세 날짜 target-day의 retained peak 544개가 모두 initial/final Gaussian으로 남았다.
4. **M3/M4는 후보 수를 줄였다.** Target-day M3는 23개, M4는 41개 감소했고 M2는 1개 감소했다. Accepted merge는 없다.
5. **1-D area loss의 병합 이점은 확인되지 않았다.** 비중첩 각도 표현이 단순해져도 같은 loss와 bounds에서 nested 관계는 유지된다. 이전 2-D 결과에서 보인 병합 우위와 여기의 symmetry check는 비교 기준이 다르다.
6. **Duplicate term은 duplicate mass를 줄였으나 엄격한 병합을 지지하지 않았다.** 실측 apparent win은 많아졌지만 feasible nested alternative로 뒤집혔다.
7. **관측된 후보 감소는 component collapse였다.** Collapse 후 남은 성분이 해당 peak를 설명했는지는 따로 검사해야 한다.
8. **Weak-peak preservation은 보장되지 않았다.** 일부 실제 peak의 evidence recovery가 크게 감소했다.
9. **새로 승인한 false merge는 없었지만 독립 신호의 angular 혼동은 남았다.** 동일 PA·다른 r 또는 연속 시간의 독립 events가 같은 모델이나 ID를 공유했다.
10. **Temporal 개선은 일관되지 않았다.** 일부 날짜의 track 수는 감소했지만 reference dominant switch는 그대로였고 full competitor 흡수와 FWHM outer 손실이 증가했다.
11. **대표 CME를 전체 sequence에서 하나의 ID로 유지하지 못했다.** Pair 36 one-Gaussian은 M0부터 성립한 보존 대조군이다.
12. **현재 selection behavior로 downstream 확장이나 ownership/lifecycle 보정을 정당화하기 어렵다.** 후보 수 감소의 근거가 collapse이고 물리적 속성의 independent truth가 없다.

## 검증, 제한 및 재현

최종 `v02`는 wall 296.37초, candidate/synthetic 229.54초, tracking replay 43.78초, peak RSS 850.84 MiB였다. 1509개 pair proposal은 real history 전체를 포함한다. Joint scene, local separate/merged의 각 solver 종료와 bound flags를 저장했다. 예를 들어 M4의 3469개 optimizer record 중 3382개가 convergence 성공을 기록했다. Local optimum과 nondifferentiable point가 있으므로 global parameter optimum은 확인하지 않았다. 3-component complete comparison도 finite start audit다. Figure의 additive red curve는 Gaussian sum을 보여 주며 M4의 loss와 residual quantity는 envelope에서 계산했다.

첫 run `v01`은 fitted-center order를 사용했다. 지시대로 original-peak order에서 adjacency를 정의한 `v02`를 최종본으로 사용했고 앞선 run은 보존했다. 최종 관련 regression은 **10개 통과**, 진단 PNG는 **49개**이며 ZIP CRC를 확인했다. Protected main과 기존 산출물은 변경하지 않았다. RET evidence 재계산, E1 재실행, commit/push는 하지 않았다.

```bash
cd /home/aababc/stereo_cor2_ret
export PYTHONPATH=/home/aababc/stereo_cor2_clean:/home/aababc/stereo_cor2_ret
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/e1-mpl
p=/home/aababc/stereo_cor2_clean/.venv/bin/python
"$p" experiments/ret_tracking/run_d6m_angular_model_selection.py --run-id repro01
env -u PYTHONPATH "$p" -m pytest -q -p no:cacheprovider \
  tests/test_d6m_angular_model_selection.py tests/test_d6_angular_tracker.py \
  tests/test_d5_angular_profile_fitting.py tests/test_d4f_direct_area_fitting.py
```

`/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d6m_angular_model_selection/v02/`에 peak audit, initial/final parameters, pairwise objectives, optimization/merge/collapse diagnostics, complete partition audit, peak coverage, candidate count 및 synthetic summaries, tracking과 reference summary, runtime, PNG ZIP을 저장했다. 날짜별 replay tables와 observed owner arrays는 `tracking/<DATE>/`에 있다. Regression 및 실행 로그는 상위 `logs/`에 있다.

```bash
v=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d6m_angular_model_selection/v02
wslview "$v/figures/20101212_Pair034_peak_audit.png"
wslview "$v/figures/20101212_Pair034_pairwise.png"
wslview "$v/figures/20101212_Pair035_models.png"
wslview "$v/figures/20101212_Pair036_models.png"
wslview "$v/figures/20101212_Pair042_pairwise.png"
wslview "$v/figures/20240503_candidate_and_time.png"
wslview "$v/figures/daily_candidate_counts.png"
explorer.exe "$(wslpath -w "$v")"
```
