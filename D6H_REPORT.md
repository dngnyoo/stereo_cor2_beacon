# RET-D6-H | Height-based Angular Gaussian Fitting

## 결론

**Absolute height는 near-zero frame의 후보를 제거하고, 강한 evidence 위의 low-prominence peak를 살렸다.** 그 결과는 후보 감소와 다르다. 같은 숫자 10을 적용하면 height는 세 날짜 모두 raw prominence보다 후보를 더 많이 유지했고, Pair 36에는 기존 H0 한 개 대신 세 Gaussian이 만들어졌다. 2010년 reference PA peak 13개 전부를 보존하는 height threshold도 있었지만, 날짜별 분포가 달라 운영 기준은 선정하지 않았다.

## 입력과 방법

RET `experiment/ret`에서 D6, D6-M, D6-N 보고서 및 기존 code path를 확인했다. D6의 saved Angular Sum (A_t(\theta)=\sum_{r\in\Omega_{t,\theta}} P_t(\theta,r)), D6-N `v02` peak/fit archives, original QC와 mask를 사용했다. 원본 ST0 Z-score, R0, D1-E2와 D1-F1 6시간/τ=3시간 조건은 저장된 evidence를 통해 보존했다. Angular Sum은 valid radial bins에서 Z-score-derived evidence를 합한 값이다. D2의 1.5는 2-D score height이므로 이 profile에 적용하지 않았다.

- **H0**는 archived D6-B. Frame maximum 정규화 후 relative prominence 0.10.
- **H1**은 archived D6-N absolute prominence. Threshold sweep과 fit을 재실행하지 않았다.
- **H2**는 (B=K_{2°}*(VA)/(K_{2°}*V))에서 `find_peaks(height=Hmin,distance=15)`만 적용했다. Wrapped smoothing과 peak separation, positive raw bin, 양쪽 유효 neighbor, original QC 조건을 그대로 사용했다. H2는 prominence 입력과 amplitude normalization 없이 admission한다. `height_pass`는 간격 제한 전 count, `separation_pass`는 두 조건을 포함한 count다.

Height sweep은 전체 분포보다 넓은 `10⁻¹¹–10³` 반 decade grid에 정확한 3과 30을 더했다. 0.01, 0.1, 1, 10, 100은 이미 grid에 있다. B2 count, reference label, catalog로 calibration하지 않았다. H1의 3.162/31.623은 H2의 3/30과 별개 지점이다. 같은 수치인 경우에도 height와 prominence는 서로 다른 측정이다.

D6의 Gaussian (a\exp[-\operatorname{wrap}(\theta-\mu)^2/(2\sigma^2)]\)를 사용했다. Peak PA로 중심, 그 PA의 원본 unsmoothed height로 amplitude, 22°로 σ를 초기화하고 원본 evidence에 joint additive SSE를 최소화했다. D6 fitter를 그대로 호출하며 전달 peak 목록만 바꿨다. D6와 동일하게 내부 계산은 공통 peak로 scale을 조정한 후 amplitude를 복원한다. 이는 원본 SSE minimizer를 바꾸지 않는다. 기존 σ bounds 1.5°–120°, 기타 bounds와 종료 조건을 유지했다. 동일 seed set의 기존 H0/H1 또는 새 fit은 재사용했다. FWHM은 (2\sqrt{2\ln2}\,\sigma\)다. Bound 진단은 공개된 parameter에서 amplitude와 σ가 bound에 (10^{-8}) 이내인 경우다. 저장된 wrapped PA만으로는 내부 중심 bound hit를 판별할 수 없다.

## Absolute height 분포

Target-day QC 허용 frame에서 positive smoothed maxima를 집계했다. Raw height, prominence, radial support는 개별 CSV에 있다. Frame별 unsmoothed peak 및 smoothed maxima의 분포도 별도로 저장했다.

| UTC date | Min | P05 | P25 | Median | P75 | P95 | P99 | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20101212 | 2.32×10⁻⁸ | 7.34×10⁻⁷ | 3.58 | 6.72 | 12.44 | 108.32 | 221.94 | 303.79 |
| 20240503 | 4.38×10⁻⁸ | 0.306 | 1.03 | 1.80 | 3.41 | 15.78 | 68.47 | 152.90 |
| 20240510 | 1.11×10⁻⁷ | 0.548 | 3.48 | 8.44 | 20.24 | 80.26 | 213.12 | 266.51 |

## Sensitivity와 대표 관측

범례는 **할당 전 후보 수 / QC 허용 frame 중 후보 없는 수**다. 유지 분모는 D6-N와 같은 Pairs 34–44의 reference-band 13 peak-observations다. 이 reference는 최종 평가에만 사용했다.

| 방식·기준 | 20101212 | 20240503 | 20240510 | Reference 유지 |
| --- | ---: | ---: | ---: | ---: |
| H0 | 126 / 0 | 223 / 0 | 195 / 0 | 13/13 |
| H1 prominence 1 | 303 / 2 | 307 / 1 | 308 / 1 | 13/13 |
| H1 prominence 10 | 100 / 2 | 53 / 13 | 119 / 4 | 12/13 |
| H1 prominence 100 | 17 / 17 | 4 / 39 | 8 / 23 | 7/13 |
| H2 height 0.01 | 420 / 2 | 589 / 1 | 392 / 1 | 13/13 |
| H2 height 0.1 | 420 / 2 | 588 / 1 | 392 / 1 | 13/13 |
| H2 height 1 | 405 / 2 | 477 / 1 | 383 / 1 | 13/13 |
| H2 height 3 | 359 / 2 | 211 / 2 | 346 / 1 | 13/13 |
| H2 height 10 | 174 / 2 | 67 / 13 | 195 / 4 | 13/13 |
| H2 height 30 | 75 / 7 | 19 / 31 | 84 / 9 | 13/13 |
| H2 height 100 | 35 / 17 | 5 / 39 | 16 / 23 | 10/13 |

- **High height, low prominence.** Pair 34의 96° peak는 smoothed 64.37, raw 65.35, prominence 9.71이었다. 같은 기준 10에서 H2가 보존하고 H1이 제외했다. Pair 36의 87°도 height 118.27, prominence 16.84여서 height 30은 유지하고 archive prominence 31.623은 제외했다.
- **Low height, high relative prominence.** 20240510 Pair 120, 82°는 height와 absolute prominence 모두 약 2×10⁻⁶이나 frame-relative prominence는 0.780이었다. H0가 해당 frame에 만든 8개는 H2=0.01에서 모두 사라졌다. 20101212 Pair 33/53과 20240503 Pair 120도 같은 조건에서 candidate-free였다.
- **Both high.** Pair 36의 120°는 height 194.20, prominence 193.73으로 height 및 prominence 10에서 유지됐다. **Both low.** 20240503 Pair 124의 33°는 height 1.73, prominence 0.846으로 기준 10에서 둘 다 제외됐다. 같은 기준 1에선 H2가 보존하고 H1은 제외했다. Pair 100의 PA 1°는 height 3.52, prominence 2.41로 1에선 유지되고 10에선 둘 다 사라졌다.
- **Broad structures.** H2=10은 20101212 Pairs 34–35의 각 두 peak를 보존했다. Pair 36에는 41°·87°·120°의 3개가 남았고 height 30에서도 87°·120° 두 개였다. Pairs 37–44에서는 strong core 주변 local maxima가 더 많이 유지되는 사례가 있었다. 동일 CME의 물리적 소속이나 Cartesian coverage로 해석할 수 없다.
- **Candidate-heavy controls.** 20240503 Pair 121은 H0 11개, H2=1에서 11개, H2=10에서 0개였다. 20240510 Pair 134는 H0 4개, H2=10 6개, H1=10 3개였다. Peak 값의 보존과 distant patch 할당은 다른 문제이며 ownership은 실행하지 않았다.

## Gaussian fit 품질

QC 허용 target-day 중 해당 방식에서 적어도 한 후보가 있는 frame의 median이다. 조건별로 포함 frame이 달라 paired comparison은 아니다.

| UTC date | H0 nSSE / nL1 | H1 prominence 10 | H2 height 10 |
| --- | ---: | ---: | ---: |
| 20101212 | 0.06014 / 0.23904 | 0.05032 / 0.27075 | 0.01936 / 0.15408 |
| 20240503 | 0.05793 / 0.25278 | 0.14078 / 0.47317 | 0.11013 / 0.43874 |
| 20240510 | 0.04142 / 0.22185 | 0.04466 / 0.24534 | 0.03080 / 0.18833 |

Pair 34는 H2가 H1보다 하나의 peak를 더 보존해 nSSE가 0.05032에서 0.00399로 줄었다. Pair 36의 H1/H2 기준 10은 같은 3개 seed set을 사용했고 nSSE 0.00746이었다. H0의 one-Gaussian은 0.06014였다. 이 차이를 확인한 뒤에도 H0의 one-CME 해석이나 H2의 three-CME 해석을 검증하지 않았다. 기준 10에서 height-only peak 수는 날짜별 74/14/76개였고 prominence-only는 0개였다. 같은 peak separation 안에서 prominence가 10 이상인 peak는 smoothed height도 10 이상이어야 하기 때문이다.

339 archive frames × 31 height 설정의 10,509개 시나리오에서 initial과 nonzero component 수가 일치했다. 그중 91개 시나리오에서 solver가 수렴을 보고하지 않아 final parameter와 flag를 보존했다. H0/H1 archive의 100,027 parameter rows를 수치 대조했다.

## 연구 질문에 대한 답

1. **Near-zero frame은 fixed height로 제외됐다.** 0.01에서 2010 Pair 33/53과 두 2024 Pair 120 모두 후보가 없었다.
2. **Height는 peak의 절대 level을, prominence는 그 주변 base보다 올라간 높이를 본다.** 같은 기준값에서 strong broad shoulder까지 유지하는 경우가 관찰됐다.
3. **높고 prominence가 낮은 peak가 유지됐다.** Pair 34 PA 96°와 Pair 36 PA 87°가 대표 사례다.
4. **세 날짜 공통 운영 threshold는 입증되지 않았다.** Height 30은 reference 13개를 유지하지만 20240503 QC 허용 43개 중 31개에서 후보를 남기지 않았다. Candidate-free가 실제 missed CME인지 판정할 label은 없다.
5. **대표 reference peak는 높이 30까지 13/13이 유지됐다.** 높이 100에서는 10/13이었다. 각도 peak retention은 CME identity나 patch coverage의 확인이 아니다.
6. **후보를 줄이는지는 기준과 날짜에 달렸다.** 높이 10은 20240503을 줄였고 20101212는 오히려 늘렸다. 20240510의 total은 같지만 retained peak 위치는 바뀌었다.
7. **한 broad structure 또는 인접 angular feature에서 여러 peak가 남는다.** Pairs 34–36이 이를 보여 준다. Fit component 수를 CME 수로 읽을 수 없다.
8. **원래 unsmoothed evidence에서 SSE 및 absolute residual을 평가했다.** Peak를 많이 남긴 model의 더 낮은 SSE는 geometry 설명의 개선일 수 있으나 물리적 개수의 검증은 아니다. 위의 최종 fit 표와 per-frame CSV를 함께 읽어야 한다.
9. **Peak admission만으로 separate-versus-merged 판단을 해결하지 못했다.** 후속 분석에서 별개 가설의 evidence 보존을 비교할 수 있지만, 이전 D6-M의 nested-model 한계를 함께 고려해야 한다. 이번 실행에는 merging, tracking, ownership 또는 E1을 포함하지 않았다.

## 재현과 산출물

실행은 124.53초, peak RSS 499.47 MiB, 신규 nonempty seed-set fit 628회였다. Regression 8개 통과, PNG 24개와 ZIP CRC 확인. Protected main과 이전 산출물은 변경하지 않았다. 운영 기준을 선택하거나 커밋·푸시하지 않았다.

최종 경로는 `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d6h_height_based_gaussian_fitting/v01/`이다. `absolute_height_statistics.csv`, `height_prominence_comparison.csv`, `height_threshold_sensitivity.csv`, `candidate_count_by_frame.csv`, `daily_candidate_summary.csv`, `representative_peak_retention.csv`, `gaussian_candidate_parameters.csv`, `gaussian_fit_metrics.csv`, `runtime.json`, `figures/`, `diagnostic_pngs.zip`과 상위 `logs/`를 저장했다.

```bash
cd /home/aababc/stereo_cor2_ret
export PYTHONPATH=/home/aababc/stereo_cor2_clean:/home/aababc/stereo_cor2_ret
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/e1-mpl
p=/home/aababc/stereo_cor2_clean/.venv/bin/python
"$p" experiments/ret_tracking/run_d6h_height_gaussian.py --run-id repro01
env -u PYTHONPATH "$p" -m pytest -q -p no:cacheprovider \
  tests/test_d6h_height_gaussian.py tests/test_d6n_raw_angular_peak_detection.py \
  tests/test_d6_angular_tracker.py tests/test_d5_angular_profile_fitting.py
```

```bash
v=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d6h_height_based_gaussian_fitting/v01
wslview "$v/figures/threshold_sensitivity.png"
wslview "$v/figures/height_vs_prominence.png"
for name in 20101212_Pair033 20101212_Pair034 20101212_Pair036 20240503_Pair100 20240503_Pair121 20240503_Pair124 20240510_Pair120 20240510_Pair134; do
  wslview "$v/figures/${name}.png"
done
for day in 20101212 20240503 20240510; do
  wslview "$v/figures/${day}_temporal.png"
done
explorer.exe "$(wslpath -w "$v")"
```
