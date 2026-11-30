# RET-D6-N | Raw Angular Evidence Peak Detection

## 질문과 실험 통제

D6의 frame-max normalization이 낮은 절대 evidence를 강한 frame과 동일한 상대 scale로 바꿔 후보를 많이 만드는지 조사했다. RET `experiment/ret`의 기존 D6-B Angular Sum arrays, D6-M v02 audit, RD archive QC와 PA/r validity를 읽었다. ST0 Z-score, R0, D1-E2 outward–static, D1-F1 6 h trailing/τ=3 h 결과를 그대로 사용했다. Positive outward score의 radial sum은 Z-score 기반 **evidence의 유효 radial-bin 합**이며 표준정규 Z-score가 아니다.

## 기존 absolute convention 감사

- `ret_evidence_engine.py::accumulate_radial_evidence`는 초기 polar evidence를 `Σ evidence × dr`로 적분하고 선택적으로 valid length를 보정한 후 circular smoothing한다. `detect_angular_candidates`의 기본 absolute prominence 3.0은 그 legacy profile에 대한 값이다. 입력 evidence와 radial integration/length 처리 모두 D6-B와 같지 않다.
- `d2_continuous_localization.py::extract_cme_candidates_at_t`의 1.5는 positive outward **PA-radius 2D** smoothed cell의 최소 peak **height**다. PA sum 1-D prominence와 다른 측정이다. D2의 `a_max`는 valid radial max, `a_int`는 valid radial mean이다. D1 max score와 D1-E signed max도 sum 대신 max를 사용한다.
- D6에 frame-max를 넣은 목적은 서로 다른 intensity 단위를 갖는 Angular Max와 Sum에 dimensionless prominence 0.10을 공통 적용하는 것이었다. 현재 Angular Sum에 직접 재사용할 absolute threshold는 확인되지 않았다. D2의 1.5나 legacy prominence 3.0을 calibration으로 사용하지 않았다.

## 정의와 재현

(A_t(\theta)=\sum_{r\in\Omega_{t,\theta}}P_t(\theta,r)), (M_t=\max_\theta A_t(\theta)). Mask-aware wrapped Gaussian smoothing은 (B(A)=K_\sigma*(V A)/(K_\sigma*V)), σ=2°다. Valid bins 사이에서만 같은 검출을 수행한다. D6의 circular 15° minimum peak separation, 원본 positive value 및 valid neighbors 조건을 유지했다. QC-excluded에는 후보를 만들지 않았다. N0는 (B(A/M_t))에 prominence 0.10, N1은 (B(A))에 fixed absolute prominence를 적용했다.

(M_t>0)일 때 (B(A/M_t)=B(A)/M_t)이며 양수 scaling은 peak 위치와 prominence base ordering을 유지한다. 따라서 N0의 실제 absolute criterion은 (0.10M_t)이고 매 frame 달라진다. 기존 D6-B peak 위치·parameter, D6-M audit count, raw profile에 (0.10M_t)를 적용한 결과를 모두 대조했다. (M_t=0)은 empty 후보 조건이다.

N1은 전체 관측 prominence 범위를 포괄하는 (10^{-11}\)–(10^3\)의 반 decade 간격 29개 공통 threshold를 탐색했다. 0.01/1/10은 시각화에 표시한 예시다. Raw peak 검출에는 magnitude normalization을 적용하지 않았다. Retained peak 목록만 공급하고 나머지 Gaussian fitting은 `d6_angular_tracker.angular_fit`의 기존 최적화 code path를 실행했다. Fitter 내부 scaling은 동일 SSE minimizer를 보존하고 원래 amplitude로 복원한다. 다른 threshold가 동일 seed set을 만들면 그 frame의 fit을 한 번만 실행했다. Track, model selection, ownership은 실행하지 않았다.

## Absolute prominence 분포

Target-day QC 허용 frame의 raw smoothed local maxima 전부를 사용했다. 아래 수치는 prominence 원래 단위다. Profile/radial support를 유지했으며 H2 component나 외부 catalog를 이용해 peak를 사전 분류하지 않았다.

| UTC date | 최소 양수 | P05 | 중앙값 | P95 | 최대 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20101212 | 5.72×10⁻¹¹ | 3.48×10⁻⁷ | 1.464 | 40.58 | 303.20 |
| 20240503 | 1.26×10⁻¹⁰ | 0.00333 | 0.512 | 11.25 | 152.83 |
| 20240510 | 4.88×10⁻¹⁰ | 0.00908 | 1.900 | 49.81 | 265.02 |

N0 effective thresholds는 profile peak의 10%다. Target-day 허용 frame의 median frame maximum은 약 95.82/17.44/79.97로 날짜별 달랐다. 따라서 raw criterion을 같은 강도로 적용하면 날짜별 candidate-free 비율에 큰 차이가 생길 수 있다.

## Threshold sensitivity

다음은 전체 29점 curve에서 읽은 대표 지점이다. 표의 값은 **target-day 후보 수 / QC 허용 frame 중 candidate-free 수**다. B2 observed instances 82/18/80은 참고값이며 목표 후보 수로 삼지 않았다.

| Absolute T | 20101212 | 20240503 | 20240510 | 2010 reference PA 유지 |
| --- | ---: | ---: | ---: | ---: |
| N0 adaptive | 126 / 0 | 223 / 0 | 195 / 0 | 13/13 |
| 10⁻¹¹ | 445 / 0 | 603 / 0 | 407 / 0 | 13/13 |
| 0.01 | 418 / 2 | 570 / 1 | 390 / 1 | 13/13 |
| 1 | 303 / 2 | 307 / 1 | 308 / 1 | 13/13 |
| 3.162 | 217 / 2 | 141 / 2 | 221 / 1 | 13/13 |
| 10 | 100 / 2 | 53 / 13 | 119 / 4 | 12/13 |
| 31.623 | 43 / 7 | 15 / 31 | 46 / 10 | 11/13 |
| 100 | 17 / 17 | 4 / 39 | 8 / 23 | 7/13 |
| 1000 | 0 / 33 | 0 / 43 | 0 / 31 | 0/13 |

Reference 회수 분모는 Pairs 34–44에서 N0가 유지한 PA 80°–130°의 13개 peak-observations다. 이는 대표 event 각도 범위 점검이며 membership 또는 Cartesian coverage ground truth가 아니다. N0에서는 (0.1M_t)가 크던 frame에서 fixed T가 새로 통과시킨 peaks도 있다. 따라서 frame-max normalization을 제거한 것 자체가 후보 감소를 보장하지 않는다. T=10은 세 날짜 모두 후보를 줄이지만 20240503에서는 QC 허용 43개 중 13개 frame을 candidate-free로 만든다. 어느 frame의 CME가 실제로 사라졌는지 입증할 독립 label은 사용하지 않았다.

### 대표 관측

- **20101212 Pair 33/53:** N0가 3/4개를 검출했지만 fixed T=0.01 이상에서는 모두 제외됐다. Pair 33은 원래 profile maximum이 약 (4\times10^{-6})였다.
- **20101212 Pairs 34–44:** T=1은 reference 13개를 모두 유지했지만 Pair 36은 N0의 120° 하나에서 1°/41°/87°/120°/263° 다섯 후보로 늘었다. T=10에서도 41°/87°/120° 세 개였다. Pair 34의 96°가 T=10에서 사라졌고 118°는 유지됐다. 동일 angular event에서 일부 peak를 유지하는 것과 한 후보를 생성하는 것은 별개다.
- **20240503 Pair 121:** N0 11개, T=0.01 15개, T=1 4개, T=10 0개였다. Pair 120은 near-zero profile이지만 N0가 2개를 검출했다.
- **20240503 Pair 100/124:** Pair 100의 PA 1°는 N0와 T=1에서 유지됐으나 T=10에서 빠졌다. Pair 124의 PA 33°는 N0와 T=0.01에서 유지되고 T=1에서 사라졌다. 이 신호들의 물리적 소속을 확인하지 않았으므로 fixed threshold에 따른 손실 가능성으로 기록했다.
- **20240510 Pair 120/134:** Pair 120 near-zero frame은 N0의 8개가 T=0.01에서 모두 사라졌다. Pair 134는 N0 4개, T=1 13개, T=10 3개(24°/58°/237°)였다. 여기서는 patch ownership을 실행하지 않아 distant patch 흡수 개선 여부를 판정할 수 없다.

## 연구 질문에 대한 답

1. **D6의 normalization은 Max/Sum의 단위 차이에 공통 relative prominence를 적용하기 위해 도입됐다.**
2. **Near-zero frame도 후보를 만들었다.** 20240510 Pair 120의 N0 8개가 대표 사례다.
3. **Raw+fixed criterion은 그런 후보를 억제했다.** 예를 들어 T=0.01은 확인한 모든 minimum-strength 사례에서 제거했다. 그러나 강한 frame에서는 같은 T로 더 많은 후보가 나왔다.
4. **실측 absolute prominence의 범위는 넓었다.** Target-day 전체의 양수 범위는 약 5.72×10⁻¹¹–303.20이었다.
5. **공통 criterion의 운영점은 확인되지 않았다.** 단일 T로 세 날짜 후보를 줄일 수는 있지만 날짜별 candidate-free와 weak peak 손실이 달랐다. Calibration을 대신할 ground truth가 없다.
6. **대표 CME 각도 범위는 상당 부분 유지됐다.** T=1은 13/13, T=10은 12/13을 유지했다. Membership이나 radial coverage 보존은 이 분석에서 확인하지 않았다.
7. **과잉 후보 가능성은 남았다.** 낮은 T의 하루 총 후보는 N0보다 훨씬 많고 Pair 36에서는 T=10도 N0보다 후보가 많았다.
8. **Peak admission만으로 대표 사건을 하나의 후보로 만들 수 없었다.** 여러 peak가 같은 CME라는 사실을 독립적으로 판정하지 않았으므로 어떤 peak를 병합할지 결정할 근거도 확보하지 못했다. Grouping과 downstream 실험은 실행하지 않았다.

## 재현과 보기

최종 `v02`는 339 archive frames 중 QC 허용 327개에서 peak 동등성을 모두 확인했고, 나머지 12개는 QC 때문에 양쪽 모두 후보가 없었다. Smoothing 동등성 최대 절대 오차는 1.14×10⁻¹³이었다. 394.86초, peak RSS 361.72 MiB, 추가 unique seed-set fit 2015개를 기록했다. 86개 frame/threshold 시나리오에서 solver가 수렴을 보고하지 않아 해당 best fit과 flag를 보존했다. 모든 시나리오의 nonzero fit 수는 초기 후보 수와 같았다. Regression 9개, PNG 24개와 ZIP CRC를 확인했다. Protected main 및 이전 산출물을 보존했고 커밋·푸시를 하지 않았다.

최종 run 경로는 `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d6n_raw_angular_peak_detection/v02/`다. `absolute_peak_statistics.csv`에는 모든 raw-smoothed local maximum의 prominence, height, PA, radial support, N0 여부가 있다. `normalization_equivalence_audit.csv`는 frame별 동등성, `prominence_threshold_sensitivity.csv`와 `daily_candidate_summary.csv`는 전체 threshold curve, `candidate_count_by_frame.csv`는 stage별 peak count와 nonzero fitted component count, `representative_peak_retention.csv`와 `gaussian_candidate_parameters.csv`는 대표 peak 포함 여부와 모든 fit을 담는다. `runtime.json`과 상위 `logs/`에 실행·검증 기록이 있다. 초기 v01의 low-end threshold가 아주 작은 observed prominence를 모두 포함하지 않아 v02에서 범위를 넓혔다.
`retained_rejected_peak_distributions.csv`에는 각 날짜·threshold의 eligible retained/rejected peak height와 prominence 분위수가 있다.

```bash
cd /home/aababc/stereo_cor2_ret
export PYTHONPATH=/home/aababc/stereo_cor2_clean:/home/aababc/stereo_cor2_ret
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/e1-mpl
p=/home/aababc/stereo_cor2_clean/.venv/bin/python
"$p" experiments/ret_tracking/run_d6n_raw_angular_peak_detection.py --run-id repro01
"$p" experiments/ret_tracking/summarize_d6n_peak_strength.py --run-id repro01
env -u PYTHONPATH "$p" -m pytest -q -p no:cacheprovider \
  tests/test_d6n_raw_angular_peak_detection.py tests/test_d6m_angular_model_selection.py \
  tests/test_d6_angular_tracker.py tests/test_d5_angular_profile_fitting.py
```

```bash
v=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d6n_raw_angular_peak_detection/v02
wslview "$v/figures/threshold_sensitivity.png"
wslview "$v/figures/peak_strength_distributions.png"
for name in 20101212_Pair033 20101212_Pair036 20240503_Pair100 20240503_Pair121 20240503_Pair124 20240510_Pair134; do
  wslview "$v/figures/${name}.png"
done
for day in 20101212 20240503 20240510; do
  wslview "$v/figures/${day}_temporal.png"
done
explorer.exe "$(wslpath -w "$v")"
```
