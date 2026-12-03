# RET-D38 | Maximum-relative corridor evidence, adaptive continuation 및 signed RD bridge

## 결론

**다음 patch-free 표현 실험의 tracking 기준은 G0 original F3 + M0/C2로 유지한다.** Maximum-relative support는 Pair 038의 broad radial profile에 가해진 S2 penalty를 줄이면서 기존 D37 weak-tail 오연결을 막았다. 그러나 flat diffuse evidence에서는 최대값 자체가 약해도 ratio=1이 되어 M2–M5 모두 실패했다. M4는 별도의 continuation 후보로 남길 수 있지만 precision-first 대체 기준으로 충분하지 않다. M6는 추가 association을 만들었으나 큰 운동선 이동과 synthetic relinking failure가 관측됐다. M7 bridge는 실제 공유 RD에서도 관측됐으나 움직임의 독립 검증으로 사용할 수 없다.

## 보존 및 실행 범위

D37의 로컬 checkpoint는 **688fa68a50f0f619a043bac146ab8f1e2280db96**, annotated tag는 **ret-d37-verified**다. Source 및 artifact 1,021개, D34 parity 339 observations, causal checks 36건, 기존 regression 180개를 검증했다. D36-A는 63a0b2d99c0a20775f52b1a214113711c180e38b다. Protected main은 91dc8df242f4e88c6c114acc287bc9d399324477이고 canonical renderer hashes를 확인했다.

G0는 fixed D36 E0 original joint F3, G1은 E5, G2는 E7이다. Gaussian fit, Q, D32 B2, Maximum Static, six-hour history, original O2/P04, expiry와 birth를 보존했다. 세 날짜 G0에 M0–M5와 M6-A/B를 모두 실행했다. G1은 세 날짜 M0–M5, G2는 20101212의 전체 history에서 M0–M5와 M6-A/B다. M7은 세 날짜의 모든 adjacent observation을 검사하고, 20101212 Pairs 030–050은 이전 frame에서 accepted Gaussian이 있던 Track의 ownership을 별도 분석했다.

M0와 M1은 D37 T0/T1의 JSON decisions, membership/IDs, online/pending/delayed P04 arrays를 각 date/input에서 정확히 재현했다. G0는 method 8개 × dates 3개 × prefix, future evidence·timestamp mutation, serialized resume의 **72건**이 정확히 일치했다. Regression **190 passed**와 기존 Numba cast warning 1건을 확인했다. M7은 scientific tracker에서 호출되지 않으며 별도 runner와 파일만 사용한다.

## Corridor와 최대값

D33 support가 사용하는 원래 18° circular Gaussian angular kernel, 선형 radial interpolation 및 ±2 native bin의 nominal support를 재사용했다. Track angle에 고정된 Gaussian-owned Q의 다섯 radial samples 합을 E_pred로 평가했다. Invalid/outside sample은 같은 nominal denominator에서 0으로 기여하며, 유효 sample이 없는 candidate는 reject한다. 분모 E_max는 같은 angle 및 같은 corridor로 native center 전체를 평가한 최대값이다.

분모 계산은 정확히 정렬된 native bin의 값을 사용해 floating-point 좌표 역변환이 정확한 grid center를 인접 불연속 mask로 오인하는 일을 피했다. Native centers 사이에서 유효한 각 term은 선형이며, 구간에서 invalid가 되는 term은 0이다. Profile이 비음수가 아니므로 각 fractional 구간의 합은 양 끝 native center 합의 최대를 초과할 수 없다. Numerator는 original corridor interpolation을 그대로 사용한다. 관측된 G0 원래 history candidates 724개에서 **M>1은 0건**, numerical tie로 여러 maximizing radius를 가진 case는 29건이었다. 비율을 clamp하지 않았다.

M2는 가장 가까운 global maximizing center의 거리 ≤2 native bins를 요구한다. M3/M4/M5는 E_pred/E_max ≥.75/.50/.25다. 기존 angular coverage ≥.10 및 실제 양의 valid corridor를 유지한다. Numerical zero는 10⁻¹² convention을 썼다. Track별 eligible objects 간 ranking은 원래 **raw absolute corridor**이며 maximum-relative ranking으로 바꾸지 않았다. Original S2 refinement가 불가능해도 accepted member와 최신 timestamp는 그대로 갱신한다. Local maxima·prominence·width는 진단용이다. Focus 외 모든 평가 profile도 angle/slot별 array와 lookup index로 저장했다.

## Pairs 037–044

| Case | 관측 | 해석 |
|---|---|---|
| 037 G0 | Main slot 0/1의 relative=.9647/.9733, raw=139.06/668.42 | M3–M5는 둘 다 적격이며 raw competition에서 원래 slot 1 유지. 멀리 떨어진 slot은 coverage gate에서 차단 |
| 038 G0 | E_pred=651.14, E_max=660.42, M=.98595, S2=.02125, peak 거리 2.927 px | M3–M5는 main Gaussian을 연결하고 **46 main-wedge P04** 발행. M2는 약 2.01 px tolerance를 넘어 reject |
| 039 G2 | 큰 slot 1의 raw=212.88, M=.59481, S2=.02444. 작은 slot 2 raw=19.72, M=.33536 | M4/M5는 큰 Gaussian을 계속 연결. M4에서는 작은 Gaussian이 ratio gate 탈락하며, M5는 raw 경쟁으로 큰 것 선택. M3의 scientific P04가 비슷해도 upper-left slot은 새 birth |
| 040–041 G2 | 040 K1, 041 broad K1은 고정 | M4/M5의 040–041 scientific P04는 0. Mixed decomposition 및 conflict를 continuation gate로 바로잡을 수 없음 |
| 042 G0 | Original upper-left candidate M=.81475, closest max 거리 17.96 px | M3–M5는 연결해 upper-left wedge 109개를 발행. M2는 peak 거리 때문에 거절 |
| 043 G0 | M4/M5 현재 모델에서 relative=.54573 | M4/M5는 기존 ID continuation 및 upper-left P04 124개. M3는 0 |
| 044 G0 | M4/M5 현재 모델에서 relative=.36790 | M5만 기존 ID continuation 및 upper-left P04 159개. M0의 159개는 replacement birth |

G0 2010에서 042–044의 전체 scientific P04는 M0 **0/0/162**, M3 **121/0/0**, M4 **121/127/0**, M5 **121/127/162**였다. M2는 Pair 038을 놓쳤으며 세 날짜 G0의 continuation이 M0의 16/8/30에서 7/5/12로 감소했다. Pair 038과 039의 개선은 동일한 mechanism이 아니다. 038은 넓은 분포의 predicted corridor가 top plateau에 위치했고, 039에서는 작은 radial component의 상대 지지가 낮았다.

강한 trailing peak와 약한 outer peak가 공존하는 analytic control에서 outer E_pred/E_max=.3978, S2=.03155였다. M0와 M5는 outer corridor를 유지했고 M2–M4는 탈락했다. Peak가 더 강한 내부 구조 쪽으로 이동하면 global maximum은 원래 tracked feature와 다를 수 있다. 이는 peak 위치를 motion truth로 해석하기 어려운 이유다.

## Adaptive continuation

M6-A는 M0, M6-B는 M4를 frozen-line 기준으로 사용했다. Frozen associations를 먼저 확정하고 reserved/blocked slots를 제외했다. Frozen eligible objects가 둘 이상 competing하는 Track에는 fallback을 적용하지 않았다. 나머지는 previous accepted Gaussian의 ±1σ PA anchor, original radius/velocity grid 및 누적 witness로 native search를 수행했다. 역사 witness는 모두 기존 S2 적격이어야 하며, current에는 M6-A의 원래 S2 또는 M6-B의 M4 gate를 사용한다. 동일 witness set의 mean S2가 엄격히 개선될 때만 admissible하다. Track에 복수 적격 대안이 있거나 동일 object를 복수 Track이 요구하면 abstain한다.

| 날짜 G0, warm-up 포함 | M6-A accepted / attempts | M6-B accepted / attempts |
|---|---:|---:|
| 20101212 | 6 / 44 | 6 / 41 |
| 20240503 | 7 / 85 | 5 / 64 |
| 20240510 | 12 / 179 | 7 / 85 |

20240510 Pair 058의 M6-A는 velocity **360→20 km/s**, common-time predicted radius **71.15→109.43 px**로 이동했다. First-fit constraint 안에서도 물리적으로 큰 jump다. M6-A는 weak-concentrated identity-transfer stress의 wrong continuation 1건을 만들었다. Pair 038을 M6-A가 복원하지 못했고, M6-B는 M4가 이미 연결했으므로 그 성공을 adaptive 효과로 볼 수 없다. 20240510 G0의 main-wedge publication은 M4 59에서 M6-B 0으로 줄었다. Adaptive는 일반 기본값으로 지지되지 않는다.

## Synthetic controls

D37의 32 ideal-Q와 6 synthetic RD cases를 재사용했다. Ideal-Q의 37 truth instances는 각 method에서 36개 covered였고, 기존 stationary false Track 1개가 모두 남았다. Synthetic RD는 각 method에서 6/6 coverage와 wrong/merge/fragment 0을 기록했다. Ideal-Q fragmentation은 M0/M1/M2/M3/M4/M5/M6-A/M6-B 순으로 **3/1/4/4/3/3/3/3**이다.

별도 stress에서 weak radial tail의 5개 잘못된 continuation은 M1만 재현했고 M2–M6는 모두 방지했다. Flat diffuse 다른 object는 **M1–M5와 M6-B에서 5개**가 이전 ID에 붙었으며 M0/M6-A는 0이었다. Analytic flat control에는 E_max=5×10⁻¹⁰ 및 relative=1인 조건이 있었다. Extremely weak concentrated case도 중심이 정확히 겹치면 scale-free gate를 통과할 수 있다. Angular coverage는 멀리 떨어진 PA를 막지만 같은 PA에서 radial contrast가 없는 경우에는 충분하지 않다. Broad low-S2, fractional center, equal maxima, clipped FOV, brightness reversal 결과를 별도 저장했다.

## M7 | 공유 original RD의 polarity bridge

캐노니컬 north-up signed RD 및 native valid mask를 사용했다. FITS 파일 identity는 timestamp만 비교하지 않고 실제 파일 identity를 확인했다. Original IDs/UTC, Science/Beacon, exposure header, RD 자체 interval, RD-to-RD gap, QC, segment reset을 저장했다. Rate는 canonical DN/s를 재사용했고, 기록된 interval을 다시 곱한 delta-DN bridge를 별도 배열로 남겼다. Rate와 delta-DN을 같은 score로 섞지 않았다.

| 날짜 | 전체 adjacent | Exact shared | Bridge available | Target adjacent / shared / available |
|---|---:|---:|---:|---:|
| 20101212 | 62 | 56 | 56 | 33 / 31 / 31 |
| 20240503 | 137 | 136 | 136 | 43 / 42 / 42 |
| 20240510 | 137 | 136 | 123 | 43 / 42 / 29 |

전체 **328/336 (97.62%)**의 adjacent RD가 정확히 같은 original image를 공유했고, QC/reset/validity 적용 후 **315**개 usable pair가 남았다. Exact original을 공유하지 못한 rows와 QC-excluded rows는 chronology에서 제거하지 않고 unavailable로 표시했다.

Previous own-positive는 이전 관측의 confirmed Gaussian W에 current가 아닌 **이전 signed RD의 양의 부분**을 곱한다. 직접 bridge min(W P_prev, N_curr)와 대안 W min(P_prev,N_curr)는 공통 valid domain에서 따로 저장했다. Shift는 적용하지 않았다. Pair 038의 기존 main T5에서 두 합은 각각 **138,192 / 115,531** DN/s polar-sample sum였고 bridge centroid는 **52.67 px**였다. Current main slot 0에서 centroid 바깥 Q 합은 약 **7,909**였으며 upper-left slot 1은 약 **77**이었다. Original model predicted radius는 79.37 px였다. 이 spatial ordering은 outward structure와 일치하지만 displacement를 직접 측정하거나 current identity를 확정하지 않는다.

Original synthetic intensities에서 만들었던 outward case의 direct bridge는 **4.15**, single bright-artifact case는 **4.51**이었다. Outward case에는 current exterior positive 7.16이 있고 artifact 단독에는 0이었으나 unrelated current bright structure control은 bridge 4.51과 exterior positive 7.52를 동시에 만들었다. 따라서 exterior positive도 continuity의 충분조건은 아니다. Negative bridge는 기존 evidence와 분리된 후속 진단으로 가치가 있다. Production scoring이나 patch-free evidence accumulation에는 사용하지 않았다.

## 범위, 다음 단계 및 파일

결과는 patch coverage 지표이며 physical CME ground truth가 아니다. F3와 E5/E7의 분해 차이는 남고 same-PA flat evidence에서도 상대 ratio가 충분하지 않았다. G1에서 adaptive를 추가 실행하지 않았다. M7 target-day animation은 observation-wide bridge를 보여주며 Track-specific 비교는 수치 배열과 focused table에서 제공한다. Original positive RET와 F3/C2를 고정한 다음 독립 patch-free representation 실험에서는 단독 normalized-relative 또는 signed bridge gate를 기본값으로 올리지 않는다.

정량 파일은 date/input의 maximum_relative_candidates.csv, original_history_relative_audit.csv, radial_maxima_audit.csv, full_radial_profiles.npz와 radial_profile_index.csv, adaptive_continuation.csv 및 adaptive_witness_support.csv에 있다. 각 날짜 bridge/signed_bridge.npz는 signed RD, valid masks, 두 amplitude units 및 20101212의 track-specific focused arrays를 보존한다.

## 재현 및 WSL 열기

```bash
cd /home/aababc/stereo_cor2_ret
export PYTHONPATH="$PWD:/home/aababc/stereo_cor2_clean"
export OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/ret-d38-mpl NUMBA_CACHE_DIR=/tmp/ret-d38-numba
PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
P="$PWD/experiments/ret_tracking/results/ret_d38_maximum_relative_continuation/v02"
for date in 20101212 20240503 20240510; do
  "$PY" -m experiments.ret_tracking.run_d38 --date "$date" --run-id v02
  "$PY" -m experiments.ret_tracking.run_d38 --date "$date" --run-id v02 --group G1 --skip-causal --modes M0 M1 M2 M3 M4 M5
  "$PY" -m experiments.ret_tracking.d38_bridge --date "$date" --run-id v02
done
"$PY" -m experiments.ret_tracking.run_d38 --date 20101212 --run-id v02 --group G2 --skip-causal
"$PY" -m experiments.ret_tracking.d38_bridge --date synthetic --run-id v02
"$PY" -m experiments.ret_tracking.d38_synthetic "$P/synthetic"
"$PY" -m experiments.ret_tracking.d38_stress "$P/synthetic"
"$PY" -m experiments.ret_tracking.d38_summary --run-id v02
"$PY" -m experiments.ret_tracking.d38_profiles "$P"
"$PY" -m experiments.ret_tracking.d38_focus "$P"
for date in 20101212 20240503 20240510; do
  "$PY" -m experiments.ret_tracking.d38_review --date "$date" --run-id v02
done
"$PY" -m experiments.ret_tracking.d38_summary --run-id v02 --verify
"$PY" -m pytest -q tests/test_d{22_online_evidence,23_static_ablation,24_polarity_fusion,25_causal_gaussian,26_angular,27_volume,28_velocity,29_gaussian,30_ridge,31_global,32_initial,33_model,34_competition,35_overlap,36_sequential,36a_lifecycle,37_raw,38_relative}.py tests/test_ret_{pa_time_count,pa_time_overlap,pa_time_loss,pa_time_model,minimal_fuzzy,track_output,region_relationships,velocity_affinity,direct_fuzzy,fuzzy_connectivity,local_motion,region_connectivity}.py tests/test_d{10_motion_masks,9_outward_ridges,8_evidence_volume,7_sequential_gaussian,6h_height_gaussian,6_angular_tracker,5_angular_profile_fitting}.py
```

```bash
P=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d38_maximum_relative_continuation/v01
for date in 20101212 20240503 20240510; do
  for topic in maximum_relative_tracking radial_support lifecycle adaptive_continuation polarity_bridge; do
    wslview "$P/$date/animations/$topic/tracking.gif"
    wslview "$P/$date/animations/$topic/contact_sheet.png"
  done
  wslview "$P/$date/G0/raw_s2_maximum_relative.png"
done
for topic in main_cme_continuity upper_left_continuity; do
  wslview "$P/20101212/animations/$topic/tracking.gif"
done
for pair in 037 038 039 040 041 042 043 044; do
  for topic in radial_support adaptive_continuation polarity_bridge; do
    wslview "$P/20101212/figures/Pair${pair}_${topic}.png"
  done
done
wslview "$P/20101212/focused/continuation_timeline.png"
```

## 전체 관측 결과 및 비용

Target-day valid observations의 P04 patch-frame 합이다. Shared initial S2 discovery는 date/input batch의 공통 비용이다. 아래 per-mode update latency에는 이를 중복 부과하지 않았다. Full replay wall time은 causal check 포함 여부의 차이가 있다.

### 20101212

| Input | Mode | Valid | Birth | Continuation | Scientific | Pending | Delayed | Update median/p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| G0 | M0 | 33 | 8 | 16 | 1400 | 1351 | 2148 | 1.5/8.0 |
| G0 | M1 | 33 | 8 | 23 | 1824 | 741 | 2214 | 5.1/10.3 |
| G0 | M2 | 33 | 13 | 7 | 1065 | 1705 | 2248 | 1.8/7.8 |
| G0 | M3 | 33 | 9 | 21 | 1554 | 1218 | 2295 | 4.0/11.0 |
| G0 | M4 | 33 | 9 | 21 | 1604 | 1168 | 2290 | 4.3/11.1 |
| G0 | M5 | 33 | 8 | 24 | 1721 | 1039 | 2290 | 5.6/11.4 |
| G0 | M6-A | 33 | 7 | 22 | 1502 | 1264 | 2247 | 6.8/15.4 |
| G0 | M6-B | 33 | 8 | 27 | 1745 | 1019 | 2432 | 8.3/21.9 |
| G1 | M0 | 33 | 10 | 21 | 1675 | 871 | 2362 | 5.7/14.2 |
| G1 | M1 | 33 | 8 | 26 | 1884 | 464 | 2387 | 6.4/19.2 |
| G1 | M2 | 33 | 12 | 12 | 1129 | 1416 | 2322 | 3.0/15.0 |
| G1 | M3 | 33 | 9 | 23 | 1877 | 664 | 2363 | 8.4/19.0 |
| G1 | M4 | 33 | 9 | 24 | 1816 | 538 | 2405 | 6.5/15.1 |
| G1 | M5 | 33 | 8 | 26 | 1884 | 464 | 2387 | 7.1/18.4 |
| G2 | M0 | 33 | 13 | 19 | 1512 | 1065 | 2413 | 3.9/16.5 |
| G2 | M1 | 33 | 10 | 27 | 1949 | 429 | 2469 | 5.7/16.3 |
| G2 | M2 | 33 | 14 | 12 | 1191 | 1385 | 2244 | 2.9/11.6 |
| G2 | M3 | 33 | 11 | 24 | 1735 | 841 | 2405 | 6.2/18.1 |
| G2 | M4 | 33 | 11 | 24 | 1803 | 581 | 2469 | 6.2/17.8 |
| G2 | M5 | 33 | 10 | 27 | 1949 | 429 | 2469 | 6.7/17.5 |
| G2 | M6-A | 33 | 9 | 23 | 1579 | 903 | 2210 | 9.3/23.2 |
| G2 | M6-B | 33 | 9 | 28 | 1879 | 511 | 2509 | 10.0/31.1 |

- G0 batch 21.9초, peak RSS 669 MiB.
- G1 batch 14.2초, peak RSS 582 MiB.
- G2 batch 17.8초, peak RSS 640 MiB.

### 20240503

| Input | Mode | Valid | Birth | Continuation | Scientific | Pending | Delayed | Update median/p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| G0 | M0 | 43 | 9 | 8 | 1164 | 2274 | 2426 | 0.1/7.5 |
| G0 | M1 | 43 | 7 | 16 | 1829 | 1204 | 2620 | 0.1/8.0 |
| G0 | M2 | 43 | 10 | 5 | 918 | 2509 | 2498 | 0.5/8.0 |
| G0 | M3 | 43 | 10 | 9 | 1335 | 2096 | 2731 | 0.6/7.9 |
| G0 | M4 | 43 | 9 | 14 | 1594 | 1837 | 2859 | 1.2/7.0 |
| G0 | M5 | 43 | 8 | 16 | 1700 | 1528 | 2868 | 0.8/9.5 |
| G0 | M6-A | 43 | 8 | 10 | 1258 | 1867 | 2435 | 0.4/16.3 |
| G0 | M6-B | 43 | 8 | 18 | 1893 | 1540 | 3073 | 2.8/15.8 |
| G1 | M0 | 43 | 7 | 14 | 1460 | 2484 | 2459 | 0.1/8.3 |
| G1 | M1 | 43 | 6 | 21 | 1914 | 2029 | 2842 | 1.0/9.3 |
| G1 | M2 | 43 | 9 | 7 | 1084 | 2860 | 2489 | 0.4/6.4 |
| G1 | M3 | 43 | 8 | 12 | 1561 | 2382 | 2577 | 0.5/8.2 |
| G1 | M4 | 43 | 7 | 16 | 1603 | 2340 | 2602 | 1.3/8.1 |
| G1 | M5 | 43 | 6 | 21 | 1914 | 2029 | 2842 | 1.3/12.5 |

- G0 batch 47.5초, peak RSS 1006 MiB.
- G1 batch 20.5초, peak RSS 881 MiB.

### 20240510

| Input | Mode | Valid | Birth | Continuation | Scientific | Pending | Delayed | Update median/p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| G0 | M0 | 31 | 11 | 30 | 2219 | 2431 | 3445 | 4.2/25.2 |
| G0 | M1 | 31 | 16 | 16 | 2918 | 897 | 4501 | 4.0/11.7 |
| G0 | M2 | 31 | 17 | 12 | 1328 | 3337 | 3116 | 3.2/13.9 |
| G0 | M3 | 31 | 13 | 30 | 3085 | 1572 | 4451 | 5.0/21.3 |
| G0 | M4 | 31 | 11 | 34 | 3462 | 1052 | 4433 | 7.0/30.6 |
| G0 | M5 | 31 | 11 | 32 | 3454 | 958 | 4432 | 4.8/23.6 |
| G0 | M6-A | 31 | 10 | 32 | 2299 | 2351 | 3427 | 5.9/38.6 |
| G0 | M6-B | 31 | 10 | 33 | 3232 | 1286 | 4075 | 8.4/34.0 |
| G1 | M0 | 31 | 11 | 37 | 1913 | 2235 | 2838 | 7.4/26.5 |
| G1 | M1 | 31 | 15 | 28 | 2863 | 1058 | 3933 | 6.4/14.6 |
| G1 | M2 | 31 | 16 | 19 | 1330 | 2819 | 2358 | 2.6/24.8 |
| G1 | M3 | 31 | 13 | 37 | 3073 | 1076 | 4020 | 6.6/30.3 |
| G1 | M4 | 31 | 12 | 39 | 3092 | 1055 | 4017 | 9.9/24.7 |
| G1 | M5 | 31 | 12 | 39 | 3080 | 1067 | 4017 | 9.5/27.4 |

- G0 batch 77.2초, peak RSS 1314 MiB.
- G1 batch 30.4초, peak RSS 942 MiB.

Full-day GIF·PNG ZIP·contact sheet 17세트에서 33/43/43 frames, 20240510의 QC-excluded 12개, UTC/pair chronology, ZIP CRC 및 원래 PNG byte equality를 검증했다.
- 20101212 렌더 1:42.29, peak RSS 821 MiB.
- 20240503 렌더 1:29.86, peak RSS 1143 MiB.
- 20240510 렌더 1:30.01, peak RSS 1443 MiB.
