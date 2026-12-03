# RET-D40 | Positive–Negative–Positive bridge와 age-faded Gaussian RD overlay

## 결론

**Precision-first tracking은 original F3 + C2(B0)를 유지한다.** Bridge fallback은 20101212 Pair 038의 main CME를 다시 이어주고 Pairs 042–044의 upper-left continuation을 유지했다. 그러나 같은 PA의 unrelated exterior-positive, weak-tail, flat-diffuse 조건에서도 잘못된 ID를 이어갔다. Matched motion-null 비교는 이동 방향의 대응을 평가하는 데 유용하지만 event identity를 증명하지 못한다.

**연구용 표시에는 current Gaussian-owned Q와 absolute RD의 age-faded overlay를 나란히 남긴다.** Q는 outward motion의 궤적을, absolute RD는 현재 brightness 변화와 더 넓은 swept region을 보여준다. 각 패널은 원본 canonical RD 위에 실제 evidence를 그리고, overlay 설정은 tracking에 들어가지 않는다.

## 보존과 입력

D39 checkpoint는 **c303340961cb4ce26e7aa823f427521cd71029a5**, annotated tag는 **ret-d39-verified**다. D39 artifact 5,858개와 source manifest, patch-independent parity 1,017건, causal check 45건을 확인했다. D38의 causal checks 72건과 protected main 91dc8df242f4e88c6c114acc287bc9d399324477 및 canonical renderer hashes를 확인했다.

G0의 original joint F3와 signed RD는 frozen D38/D39를 읽었다. D39 archive에서 Q와 W의 bitwise array equality를 검증했다. P04는 scientific replay와 overlay에 입력되지 않았다. G0의 세 날짜 339 observations에서 B0와 B5-A/B5-B/B5-best/B6-A/B6-B를 실행했다. B1–B4는 B0의 진단으로만 계산했다. E7/G2는 20101212 전체 predecessor history를 보존해 집중 사례를 비교했다. Gaussian refit, adaptive search, new birth scoring 또는 changed reservation은 없다.

Canonical signed RD는 **노출 보정된 두 DN/s 이미지의 차**다. Pair interval로 다시 나누거나 곱하지 않았다. Elapsed time은 radial displacement 변환에만 사용했다. D38의 legacy cadence-weighted 배열은 사용하지 않았다.

## Bridge와 matched motion hypotheses

정확한 shared FITS identity와 QC/validity/segment를 기존 audited manifest로 확인했다. 이전 RD에 해당 Track의 accepted Gaussian이 없으면 bridge를 unavailable로 남겼다. 다른 frame의 마지막 accepted Gaussian을 직전 RD에 재사용하지 않았다.

| Date | Adjacent RD | Exact shared original | Valid shared RD | B0 Track-candidate bridge available / tested |
|---|---:|---:|---:|---:|
| 20101212 | 62 | 56 | 56 | 80 / 99 |
| 20240503 | 137 | 136 | 136 | 120 / 161 |
| 20240510 | 137 | 136 | 123 | 348 / 464 |

Overall 328/336 adjacent RD가 원본을 공유했고, 315개가 관측 수준에서 bridge 가능했다. Track/candidate 수준에서는 548/724가 사용 가능했다. 나머지 candidate comparisons는 직전 accepted track observation이 없었다. Unavailable bridge가 기존 eligible B0 continuation을 차단하지 않는다.

C0=min(W_prev P_prev,N_curr), C1=W_prev min(P_prev,N_curr)를 각각 저장했고, C1을 미리 정한 primary representation으로 사용했다. Current candidate positive는 W_current P_current이며 slots를 섞지 않는다. RD amplitudes에 새 물리 threshold를 두지 않고 Q와 signed-RD ownership fields를 분리 보존했다. 각 후보에서 radial pull한 C1과 현재 positive의 min을 합산했다. 보간 시 양쪽 source samples와 target가 valid여야 한다. Native radial PA, FOV, lost mass를 유지하고 displacement별 intensity 보정으로 FOV loss를 숨기지 않았다. 100 outward hypotheses **20–2000 km/s**, 0 stationary, 100 matched inward grid, 총 **201**개를 평가했다. Unit은 DN/s polar-sample sum이며 물리적 면적 적분과 다르다.

B0는 원래 S2/coverage 및 raw corridor competition이다. B1은 direct, B2는 predicted displacement, B3은 outward full grid, B4는 matched null diagnostics다. 동일 B0 decisions를 참조하며 diagnostic branch가 membership을 쓰지 않는다. B5-A/B5-B는 ordinary frozen associations을 먼저 평가하고 original eligible 후보가 전혀 없던 active Track에서만 fallback한다. Predicted outward correspondence가 stationary와 best inward를 넘어야 한다. B5-A는 original raw corridor, B5-B는 best outward overlap으로 eligible fallback을 순위화한다. B5-best는 positive predicted intersection도 보존하면서 최대 outward가 null보다 크고 old predicted displacement에서 ±2 native radial bins 이내인 exploratory control이다. Existing C2 tie/multi-track conflict 및 exclusive membership을 유지했다. S2 refinement가 불가능한 경우 bridge로 새로운 velocity를 넣지 않고 original model을 유지했다.

B6-A는 실제 original raw numerical tie에만 bridge를 적용한다. B6-B는 original S2-eligible slots에서 predicted bridge로 경쟁하고, strict outward support가 불명확하면 original choice/abstention으로 돌아간다. Multi-track conflict는 bridge로 해소하지 않았다. Target-day에서 B6-B가 평가한 ranking은 7건이었지만 original winner 변경은 **0건**이었다. Warm-up의 두 사례에서 slot이 바뀌었으며 physical precision의 개선은 확인되지 않았다.

## 주요 관측

- **Pair 038, G0 main T5.** Baseline S2=.021252, coverage=.62340, raw corridor=651.14였고 B0는 거절했다. C1=115,531.06, C0=138,191.88이었다. Predicted 480 km/s displacement 10.14 px의 overlap은 **73,175.07**, best outward **75,832.79 (460 km/s)**, stationary **0**, best inward **29,492.51**이다. Predicted translated FOV loss는 5,841.01이었다. B5-A/B5-B가 같은 frozen Track에 main Gaussian을 붙였다. Original Gaussian track representation 역시 그때부터 추가됐다. 새 P04 count를 success 지표로 계산하지 않았다.
- **Pair 039, G2.** Baseline T10의 작은 slot 2는 이미 S2 eligible이었다. 큰 slot 1은 S2 gate 밖이므로 B6 candidate pool에 들어가지 않고, B5 역시 existing eligible slot을 교체하지 않는다. 따라서 B5/B6는 작은 slot을 유지했다. B5는 별도로 main slot 0을 연결했다. 이 결과는 bridge가 D37의 큰-versus-작은 Gaussian 선택을 해결했다는 뜻이 아니다.
- **Pairs 040–041, G2.** 040에는 B0와 primary B5-A/B5-B 및 B6에서 continuation이 0이었다. Exploratory B5-best는 단일 broad object에 continuation 1건을 만들었다. 041 baseline broad K1의 continuation은 남았다. Bridge가 K1/혼합 geometry 또는 radial ownership을 수정하지 않았다.
- **Pairs 042–044, G0.** B0 continuation은 0/0/0, 044에는 새 birth가 있었다. B5-A와 B5-B는 **2/1/1** continuations와 044 replacement birth 0을 기록했다. B0에서 043의 직접 bridge는 Track이 직전 042를 놓쳤기 때문에 unavailable이다. B5가 042에서 성공해 043의 bridge history가 생겼다. 이는 chronological consequence이며 미래 witness을 사용한 결과가 아니다.
- **추가 날짜.** Target-day B5-A continuations는 20240503 **8→10**, 20240510 **30→38**였다. False relink의 가능성을 배제할 physical real-data identity annotation은 없다. Best outward speed와 frozen model speed의 절대 차 중앙값은 2010/20240503/20240510에서 **120/180/100 km/s**였다. Best-displacement velocity로 원래 persistent line을 대체하기에는 일치도가 낮다.

## Synthetic 검증과 실패 사례

28 canonical signed RD + ideal-Q controls는 원본 intensity sequence에서 J_i−J_(i−1)로 생성했다. Ideal-Q는 controlled proxy다. 별도로 4 synthetic calibrated-image cases를 원래 B2와 joint F3에 통과시켰다.

| Ideal-Q mode | Truth / covered | Wrong Track 수 | Merge | Fragment / ID switch |
|---|---:|---:|---:|---:|
| B0 | 29 / 25 | 6 | 0 | 2 / 2 |
| B5-A / B5-B 각각 | 29 / 29 | 6 | 5 | 2 / 2 |
| B5-best | 29 / 27 | 6 | 2 | 2 / 2 |
| B6-A / B6-B 각각 | 29 / 25 | 6 | 0 | 2 / 2 |

Pure bright artifact의 C1 83.94는 true outward case의 **81.08**보다 컸다. Artifact 단독에는 current positive가 없어 predicted match가 0인 반면, inward control은 matched inward 80.68이 outward 0보다 커서 배제됐다. 같은 모양의 별개 구조가 기존 속도에 맞춰 나타나는 case에서는 관측된 signed RD와 overlap이 outward와 동일했다. B5-A/B5-B는 unrelated exterior, same-geometry unrelated, weak-tail, flat-diffuse, weak concentrated case에서 각각 **4개** 후속 관측을 이전 ID에 잘못 연결했다. B5-best 역시 same-geometry unrelated와 weak concentrated case에 실패했다. 상이한 radial displacement를 주면 일부 false maximum은 억제되지만, predicted overlap이 아주 작아도 null이 0이면 원래 experimental positive test를 통과할 수 있다. Unrelated exterior control에서 predicted overlap은 **.0168**, best outward는 **81.80 (1100 km/s)**였다. Motion-null만으로 identity는 구별되지 않는다.

## Patch-free 표현과 overlay

B5/B6의 실제 confirmed slots를 사용해 online-current와 causal backfill Q SUM, final Q SUM/MAX/valid-count MEAN, absolute/signed RD 누적, accepted bridge maps를 모드/Track별로 생성했다. Per-observation Q·RD는 immutable D39 frame/slot source를 참조하고, 실제 changed associations의 native/cartesian maps는 별도 복사해 보관했다. 이 결과는 P04 또는 binary segmentation을 필요로 하지 않는다.

Canonical signed RD는 기존 renderer를 그대로 사용했다. 색은 Track ID에 따라 결정적이며 다른 mode의 같은 숫자가 같은 physical object를 뜻하지 않는다. Filled opacity는 전체 sequence의 fixed contrast로 현재 evidence를 표시한다. Q와 RD의 scale은 분리했다. Historical opacity는 실제 UTC age에 따라 exp(−age/60min)로 줄였다. 같은 Track의 historical layers는 기본 **L0 age-weighted max**, current layer는 그 위에 별도로 합성한다. Old-layer cap은 .50, current cap은 .82이며 같은 Track/current pixel이 겹치면 역사 opacity를 current의 절반 이하로 제한한다. 다른 Track의 historical footprint는 보존하고 결정적 순서로 합성한다. Scientific evidence arrays와 display normalization은 분리돼 있다.

- **Q vs absolute:** Q에서 outward trail이 읽기 쉽고 absolute RD는 positive-only가 놓치는 감소 위치까지 보여준다. Negative-only는 brightness-decrease의 origin이 모호하다. 어느 쪽도 검증된 segmentation이 아니다.
- **History:** Full-history H0는 선행 관측이 적은 구간의 track progression을 보존한다. Recent-six H1은 겹치는 흔적을 줄인다. Default 60분은 30/120분 및 frame-age control 사이의 비교 기준이며 최적값이라고 주장하지 않는다. Fixed Track-wide contrast와 capped chronological L1은 static sensitivity에 있다.
- **Lifecycle:** Unsupported는 old 위치에서 계속 감쇠하며 새로운 current evidence를 그리지 않는다. 기본 active-only는 expiry 후 표시를 제거하고, 별도 expired trails control은 구분된 label로 유지한다. Pending objects에는 confirmed trail을 부여하지 않는다.
- **Publication:** O0는 현재 확정 이후의 map만, O1은 confirmation 시점부터 선택된 이전 witnesses를 추가한다. O2는 final delayed retrospective comparison으로 분리했다. 현재 slot에 없는 관측을 physical advance로 보간하지 않았다.

표준 연구 표시로는 **O1, H0, L0, 60분, active-only**의 Q·absolute 세 패널을 유지하고 길거나 혼잡한 Track에는 recent-six 비교를 사용한다. 이 설정이 scientific association을 바꾸지는 않는다.

## 검증, 비용 및 한계

B0는 339 G0 observations와 G2 63 observations의 full decision parity를 재현했다. B0–B4는 같은 authoritative B0 ledger다. G0의 6 modes × 3 dates × prefix/future-signed mutation/resume **54건**을 실행했다. 추가로 future signed RD·Q·W·UTC를 함께 변경한 **18건**을 수행했다. Overlay는 O0/O1에서 prefix와 future RD/Q/UTC/membership mutation을 조합한 **12건**에서 pixel-byte equality를 확인했다. Regression **201 passed**와 기존 Numba cast warning 1건이었다.

Full-day GIF·PNG ZIP·contact sheet는 날짜별 9종, 총 27세트이며 각 **33/43/43** frames다. 20240510의 QC-excluded 12개를 포함한다. Pair 038 within-observation displacement sweep은 **201 hypotheses**이며 chronological 33 frames와 별개다. Individual 2010 focus GIF와 numeric displacement curves를 보존했다. Track별 polarity bridge 상세 배열은 2010 focus 및 모드별 representation archives에서 제공한다. Full sequence의 visual ranking은 quantitative physical validation의 대용이 아니다.

현재 자료는 **원래 C2를 고정하고 available-witness discovery를 별도로 평가하는 방향**을 지지한다. Bridge와 current exterior positive는 후속 event-specific diagnosis로 유지할 수 있다. 불확실한 pair identity, 중첩 CME, cadence/FOV 및 shared-image artifact를 분리할 reference가 필요하다. Production Negative Bridge gate와 velocity replacement를 채택하지 않았다.

## 재현 및 WSL 열기

```bash
cd /home/aababc/stereo_cor2_ret
export PYTHONPATH="$PWD:/home/aababc/stereo_cor2_clean"
export OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg NUMBA_CACHE_DIR=/tmp/ret-d40-numba MPLCONFIGDIR=/tmp/ret-d40-mpl
PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
P="$PWD/experiments/ret_tracking/results/ret_d40_negative_bridge_tracking/v02"
for date in 20101212 20240503 20240510; do
  "$PY" -m experiments.ret_tracking.run_d40 --date "$date" --run-id v02
  "$PY" -m experiments.ret_tracking.d40_products --date "$date" --run-id v02
  "$PY" -m experiments.ret_tracking.d40_review --date "$date" --run-id v02
  "$PY" -m experiments.ret_tracking.d40_focus_review --date "$date" --run-id v02
  "$PY" -m experiments.ret_tracking.d40_causal_extras --date "$date" --run-id v02
done
"$PY" -m experiments.ret_tracking.run_d40 --date 20101212 --group G2 --run-id v02
"$PY" -m experiments.ret_tracking.d40_synthetic "$P"
"$PY" -m experiments.ret_tracking.d40_end_to_end "$P/synthetic"
"$PY" -m experiments.ret_tracking.d40_scan_review "$P"
"$PY" -m experiments.ret_tracking.d40_summary --run-id v02
"$PY" -m experiments.ret_tracking.d40_verify --run-id v02
"$PY" -m pytest -q tests/test_d{22_online_evidence,23_static_ablation,24_polarity_fusion,25_causal_gaussian,26_angular,27_volume,28_velocity,29_gaussian,30_ridge,31_global,32_initial,33_model,34_competition,35_overlap,36_sequential,36a_lifecycle,37_raw,38_relative,39_accumulation,40_bridge_overlay}.py tests/test_ret_{pa_time_count,pa_time_overlap,pa_time_loss,pa_time_model,minimal_fuzzy,track_output,region_relationships,velocity_affinity,direct_fuzzy,fuzzy_connectivity,local_motion,region_connectivity}.py tests/test_d{10_motion_masks,9_outward_ridges,8_evidence_volume,7_sequential_gaussian,6h_height_gaussian,6_angular_tracker,5_angular_profile_fitting}.py
```

```bash
P=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40_negative_bridge_tracking/v01
for date in 20101212 20240503 20240510; do
  for topic in rd_q_temporal_overlay rd_absolute_temporal_overlay rd_polarity_temporal_overlay rd_history_window_comparison d39_tracking_overlay_comparison negative_bridge_tracking bridge_correspondence overlay_confirmation_backfill presentation_overlay; do
    wslview "$P/$date/animations/$topic/tracking.gif"
    wslview "$P/$date/animations/$topic/tracking_contact_01.png"
  done
  wslview "$P/$date/figures/overlay_dashboard.png"
  wslview "$P/$date/figures/opacity_controls.png"
  wslview "$P/$date/figures/current_q_contour.png"
done
for focus in main upper_left upper_left_replacement Pair038_displacement_scan; do
  wslview "$P/20101212/focused/$focus/tracking.gif"
done
wslview "$P/20240503/focused/weak_candidate/tracking.gif"
wslview "$P/20240510/focused/strong_candidate/tracking.gif"
for pair in 038 042; do
  wslview "$P/20101212/figures/Pair${pair}_displacement_curve.png"
done
```

## 전체 비교 및 런타임

네 end-to-end synthetic cases에서 모든 mode는 outward/weak를 같은 방식으로 검출했다. Single bright artifact의 wrong birth 및 same-geometry unrelated의 merge는 B0와 모든 bridge variant에 남았다. Blank artifact RD의 original preprocessing에는 zero-variance standardization warning이 발생했다.

| Date | Input | Mode | Lifetime tracks | Members | Target births | Continuations | Unsupported | Fallback | Winner changes |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 20101212 | G0 | B0 | 12 | 61 | 8 | 16 | 14 | 0 | 0 |
| 20101212 | G0 | B5-A | 13 | 72 | 9 | 23 | 15 | 13 | 0 |
| 20101212 | G0 | B5-B | 12 | 71 | 8 | 26 | 12 | 15 | 0 |
| 20101212 | G0 | B5-best | 12 | 69 | 8 | 23 | 14 | 8 | 0 |
| 20101212 | G0 | B6-A | 12 | 61 | 8 | 16 | 14 | 0 | 0 |
| 20101212 | G0 | B6-B | 12 | 61 | 8 | 16 | 14 | 0 | 0 |
| 20101212 | G2 | B0 | 20 | 89 | 13 | 19 | 19 | 0 | 0 |
| 20101212 | G2 | B5-A | 17 | 89 | 10 | 27 | 13 | 9 | 0 |
| 20101212 | G2 | B5-B | 17 | 89 | 10 | 27 | 13 | 9 | 0 |
| 20101212 | G2 | B5-best | 18 | 90 | 11 | 25 | 15 | 7 | 0 |
| 20101212 | G2 | B6-A | 20 | 89 | 13 | 19 | 19 | 0 | 0 |
| 20101212 | G2 | B6-B | 20 | 89 | 13 | 19 | 19 | 0 | 0 |
| 20240503 | G0 | B0 | 30 | 127 | 9 | 8 | 14 | 0 | 0 |
| 20240503 | G0 | B5-A | 29 | 150 | 9 | 10 | 14 | 2 | 0 |
| 20240503 | G0 | B5-B | 29 | 150 | 9 | 10 | 14 | 2 | 0 |
| 20240503 | G0 | B5-best | 30 | 133 | 9 | 8 | 14 | 0 | 0 |
| 20240503 | G0 | B6-A | 30 | 127 | 9 | 8 | 14 | 0 | 0 |
| 20240503 | G0 | B6-B | 30 | 127 | 9 | 8 | 14 | 0 | 0 |
| 20240510 | G0 | B0 | 49 | 223 | 11 | 30 | 20 | 0 | 0 |
| 20240510 | G0 | B5-A | 43 | 233 | 9 | 38 | 17 | 7 | 0 |
| 20240510 | G0 | B5-B | 42 | 235 | 9 | 38 | 17 | 7 | 0 |
| 20240510 | G0 | B5-best | 46 | 230 | 11 | 35 | 16 | 5 | 0 |
| 20240510 | G0 | B6-A | 49 | 223 | 11 | 30 | 20 | 0 | 0 |
| 20240510 | G0 | B6-B | 49 | 223 | 11 | 30 | 20 | 0 | 0 |

- 20101212 scientific replay와 기본 causal checks 24.9초, peak RSS 771 MiB.
- 20240503 scientific replay와 기본 causal checks 45.7초, peak RSS 1159 MiB.
- 20240510 scientific replay와 기본 causal checks 87.0초, peak RSS 1824 MiB.

모드별 update median/p95는 tracking_summary.csv에 저장했다. Shared initial discovery는 batch 공통 비용이며 update row에 중복 부과하지 않았다. 주요 산출물 약 4.3 GiB다.
