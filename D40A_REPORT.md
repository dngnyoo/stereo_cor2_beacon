# RET-D40-A | Gaussian spatial coverage 및 contour 기반 RD 시각화

## 결론

**Pairs 038–040에서 T6가 좁게 보이는 원인은 한 가지가 아닙니다.** 038·039는 현재 RD에서 밝은 영역의 일부가 Maximum Static subtraction 뒤 사라졌고, 남은 RET 중 상당량은 다른 Gaussian에 배분됐습니다. 040에서는 T6의 FWHM과 ROI 점유율이 둘 다 커졌지만, ROI 절대 RD의 **57.3%가 negative magnitude**였습니다. Positive-only RET와 signed RD가 다른 구조를 보여주는 비중이 더 컸습니다. 기존 alpha는 약한 Q의 넓은 꼬리를 덜 보이게 하지만, 사라진 주된 신호량을 설명하지는 못합니다.

## 보존, 입력과 ROI

D40을 로컬 commit **ce31e3190fe7042b93021af6a25f190f76a2e90b**, annotated tag **ret-d40-verified**에 보존했습니다. D40의 3,713개 artifact 및 source SHA-256과 기존 regression 201개를 확인했습니다. D39 checkpoint는 c303340961cb4ce26e7aa823f427521cd71029a5입니다. Protected main 91dc8df242f4e88c6c114acc287bc9d399324477과 canonical renderer hashes를 확인했습니다.

붉은 윤곽이 있는 스크린샷은 실행 환경에서 찾지 못했습니다. 따라서 붉은 선의 정확한 PA·반경은 측정할 수 없습니다. 분석은 지정된 **PA20°–80°, radius22.0–122.5 native px**의 retrospective wedge를 사용했습니다. 20101212 calibration 8.163 px/Rsun에서 대략 **2.70–15.01 Rsun**입니다. Native polar mask는 61×101 cells, Cartesian mask는 원래 이미지의 solar center와 north-up/east-left convention에 따라 독립 평가했습니다. 이 영역은 표시용 진단 범위입니다. 정확한 annotation이 제공되면 native pixel vertex 목록을 --roi-json으로 입력할 수 있습니다.

D40 B0 archived membership에서 세 Pair 모두 **slot 1, T6**가 현재 object임을 확인했습니다. Pair 038은 T6의 birth이므로 기존 frozen model로부터 계산된 predicted radius는 missing입니다. Pairs 039/040의 predicted radii는 46.91/50.71 px였습니다. Main lower-left는 별도 PA90°–150° 진단 비교 영역입니다.

## RD, 전처리, temporal·static 분리

Original north-up RD는 exposure-normalized 두 DN/s 영상의 차입니다. Pair interval로 나누지 않습니다. Protected main live_tracking_input의 mask-normalized Gaussian smoothing(σ=1 px)과 valid-pixel global standardization 뒤, D22의 polarities가 양의 z를 선택합니다. Primary branch는 추가 z 상한 clipping 없이 positive clipping을 수행합니다. 이어서 mask-normalized σ=2 px spatial spread와 native polar interpolation을 거칩니다. 저장한 signed_z와 positive ST0 input은 새 처리 없이 실제 D22 archive에서 읽었습니다.

| Pair | Positive RD | Negative magnitude | Absolute RD | Negative 비중 | Preprocessed positive | Outward | Maximum Static | Final positive RET |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 038 | 453,157 | 208,316 | 661,472 | 31.5% | 5,564 | 12,201 | 9,514 | 2,722 |
| 039 | 438,754 | 310,530 | 749,285 | 41.4% | 4,553 | 14,237 | 10,170 | 4,121 |
| 040 | 354,298 | 476,221 | 830,519 | 57.3% | 3,487 | 17,798 | 12,379 | 5,468 |

첫 세 열은 같은 ROI의 DN/s polar-sample sums입니다. 전처리와 RET 열은 서로 다른 normalization을 가진 각각의 score sums입니다. DN/s를 RET로 나눈 retention ratio는 계산하지 않았습니다.

Positive RD의 ROI radial peak는 **29.03/36.07/44.11 px**였습니다. 실제 전처리 input에서도 **30.04/37.08/44.11 px**에 peak가 남았습니다. Positive RD mass가 preprocessed zero cell에 위치한 비중은 세 Pair 모두 0으로 측정됐습니다. 이는 spread된 양의 tail을 포함하는 support 검사이며 contrast 보존을 뜻하지 않습니다. 038은 final RET peak가 45.12 px까지 이동했습니다. 039/040은 37.08/44.11 px로 전처리 peak와 가까웠습니다. 가장 밝은 RD 위치마다 historical support 및 static competition이 달랐습니다.

| Pair | Outward>0이지만 signed RET≤0인 ROI cells | 그 위치의 Positive RD mass 비중 | 대표 억제 cell에서 temporal samples | Outward / Static |
|---|---:|---:|---:|---:|
| 038 | 2,702 | 15.1% | 1 | 11.045 / 11.045 |
| 039 | 2,698 | 13.7% | 1 | 4.683 / 4.683 |
| 040 | 1,743 | 7.1% | 8 | .296 / .333 |

대표 억제 cell은 해당 조건에서 current positive RD가 가장 큰 실제 cell입니다. 038 PA52°, 32.05 px와 039 PA51°, 54.16 px에서는 winning path에서 현재 관측만 FOV·validity 조건을 충족했습니다. 이때 outward와 matched static이 같아 net RET가 0이었습니다. Short support와 static subtraction이 함께 설명합니다. 이것이 구조가 실제로 막 출현했다는 증거는 아닙니다. 다른 trajectory를 따라갈 수도 있고, 해당 winning speed의 역사 위치가 FOV 밖일 수도 있습니다. 040 PA22°, 82.30 px에서는 8개 samples와 n_eff 7.01이 있었지만 static이 더 강했습니다. 따라서 040의 이 cell은 short-history 사례가 아닙니다. Temporal files에 cell마다 winning velocity, actual sample radius/weight, current 및 역사 contribution을 기록했고 original archived outward/static score를 재현했습니다.

## Angular fit과 spatial attribution

| Pair | T6 CPA | σ / FWHM | ROI T6 Q | T6 / 다른 미확정 Gaussian | Background / unexplained |
|---|---:|---:|---:|---:|---:|
| 038 | 33.36° | 6.82° / 16.06° | 1,249.49 | 45.9% / 33.6% | 7.0% / 13.5% |
| 039 | 36.08° | 10.23° / 24.09° | 2,366.85 | 57.4% / 26.1% | 3.8% / 12.6% |
| 040 | 40.72° | 13.94° / 32.83° | 4,073.90 | 74.5% / 16.2% | 2.4% / 6.8% |

다른 confirmed Gaussian은 세 Pair에서 ROI Q를 받지 않았습니다. 표의 다른 Gaussian은 실제 pending slots입니다. 040에서 G2는 CPA 80.08°, σ6.96°이며 upper-left wedge의 80° 근처 evidence 일부를 받았습니다. 038–040의 PA76°에서 target T6 ownership은 각각 약 **0%, .06%, 6.08%**, 다른 Gaussian ownership은 **71.1%, 76.8%, 91.3%**입니다. 이 배분만으로 해당 structure가 다른 물리적 CME라는 결론은 내릴 수 없습니다.

ROI 내 final RET의 target ±1σ 바깥 비중은 **65.1/52.8/40.2%**, ±2σ 바깥은 **49.9/34.8/17.0%**였습니다. ROI RET 80% angular arc는 **49/49/45°**, target Q arc는 **17/24/32°**였습니다. 즉 target Gaussian은 전체 wedge의 RET보다 좁지만, 원래 **full** PA Sum은 다른 component도 함께 설명합니다. 이를 T6 fit 오류나 물리적 폭 부족으로 단정할 수 없습니다. T6 Q 자체의 약 **26–29%**가 ±1σ 바깥에 있어 Gaussian ray는 hard cutoff가 아닙니다. Background가 원래 ROI loss의 지배적인 채널이라는 근거도 없습니다.

### Pair별 해석

- **038:** Signed RD의 바깥 positive structure가 전처리에는 남았습니다. 일부 inward/inner radial region은 temporal·static 단계에서 부호가 0으로 줄었고, 남은 positive RET의 33.6%는 다른 pending Gaussian에 갔습니다. T6의 좁은 angular response가 추가 요인입니다.
- **039:** Radial peaks는 비슷했지만 ownership의 lateral 차이가 남았습니다. PA51°의 T6 weight가 038의 .239에서 .696으로 증가했고, ROI의 26.1%는 여전히 다른 Gaussian이 받았습니다. Positive RD에서 강해도 winning path가 current-only인 lateral cell도 확인됐습니다.
- **040:** T6가 넓어지고 ROI RET의 74.5%를 받았습니다. 그런데 negative RD가 absolute RD의 과반이며 T6의 positive-only Q는 이를 표현하지 않습니다. Remaining lateral positive structure에는 PA80.08° G2가 관여했습니다.

전후에도 원인은 변합니다. 041의 T6 ROI Q는 5,208.17입니다. 042/043 ROI final RET는 7,417.89/7,978.37로 더 크지만 T6에는 current association이 없어 Q가 **missing**입니다. 044의 새로운 T7 membership은 T6를 되살린 것이 아닙니다. Historical contour가 fade 중이라는 사실과 current Gaussian이 있다는 사실을 분리했습니다.

## Dispersion, opacity와 contour 비교

D40 renderer는 date-wide positive RET 99th percentile을 contrast denominator로 패치 없이 실제 Q를 canonical Cartesian pixel에 투영합니다. 20101212의 값은 **2.78976**이고 current cap은 .82입니다. Historical factors는 실제 UTC와 τ_vis=60분을 사용합니다. Planar current-alpha, original composited RGB, direct Cartesian attribution을 별도 배열로 저장했습니다. 아래 0.10은 display diagnostic일 뿐 tracking cutoff가 아닙니다.

| Pair | ROI Q>0 pixels | Current alpha≤.10 pixels | 낮은 alpha 위치의 Q mass 비중 |
|---|---:|---:|---:|
| 038 | 4,877 | 4,453 | 3.34% |
| 039 | 4,692 | 3,803 | 2.96% |
| 040 | 5,478 | 3,530 | 5.15% |

많은 낮은 opacity 픽셀이 있지만 그 Q mass는 작습니다. 따라서 낮은 contrast에서 넓은 low-amplitude tail의 일부를 시각적으로 드러낼 수 있어도, before-ownership에서 없어진 RET나 다른 Gaussian의 mass를 복구하지 못합니다. 0.35× scale은 오직 표시입니다.

Direct Cartesian absolute RD에는 Q에 없는 negative structure가 보이지만 모든 프레임의 footprint가 더 넓다는 결론은 지지되지 않습니다. 각 field **자체 maximum의 25%**를 넘는 ROI pixel 수는 absolute RD **234/36/44**, Q **229/467/476**이었습니다. 서로 다른 units이므로 이 수치는 support 모양을 진단하는 상대-threshold 비교입니다. Uniform coverage나 물리적 completeness를 뜻하지 않습니다.

가장 직접적인 비교는 **RD 위 CPA/±σ/±2σ rays와 실제 Q contours**, 그리고 별도의 direct positive/negative/absolute RD contours입니다. Angular boundaries는 무한 radial wedge의 model direction이며 Q contour는 실제 data projection입니다. 각각의 disconnected pieces를 유지했습니다. 10/25/50/75% current-relative와 fixed-sequence Q scale을 분리했습니다. Relative contour는 작은 절댓값을 돋보이게 할 수 있으므로 두 버전을 함께 보는 것이 안전합니다. Full history와 recent-six 및 current-only 비교는 causal backfill을 유지했고 unsupported frame에 새 contour를 만들지 않았습니다.

## 검증, 범위 및 다음 판단

세 날짜 **339개**의 original RET·Q·Gaussian parameters·weights·Track membership을 archived inputs와 대조했습니다. ROI geometry 및 disconnected contour regression을 포함해 **205 tests**가 통과했습니다. 기존 Numba cast warning 1건이 남았습니다. Fixed geometry, canonical renderer 및 causal history prefix 50건을 확인했습니다. Polar stage figure는 upper-left와 main comparison을 보여주기 위해 PA 0°–180°를 표시합니다. 원본 저장 배열과 authoritative PA Sum fitting figure는 360°를 유지합니다.

20101212의 full-day 7종 및 Pairs 033–049 focused 7종, 두 2024 날짜의 full-day contour 3종씩을 저장했습니다. Full-day 각 파일의 33/43/43 frames, 20240510 QC-excluded 12개, ZIP CRC와 PNG byte equality를 검증했습니다. 집중 static figures는 각 row 별도 고해상도 파일, Cartesian·polar stage 비교, full PA Sum fit, ownership, radial profiles와 contour panels를 포함합니다.

이번 결과는 **시각화만 넓히는 것으로 차이를 설명할 수 없음을 보여줍니다.** Physical morphology를 얻는 것이 목표라면 positive-only/temporal support, static rejection과 angular attribution을 별도의 검증 대상으로 남겨야 합니다. 이 분석에서는 scientific fitting·tracking·Q·RD를 변경하지 않았으며 region growing, Gaussian expansion, Recovery 또는 segmentation을 실행하지 않았습니다. 독립 annotation이 없어 표시된 wedge 내 개별 structure의 물리적 동질성이나 정확한 user polygon coverage는 확정할 수 없습니다.

## 재현 및 WSL 열기

```bash
cd /home/aababc/stereo_cor2_ret
export PYTHONPATH="$PWD:/home/aababc/stereo_cor2_clean"
export OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/ret-d40a-mpl NUMBA_CACHE_DIR=/tmp/ret-d40a-numba
PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
"$PY" -m experiments.ret_tracking.d40a_audit --run-id v02
"$PY" -m experiments.ret_tracking.d40a_analysis --run-id v02
"$PY" -m experiments.ret_tracking.d40a_figures audit --run-id v02
"$PY" -m experiments.ret_tracking.d40a_figures outside --run-id v02
for date in 20101212 20240503 20240510; do
  "$PY" -m experiments.ret_tracking.d40a_figures contours --date "$date" --run-id v02
done
"$PY" -m experiments.ret_tracking.d40a_figures focus --run-id v02
"$PY" -m experiments.ret_tracking.d40a_figures full --run-id v02
"$PY" -m experiments.ret_tracking.d40a_verify --scientific --run-id v02
"$PY" -m experiments.ret_tracking.d40a_verify --run-id v02
"$PY" -m pytest -q tests/test_d{22_online_evidence,23_static_ablation,24_polarity_fusion,25_causal_gaussian,26_angular,27_volume,28_velocity,29_gaussian,30_ridge,31_global,32_initial,33_model,34_competition,35_overlap,36_sequential,36a_lifecycle,37_raw,38_relative,39_accumulation,40_bridge_overlay,40a_coverage}.py tests/test_ret_{pa_time_count,pa_time_overlap,pa_time_loss,pa_time_model,minimal_fuzzy,track_output,region_relationships,velocity_affinity,direct_fuzzy,fuzzy_connectivity,local_motion,region_connectivity}.py tests/test_d{10_motion_masks,9_outward_ridges,8_evidence_volume,7_sequential_gaussian,6h_height_gaussian,6_angular_tracker,5_angular_profile_fitting}.py
```

```bash
P=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40a_gaussian_coverage_audit/v01
for pair in 038 039 040; do
  for view in coverage_dashboard cartesian_stages polar_evidence gaussian_fit ownership contours opacity_comparison radial_profiles; do
    wslview "$P/20101212/figures/Pair${pair}_${view}.png"
  done
done
for topic in gaussian_coverage_audit ret_stage_comparison angular_gaussian_fitting ownership_decomposition rd_q_contour rd_age_faded_contours rd_attribution_contours; do
  wslview "$P/20101212/animations/$topic/tracking.gif"
  wslview "$P/20101212/focused_033_049/$topic/tracking.gif"
done
for date in 20240503 20240510; do
  for topic in rd_q_contour rd_age_faded_contours rd_attribution_contours; do
    wslview "$P/$date/animations/$topic/tracking.gif"
  done
done
```

기존 D29/D36/D36-A/D38/D39/D40의 실제 파일 경로는 20101212/prior_visualization_inventory.csv에 있습니다. 기존 뷰를 WSL에서 열려면 아래를 실행합니다.

```bash
P=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40a_gaussian_coverage_audit/v01
tail -n +2 "$P/20101212/prior_visualization_inventory.csv" |
while IFS=, read -r experiment file; do wslview "$file"; done
```
