# RET-D39 | Patch-free Gaussian Track 표현과 시간 누적

## 결론

**기존 Gaussian tracker의 확인된 membership으로 P04 없이 연속 spatial output을 만들 수 있었다.** 기존 G0/F3 + M0/C2를 기준으로 유지하고, **current Q와 direct Cartesian positive/negative RD를 함께 저장**하는 방식이 적합하다. Q는 outward motion의 연속성을, signed RD의 두 polarity는 현재 brightness 증가·감소를 보여준다. Lifetime Q MAX/MEAN과 absolute RD SUM은 서로 다른 정보를 보존한다. 누적 map은 해당 Track이 지나간 영역의 표현으로, 한 시각의 물리적 CME 경계나 intensity 적분으로 해석할 수 없다.

## 보존과 과학적 입력

D38을 로컬 commit **55eea8fd8d83709d07fbdf9c61dcd4ae6dcfe4f3**, annotated tag **ret-d38-verified**에 보존했다. D38 source·artifact hashes, M0/M1 parity, causal checks 72건과 기존 regression 190개를 먼저 확인했다. D37 tag는 688fa68a50f0f619a043bac146ab8f1e2280db96이다. Protected main 91dc8df242f4e88c6c114acc287bc9d399324477과 canonical renderer hashes를 확인했다.

세 날짜 63/138/138 observations에 archived F3 parameters, positive B2와 D38 membership을 사용했다. D39 T0/T1/T2는 각각 D38 **M0/M4/M5**이며 D37의 같은 이름과 다르다. New fit, retuning, Recovery, binary Segmentation 또는 authoritative Negative Bridge는 실행하지 않았다.

### Patch-independent replay와 Q parity

D29 Gaussian fitting 및 D38 continuation/birth logic는 PA Sum·Q와 관측 시각, validity를 사용한다. Original P04는 ID가 결정된 뒤 footprint allocator에서 사용된다. D39 입력 경로는 north-up preprocessed RD/WCS, B2 산출물, 고정 Gaussian fits와 archived decisions를 읽는다. 이 경로는 patch grid 및 detection ownership arrays 없이 **1,017 frame-mode decisions**를 재현했다. Gaussian ID, accepted witnesses, model, expiry와 ledgers는 D38과 동일했다. 339개 관측의 positive RET, PA Sum, validity, UTC, radius를 기존 D33 loader와 별도 비교해 array equality를 확인했다. P04는 그 이후 비교표에서만 사용한다. Runner의 --patch-free-only는 해당 비교 파일에 의존하지 않는 실행 경로를 제공한다.

## 표현과 보존

각 native PA에서 original O2의 W=G/max(Y,B+ΣG)를 적용하고, background/unexplained weights도 보존했다. Q는 W×B2 RET로 원래 수치 정밀도로 재구성했다. Signed RD를 양의 증분과 음의 magnitude로 나누고 동일 W를 전달했다. Absolute는 두 magnitude의 합이고 signed는 차다. 모든 frame에서 Gaussian·background·unexplained의 합이 원래 RET를 재구성했으며, Cartesian positive·negative RD 각각의 mass conservation을 확인했다. Confirmed/unconfirmed, background, unexplained의 RD partition을 따로 저장했다.

North-up Cartesian RD는 원래 solar center/WCS에 정렬되어 있다. 실제 Cartesian pixel PA에서 원래 circular interpolation으로 W를 보간해 원본 signed DN/s에 직접 적용했다. Polar→Cartesian 진단에는 기존 valid-corner bilinear sampling을 적용했다. Direct weight와 polar-weighted sample은 보간 순서와 공통 validity가 달라 동일하지 않으며 비교 가능 위치의 L1 차를 저장했다. 각 날짜의 native scale과 solar radius calibration은 geometry.json 및 signed_rd_and_candidates.npz에 있다. 예를 들어 20101212는 117.6 arcsec/px, 8.163 px/Rsun이다. Polar sample sums와 Cartesian pixel sums를 별도로 보고했다. Projection의 면적 보존이나 polar sample 합의 물리적 intensity 보존을 가정하지 않았다.

RD weights는 angular RET model에서 전달된 attribution이다. 같은 PA의 다른 radial 구조·stationary 변화·외부 artifact도 받을 수 있다. Positive만 저장하면 이전 위치의 감소와 trailing negative signal이 빠진다. Negative는 movement 자체보다 brightness 감소를 나타낸다. Absolute는 swept region 비교에 유용하지만 두 polarity의 unrelated structure를 함께 포함할 수 있다.

## Online, confirmation-time backfill, final delayed

Online-current는 확인 프레임부터 현재 accepted slot을 추가한다. Confirmation-time backfill은 확인 순간에 이전에 관측된 **선택된 birth witnesses**만 추가한다. 이전 PNG와 digest를 다시 쓰지 않았다. 최종 delayed는 exclusive membership ledger에서 actual observations만 재구성했다. Unsupported/QC frame에는 map을 추가하지 않았고 마지막 accumulator를 유지한다. Frozen track을 다시 활성화하거나 교체 ID를 하나로 합치지 않았다.

20101212 M0 main T5는 Pairs 033/034를 Pair 035 확인 순간에 추가한다. Final T5 membership은 Pairs 033–037이며 038에는 main slot이 있어도 해당 ID에 연결되지 않는다. Upper-left T6는 Pair 033을 포함한 선택 witness를 나중에 추가했다. Pairs 042–043의 upper-left는 M0에서 Track 7의 delayed witnesses이고 online P04는 0이었다. 044에서 현재 Track 7이 확인됐다. 이 row들은 zero-patch 현재 association과 구분했다.

각 날짜/모드의 prefix, future signed RD/Q/UTC mutation, future membership mutation, serialized resume를 실행해 **36 records**를 확인했다. 2010의 Pairs 034/036/039에서 mode별 추가 집중 검증 **9 records**가 통과했다. Pair 034 이전 데이터에 대한 later witness claim이 final ledger에 최대 3개 있어도 emitted prefix는 그대로였다. Perturbation은 representation-level이며 기존 D38 tracking의 72 causal checks와 별개다. Regression **195 passed**, 기존 Numba warning 1건이었다.

## SUM, MAX, MEAN 및 cancellation

Lifetime L0와 target-day-only L1을 따로 계산했다. SUM은 반복 지지와 duration이 큰 Track을 강조한다. MAX는 한 위치의 강한 관측을 유지하고 약한 장기 contributions를 덜 강조한다. Valid-count MEAN은 공통 단위 내에서 반복 sampling 차이를 완화하지만 coverage·track duration 및 noise 차이를 없애지 않는다. Invalid는 missing을 유지했다. 대조군으로 whole-observation-count mean도 저장했다. Signed에서는 temporal signed min/max와 max-absolute sample의 부호·UTC를 별도로 기록했다.

Canonical preprocessing의 calibrate_no_msb는 개별 영상을 EXPTIME으로 정규화한다. 그 뒤 north_up_preprocessing.py는 정렬된 두 DN/s 영상을 빼며 pair cadence로 다시 나누지 않는다. 따라서 U0는 sampled **DN/s 차이의 합**이다. U1(파일의 legacy key delta_dn_sum)은 cadence-weighted sum이다. 차원은 DN이지만 검출기 delta-DN이나 원래 영상 차의 복원값은 아니다. U2는 pair interval로 가중한 DN/s mean이다. Pair intervals는 서로 독립적인 temporal exposure가 아니다. 공통 valid mask의 공유 원본 chain에서는 weight가 없을 때 **U0**가 calibrated endpoint DN/s 차이로 telescopes한다. Lifetime W가 달라지거나 공유 chain이 끊기면 동일 등식은 적용되지 않는다. Synthetic 기본 fixture는 cadence-divided rate를 정의한 대조군이므로 그 fixture에서 interval을 되곱한 telescoping을 canonical RD에 일반화하지 않았다. 이 단위 감사는 D38의 delta-DN 표현에도 적용된다.

| 20101212 M0 Cartesian L0 | Pairs 포함 수 | Absolute rate sum | abs(Signed rate sum) | 취소된 비율 |
|---|---:|---:|---:|---:|
| T5 main | 5 | 3,157,537 | 1,502,762 | 52.4% |
| T6 upper-left | 6 | 2,374,346 | 991,267 | 58.3% |
| T7 later upper-left | 9 | 2,256,315 | 956,662 | 57.6% |

취소는 absolute accumulation에서 abs(signed accumulation)을 뺀 값이다. 실제 shared Pair 035→036은 signed와 absolute가 다른 공간을 남기는 사례다. Signed는 net change 비교에 유용하고 absolute는 더 넓은 시간 경로를 보존한다. 한 표현이 다른 표현을 대체하지 않는다.

RET 자체가 과거를 사용한다. Main T5의 Pairs 035→036→037의 scoring windows는 각각 3/4/5 observations를 포함하며, 인접 radial-FOV window overlap은 3개와 4개였다. Pair 037의 peak cell에서 published effective support는 4.74였다. 파일에는 actual UTC, τ=3h weights, winning velocity, n_eff 및 radial-FOV overlap이 있다. 이 overlap은 모든 cell에서 validity와 static subtraction까지 반영한 독립 원본 contribution 계산과 다르다. Q SUM은 coherent evidence 시각화에 사용할 수 있으나 반복 historical support를 독립 intensity로 합산한 값으로 사용할 수 없다.

## 사례와 P04 비교

**Pair 038 main CME.** M0에는 main Gaussian 후보가 있지만 현재 T5 membership이 없으므로 patch-free 누적도 이 확장 구간을 자동으로 복원하지 않는다. M4/M5의 T5는 현재 Q와 RD map을 갖는다. 두 mode에서 Q radial peak는 **78.28 px**, current positive RD peak는 **29.03 px**, negative magnitude peak는 **39.08 px**다. Original P04는 해당 Track 총 56개이며 direct Cartesian positive mass의 약 **19.5%**가 그 footprint 안에 있었다. 저반경 brightness structure와 외측 spatiotemporal evidence가 동시에 남는다. Q maximum은 검증된 leading height가 아니다.

**Upper-left.** M0의 042/043은 online association 없이 044 birth에서 delayed witness가 됐다. Q peaks는 60.19/67.22/92.35 px였다. M4는 042–043에 이어지지만 044 현재 slot은 online unconfirmed이며 이후 다른 delayed ID가 붙는다. M5는 042–044 모두 같은 upper-left ID로 발행한다. 043의 current positive peak는 inner FOV edge 22 px여서 persistence 또는 physical leading height의 대용으로 쓰기 어렵다.

**추가 날짜.** 20240503 M0 Pair 112는 Track 26의 delayed witness이며 Q peak 39.08 px, current positive peak 45.12 px, 당시 online P04=0이었다. 20240510 M0의 113/114 Q peak는 56.17/68.23 px, current positive peak는 55.17/69.24 px였다. 116과 120에는 후속 confirmation에서 채택된 witness가 있었지만 당시 online P04는 0이었다. 이 경우 delayed evidence와 현재 scientific ownership을 섞으면 시작 시간을 잘못 해석한다.

P04 비교에는 동일 Cartesian footprint 안 mass fraction을 썼다. Region 전체의 진짜 CME coverage라는 가정 없이 원래 patch의 spatial support만 측정한다. P04가 0이어도 accepted Gaussian은 연속 map을 만들 수 있지만, outer CME를 실제 순간 mask로 복원했는지는 이 검사로 확인할 수 없다.

## 직접 measurement 및 synthetic truth

Current Gaussian CPA/σ/FWHM, Q와 RD circular centroid/concentration 및 shortest 50/80/90% interval, radial R10/R50/R90/R95, peak, centroid를 저장했다. PA wraparound를 지원하고 Gaussian FWHM은 360°를 상한으로 했다. Gaussian width와 continuous-evidence arc는 서로 다른 descriptive quantity다. 지금 단계에서는 catalog physical angular width를 확정할 수 없다.

20101212 M0 main T5 속도 preview는 existing model median **460 km/s**, Q radial peak slope **476 km/s**, Q R90 slope **542 km/s**, current positive peak slope **148 km/s**, current positive R90 slope **509 km/s**였다. Observed UTC와 radius-to-Rsun calibration을 사용했다. Positive peak는 밝기 구조에 이동할 수 있으므로 physical speed의 단일 대표값으로 취급하기 어렵다. Persistent model velocity는 연구용 proxy로 유지할 수 있으나 외부 검증이 필요하다. Diagnostic catalog에서 first witness, algorithmic confirmation, current/target membership 수를 분리했다.

17 synthetic intensity/validity controls는 원본 intensity 차를 관측 간격으로 나눈 signed-rate 대조군이다. Synthetic outward와 expanding cases의 absolute accumulation swept-truth fraction은 각각 **.969/.966**이었고, positive peak slope는 truth .010 px/s에 대해 **.010/.011 px/s**였다. Synthetic Q는 controlled positive proxy이고 실제 RET algorithm을 반복 수행한 값은 아니다. Artifact, stationary 변화, 같은 PA의 unrelated radial structure는 transfer weights의 spatial specificity가 제한됨을 보여준다.

## D40 자료와 권고

[Negative Bridge handover](D40_NEGATIVE_BRIDGE_HANDOVER.md)에 exact shared-image IDs, DN/s arrays, validity, original Gaussian weights와 candidate-specific Q, motion trials 및 causal fixtures 경로를 남겼다. B0=min(W_prev P_prev,N_curr), B1=W_prev min(P_prev,N_curr)는 서로 다르며, 현재 candidate association이 실패한 경우도 2010 focus arrays에 남겼다. Bridge는 실제 이전·현재 RD의 동일 pixel correspondence를 보여주지만 shared-image artifact와 unrelated exterior-positive가 존재한다. 328/336 exact shared audit와 315 valid available pairs는 D38과 동일하다.

현재 scientific output이 **continuous evidence**인 경우 P04 allocation, Recovery, binary Segmentation 없이 사용할 수 있다. 물리적 pixel masks가 필요할 때에는 radial background rejection, morphology·front validation, external catalog alignment가 별도로 필요하다. D40에는 current Q + 직접 Cartesian positive·negative RD + 별도 bridge를 넘긴다. D39에서 Negative Bridge association이나 새로운 membership은 계산하지 않았다.

## 재현 및 시각화

```bash
cd /home/aababc/stereo_cor2_ret
export PYTHONPATH="$PWD:/home/aababc/stereo_cor2_clean"
export OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg NUMBA_CACHE_DIR=/tmp/ret-d39-numba MPLCONFIGDIR=/tmp/ret-d39-mpl
PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
P="$PWD/experiments/ret_tracking/results/ret_d39_patch_free_accumulation/v02"
for date in 20101212 20240503 20240510; do
  "$PY" -m experiments.ret_tracking.run_d39 --date "$date" --run-id v02
  "$PY" -m experiments.ret_tracking.d39_summary --date "$date" --run-id v02
  "$PY" -m experiments.ret_tracking.d39_review --date "$date" --run-id v02
  "$PY" -m experiments.ret_tracking.d39_focus --date "$date" --run-id v02
done
"$PY" -m experiments.ret_tracking.d39_synthetic "$P/synthetic"
"$PY" -m experiments.ret_tracking.d39_verify --run-id v02 --q-input
"$PY" -m experiments.ret_tracking.d39_verify --run-id v02 --focus
"$PY" -m experiments.ret_tracking.d39_verify --run-id v02
"$PY" -m pytest -q tests/test_d{22_online_evidence,23_static_ablation,24_polarity_fusion,25_causal_gaussian,26_angular,27_volume,28_velocity,29_gaussian,30_ridge,31_global,32_initial,33_model,34_competition,35_overlap,36_sequential,36a_lifecycle,37_raw,38_relative,39_accumulation}.py tests/test_ret_{pa_time_count,pa_time_overlap,pa_time_loss,pa_time_model,minimal_fuzzy,track_output,region_relationships,velocity_affinity,direct_fuzzy,fuzzy_connectivity,local_motion,region_connectivity}.py tests/test_d{10_motion_masks,9_outward_ridges,8_evidence_volume,7_sequential_gaussian,6h_height_gaussian,6_angular_tracker,5_angular_profile_fitting}.py
```

```bash
P=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d39_patch_free_accumulation/v01
for date in 20101212 20240503 20240510; do
  for topic in patch_free_current q_accumulation signed_rd_accumulation patch_comparison tracking_configuration_comparison polarity_bridge; do
    wslview "$P/$date/animations/$topic/tracking.gif"
    wslview "$P/$date/animations/$topic/tracking_contact_01.png"
  done
  for mode in M0 M4 M5; do wslview "$P/$date/$mode/overview.png"; done
done
for topic in main_cme upper_left initial_delayed main_m4; do
  wslview "$P/20101212/focused/$topic/tracking.gif"
done
wslview "$P/20101212/focused/actual_temporal_cancellation.png"
wslview "$P/20101212/M0/tracks/T0005/cartesian_measurements.png"
wslview "$P/20101212/M0/tracks/T0005/tracking.gif"
```

배열은 정밀도를 줄이지 않고 압축했다. Per-observation 파일은 Q·positive·negative를 독립 channel로 보관해 absolute/signed를 정확한 합과 차로 재구성한다. Final accumulators는 전체 channel을 저장하고 online snapshots는 바뀐 polar SUM과 publication index 및 digest를 저장한다. Full-day 영상은 현재 연결된 Track 중 Q가 가장 큰 것을 대표로 표시한다. 별도 lifetime chronology는 unsupported 구간을 포함하며, supplemental figure는 direct Cartesian RD와 PA/radius 측정을 보여준다.

## 전체 결과 및 비용

Gaussian-only online은 실제 accepted Gaussian이 있고 같은 시각 scientific P04가 0인 row다. Historical witness는 다른 열로 구분했다.

| Date | Mode | Tracks | Lifetime members | Historical | Target members | Gaussian-only online | Target Gaussian-only online |
|---|---|---:|---:|---:|---:|---:|---:|
| 20101212 | M0 | 12 | 61 | 25 | 41 | 15 | 3 |
| 20101212 | M4 | 13 | 70 | 27 | 49 | 18 | 5 |
| 20101212 | M5 | 12 | 70 | 25 | 49 | 18 | 5 |
| 20240503 | M0 | 30 | 127 | 60 | 35 | 33 | 0 |
| 20240503 | M4 | 28 | 150 | 57 | 41 | 46 | 0 |
| 20240503 | M5 | 27 | 152 | 56 | 40 | 47 | 0 |
| 20240510 | M0 | 49 | 223 | 101 | 63 | 50 | 5 |
| 20240510 | M4 | 44 | 230 | 90 | 68 | 57 | 5 |
| 20240510 | M5 | 44 | 232 | 92 | 66 | 57 | 4 |

- 20101212 replay, accumulation, causal checks 포함 115.9초, peak RSS 895 MiB.
- 20240503 replay, accumulation, causal checks 포함 276.6초, peak RSS 1161 MiB.
- 20240510 replay, accumulation, causal checks 포함 415.6초, peak RSS 1642 MiB.

Target-day 18세트와 lifetime 259세트에서 GIF·PNG ZIP·contact sheet 및 chronology를 검증했다. Target-day는 33/43/43 observations이며 20240510의 QC-excluded 12 frames를 포함한다. 20101212에는 별도 focus 4세트도 저장했다. 주요 산출물 크기는 약 12.1 GiB다.
- 20101212 렌더 0:51.00, peak RSS 817 MiB.
- 20240503 렌더 1:29.53, peak RSS 1340 MiB.
- 20240510 렌더 2:13.04, peak RSS 1773 MiB.
