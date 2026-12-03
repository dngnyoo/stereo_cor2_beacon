# RET-D37 | Raw corridor evidence와 normalized S2 ablation

## 결론

**Precision-first 기준으로는 기존 G0/F3 + T0/C2를 유지한다.** T1은 Pair 038에서 main CME의 기존 association을 복원하고 main wedge P04 **46개**를 발행했다. 그러나 angular coverage를 통과하는 미량 Q tail만으로 서로 다른 synthetic events를 연결했다. T2는 bright witness 하나를 크게 개선하면서 이전 witness 다수를 악화시키는 refinement를 허용했다. T3는 원래 S2 기준을 통과하지 못하는 witness를 birth에 포함했고, ideal-Q의 fragmentation을 늘렸다. 세 변화는 별개이며, Pair 038의 개선이 refinement나 birth scoring까지 완화할 근거는 아니다.

## 보존·정확한 입력·재현성

D36-A를 로컬 commit **63a0b2d99c0a20775f52b1a214113711c180e38b**, annotated tag **ret-d36a-verified**에 보존했다. D36-A source와 artifact hashes, 378 archived decisions와 ownership parity 기록, causal check 9건을 확인했다. D36 tag는 b8a1cda0deda1eb12d55a43b6697a7d3b61b48e7, D35 tag는 4e50144773cccabd0e461c25cdd85a94433e624f다. Protected main 91dc8df242f4e88c6c114acc287bc9d399324477과 canonical render hashes를 확인했다.

D32 B2 positive RET, D29 O2 allocation, P04 footprint, Gaussian parameters 및 B를 그대로 읽었다. G0는 D36 E0에 보존된 original joint F3, owned mass100, α=.01, A2다. G1은 E5, G2는 E7이다. G0/T0–T3와 G1/T0–T2는 세 날짜 전부, G2/T0/T1/T2/T2-R은 20101212 전체 history에서 실행했다. G0 T0는 D34 C2의 **339 frame decisions** 및 online/pending/delayed ID raster와 정확히 일치했다. G1/G2 T0는 각각 archived D36 E5/E7과 정확히 일치했다. G0 세 날짜의 T0–T3에서 prefix, future evidence·timestamp mutation, serialized checkpoint resume **36건**이 통과했다. Regression 171→**180 passed**, 기존 Numba cast warning 1건이다.

## S2의 역할과 실험 조작

D31 prepared의 18° Gaussian angular kernel이 PA별 Q radial profile을 만들고, angular-conditioned Q mass가 full mass의 10% 이상인 angle을 남긴다. S2는 해당 angular-conditioned mass로 나눈 radial profile의 ±2 native bins 평균이다. Existing raw corridor는 같은 trajectory 위치에서 동일한 validity/interpolation을 적용한 **5개 샘플의 unnormalized angular-filtered Q 합**이다. D33 support에서 absolute profile의 corridor 평균 ×5×object mass로 이 값을 복원한다. Geometry, validity, coverage .10, ±1σ anchor, original outward speed grid와 actual elapsed UTC를 유지했다.

| 경로 | Original C2에서 S2 역할 | D37 비교 |
|---|---|---|
| Current frozen line | S2≥.025 및 angular coverage ≥.10으로 후보 적격 판정 | T1–T3는 numerical positive raw 및 기존 coverage/valid sample을 사용 |
| Current competition | Eligible object 간 raw corridor 최대, original tie 및 multi-track abstention | 전 mode 동일 |
| Persistent refinement | 같은 역사 witness와 현재 object가 모두 S2 floor를 통과해야 하며 mean S2를 개선 | T1 유지, T2/T3는 동일 witness set의 raw sum 개선, T2-R은 S2 적격 조건과 raw ranking |
| Native birth search | UTC별 최고 S2 object, distinct UTC 우선, score는 witness S2의 합을 window frame 수로 나눔 | T3만 raw로 대표 object와 line을 평가 |
| Duplicate 및 null | 동일 witness-set key로 대표 line 선택, stationary/inward와 동일 점수·support-count 사용 | T3는 outward와 null에 raw를 같이 적용 |
| Birth 및 reservation | Current object와 3 UTC, exclusive membership, accepted key 예약 | 모든 mode 동일 |
| Pending/visualization | 대표 hypothesis에서 label/support 표시. Eligible/confirmed의 대용이 아님 | 별도의 표, authoritative P04와 분리 |

T1에서 association에 성공해도 S2-based refinement에 적합한 model이 없으면 원래 motion line을 유지한다. Membership 및 accepted timestamp는 갱신한다. T2/T3에서는 이전과 새 line에 같은 전체 witness를 사용한다. T2-R의 raw ranking은 S2-qualified candidate grid 내부에서만 수행했다. T3는 D31의 native 360×101 grid, original outward velocity 및 matched stationary/inward scan, same count priority, duplicate order, reservation과 3-UTC birth contract를 재사용한다. Original scan에서 mean은 같은 causal window의 고정 분모를 쓴다. T3는 그 분모와 five-bin 평균을 되돌려 보고용 raw sum을 기록한다. Positive support는 기존 10⁻¹² 수치 비교로 구분했다. 새 물리 threshold는 없다.

## 20101212 집중 결과

**Pair 037, G0.** Main T5는 slot 0의 S2 .029261보다 slot 1의 S2 .026211가 낮았지만 raw corridor가 139.06 대 **668.42**여서 T0와 T1 모두 slot 1을 채택했다. Slot 2에는 raw .01507이 있었지만 coverage .001512로 T1에서도 ineligible이었다. 이 case에서 coverage는 PA가 크게 다른 후보를 잘 배제했다.

**Pair 038, G0.** Frozen T5 line의 main slot 0은 raw **651.14**, coverage .623402, S2 **.021252**였다. T0는 reject, T1은 accepted였으며 원래 refinement에 admissible grid model이 없어 line은 frozen 상태였다. Main wedge scientific P04는 **0→46**, 전체는 **39→99**였다. G1/G2도 main wedge 46개를 회복했다. 이는 실제 replay의 P04 결과다. D36-A가 확인한 바깥쪽 radial P04 부족은 남는다.

**Pair 039, G2.** T0의 upper-left T10은 slot 2 (57°)만 S2 통과해 raw **19.72**의 작은 Gaussian에 붙었고 scientific P04는 0이었다. Slot 1은 raw **212.88**, coverage **.88047**, S2 **.024440**였다. 해당 흐름의 T1 ID는 9이며, slot 1이 eligible해져 raw competition에서 이겼다. 실제 upper-left Track label이 **51** P04를 발행했다. Main continuation 34개를 포함한 전체 scientific은 0→85다. 저조한 P04는 S2 gate와 split object/residual competition의 상호작용이다.

**Pairs 040–041, G2.** B=0으로 생긴 040의 K1과 041의 broad Gaussian은 그대로다. T1에서 040의 두 established tracks가 동일 slot에 대해 eligible이며 C2는 conservative multi-track conflict로 둘 다 abstain했다. 041도 마찬가지다. Association 완화가 공간 decomposition을 교정하지 못했고, 041의 baseline 99개 patch를 유지하지도 못했다.

**Pairs 042–044.** G0 T1은 scientific P04 **121/127/162**를 기록했다. T0는 **0/0/162**이며 044의 162개는 새 birth였지만 T1은 continuation이었다. G2에서는 T1이 042에서 새 Track 10을 확인한 뒤 043–044에 그 ID로 이어간다. G2의 040–041 공백과 replacement birth는 남아 있다. Track 번호는 mode 내부에서만 의미가 있다.

**추가 날짜.** 20240503 Pair 112와 120의 G0는 T0/T1 모두 scientific 0이었다. 20240510 Pairs 110–112도 양쪽 모두 0이었다. 113–114는 두 mode에서 동일하게 370/372개였다. 115–116의 T1은 336/255개를 발행했고 T0는 0이었다. 120은 둘 다 0이다. 20240510 전체에서는 T1이 P04를 늘리면서도 births가 11→16, continuations는 30→16이었다. Patch count 증가를 identity continuity 향상으로 간주할 수 없다.

## 약한 support, refinement 및 birth

G0 target-day T1의 continuations 55개 중 **26개**가 이전 S2 floor 미달이었으며 **36개**는 motion line을 유지했다. Angular coverage가 충분한데 radial corridor는 극히 약한 경우가 존재한다. Truth-labelled weak-tail transfer control에서 T0는 틀린 연결이 없었고 T1/T2/T3는 각각 **5개 후속 observations**를 이전 ID에 잘못 연결했다. T1에서 첫 잘못된 연결의 raw는 **2.66×10⁻⁵**, S2 **2.06×10⁻⁷**이었다. 마지막 잘못된 연결은 raw **1.93×10⁻¹¹**이었다.

T2의 accepted changes 131건 가운데 **23건**은 같은 set의 witness 절반 초과에서 raw support가 감소했다. Bright-witness control에서는 1개 witness의 증가 약 **1,259.28**이 다른 5개의 감소를 상쇄해 합이 약 **1,182.40** 개선된 line을 채택했다. G0 20240510 Pair 010에서 T2 common-time current predicted radius는 약 **−43.66 px** 변했고 velocity는 20→100 km/s였다. 이는 grid 내에서 가능하지만 physical continuity의 검증은 아니다. G2 T2-R은 T2보다 T1에 가까운 총 births와 delayed mass 배분을 보였으나 모든 결과가 같지는 않았다. 동일 2010 run의 scientific P04는 T1/T2/T2-R **1949/1788/1810**, births **10/9/10**이었다.

T3의 sampled highest-ranked 및 confirmed hypotheses에서 **2,598 witness entries 중 1,359**가 같은 line의 기존 S2 적격 조건을 통과하지 못했다. Confirmed hypotheses의 **260 entries 중 86**도 같은 조건에 미달했다. 이는 unique object가 아닌 witness entry 집계다. Reservation은 unchanged라 더 많은 weak witnesses가 long hypothesis에 섞여도 reserved member를 포함한 경우 여전히 birth를 차단한다. Stationary/inward null은 동일 raw로 비교했다. Ideal-Q stationary에서 한 false Track은 T0–T3 모두 발생했고 inward case는 모두 reject됐다. 이 표본에서 T3만의 stationary false-birth 증가는 관측되지 않았다.

| Synthetic input | Mode | Truth / covered | Wrong Tracks | Merge | Fragments / switches |
|---|---|---:|---:|---:|---:|
| 32 ideal-Q cases | T0 | 37 / 36 | 1 | 0 | 3 / 3 |
| 32 ideal-Q cases | T1 | 37 / 36 | 1 | 0 | 1 / 1 |
| 32 ideal-Q cases | T2 | 37 / 36 | 1 | 0 | 1 / 1 |
| 32 ideal-Q cases | T3 | 37 / 36 | 1 | 0 | 5 / 5 |
| 6 synthetic RD→B2→F3 cases | T0–T3 각각 | 6 / 6 | 0 | 0 | 0 / 0 |

Weak-tail 및 bright-witness 강제 stress test 2개는 위 집계와 별도 파일이다. Synthetic RD의 truth 대응은 알려진 spatial masks와 fitted Q의 overlap으로 평가했다. Real sequences에 정답 identity 또는 catalog matching을 적용하지 않았다.

## 한계와 다음 독립 실험

Original O2 residual은 그대로이며 association 성공 후에도 patch 발행이 보장되지 않는다. Additional P04는 FOV 밖이나 미검출 patch를 생성하지 못한다. T3의 raw score count-priority가 약한 witness를 추가할 때의 위험과 T2의 amplitude bias를 분리해서 관측했다. Full factorial T2-R은 실행하지 않았고 G2의 전체 2010 history에서 비교했다. Secondary modes의 dedicated causal mutation은 실행하지 않았으며 T0 parity는 각 input/date에서 확인했다. Birth의 independent available-object search는 건드리지 않았다.

다음 실험은 T0와 original F3를 유지하면서 available-witness discovery를 별도 평가하는 것이다. 그 이후 stationary/inward null 비교와 weak radial tails의 실질적인 관측 지지 여부를 분리 검증할 수 있다. D37 결과만으로 S2 의존성을 일괄 제거할 근거는 없다.

## 재현 및 WSL 열기

```bash
cd /home/aababc/stereo_cor2_ret
export PYTHONPATH="$PWD:/home/aababc/stereo_cor2_clean"
export OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg NUMBA_CACHE_DIR=/tmp/ret-d37-numba MPLCONFIGDIR=/tmp/ret-d37-mpl
PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
P="$PWD/experiments/ret_tracking/results/ret_d37_raw_evidence_tracking/v02"
for date in 20101212 20240503 20240510; do
  "$PY" -m experiments.ret_tracking.run_d37 --run-id v02 --date "$date"
  "$PY" -m experiments.ret_tracking.run_d37 --run-id v02 --date "$date" --group G1 --skip-causal --modes T0 T1 T2
done
"$PY" -m experiments.ret_tracking.run_d37 --run-id v02 --date 20101212 --group G2 --skip-causal --modes T0 T1 T2 T2-R
"$PY" -m experiments.ret_tracking.d37_synthetic "$P/synthetic"
"$PY" -m experiments.ret_tracking.d37_stress "$P/synthetic"
"$PY" -m experiments.ret_tracking.d37_summary --run-id v02
"$PY" -m experiments.ret_tracking.d37_focus "$P"
for date in 20101212 20240503 20240510; do
  "$PY" -m experiments.ret_tracking.d37_review --run-id v02 --date "$date"
done
"$PY" -m experiments.ret_tracking.d37_verify --run-id v02
"$PY" -m pytest -q tests/test_d{22_online_evidence,23_static_ablation,24_polarity_fusion,25_causal_gaussian,26_angular,27_volume,28_velocity,29_gaussian,30_ridge,31_global,32_initial,33_model,34_competition,35_overlap,36_sequential,36a_lifecycle,37_raw}.py tests/test_ret_{pa_time_count,pa_time_overlap,pa_time_loss,pa_time_model,minimal_fuzzy,track_output,region_relationships,velocity_affinity,direct_fuzzy,fuzzy_connectivity,local_motion,region_connectivity}.py tests/test_d{10_motion_masks,9_outward_ridges,8_evidence_volume,7_sequential_gaussian,6h_height_gaussian,6_angular_tracker,5_angular_profile_fitting}.py
```

```bash
P=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d37_raw_evidence_tracking/v01
for date in 20101212 20240503 20240510; do
  for topic in ownership association raw_vs_s2 persistent_model lifecycle; do
    wslview "$P/$date/animations/$topic/tracking.gif"
    wslview "$P/$date/animations/$topic/contact_sheet.png"
  done
done
for topic in main_cme_continuity upper_left_continuity gaussian_input_comparison; do
  wslview "$P/20101212/animations/$topic/tracking.gif"
done
wslview "$P/20101212/figures/Pair038_association.png"
wslview "$P/20101212/focused/Pair039_G2_competition.png"
wslview "$P/20101212/focused/G0_continuation_birth_timeline.png"
```

## 전체 관측 정량 결과

Target-day valid frames 집계다. P04는 patch-frame 합이다. C2와 raw variants가 함께 실행되는 batch에서 T0에 shared original birth discovery의 시간이 기록된다. 이 조건에서 T1/T2 row의 wall-time을 T0 standalone에 직접 나누지 않는다.

### 20101212

| Input | Mode | Valid | Birth | Continuation | Scientific | Pending | Delayed |
|---|---|---:|---:|---:|---:|---:|---:|
| G0 | T0 | 33 | 8 | 16 | 1400 | 1351 | 2148 |
| G0 | T1 | 33 | 8 | 23 | 1824 | 741 | 2214 |
| G0 | T2 | 33 | 8 | 25 | 1834 | 751 | 2401 |
| G0 | T3 | 33 | 6 | 31 | 1929 | 821 | 2198 |
| G1 | T0 | 33 | 10 | 21 | 1675 | 871 | 2362 |
| G1 | T1 | 33 | 8 | 26 | 1884 | 464 | 2387 |
| G1 | T2 | 33 | 8 | 25 | 1842 | 501 | 2345 |
| G2 | T0 | 33 | 13 | 19 | 1512 | 1065 | 2413 |
| G2 | T1 | 33 | 10 | 27 | 1949 | 429 | 2469 |
| G2 | T2 | 33 | 9 | 25 | 1788 | 501 | 2284 |
| G2 | T2-R | 33 | 10 | 25 | 1810 | 479 | 2408 |

- G0 replay wall time 65.4초, peak RSS 646 MiB.
- G1 replay wall time 10.5초, peak RSS 572 MiB.
- G2 replay wall time 13.2초, peak RSS 593 MiB.

- G0 T0 batch update median/p95/max 58.9/249.6/259.1 ms.
- G0 T1 batch update median/p95/max 5.0/12.6/14.5 ms.
- G0 T2 batch update median/p95/max 15.8/63.5/83.0 ms.
- G0 T3 batch update median/p95/max 381.4/755.2/907.9 ms.

### 20240503

| Input | Mode | Valid | Birth | Continuation | Scientific | Pending | Delayed |
|---|---|---:|---:|---:|---:|---:|---:|
| G0 | T0 | 43 | 9 | 8 | 1164 | 2274 | 2426 |
| G0 | T1 | 43 | 7 | 16 | 1829 | 1204 | 2620 |
| G0 | T2 | 43 | 7 | 18 | 1908 | 1147 | 2702 |
| G0 | T3 | 43 | 7 | 16 | 1907 | 1523 | 2588 |
| G1 | T0 | 43 | 7 | 14 | 1460 | 2484 | 2459 |
| G1 | T1 | 43 | 6 | 21 | 1914 | 2029 | 2842 |
| G1 | T2 | 43 | 5 | 23 | 1985 | 1952 | 2844 |

- G0 replay wall time 148.0초, peak RSS 927 MiB.
- G1 replay wall time 17.9초, peak RSS 867 MiB.

- G0 T0 batch update median/p95/max 31.7/107.6/116.8 ms.
- G0 T1 batch update median/p95/max 0.1/10.7/12.2 ms.
- G0 T2 batch update median/p95/max 0.9/24.1/32.8 ms.
- G0 T3 batch update median/p95/max 187.3/372.6/542.4 ms.

### 20240510

| Input | Mode | Valid | Birth | Continuation | Scientific | Pending | Delayed |
|---|---|---:|---:|---:|---:|---:|---:|
| G0 | T0 | 31 | 11 | 30 | 2219 | 2431 | 3445 |
| G0 | T1 | 31 | 16 | 16 | 2918 | 897 | 4501 |
| G0 | T2 | 31 | 15 | 20 | 2940 | 1059 | 4396 |
| G0 | T3 | 31 | 8 | 30 | 2839 | 1599 | 4315 |
| G1 | T0 | 31 | 11 | 37 | 1913 | 2235 | 2838 |
| G1 | T1 | 31 | 15 | 28 | 2863 | 1058 | 3933 |
| G1 | T2 | 31 | 17 | 23 | 2620 | 1193 | 3848 |

- G0 replay wall time 239.5초, peak RSS 1163 MiB.
- G1 replay wall time 26.5초, peak RSS 939 MiB.

- G0 T0 batch update median/p95/max 89.6/491.7/677.3 ms.
- G0 T1 batch update median/p95/max 4.5/16.2/21.1 ms.
- G0 T2 batch update median/p95/max 9.6/59.8/79.3 ms.
- G0 T3 batch update median/p95/max 425.7/1590.9/1782.2 ms.

GIF·PNG ZIP·contact sheet 18세트를 검증했다. Target-day frames는 날짜별 33/43/43개이며 20240510 QC-excluded 12개가 포함된다. ZIP CRC·PNG byte equality·pair 및 UTC 순서는 verified_exports.csv에 기록했다.
