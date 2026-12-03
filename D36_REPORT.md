# RET-D36 | Sequential Background-Guided Angular Exclusion and Count-Penalty Ablation

## 결론

**Original joint F3 (E0)를 기준으로 유지한다.** Background-guided exclusion은 Pair 037의 완전 중첩을 제거하고, α를 .003으로 낮추면 Pair 036의 약한 상단 좌측 성분이 살아난다. 하지만 synthetic count recovery와 실제 PA profile 재구성의 손실, 20240510의 추가 성분, C2 ID 단절이 함께 관찰됐다. **E5 (α=.003)**는 해당 사례의 재현을 위한 후보로 남긴다. α=0인 E7을 전체 표준으로 채택할 근거는 부족하다.

## 보존 및 입력

D35 artifact SHA-256 **924개**, source manifest, 저장된 causal check **45건**, regression **157개**를 확인했다. D35 로컬 보존 commit과 annotated tag `ret-d35-verified`는 `4e50144773cccabd0e461c25cdd85a94433e624f`를 가리킨다. 이전 `ret-d34-verified`는 `07def48c9564289d902b8950f7b0151d401c8cb6`다. Protected main `91dc8df242f4e88c6c114acc287bc9d399324477` 및 두 canonical renderer의 SHA-256을 확인했다.

D32 B2 positive RET, 원래 PA Sum, D29 F3/O2와 original P04 footprint, D34 C2를 재사용했다. Warm-up과 QC 구간을 포함한 내부 sequence는 **63/138/138**, 총 339 observations이다. Target-day chronological export는 **33/43/43**이며 20240510의 QC-excluded 12개를 포함한다. Catalog 및 retrospective PA wedge는 fitting과 motion association 입력으로 사용하지 않았다. 두 구조가 같은 PA에 있을 때 radius 또는 velocity 차이만으로 분리하는 기능은 이 angular 모델에 없다. 이 한계는 overlapping physical events와 같은 CME의 내부 구조 모두에 해당한다.

## 모델 및 실행 순서

1. (Y(\theta))의 valid bin에서 nonnegative shared constant background를 profile한다. 관측별 scale은 valid (Y)의 최대값이며 SSE는 최초 valid \(\sum Y^2\)로 고정한다.
2. 이미 채택한 Gaussian을 고정한 상태에서 signed residual \(e=Y-B-\sum G_i\)를 계산한다. Available bin에서 양의 local maximum을 내림차순으로 시도한다. 동점은 native ascending PA index 순서다. Initialization width는 기존 22°, center는 seed PA, amplitude는 양의 residual이다.
3. Signed candidate loss로 L-BFGS-B를 수행한다. Excluded/invalid bin은 계산에서 제외한다. Center는 seed가 속한 circular available 구간으로 제한하고 width 1°–180°, amplitude ≥0, 기존 optimizer options를 유지한다. 첫 Gaussian에 한해 primary B0에서 shared background를 같이 profile하며, 이후 B는 고정한다.
4. Gaussian tail과 원래 valid bin을 포함해 full-domain (R)을 다시 계산한다. 새 component와 기존 component의 F3 owned mass가 모두 100 이상이고 \(\Delta R>\alpha+10^{-12}\)일 때만 feasible addition이다. 모든 start를 비교해 가장 큰 improvement를 채택한다. Candidate 하나의 거절은 iteration 종료 조건이 아니다. K8 또는 적격 개선 고갈 시 종료한다. Joint F3는 기존 A2 count selection을 유지한다.
5. E1은 exclusion 없이, E2는 ±1σ, E3–E7은 grid상의 엄격한 (G>B)를 적용한다. E1–E3의 α는 .01이며 E4–E7은 각각 .005/.003/.001/0이다. Joint F3에서도 동일한 α 비교를 수행했다.
6. \(A>B>0\)에서 analytic crossing half-width는 \(w=\sigma\sqrt{2\ln(A/B)}\)이다. 순환 거리와 native grid가 실제 mask를 정한다. B=0일 때 epsilon을 더하지 않았다. A≤B일 때 primary support는 빈 mask가 될 수 있으며 mass와 SSE 조건은 계속 적용된다.
7. O2는 \(W_i=G_i/\max(Y,B+\sum_jG_j)\), \(Q_i(\theta,r)=V(\theta,r)W_i\)를 그대로 사용한다. Gaussian tail과 background/residual mass를 유지한다. Exclusion mask는 fitting domain이며 Q나 P04 segmentation을 자르는 데 쓰지 않는다.
8. C2 association을 그대로 replay했다. Frozen S2/coverage, exclusive one Gaussian per Track, 세 UTC birth witness, reservation, expiry와 reset을 유지했다. Scientific online, pending, delayed는 별도 arrays에 저장했다.

B1은 새 model마다 original valid PA에서 \(B^*=\max(0,\mathrm{mean}(Y-\sum G_i))\)로 profile한다. M0는 기존 mask를 고정하고 M1은 B가 변할 때 모든 mask를 재계산한다. Primary B0 외에 B1/M0·M1, ±2σ cap, empty-support reject 및 ±1σ fallback, reciprocal center, support disjointness, first-admissible, cutoff 200을 focus controls로 실행했다.

## Pairs 036–037

| Pair | Mode | K | Normalized SSE | Upper-left center 수 | Wedge Q |
|---|---|---:|---:|---:|---:|
| 036 | E0 | 1 | .058715 | 0 | 657.91 |
| 036 | E2 | 2 | .048171 | 0 | 793.65 |
| 036 | E3 / E4 | 1 | .058715 | 0 | 657.91 |
| 036 | E5 / E6 / E7 | 2 | .054028 | 1 | 1,029.84 |
| 036 | Joint F3 α=0 | 2 | .054852 | 1 | 989.19 |
| 037 | E0 | 3 | .013513 | 1 | 1,693.15 |
| 037 | E3 | 2 | .033361 | 1 | 1,341.97 |
| 037 | E7 | 3 | .030980 | 2 | 1,476.65 |
| 037 | Joint F3 α=0 | 4 | .012948 | 1 | 1,763.62 |

- **036**의 first E3–E7 fit은 CPA 110.706°, σ 22.401°, B 2.524다. 첫 amplitude는 156.529, A/B=62.02, crossing half-width=64.36°로 native PA 47°–175°를 제외했다. E7이 채택한 후속 성분은 CPA 40.938°, σ 8.704°, owned mass 391.88이다. 이 성분의 중심은 첫 exclusion 바깥에 있다. Sequential full-domain \(\Delta R=.00468724\)라서 .005에서는 거절되고 .003부터 채택된다. Joint F3에서 확인한 \(\Delta R=.00386283\)과 다른 수치다. E2는 더 낮은 SSE를 얻었으나 중심이 PA20°–80°인 Gaussian은 없고 fitted-profile containment가 1이었다.
- **037**의 원래 E0 G0/G1은 profile, ±1σ interval, Q containment 각각 1.000이고 Q IoU .13356이었다. E3·E7의 first CPA는 110.999°, σ 22.170°, B 5.701이다. 여기서 118.465°는 제외되고 35.699°는 남는다. E3의 최대 profile containment는 .0594, E7은 .3763이다. E7은 34.230° 및 52.000°를 추가해 nested triple을 다른 triple로 바꿨다. K2가 자동으로 보장되지 않는다. Archived D35 O1 λ=.01/.03은 모두 K2이고 R .02909/.03000, wedge Q 1549.20/1550.77이었다. G>B는 E3의 containment를 더 줄였지만 이 pair에서는 wedge Q와 SSE를 함께 개선하지 못했다.
- **Optional refinement**는 E7 count를 유지해 기존 joint optimizer를 돌린 뒤 discovery mask, 새 forward support, mass, full SSE를 검사했다. 036·037은 각각 SSE .000830·.002369 개선 제안이 center feasibility에서 탈락했다. 042는 SSE 이득이 0이었다. 043은 .081751→.058975로 개선되어 통과했다. 이는 feasibility 검사형 focused control이며 constrained joint solver는 아니다.

## Angular support, background, order

세 target-day sequence를 합치면 완전 profile containment (≥.999999) frame은 E0 **1**, E1 **5**, E2 **7**, E3/E5/E7 **0**, joint F3 α=0 **4**였다. 이 지표에서 G>B가 ±1σ보다 강력했으나 20101212에서 E3의 평균 SSE .09287은 E2 .08852보다 높고 wedge Q도 더 적었다. Pure sequential E1은 중첩을 자동 제거하지 못했다.

20101212 전체 observation history에서 E3 accepted Gaussian 115개 중 B=0 및 full-circle mask는 4개, A≤B는 14개였다. E7의 141개 중 각각 4개, 30개였다. Infinite width를 별도로 세고 빈 support를 0°로 포함한 analytic width 5/50/95 percentile은 E3 **0/9.31/56.18°**, E7 **0/8.55/54.46°**였다. 2σ 초과는 각각 27·28개로, cap은 실질적으로 model domain을 바꾼다.

±2σ cap은 036 wedge Q를 E7의 1029.84에서 1008.29로 낮추고, 037에서 3→2 성분과 1476.65→1383.66 wedge Q를 만들었다. Full-circle 특이점을 피할 수 있지만 자동 기본값으로 삼을 증거는 부족하다. 2010 focus overlap controls에서 disjoint mask는 42 components / 16 wedge centers, reciprocal은 48 / 21로, disjoint 제약이 더 많은 후보를 막았다. Reverse containment는 `reverse_containment.csv`에서 구분했다. 세 날짜의 전체 E7에서 accepted pair 398쌍 중 reverse center는 0이었다. One-direction rule의 구조상 later broad component의 reverse containment는 여전히 가능하므로 reciprocal safeguard의 일반적인 필요성은 이 표본에서 입증되지 않았다. E7 전체 566 components 중 B=0은 20개, full-circle은 21개, A≤B는 50개였다. B가 작은 양수여도 full-circle이 생길 수 있다.

036에서 B1/M1은 B .480, K4, wedge Q 1104.03으로 E7의 B 2.524, K2, Q 1029.84보다 컸다. 037에서는 B1/M1이 B 3.614, K2, wedge Q 1435.66이었다. B0에서 첫 background가 약한 구조를 흡수하는 효과와, B1에서 support가 재조정되며 추가 fragmentation이 생기는 효과가 공존한다. M0/M1 중 어느 쪽이 연속 sequence에서 안정적인지는 확인하지 못했다. 두 정책은 focused controls로만 분석했다.

## Synthetic 및 고정 C2

D35 angular fixtures 20개에서 exact K 일치는 E0 **16**, E1/E2/E3 **14**, E5/E7 **13**, joint F3 α=0 **16**이었다. 추가 order/edge fixtures에서는 가장 강한 seed 우선, 반대 순서 첫 seed, cap, reciprocal, M0/M1을 비교했다. First-admissible과 best-improvement는 서로 다른 모델에 도달할 수 있다. 실제 Pair 036–037에서 유리해도 α=0은 wide support, weak-on-floor, narrow same-PA stress를 일관되게 해결하지 못했다.

Ideal Q/C2에서 16개 truth instance는 E0/E2/E3/E5/E7 모두 covered였다. E0은 merge 1, fragmentation 2, ID switch 2였고, E2/E3/E5/E7은 merge 3, fragmentation 1, ID switch 1이었다. Synthetic RD→B2→F3/D36→C2의 6개 truth instance는 다섯 mode에서 모두 covered였고 표의 wrong/merge/fragment/ID switch는 0이었다. 별도 widely-separated fixture에서 strongest-first와 weakest-first 모두 K2였지만 R은 .02183과 .09933이었다. 첫 Gaussian과 B의 동결이 순서의 영향을 이후 단계까지 전달한다. 이 controlled case 성적만으로 실제 weak event selectivity를 판단할 수 없다.

20101212의 E7은 Pair 036에 Track 10을 확인하고 wedge scientific P04 **47**개를 얻었다. Birth witness는 reservation이 비어 있던 Pairs 033/034/036의 세 UTC였다. Pair 037에서 Track 10이 계속 연결되고, PA 52° candidate에는 pending P04가 남았다. Pair 042에서 Track 10 continuation이 S2 **.029669**로 가능해졌다. Pair 043의 기존 Track 10에 대한 S2는 **.021693**으로 실패했고, 예약 상태가 비어 있던 Pairs 039/040/043의 세 witness가 Track 11 birth를 확인해 wedge scientific P04 **124**개를 받았다. Pair 044에서는 E7도 wedge scientific P04가 0이고 pending 159개였다. Main sector의 Pair 038은 E0·E5·E7 모두 scientific 0, pending 46으로, 처음 main-CME continuation 문제는 남았다. Diagnostic wedge 내 patch 수는 물리적 CME truth coverage가 아니다. E5와 E7의 전체 patch 수 및 main region 변화는 아래 표와 stage audit에서 확인할 수 있다.

## 검증 및 적용 범위

E0는 유효 PA profiles의 original F3 parameters/background/R을 다시 계산해 정확히 일치했고, 저장된 D34 C2 decisions와 scientific/pending/delayed arrays를 재현했다. D36 C2의 prefix, future evidence 및 timestamp mutation, checkpoint resume 총 63건은 날짜별 E0/E1/E2/E3/E5/E7 및 joint F3 α=0에 적용했다. 별도 current-observation refit 32건은 focus pair에서 E2/E3/E5/E7의 parameters, native masks, seed order, rejections까지 비교했다. Future mutation은 fit에서 evidence, downstream C2에서 evidence와 timestamps를 변경했다. Online과 delayed를 서로 덮어쓰지 않았다.

기존 regression **157 passed**, D36 추가 test 포함 **168 passed**. Numba의 기존 typed-dict cast warning 1건이 남았다. 각 날짜의 fitting batch는 full K0–8 joint paths를 한 번 계산해 joint α 후보들과 공유했다. 따라서 joint sensitivity row의 저렴한 비용은 standalone solver latency가 아니다. 별도 benchmark에서 lazy A2의 freshly optimized F3와 비교했다. E7 median 169.0 ms는 E0 53.4 ms의 약 3.2배다. Sequential 탐색은 초기 component를 동결해 optimizer 차원을 줄이지만 residual peak별 starts가 늘어 이 구현에서는 CPU 비용이 더 컸다.

세 날짜의 complete fitting에서 E0–E7과 joint α ablation을 실행했다. C2 replay는 E4/E6, 중간 joint α, cap/B1/reciprocal 등 robustness variants에 확대하지 않았다. Numeric candidate-level attempt logs는 focused observations 중심이며, 모든 피팅 stage의 분리 timing 및 frame별 신규 independent-witness discovery volume은 만들지 않았다. 세 날짜의 target-day fitting comparison에는 canonical RD와 Q contours를 재사용했고, 자세한 residual history 및 G=B dashboard는 20101212 focus에 제공한다. E3–E7의 center separation은 physical identity 또는 exclusive angular segmentation의 근거로 사용하지 않았다.

## 다음 조사

E0를 유지한 상태에서 실제 독립 witness를 만들기 전에 이미 예약된 historical object를 제외하는 효과를 별도 ablation으로 확인하는 편이 타당하다. E7의 036 witness 증가와 043의 ID 교체는 fitting과 reservation/continuation을 분리해 살펴볼 근거를 제공한다. Raw corridor evidence, adaptive continuation, stationary/inward null은 별도 비교 대상으로 남긴다. 현재 결과로 exclusive angular ownership 또는 production integration을 시작할 근거는 없다.

## 재현 및 파일 열기

아래 명령은 기존 v01을 보존하고 새 `v02`에 계산한다. Local artifact 경로는 `v01`이다.

```bash
cd /home/aababc/stereo_cor2_ret
export PYTHONPATH="$PWD:/home/aababc/stereo_cor2_clean"
export MPLBACKEND=Agg MPLCONFIGDIR=/tmp/ret-d36-mpl OPENBLAS_NUM_THREADS=1 NUMBA_CACHE_DIR=/tmp/ret-d36-numba
PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
for date in 20101212 20240503 20240510; do
  "$PY" -m experiments.ret_tracking.run_d36 fit --run-id v02 --date "$date"
  "$PY" -m experiments.ret_tracking.run_d36 track --run-id v02 --date "$date"
  "$PY" -m experiments.ret_tracking.d36_summary --run-id v02 --date "$date"
  "$PY" -m experiments.ret_tracking.d36_review --run-id v02 --date "$date"
done
"$PY" -m experiments.ret_tracking.run_d36 synthetic --run-id v02
P="$PWD/experiments/ret_tracking/results/ret_d36_sequential_angular_exclusion/v02"
for module in d36_synthetic d36_controls d36_order d36_focus_figures d36_benchmark d36_witness d36_sensitivity d36_verify; do
  "$PY" -m "experiments.ret_tracking.$module" "$P"
done
"$PY" -m pytest -q tests/test_d{22_online_evidence,23_static_ablation,24_polarity_fusion,25_causal_gaussian,26_angular,27_volume,28_velocity,29_gaussian,30_ridge,31_global,32_initial,33_model,34_competition,35_overlap,36_sequential}.py tests/test_ret_{pa_time_count,pa_time_overlap,pa_time_loss,pa_time_model,minimal_fuzzy,track_output,region_relationships,velocity_affinity,direct_fuzzy,fuzzy_connectivity,local_motion,region_connectivity}.py tests/test_d{10_motion_masks,9_outward_ridges,8_evidence_volume,7_sequential_gaussian,6h_height_gaussian,6_angular_tracker,5_angular_profile_fitting}.py
```

```bash
P=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d36_sequential_angular_exclusion/v01
for date in 20101212 20240503 20240510; do
  for topic in gaussian_fitting sequential_fitting angular_exclusion gaussian_rd count_ablation ownership; do
    wslview "$P/$date/animations/$topic/tracking.gif"
    wslview "$P/$date/animations/$topic/contact_sheet.png"
    # tracking.zip and frames/ are alongside the GIF.
  done
  wslview "$P/$date/diagnostics/count_penalty_ablation.png"
  wslview "$P/$date/diagnostics/background_width_sensitivity.png"
done
for topic in upper_left_comparison nested_component_audit; do
  wslview "$P/20101212/animations/$topic/tracking.gif"
done
for pair in 036 037 042 043; do
  wslview "$P/20101212/figures/Pair${pair}_dashboard.png"
  wslview "$P/20101212/steps/Pair${pair}/steps.gif"
done
wslview "$P/20101212/figures/upper_left_timeline.png"
```

Chronological GIF·PNG ZIP·contact sheet 20세트와 별도 fitting-step GIF·ZIP 4세트를 검증했다. ZIP CRC, PNG byte equality, timestamp와 pair 순서, GIF frame count를 확인했다.

## 정량 부록

Target-day valid frames만 집계했다. K는 frame별 component 수의 합이고 P04는 patch-frame 합이다. 빈 tracking 항목은 C2를 실행하지 않은 configuration이다.

### 20101212

렌더 wall time 2:29.78, peak RSS 692 MiB.

| Mode | Valid | ΣK | Mean R | Birth | Scientific P04 | Pending P04 | Delayed P04 |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0 | 33 | 72 | 0.06508 | 8 | 1400 | 1351 | 2148 |
| E1 | 33 | 71 | 0.08408 | 11 | 1401 | 1129 | 2318 |
| E2 | 33 | 72 | 0.08852 | 11 | 1272 | 1212 | 2274 |
| E3 | 33 | 65 | 0.09287 | 11 | 1372 | 1137 | 2319 |
| E4 | 33 | 70 | 0.09150 | — | — | — | — |
| E5 | 33 | 73 | 0.09108 | 10 | 1675 | 871 | 2362 |
| E6 | 33 | 78 | 0.09077 | — | — | — | — |
| E7 | 33 | 79 | 0.09076 | 13 | 1512 | 1065 | 2413 |
| F3-0.005 | 33 | 79 | 0.06328 | — | — | — | — |
| F3-0.003 | 33 | 82 | 0.06296 | — | — | — | — |
| F3-0.001 | 33 | 85 | 0.06280 | — | — | — | — |
| F3-0 | 33 | 87 | 0.06278 | 11 | 1324 | 1252 | 2147 |

Full fitting batch 109.5초, peak RSS 489 MiB. C2와 causal replay 91.5초, peak RSS 770 MiB.

### 20240503

렌더 wall time 2:45.58, peak RSS 820 MiB.

| Mode | Valid | ΣK | Mean R | Birth | Scientific P04 | Pending P04 | Delayed P04 |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0 | 43 | 53 | 0.20361 | 9 | 1164 | 2274 | 2426 |
| E1 | 43 | 55 | 0.20645 | 9 | 883 | 2702 | 2745 |
| E2 | 43 | 52 | 0.21207 | 9 | 883 | 2691 | 2748 |
| E3 | 43 | 50 | 0.21367 | 8 | 1442 | 2463 | 3000 |
| E4 | 43 | 51 | 0.21355 | — | — | — | — |
| E5 | 43 | 52 | 0.21344 | 7 | 1460 | 2484 | 2459 |
| E6 | 43 | 53 | 0.21341 | — | — | — | — |
| E7 | 43 | 55 | 0.21337 | 8 | 1494 | 2485 | 2654 |
| F3-0.005 | 43 | 57 | 0.20287 | — | — | — | — |
| F3-0.003 | 43 | 60 | 0.20260 | — | — | — | — |
| F3-0.001 | 43 | 60 | 0.20260 | — | — | — | — |
| F3-0 | 43 | 60 | 0.20260 | 9 | 888 | 2918 | 2080 |

Full fitting batch 116.3초, peak RSS 779 MiB. C2와 causal replay 198.0초, peak RSS 1100 MiB.

### 20240510

렌더 wall time 1:56.14, peak RSS 997 MiB.

| Mode | Valid | ΣK | Mean R | Birth | Scientific P04 | Pending P04 | Delayed P04 |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0 | 31 | 76 | 0.10123 | 11 | 2219 | 2431 | 3445 |
| E1 | 31 | 71 | 0.12387 | 11 | 1746 | 2237 | 2764 |
| E2 | 31 | 70 | 0.12590 | 9 | 1758 | 2226 | 2746 |
| E3 | 31 | 70 | 0.12337 | 10 | 1722 | 2234 | 2726 |
| E4 | 31 | 81 | 0.12059 | — | — | — | — |
| E5 | 31 | 86 | 0.11992 | 11 | 1913 | 2235 | 2838 |
| E6 | 31 | 89 | 0.11978 | — | — | — | — |
| E7 | 31 | 91 | 0.11973 | 12 | 1936 | 2225 | 2821 |
| F3-0.005 | 31 | 82 | 0.09976 | — | — | — | — |
| F3-0.003 | 31 | 85 | 0.09939 | — | — | — | — |
| F3-0.001 | 31 | 87 | 0.09919 | — | — | — | — |
| F3-0 | 31 | 88 | 0.09916 | 13 | 2291 | 2677 | 3528 |

Full fitting batch 120.3초, peak RSS 771 MiB. C2와 causal replay 358.8초, peak RSS 1415 MiB.

### Fresh solver benchmark

| Mode | Observations | Median ms | p95 ms | Max ms | Median starts/trials |
|---|---:|---:|---:|---:|---:|
| E0 | 107 | 53.4 | 210.0 | 267.4 | 4 |
| E1 | 107 | 198.5 | 486.8 | 717.8 | 49 |
| E2 | 107 | 197.3 | 485.4 | 581.6 | 43 |
| E3 | 107 | 167.9 | 507.1 | 669.8 | 36 |
| E5 | 107 | 178.1 | 482.8 | 821.2 | 39 |
| E7 | 107 | 169.0 | 479.1 | 890.9 | 41 |

E0의 trials는 A2가 탐색한 K 단계 수이며 sequential starts는 residual peak별 optimizer 호출 수다. Wall-time은 같은 환경의 fresh solver 전체 비용이다. 처리 중 다른 실험 프로세스와 CPU를 공유한 구간이 있어 단독 실행 latency 보장은 아니다.

### 저장된 표와 배열

- [fit_causal_refits.csv](experiments/ret_tracking/results/ret_d36_sequential_angular_exclusion/v01/fit_causal_refits.csv)
- [focused_refinement.csv](experiments/ret_tracking/results/ret_d36_sequential_angular_exclusion/v01/focused_refinement.csv)
- [fresh_optimizer_benchmark.csv](experiments/ret_tracking/results/ret_d36_sequential_angular_exclusion/v01/fresh_optimizer_benchmark.csv)
- [synthetic/fit_summary.csv](experiments/ret_tracking/results/ret_d36_sequential_angular_exclusion/v01/synthetic/fit_summary.csv)
- [synthetic/edge_and_order_comparison.csv](experiments/ret_tracking/results/ret_d36_sequential_angular_exclusion/v01/synthetic/edge_and_order_comparison.csv)
- [synthetic/spatial_metrics.csv](experiments/ret_tracking/results/ret_d36_sequential_angular_exclusion/v01/synthetic/spatial_metrics.csv)
- [synthetic/rd_metrics.csv](experiments/ret_tracking/results/ret_d36_sequential_angular_exclusion/v01/synthetic/rd_metrics.csv)
- [20101212/diagnostics/upper_left_stage_audit.csv](experiments/ret_tracking/results/ret_d36_sequential_angular_exclusion/v01/20101212/diagnostics/upper_left_stage_audit.csv)
- [20101212/diagnostics/actual_target_witnesses.csv](experiments/ret_tracking/results/ret_d36_sequential_angular_exclusion/v01/20101212/diagnostics/actual_target_witnesses.csv)

각 날짜의 `fitting/models.jsonl.gz`에는 model parameters, `fitting/search.jsonl.gz`에는 focused masks·residual·attempts, `tracking/ownership.npz`에는 P04 arrays, `tracking/decisions.jsonl.gz`에는 C2 histories가 있다. `diagnostics/`의 effective width·containment·evidence budget을 함께 보존했다.
