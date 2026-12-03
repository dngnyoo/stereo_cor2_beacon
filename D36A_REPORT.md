# RET-D36-A | Gaussian association, delayed ownership 및 P04 공간 진단

## 결론

Pair 039의 E7 Track 10은 Gaussian에 실제 연결됐고 association timer도 갱신됐다. Scientific P04가 0인 이유는 unconfirmed Gaussian을 포함한 effective residual이 footprint에서 우세했기 때문이다. Pair 040에서는 첫 fit의 B=0이 360° 전체를 제외해 후속 seed 탐색이 막혔다. T10은 만료되지 않았고, Pair 041에서 같은 ID가 다시 연결됐다. Pair 038의 main CME에는 별도의 association failure와 radial footprint 차이가 함께 있다.

## 보존, parity 및 regression

D36 로컬 checkpoint는 b8a1cda0deda1eb12d55a43b6697a7d3b61b48e7, annotated tag는 ret-d36-verified다. D35는 4e50144773cccabd0e461c25cdd85a94433e624f 및 ret-d35-verified에 남아 있다. D36 artifact 1,056개, source/report hashes, archived C2 check 63건, archived fitting refit 32건을 검증했다.

E0/E1/E2/E3/E5/E7에서 warm-up을 포함한 63 observations를 replay했다. 378 frame-mode decisions 및 online/pending/delayed P04 arrays가 원본과 정확히 일치했다. E0/E5/E7의 prefix, future evidence·timestamp mutation, checkpoint resume 9건이 통과했다. Pair 039–041의 E7 fit은 parameters, B, K, masks, seeds와 candidate decisions를 정확히 재현했다. Regression은 기존 168개, 진단 테스트 포함 171개 통과다. 기존 Numba cast warning 1건이 남았다. Replay 약 50초 및 peak RSS 838 MiB, 렌더 약 69초 및 peak RSS 763 MiB였다.

## Early observations, delayed ownership, catalog preview

Pair 032 Beacon RD는 00:24:24.018–00:54:24.005 UTC, Pair 033 Science RD는 04:54:24.006–05:24:24.006 UTC다. RD 자체는 각각 약 30분이고 RD end UTC 간격은 270.000017분이다. Pair 033은 RET segment 5의 첫 관측이다. History는 Pair 033에서 1, Pair 034에서 2이므로 새 C2 birth에 필요한 세 UTC를 구성하지 못했다. C2의 75분 gap은 active track과 rolling witness history를 reset한다. 기존 confirmed membership과 delayed ledger 및 표시용 pending ID 저장소는 그대로 남는다.

| Mode / 객체 | 확인 Pair | Early delayed P04 |
|---|---:|---|
| E0 main T5, 033/034/035 slot 0 | 035 | 033에서 35개, 034에서 74개 |
| E0 upper-left T6 | 038 | 033 slot 1에서 10개. 034–036은 이 ID에서 비어 있음 |
| E7 main T9, 033/034/035 slot 0 | 035 | 033에서 35개, 034에서 74개 |
| E7 upper-left T10, 033/034/036 slot 1 | 036 | 033에서 10개, 034에서 17개. 035는 포함되지 않음 |

Birth가 선택한 (frame, slot)만 membership 및 delayed ledger에 기록된다. 이미 예약된 witness를 포함하는 birth를 거절한다. 건너뛴 관측을 자동으로 메우거나 expired ID를 다시 여는 경로는 없다. Delayed ownership은 최종 membership과 기존 footprint allocator로 별도 재계산한다. 원래 online/pending은 byte-for-byte 동일하며 delayed 값은 같은 frame의 최종 경쟁에 따라 달라진다. 예를 들어 T10의 037 scientific P04는 25, delayed P04는 27이다. Pending ID는 확정 identity가 아니며 두 Gaussian이 하나의 표시 group을 공유할 수 있다. Initial table의 pending P04도 group count다.

E7 T10의 최초 accepted witness 및 delayed P04는 05:24:24.006 UTC, confirmation과 첫 online scientific P04는 06:54:24.009 UTC다. Last accepted association은 09:54:24.005 UTC다. Online association 6개 중 patch-bearing observation은 5개다. Gaussian-only Pair 039는 preview에 남는다. Protected main의 cme_pipeline/stages/segmentation/cme_catalog.py 내 build_cme_catalog는 nonempty family pixel masks로 onset, observed-frame count, CPA, width, front radius 및 height–time speed를 만든다. 향후 RET catalog는 witness onset, algorithmic confirmation, mask onset을 별도 필드로 두고, Gaussian-only row의 mask-derived leading front와 속도는 missing으로 남겨야 한다. Production catalog integration은 이 실험 범위 밖이다.

## Pair 038 | Main CME association 및 radial mismatch

세 mode 모두 main Gaussian slot 0이 있다. E0 CPA 111.022°, σ 22.479°, E5/E7 CPA 111.043°, σ 21.788°다. Frozen E7 T9의 model PA108°, 480 km/s, predicted radius 79.37 px에서 후보 raw corridor 628.34, angular coverage .63760, S2 .021230이었다. E0 T5도 raw corridor 651.14, coverage .62340, S2 .021252였다. Coverage .10은 통과했으나 S2 .025에 미달해 competition과 refinement 전에 탈락했다.

좌표는 north-up에서 PA 0° 북, 90° 동쪽 화면 좌측이다. Main PA90–150°와 upper-left PA20–80°, radius 22.0–122.5 px는 retrospective proxy다.

| Main wedge 측정 | Peak px | Centroid px | P10–P90 px |
|---|---:|---:|---:|
| E7 Gaussian 0 Q | 78.28 | 71.78 | 47.87–93.38 |
| Accumulated positive RET | 78.28 | 71.93 | 47.98–93.53 |
| Current preprocessed positive input | 56.17 | 65.78 | 41.50–91.24 |
| Current P04 centers | 38.08 | 44.07 | 28.33–59.59 |

같은 PA wedge 안에서 Q와 P04의 centroid가 27.71 px 떨어져 있어 radial mismatch가 명확하다. Current RD에도 바깥쪽 evidence가 일부 있다. PA124°, 79.285 px의 대표 Q cell에서 archive의 480 km/s outward 9.01619와 matched-static 3.43480을 기존 interpolation으로 재구성했다. 033–038의 여섯 samples가 지원했고 n_eff는 5.55824다. Current outward contribution은 0.67133으로 약 7.45%, 이전 aligned observations는 약 92.55%를 설명한다. 이 비율은 대표 cell 한 곳에 해당한다. Q maximum은 물리적 leading height로 사용하지 않았다.

| Mode | 진단 확인 시 새 owner P04 | Main wedge | 다른 confirmed | Unassigned |
|---|---:|---:|---:|---:|
| E0 | 56 | 46 | 43 | 13 |
| E5 | 49 | 46 | 35 | 28 |
| E7 | 49 | 46 | 35 | 28 |

기존 P04 112개에서 main wedge의 46개는 allocator-only confirmation으로 모두 발행됐다. 남은 unassigned는 residual-winner다. 현재 patch를 발행하지 못하는 문제의 직접 원인은 association이다. Outward Q가 강하지만 현재 P04가 없는 반경에는 원래 allocator가 새 patch를 만들 수 없다. 이 공간 차이는 Recovery에서 별도로 검증할 문제다.

## Pairs 039–041 | T10 association, K1, mixed support

| Pair | 이전 accepted association 이후 | Selected slot | Frozen S2 | T10 online P04 | Lifecycle |
|---|---:|---:|---:|---:|---|
| 039 | 30분 | 2 | .026774 | 0 | associated, timer 갱신 |
| 040 | 30분 | — | .022260, slot 0 trial | 0 | active, unsupported |
| 041 | 60분 | 0 | .030839 | 99 | 기존 ID에 연결 |
| 042 | 30분 | 0 | .029669 | 121 | continuation |
| 043 | 30분 | — | .021693, slot 0 trial | 0 | unsupported |
| 044 | 60분 | — | .014051, slot 0 trial | 0 | unsupported |

039에서 E7 T10은 PA57°, σ3.88°의 slot 2에 붙었다. 이 Gaussian mass는 218.94이고 unconfirmed slot 1의 PA35.486°, σ8.517°와 mass 1,978.60에 비해 작다. Upper-left P04 71개의 footprint score 합은 T10 9.30, unconfirmed Q 96.66, background 22.85, unexplained 6.51이다. 마지막 세 항의 합 126.02가 effective residual과 일치했다. Allocator-only로 T10을 slot 1에 두면 50개가 발행되고 48개가 upper-left다. E5의 실제 slot 1은 T8로 50개, E0 T6는 57개를 발행했다. Splitting으로 생긴 component 선택과 기존 eligibility·residual competition이 함께 작동했다. Counterfactual은 물리적 identity를 입증하지 않는다.

040의 첫 Gaussian은 CPA 93.640°, σ 43.544°, A 140.177, B=0이다. E7/E3/E5는 K1에서 각각 8개 start를 평가했고, 360 bins가 제외된 뒤 K2에는 시도 자체가 없었다. 따라서 α=0에서도 K1이다.

| 040 control | K | Normalized SSE |
|---|---:|---:|
| F0 joint F3 | 3 | .013428 |
| F1 sequential no exclusion α=.01 | 3 | .073497 |
| F2 sequential ±1σ α=.01 | 2 | .121065 |
| F3 G>B α=0 | 1 | .169595 |
| F4 ±2σ cap α=0 | 2 | .168920 |
| F5/F6 reprofiling M0/M1 | 1 | .169595 |
| F7 fixed-count refinement | 1 | .169595 |
| F8 reversed first-admissible seed | 1 | .169595 |

같은 α=0에서 no exclusion은 K4/R=.072822, ±1σ는 K3/R=.120390이었다. 따라서 탐색 정지의 직접 원인은 G>B full-circle exclusion이다. Freeze된 sequential fit 역시 joint F3보다 SSE가 높아 greedy path와 parameter freezing 영향이 남는다. B1의 후속 reprofiling과 fixed-count refinement는 첫 mask에서 멈춘 탐색에 component를 추가할 수 없다. Cap이 추가한 Gaussian은 PA271.23°라서 해당 upper-left 구조를 되살리지 못했다.

041은 039의 accepted association 이후 약 60분으로 75분 만료 이전이었다. Raw corridor 512.88, angular coverage .30388, S2 .030839로 기존 ID가 이어졌다. 단일 Gaussian CPA80.37°, σ47.48°가 P04 99개를 받았다. Upper-left 82개, main 16개, 기타 1개다. E0는 PA109.33°와 PA42.25°를 별도로 fit한다. 이는 가능한 mixed support의 직접 증거이며 physical event merge 여부는 미확정이다.

## Pairs 042–044 | Fragmentation과 witness

042의 angular coverage .37895 및 S2 .029669는 모두 통과했다. 043에서는 raw 520.59, coverage .79290이나 S2 .021693이라 T10 continuation이 실패했다. T11 birth는 039 slot 1, 040 slot 0, 043 slot 0을 사용했다. 039에 T10이 예약한 slot 2와 다르며 040 slot 0은 association을 받지 않았다. T11이 T10의 reserved key를 재사용하지 않았다.

044에서 T10과 T11의 S2는 .014051/.017448이었고, slot 0의 9-witness 표시 hypothesis에는 예약된 object가 있어 birth할 수 없었다. E7 online scientific은 0이었다. 그러나 slot 0은 Pair 046에 확인된 T12의 witness로 선택돼 delayed P04 160개를 받았다. T10은 마지막 accepted 042부터 90분 지난 045에서 만료됐다. T10→T11의 변화가 동일 apparent structure의 fragmentation과 일치할 가능성은 있지만, mixed support와 서로 다른 witness 때문에 event identity는 미확정이다.

## 범위 및 다음 진단

Scientific 알고리즘과 원본 D36 arrays는 변경하지 않았다. Retrospective wedge는 물리적 event mask가 아니며 front/trailing truth annotation은 추가하지 않았다. Hard overlap 영역과 수작업 front truth로 구분한 성능 지표는 제공하지 않는다. Association counterfactual은 실제 historical tracker 결정을 바꾸는 replay가 아니라 기존 allocator에 넣은 isolated ID copy다. D36-A 결과는 Pair 038·043처럼 raw corridor가 강하지만 normalized S2가 탈락시키는 프레임을 original F3 기준의 별도 연구 대상으로 지목한다. Available-witness discovery와 radial P04 Recovery 역시 개별 ablation으로 유지할 근거가 있다.

## 재현 및 WSL 열기

새 결과는 v02 같은 별도 run ID를 사용한다.

```bash
cd /home/aababc/stereo_cor2_ret
export PYTHONPATH="$PWD:/home/aababc/stereo_cor2_clean"
export OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg NUMBA_CACHE_DIR=/tmp/ret-d36a-numba MPLCONFIGDIR=/tmp/ret-d36a-mpl
PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
"$PY" -m experiments.ret_tracking.run_d36a --run-id v02
P="$PWD/experiments/ret_tracking/results/ret_d36a_lifecycle_ownership_audit/v02"
"$PY" -m experiments.ret_tracking.d36a_spatial "$P"
"$PY" -m experiments.ret_tracking.d36a_trajectory "$P"
"$PY" -m experiments.ret_tracking.d36a_review --run-id v02
"$PY" -m pytest -q tests/test_d{22_online_evidence,23_static_ablation,24_polarity_fusion,25_causal_gaussian,26_angular,27_volume,28_velocity,29_gaussian,30_ridge,31_global,32_initial,33_model,34_competition,35_overlap,36_sequential,36a_lifecycle}.py tests/test_ret_{pa_time_count,pa_time_overlap,pa_time_loss,pa_time_model,minimal_fuzzy,track_output,region_relationships,velocity_affinity,direct_fuzzy,fuzzy_connectivity,local_motion,region_connectivity}.py tests/test_d{10_motion_masks,9_outward_ridges,8_evidence_volume,7_sequential_gaussian,6h_height_gaussian,6_angular_tracker,5_angular_profile_fitting}.py
```

```bash
P=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d36a_lifecycle_ownership_audit/v01
for topic in association_lifecycle online_delayed_comparison front_patch_comparison track10_audit fitting_failure_audit; do
  wslview "$P/animations/$topic/tracking.gif"
  wslview "$P/animations/$topic/contact_sheet.png"
done
for pair in 033 034 038 039 040 041 043; do
  wslview "$P/figures/Pair${pair}_dashboard.png"
done
for pair in 039 040 041; do
  wslview "$P/steps/Pair${pair}/steps.gif"
done
wslview "$P/figures/Track10_timeline.png"
```

GIF 5종에서 각각 target-day 33 frames의 PNG 목록, pair/UTC 순서, ZIP CRC 및 PNG byte equality를 검증했다. Fitting-step GIF 3종은 실제 step count로 별도 검증했다. 주요 데이터는 initial_confirmation_audit.csv, track10_lifecycle.csv, track10_track11_witnesses.csv, Pair038_winning_trajectory.csv, Pair039_patch_residuals.csv, Pair040_equal_alpha_ablation.csv, Pair041_mixed_support.csv에 있다.
