# RET-D30 | HTM-Style Motion Ridge Tracking with Temporal Gaussian Confirmation

## 실험 범위와 보존

`experiment/ret`의 시작 HEAD는 `a8f1b6300aeb3c02244795f01dcd5fdfda370cb5`였다. 보존 태그 `ret-d28-verified`가 같은 commit을 가리키는지 확인했다. D29 artifact SHA-256 519개, source 및 canonical renderer hash, regression 118개를 재검증했다. D29는 로컬 commit `4d5824b90cc11b0d38de37090371f3005c9bb189`와 annotated tag `ret-d29-verified`로 보존했다. Protected main HEAD는 `91dc8df242f4e88c6c114acc287bc9d399324477`이고 worktree는 clean이다. 원격 push를 수행하지 않았다. D30은 비커밋 상태다.

결과는 `experiments/ret_tracking/results/ret_d30_motion_ridge_tracking/v02/`에 있다. `v01`은 개발 중 만든 2010년 초기 구현 trial이며 사용하지 않았다. 기존 데이터를 보존하기 위해 별도 `v02`에서 비교를 수행했다.

## 구현

G0는 D29 F1-100, G1은 F3-100, G2는 F3-200이다. D24 F0 / D23 S0-P의 positive RET, 6시간 RET window, τ=3 h, effective-support normalization, matched maximum-static subtraction, velocity archive, original QC를 유지했다. 각 관측의 D29 Gaussian 파라미터와 eligibility를 archive에서 복원한다. Gaussian fit 재실행 없이 원래 $Q_k(\theta,r)=V(\theta,r)W_k(\theta)$를 재구성한다. F3의 background-aware denominator를 재사용한다. Temporal ridge는 이 객체의 identity만 판단한다. 한 객체 안의 front와 trailing evidence는 동일한 $Q_k$로 남는다.

| 방법 | 실행 방식 |
|---|---|
| T0 | D28/D29 V0 adjacent pairwise, .25 full-mass overlap 및 기존 conflict/reset |
| T1 | D27 T3 causal 6시간 multi-observation graph, 기존 multi-witness 조건과 conflict |
| T2 | T0 association과 원래 provisional ID, 서로 다른 3번째 UTC에서 처음 확인. 2·4개 sensitivity |
| T3 | Angular compatibility와 대표 반경에 대한 공통 outward line search, 3개 관측 |
| T4 | Gaussian-owned $Q$의 angular-weighted radial evidence에 대한 공통 outward line search, 3개 관측. 2·4개 sensitivity |

T3/T4는 최근 객체와 현재 Gaussian의 circular shape overlap ≥.25인 pending 또는 confirmed group을 검사한다. 현재 CPA와 최신 증인의 CPA를 각각 공통 각방향 후보로 사용한다. 각 후보에서 현재 Gaussian 폭의 고정 angular weighting을 전체 증인에 적용한다. T3는 가중 representative radius를 radial bin에 투영하며, T4는 해당 방향의 radial evidence profile을 사용한다. 6시간 안의 그룹 증인에 대해 $r_t=r_{ref}+v\Delta t$를 실제 UTC 및 radial calibration으로 평가한다. Half-width는 기본 ±1 native radial bin, 비교 0·±2 bin이다. 보간의 양쪽 radial bin이 valid일 때만 해당 sample을 인정한다. FOV 밖과 invalid support는 score 분모에서 빼지 않는다. 저장된 sample count와 nominal corridor 폭의 차이로 누락을 확인할 수 있다.

각 증인의 score는 지원 corridor evidence의 bin 평균을 객체 전체 mass로 나눈 값이다. 기본 하한은 .025이며 synthetic에서 .0125/.025/.05를 비교했다. 지원 증인 수와 전체 대상 증인 수의 비, raw supported evidence, observation-normalized evidence 및 object-normalized score를 따로 저장했다. 판정은 지지 UTC 수를 우선하고 observation별 normalized score 평균을 다음 기준으로 쓴다. Stationary와 inward 후보를 같은 방식으로 계산하며 outward가 이 대안을 엄격히 앞서야 한다. 최초·현재 지지 관측 사이의 outward displacement가 최소 한 native bin이어야 한다. 각방향과 속도의 grid tie는 순서로 결정한다. Continuous refinement는 수행하지 않았다. Group 내부에서는 support가 중복된 여러 모션 해가 하나의 발표 ID만 갖고, 여러 group의 경쟁 또는 한 group이 여러 현 객체를 요구하면 해당 객체를 ambiguous로 남긴다. 모든 가능한 trajectory를 결합하는 graph search 대신 기존 group 이력과의 연장을 시험한다.

Single-observation 객체는 pending 상태로 시작한다. Valid K0에서는 가상의 패치를 표시하지 않는다. 가장 최근 지지 관측 이후 75분 초과, QC/unavailable 또는 연속 UTC 75분 초과 시 기존 group을 종료한다. 이 정책에서는 30분 간격의 한 번 valid miss를 넘길 수 있다. 같은 PA의 새 이벤트가 나타나도 종료된 ID는 복원하지 않는다. Pending/ambiguous/expired 및 rejected 객체, 원래 background와 unexplained evidence는 residual로 이동한다. Confirmed 객체의 원래 weight는 유지한다. 원래 P04 sampler로 patch당 exclusive ownership을 정하며 weights와 residual의 합을 확인한다. Confirmation 시점을 기록한 `online` 배열은 이전 관측을 다시 쓰지 않는다. 확인 뒤 이전 충분한 지지 관측을 연결한 `delayed` 배열은 event-history 재구성이다.

## Synthetic 평가

25개의 통제 시나리오에서 truth ID는 tracker 입력에 사용하지 않았다. 별도의 실제 RET synthetic control 원본은 D29 archive에 있고 `synthetic/ret_controls_reference.txt`로 연결했다. D30 25개는 idealized Gaussian-owned field 검증이다. 이 통제에는 약한 coherent outward, stationary/inward, irregular cadence, wrap, 임시 결측, same-PA 복수 이벤트, 두 radial structure의 상대 강도 변화, acceleration, out-of-FOV가 포함된다.

| 방법 | 확인한 truth event / 21 | 비이벤트가 포함된 track | 서로 다른 truth event 병합 | ID fragmentation 초과분 |
|---|---:|---:|---:|---:|
| T0 | 21 | 29 | 0 | 8 |
| T1 | 21 | 28 | 1 | 3 |
| T2-2 | 20 | 7 | 0 | 4 |
| T2-3 | 18 | 3 | 0 | 2 |
| T2-4 | 13 | 3 | 0 | 0 |
| T3 | 18 | 0 | 0 | 1 |
| T4-2 | 21 | 2 | 0 | 1 |
| T4-3 | 20 | 0 | 0 | 1 |
| T4-4 | 15 | 0 | 0 | 0 |

3회 확인은 single/two-frame transient를 억제한다. T2에 남은 false confirmation은 persistence만으로 부족한 사례다. T4는 대표 반경 T3에서 놓친 internal velocity가 다른 front/trailing 사례와 acceleration fixture를 회복했다. 일정 속도 모델로 실제 acceleration을 정확히 추정했다는 의미는 아니다. Out-of-FOV fixture는 T4-3에서도 관측 수가 부족해 놓쳤다. T4-2는 더 빨리 시작하지만 비이벤트 track 2개를 만들었다. T4-4는 이 fixture에서 false confirmation을 추가로 줄이지 못했고 확인한 truth event가 5개 줄었다. Half-width 0–2/sensitivity 조합은 17–20개 truth event를 확인했다. ±1 bin과 .025는 narrow case보다 공간 오차에 여유를 주면서 이 자료에서 20개를 확인한 설정이다. Synthetic precision 수치를 실제 관측으로 외삽할 수 없다.

## 실제 관측 339개

20101212 / 20240503 / 20240510 각각 전체 history 63 / 138 / 138개를 처리했다. 알림·배정 집계는 유효 대상일 관측 33 / 43 / 31개를 사용했다. 아래 각 셀은 대상일 birth / online 배정 P04 patch-frame 수다. T0/T1의 birth는 기존 방식의 즉시 ID 부여이며 T2–T4에서는 최초 확인을 뜻한다.

| 날짜 | 입력 | 후보 | T0 | T1 | T2 | T3 | T4 |
|---|---|---:|---|---|---|---|---|
| 20101212 | G0 | 88 | 29 / 3,822 | 25 / 3,776 | 7 / 2,429 | 9 / 1,545 | 3 / 606 |
| 20101212 | G1 | 69 | 25 / 2,483 | 23 / 2,483 | 6 / 1,508 | 5 / 1,713 | 4 / 710 |
| 20101212 | G2 | 60 | 20 / 2,269 | 18 / 2,269 | 6 / 1,445 | 5 / 1,650 | 4 / 647 |
| 20240503 | G0 | 84 | 43 / 7,138 | 43 / 7,138 | 9 / 2,225 | 9 / 2,061 | 4 / 401 |
| 20240503 | G1 | 49 | 21 / 3,185 | 20 / 3,281 | 6 / 1,275 | 7 / 1,241 | 5 / 460 |
| 20240503 | G2 | 35 | 13 / 2,705 | 11 / 2,801 | 5 / 1,192 | 7 / 1,241 | 4 / 423 |
| 20240510 | G0 | 99 | 29 / 7,030 | 28 / 7,030 | 11 / 4,198 | 9 / 3,418 | 3 / 819 |
| 20240510 | G1 | 73 | 19 / 4,452 | 19 / 4,452 | 9 / 2,898 | 9 / 3,223 | 5 / 878 |
| 20240510 | G2 | 71 | 18 / 4,431 | 18 / 4,431 | 9 / 2,865 | 9 / 3,228 | 4 / 878 |

G1의 T4가 online으로 배정한 patch-frame은 710 / 460 / 878개이며 delayed 복원에서는 1,136 / 1,169 / 1,280개다. 같은 G1의 T2는 1,508 / 1,275 / 2,898개를 online에 배정했다. T4 birth는 G1에서 T2보다 2 / 1 / 4개 적고 T3와 비교해도 실제 배정 P04가 크게 적다. 실측에는 물리 event truth가 없으므로 이를 false association 감소량으로 환산하지 않았다. T4에 남은 pending object-frame 수는 세 날짜에서 57 / 39 / 55개였다. Ambiguous object-frame은 0 / 2 / 0개다. G0→G1으로 초기 후보는 세 날짜 모두 줄지만 T4 birth는 3→4, 4→5, 3→5로 오히려 늘었다. Background-aware input이 여러 약한 구조를 제거하면서 일부 짧은 trajectory의 경쟁도 바꾼다. F3를 일괄적으로 더 좋은 temporal input으로 평가할 근거는 부족하다.

| G1 minimum UTC | 날짜별 T4 birth | 날짜별 T4 online P04 | 대상일 birth median latency (분) | 최대 latency (분) |
|---|---|---|---|---|
| 2 | 7 / 5 / 9 | 1,087 / 845 / 1,448 | 30 / 30 / 30 | 60 / 60 / 30 |
| 3 | 4 / 5 / 5 | 710 / 460 / 878 | 60 / 60 / 60 | 90 / 120 / 60 |
| 4 | 3 / 2 / 2 | 393 / 155 / 670 | 90 / 105 / 90 | 120 / 120 / 90 |

G1 T2의 median latency는 세 날짜에서 각각 30·60·90분(2·3·4회)이었다. T4는 긴 간격을 bridge할 수 있어 latency가 관측 수만으로 정해지지 않았다. UTC 차이는 표에서 분 단위 반올림했다. Pending 그룹 expiry는 `ridge_lifecycle.csv`와 decision log에서 확인할 수 있다. 대상일 종료 시 살아 있는 그룹은 right-censored로 표시했다.

### 2010-12-12 Pair 034–044와 약한 PA 200–220° 구조

Pair 036 reference는 outer 102, trailing 34, lower-PA 35, isolated 3개다. G1 T4는 Pair 034–036 지지로 Pair 036에서 ID 3을 처음 발표했다. 선택된 ridge의 격자 속도는 480 km/s였고 latency는 60분이었다. 같은 ID에 outer 101, trailing 34, lower-PA 4개를 배정했다. Isolated reference에는 배정이 없었다. T0/T1도 Pair 036에서 같은 공간 분포를 냈다. T4의 Pair 034–035 support는 delayed event history에만 등장하며, 당시 online publication은 0이다.

Pair 037에서는 T0/T1 주 ID가 outer 66, trailing 42개를 유지했으나 T3/T4는 해당 주 객체를 발표하지 못했다. Pair 038에서 T0/T1과 T3가 주 ID로 outer 3, trailing 44개를 유지했지만 T4는 이 객체에 확인 ID가 없었다. 별도의 T4 ID 4는 037–039의 다른 component witness로 039에서 확인됐으며 주 CME의 지속으로 간주하지 않았다. T4의 낮은 birth가 이 사례에서 나은 identity continuity로 이어지지 않았다. 후기 042·044의 reference는 `20101212/reference_regions.csv`에서 확인할 수 있다.

Pair 049의 G1 PA213.03° 후보(mass 682.21)는 T0에서 37, T1에서 35였고 T2/T3/T4에서는 online 미확인이었다. T4는 Pair 048–049와 340 km/s의 2회 지지를 찾았다. 3회 criterion을 충족하지 않아 확인 지연은 산출할 수 없다. 같은 구간에서 45/47/48/49를 잇는 다른 성분은 ID 5와 320 km/s로 유지됐다. 이를 약한 PA213° 구조의 확인으로 집계하지 않았다.

### 2024-05-03 Pair 112, 08:23:54.007 UTC

G0의 PA119.99°, mass 829.61인 broad Gaussian에 T0 ID 88, T1 ID 82, T3 ID 22가 있었다. T4는 Pair 110과 112의 100 km/s 2회 지지만 찾았고 두 G0 후보 모두 online 미확인이었다. G1은 후보 2개가 있었지만 T4에서 확인된 ridge가 없었으며, G2는 K0였다. Pairs 106–118에서 G0/T4는 confirmed 객체를 발표하지 않았다. G1/T4는 113/114/115의 별도 증인으로 Pair 115에서 ID 8을 확인했다. 112의 사용자 시각 분류는 독립 background label이 아니다. 2개 시점에서 격자선이 맞았다는 사실로 실제 coherent CME를 확정할 수 없다.

### 2024-05-10 Pair 113, 08:53:54.006 UTC

G1의 PA261.93°, mass 10,576.24 국소 성분을 T0는 47, T1은 43, T3는 21로 표시했다. T2와 T4는 확인하지 못했다. G1/T4는 111–112에서 500 km/s의 2회 지지를 찾았으나 Pair 113에는 합격한 연장이 없었다. 110–116에서 G1/T4 confirmed ID가 없었다. 강한 국소 물체도 full radial evidence의 좁은 공통 line 기준에서 끊길 수 있다. 이 관측에서는 T3가 T4의 보수성을 보완했으며, halo형 구조 검출은 평가 기준으로 삼지 않았다.

## 검증과 실행 비용

- 회귀는 D29 118개에서 D30 포함 **125개 통과**했다. 추가 검사는 single-frame expiry, 1 UTC의 중복 증인 방지, stationary/inward rejection, wrap 및 whole-object 보존, valid gap bridge, QC reset/restart, 수치 보간 support, confirmation latency와 checkpoint를 포함한다.
- 339 관측 × 3 입력에서 T0의 frame별 component ID와 P04 mask가 D29 archive와 정확히 일치했다. Historical F0 P04 array도 D28과 일치했다. D29 Gaussian fit은 그대로 사용했다.
- 입력별 독립 prefix, 미래 evidence/UTC 변조, checkpoint suffix 재생은 **27개** 모두 exact였다. 확인 이전 online 배열은 이전 publish 결과와 비교하고, resume 뒤 delayed 매핑도 비교했다. 체크포인트는 로컬 Python pickle이다. 신뢰할 수 있는 자체 생성 파일에서만 load한다.
- 단일 G1/T4의 대상일 valid update median/max는 20101212 **21/39 ms**, 20240503 **6/33 ms**, 20240510 **17/67 ms**였다. 해당 실행 RSS는 약 353 / 463 / 459 MiB다. Ridge scoring median은 18.5 / 5.2 / 14.5 ms로 지배적이었다. Input reconstruction 약 0.3–0.4 ms, hypothesis generation 약 0.1–0.4 ms, P04 ownership 약 0.6–0.9 ms였다. `single_g1_t4_runtime.csv`에 association, pending maintenance, confirmation을 따로 기록했다. Continuous refinement는 적용하지 않았다.
- 3개 입력, 9개 비교 모드, 검산 재생, 압축 log까지 포함한 실행은 약 87 / 221 / 274초였고 peak RSS는 429 / 540 / 598 MiB였다. 대상일 rendering은 38 / 51 / 50초였다. 구분된 serialization은 `runtime_frames.csv`에 있다. 단일 구성의 실측 범위에서는 annual chronological replay를 고려할 수 있으나 전체 RET 계산·fit·렌더링 비용 및 연간 I/O를 검증한 수치는 아니다.
- 6개 GIF와 6개 PNG ZIP은 target-day만 담는다. 날짜별 각 영상 33/43/43 프레임이며 20240510의 QC 제외 12개는 포함했다. 이전 warm-up 30/95/95개는 영상에서 제외했다. UTC와 Pair 순서, ZIP CRC, 각 PNG 원본 bytes 및 GIF frame count를 확인했다.

## 판단과 기술적 한계

Synthetic precision 비교에는 **G1/T4, 서로 다른 3 UTC**를 잠정 연구 설정으로 유지할 근거가 있다. T2만으로도 고립 객체를 크게 줄이며 구현이 가장 단순한 confirmation comparator다. 실제 main CME continuity에서는 T4가 T0/T1을 이기지 못했고, 강한 20240510 성분도 놓쳤다. T4를 생산 tracker로 승격할 근거는 부족하다.

T4는 valid 한 번 누락을 넘기고 same-PA independent restart를 별도 ID로 확인할 수 있었다. 이 결과는 fixture 검증이다. 실제 관측에는 독립 물리 identity가 없어 track 수나 patch 수만으로 잘못된 연결·병합을 판정할 수 없다. 기존 spatial fit에 이미 혼합된 독립 구조를 T4가 분리할 수 없다. 한 객체의 두 ridge는 한 ID에 묶고 원래 Q를 유지하지만, D29가 필요한 Gaussian을 생성하지 않았거나 F3에서 K0로 제거했으면 다시 만들 수 없다. Radial/PA support의 급변, 선형 속도 가정, 제한된 CPA 후보, 75분 expiry, 기존 그룹 우선의 greedy 방식은 temporal limitation이다. 관측 간 속도를 독립적으로 고르는 대신 각 연장마다 causal witness에서 공통 직선을 다시 계산하므로 이동 속도 추정값도 갱신된다. 모든 이전 지지 관측을 유지하는 고정 trajectory는 아니다.

PA–radius–time 3D는 관측마다 객체별 상위 evidence sample과 선택/경쟁 trajectory를 그린 진단이며 계산에 사용되지 않는다. 현재 저장한 per-object 지지 점수와 radius–time line이 coherence 진단의 기준이다. Fitted radial landmark의 별도 연속 residual, exhaustively enumerated ridge graph, 추가 D30 end-to-end image synthetic, 실제 연간 throughput은 포함하지 않았다. 기존 RET 처리 synthetic archive 링크와 새 ideal temporal fixture를 구분했다.

## 산출물과 재현

결과 트리 각 날짜의 `frames.csv`, `tracks.csv`, `focus_frames.csv`, `focus_objects.csv`, `ridge_lifecycle.csv`에 방법별 결과가 있다. `G*_decisions.jsonl.gz`는 baseline decision과 T3/T4 witness, velocity, ref radius, stationary/inward 비교, pending/confirmed/ambiguous 상태를 담는다. 대표 line만 저장했으며 velocity-grid 전 점수 배열은 저장하지 않았다. `G*_ownership.npz`에 online/delayed P04 mask, `G*_patches.jsonl.gz`에 online patch score와 ID가 있다. 공통 `methods_summary.csv`, `synthetic/metrics.csv`, `synthetic/corridor_sensitivity.csv`, `config.json`, `source.sha256`, `artifacts.sha256`로 결과를 확인할 수 있다.

```bash
cd /home/aababc/stereo_cor2_ret
PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
export PYTHONPATH="$PWD:/home/aababc/stereo_cor2_clean"
export OPENBLAS_NUM_THREADS=1 NUMBA_CACHE_DIR=/tmp/ret-d27-numba MPLCONFIGDIR=/tmp/ret-d29-mpl MPLBACKEND=Agg
RUN=repro01
D29="$PWD/experiments/ret_tracking/results/ret_d29_mass_constrained_gaussian/v01"
OUT="$PWD/experiments/ret_tracking/results/ret_d30_motion_ridge_tracking/$RUN"
(cd "$D29" && sha256sum -c --quiet artifacts.sha256)
"$PY" -m experiments.ret_tracking.d30_review synthetic --run-id "$RUN"
for day in 20101212 20240503 20240510; do
  "$PY" -m experiments.ret_tracking.run_d30_ridge --run-id "$RUN" --date "$day"
  "$PY" -m experiments.ret_tracking.d30_review review --run-id "$RUN" --date "$day"
  "$PY" -m experiments.ret_tracking.d30_review compare --run-id "$RUN" --date "$day"
  "$PY" -m experiments.ret_tracking.d30_benchmark --run-id "$RUN" --date "$day"
done
"$PY" -m experiments.ret_tracking.d30_summary --run-id "$RUN"
"$PY" -m pytest -q tests/test_d{22_online_evidence,23_static_ablation,24_polarity_fusion,25_causal_gaussian,26_angular,27_volume,28_velocity,29_gaussian,30_ridge}.py tests/test_ret_{pa_time_count,pa_time_overlap,pa_time_loss,pa_time_model,minimal_fuzzy,track_output,region_relationships,velocity_affinity,direct_fuzzy,fuzzy_connectivity,local_motion,region_connectivity}.py tests/test_d{10_motion_masks,9_outward_ridges,8_evidence_volume,7_sequential_gaussian,6h_height_gaussian,6_angular_tracker,5_angular_profile_fitting}.py | tee "$OUT/regression_after.log"
"$PY" -m experiments.ret_tracking.d30_review seal --run-id "$RUN"
(cd "$OUT" && sha256sum -c --quiet artifacts.sha256)
```

### WSL 시각화 열기

`ownership`은 canonical RD, D4 P04, G1 T0–T4 비교이며 `evidence`는 RET, accepted Q, confirmed Q, pending Q, residual, PA fit 및 motion line을 보여준다. 3D, log focus 및 G0–G2 입력 비교는 정적 PNG다.

```bash
P=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d30_motion_ridge_tracking/v02
open_wsl() { explorer.exe "$(wslpath -w "$1")"; }
for day in 20101212 20240503 20240510; do
  for topic in ownership evidence; do
    open_wsl "$P/$day/animations/$topic/tracking.gif"
    open_wsl "$P/$day/animations/$topic/tracking.zip"
  done
  open_wsl "$P/$day/figures/pa_time.png"
done
for item in 20101212:036 20240503:112 20240510:113; do
  day=${item%:*}
  pair=${item#*:}
  for view in 3d log inputs; do
    open_wsl "$P/$day/figures/Pair${pair}_${view}.png"
  done
  open_wsl "$P/$day/figures"
done
```
