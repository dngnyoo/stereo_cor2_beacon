# RET-D7 | Motion-aware Sequential Gaussian Fitting

## 실험 범위와 입력

D5의 angular projection 정보 손실, D6의 같은 PA identity collision, D6-M의 nested loss, D6-N/H의 absolute peak admission 결과를 검토했다. D6-H `v01`의 height 10/30 Gaussian을 T0로 사용했고 D6 angular tracker로 association했다. 기존 D2-I에서 저장한 positive PA-radius projection 및 mask의 radial sum을 D6-B saved Angular Sum과 대조했다. 사용 증거에는 ST0 Z-score, R0, D1-E2, D1-F1 6 h/τ=3 h가 이미 적용돼 있다. RET 재계산, frame-max admission normalization 및 추가 temporal averaging은 없었다.

2010 sequence는 archive 시작과 warm-up부터 Pair 44까지 replay했다. 2024 controls는 20240503 Pair 100/121/124 및 20240510 Pair 132/134/137에서 각각 직전 네 frame을 포함한 local replay다. 각 window는 별도로 초기화했다. 이 replay는 full-day 평가가 아니다. Saved q volume이 있는 때만 radial propagation을 계산했다. T7/T8/T9는 마지막 retrospective overlap 계산에서 사용했다.

## 구현과 수학

모든 후보는 (G_k=a_k\exp[-\operatorname{wrap}(\theta-\mu_k)^2/(2\sigma_k^2)]) 하나다. 기존 D6 angular basis, amplitude 및 width bounds, 22° 초기 width, SSE optimizer tolerances를 유지했다. 최적화 내부 scaling은 원본 nSSE와 동일한 minimizer를 갖고 amplitude는 evidence 원단위로 복원한다.

**T1 continuation.** 직전 observed/predicted parameters로 모든 아직 살아 있는 성분을 먼저 joint fit한다. 업데이트된 FWHM 내부에 같은 absolute height 기준을 통과한 현재 profile peak가 있고 amplitude가 양수이면 observed support proxy를 충족한다. 이는 관측 evidence의 지원을 나타내는 간단한 조건이며 patch나 radial front의 확인은 아니다. 지원 없는 상태는 마지막 observed parameters를 보존하고, 기존 D6처럼 두 번의 miss까지 predicted, 세 번째에서 종료한다. 실제 QC 제외 관측은 miss로 처리한다.

**T2 각도 연속성.** Spatial term은 (\sum(A-\sum G)^2/\sum A^2), angular term은 기존 (C=(d/25°)^2+2(1-s))다. (s)는 unit-peak Gaussian을 합 1로 정규화한 Bhattacharyya overlap이다. (|\sqrt{p}-\sqrt{q}|^2=2(1-s))라서 normalized residual-vector 뒤에 중심 차이와 shape 차이를 잇는 bounded least squares로 계산했다. Amplitude 변화에는 temporal cost가 없다. 기록마다 nSSE와 unweighted C를 각각 저장한다. Scale은 0.1과 1 두 진단값만 비교하며 최적값으로 보정하지 않았다. UTC interval과 missed frame 수를 별도로 기록했으며 interval에 따른 motion prior 조정은 하지 않았다.

**T3 radial-only diagnostic overlay.** T2의 0.1 replay를 그대로 사용한다. (E=Q_kP)에서 (Q_k)는 unit-peak angular Gaussian이다. D2-J archived (Q(\theta,r,v))의 cell별 dominant outward v를 구하고, 기존 `kms_to_px_per_sec`와 actual Δt로 (r+v\Delta t)를 계산해 linear radial splat했다. 전체 CME에 같은 v를 가정하지 않았다. 동일 valid-grid intersection에서 weighted IoU (\sum\min(U,V)/\sum\max(U,V))를 zero shift/advected 각각 측정했다. Raw radial marginal과 velocity spectrum, unaligned current mass를 함께 남겼다. PA 이동은 보정하지 않았다. Edge 또는 mask에서 빠진 mass가 있어 IoU는 motion posterior가 아니다. Gaussian tail의 positive radial extent는 관측 leading front로 사용하지 않았다. Radial 점수는 자동 admission에 쓰지 않았다.

**Birth diagnostic.** (R=[A-\sum G]_+)의 mask-aware smoothed height 10/30 및 기존 15° separation으로 residual peak를 찾았다. 각 proposal은 full observed profile에서 expanded model을 기존 continuation과 같은 spatial/temporal objective 및 previous anchor로 fit했다. Expanded nSSE, 설명 evidence의 변화, overlap, radial evidence를 따로 기록했다. 새 component에 fictitious temporal penalty를 부여하지 않았다. 따라서 expanded fit의 nSSE 감소는 새 CME가 필요하다는 근거가 아니다.

Limited causal replay는 **실험용 proxy**를 사용했다. Residual seed와 proposal의 fitted center가 updated existing FWHM 밖이고, 다음 관측에서 같은 조건을 만족하는 proposal이 D6 angular gate 및 one-to-one matching으로 재관측되면 확인으로 기록한다. 여러 확인 중 current residual height가 가장 큰 한 개를 그 frame에서만 추가했다. 기존 continuation fit은 유지하며 separately refitted expanded model은 counterfactual로 저장한다. Birth는 과거 frame에 소급하지 않는다. 이 rule은 angular FWHM이 물리적 경계임을 가정하지 않으며 수치상 진단용이다.

## 2010-12-12 Pairs 33–44

기준 10에서는 Pair 33 near-zero evidence에 어느 방법도 observed Gaussian을 만들지 않았다. 아래의 후보 수는 시간 누적 Gaussian instances다. T0의 birth는 archived independent fit에서 D6 tracker가 결정하며 residual proposal 열에는 포함되지 않는다.

| 기준 | 방법 | Observed Gaussian instances | Residual proposals / proxy births | Median nSSE |
| --- | --- | ---: | ---: | ---: |
| 10 | T0 | 48 | — | 0.00779 |
| 10 | T1 | 23 | 41 / 4 | 0.05178 |
| 10 | T2/T3 (0.1) | 25 | 40 / 4 | 0.04837 |
| 10 | T2 (1) | 27 | 40 / 5 | 0.05758 |
| 30 | T0 | 42 | — | 0.00875 |
| 30 | T1 | 17 | 15 / 1 | 0.05523 |
| 30 | T2/T3 (0.1) | 17 | 18 / 1 | 0.09878 |
| 30 | T2 (1) | 12 | 30 / 1 | 0.53849 |

기준 10의 T2 expanded counterfactual은 40/40 proposals에서 nSSE를 낮췄지만, 이 중 28개는 기존 FWHM을 벗어나지 않았다. 5개가 두 번째 관측으로 확인됐고 4개만 proxy replay에 포함됐다. 수치상의 SSE 이득으로 birth를 결정했으면 훨씬 더 많은 성분을 받아들였을 것이다.

기준 10의 supported continuation에서 T1의 per-record unweighted angular cost median은 0.01397, frame의 continuation nSSE median은 0.05783이었다. T2(0.1)에서는 각각 0.00661, 0.04293, weighted cost median은 0.00066이었다. T2(1)는 unweighted cost 0.000688까지 낮췄으나 대표 nSSE가 더 나빠졌고 기준 30에서는 특히 악화됐다. Strong prior는 stability를 높이는 동시에 관측 변화가 모델에 반영되지 않게 할 수 있다. 또한 통계의 frame/track support가 다른 결과이므로 구성 간 순수 penalty 효과를 동일 조건의 paired estimator로 보지 않았다.

### T7/T8/T9 retrospective overlap

D2-I I1에 저장한 B2 T7/T8 outer 406개와 T9 trailing 256개 patch-observations를 diagnostic reference로 썼다. 비교는 기존 D6의 O1 FWHM patch scorer이며 새 ownership rule을 만들지 않았다. 각 frame에서 combined overlap이 가장 큰 단일 ID가 보유한 patch만 아래 분자에 포함했다.

| 기준 10 | Dominant IDs / switches | Outer / 406 | Trailing / 256 | Competitor overlaps |
| --- | ---: | ---: | ---: | ---: |
| T0 | 3 / 4 | 152 | 213 | 8 |
| T1 | 1 / 0 | 260 | 241 | 0 |
| T2/T3 | 1 / 0 | 260 | 249 | 0 |
| T2 (1) | 1 / 0 | 208 | 253 | 0 |

T1/T2 각 replay의 ID 2는 Pair 34–44에서 dominant였다. T2(1)는 Pair 34에 dominant overlap이 없었고 Pair 35–44의 ID가 6이었다. 기준 30에서 T2(0.1)의 outer/trailing 합산은 380/250이지만 median nSSE는 0.09878이었다. T2(1)는 outer 404, trailing 209로 두 구조 보존의 균형이 나빴다. Retrospective overlap 최대화에 threshold나 prior를 맞추지 않았다.

Pair 36에서 T0 dominant는 outer 44/102, trailing 24/34였다. T1/T2/T3 dominant는 73/102, 34/34, assigned leading 74.04 px였다. 이 값은 관측된 실제 patch 최대 radius다. Predicted Gaussian을 leading front로 사용하지 않았다.

### Radial과 2024 controls

2010년 기준 10에서 q와 비교가 가능한 continuation 20건의 weighted IoU median은 stationary 0.484 → outward-shifted 0.746이었다. Residual proposal 40건은 0.116 → 0.197이었다. Proposal도 advection에 반응했다. 비교의 coverage와 scale이 다르고 q가 누락된 시각도 있어 cut-off를 도출하지 않았다. Selected 2024 windows에서는 available q가 제한된다. 20240510 기준 10에서 T0는 107 instance, T2/T3는 22 instance였으나 median nSSE가 0.037 → 0.344로 나빠졌다. 20240503 local windows에서는 T0 9, T2/T3 4 instance이고 각 median nSSE는 1.0이었다. Window가 겹치는 frame은 별도 replay observation이므로 이 합계는 unique full-day frame 수가 아니다.

## Synthetic controls

D6 temporal scenes에서 synthetic r/PA evidence를 재사용했고 초기 evidence peak scale은 같은 진단 height를 적용할 수 있도록 100으로 설정했다. 서로 다른 radial slopes에는 각각 해당 synthetic velocity channel을 사용했다. 같은 PA에서 비슷한 outward motion을 가진 독립 event case를 추가했다. Truth diagnostic은 알려진 각 structure의 PA에서 최고 Gaussian 값을 가진 observed ID를 사용한다. 동일 PA의 radial-only 차이는 angular correspondence 자체가 구별하지 못하므로 독립 구조에 공유된 ID를 collision으로 기록했다.

- **같은 CME:** Two angular peaks+trailing, changing dominant radius, different radial velocities, temporary missing evidence 및 wrap 모두 T1/T2가 한 ID로 유지했다. 이 데이터·height 조건에서는 T0도 한 ID였다. T1/T2의 synthetic onset 확인 지연은 대표적으로 한 frame(30분)이었다.
- **독립 사건:** Same-PA/different-r, 연속 same-PA, 비슷한 PA와 compatible outward motion에서 T0와 T1/T2 모두 collision을 보였다. Same-PA 사건 사이에 세 빈 frame이 있었을 때는 모두 별개 ID를 받았다.
- **Admission failure:** 분리된 PA의 독립 event에서는 T0가 분리했다. T1/T2는 두 ID가 있어도 초기 single Gaussian이 양쪽을 설명하면서 representative truth matching에서 한 birth를 놓치고 한 false-birth proxy를 낳았다. 두 ID가 곧 두 event를 안정적으로 추적했다는 뜻은 아니다.
- **Radial counterexample:** Different-velocity same-CME의 matched continuation median은 0.422 → 1.000에 가까웠다. 독립 사건이 비슷한 PA와 outward motion을 가진 negative control도 0.637 → 1.000이었다. Radial alignment 점수 하나로 물리적 membership을 결정할 수 없다.

높이 10의 T2 ID 2는 **warm-up Pair 15**에서 생성됐다. Pair 44까지 observed support proxy를 통과한 28개 관측 중 17개에는 O1 FWHM assigned patch가 하나도 없었다. 이 17개는 Pair 34 이전이었다. Pair 34–44의 dominant overlap이 안정적이어도 Pair 15부터 실제 CME가 관측됐다는 증거는 없다. `primary_patch_support_history.csv`에 이 구분을 남겼다. 2024 local windows에는 consecutive q archive가 없어 radial IoU 행이 없다. 해당 날짜의 spatial/temporal 비교는 q 없이 수행했다.

## 연구 질문에 대한 답

1. **이전 모델을 먼저 refit하면 후보 instance가 줄었다.** 기준 10에서 48 → 23/25였다. Causal proxy의 admission 제한도 카운트 감소에 기여하므로 초기화만의 인과 효과로 보지 않았다.
2. **하나의 Gaussian이 일시적인 angular peak 다중성을 통과할 수 있었다.** 대표 sequence와 synthetic에서 확인했지만, independent baseline도 일부 synthetic에서는 이미 하나를 유지했다.
3. **가벼운 angular prior는 cost를 낮췄고 일부 설정에서 fit도 개선했다.** 강한 prior는 특히 height 30에서 nSSE를 크게 악화시켰다.
4. **Radial motion은 continuation 근거를 보탰지만 독립 CME를 판별하지 못했다.** 높은 IoU를 갖는 독립 synthetic이 있었다.
5. **빠른 outer와 느린 trailing은 하나의 angular identity로 남을 수 있었다.** 모델이 v를 동일하게 요구하지 않으므로 가능한 결과다.
6. **T7/T8/T9 reference ID 연속성은 이 진단에서 개선됐다.** 하지만 warm-up에 생성된 ID에 patch support가 없었던 관측이 많고, 대표 outer patches도 일부 누락됐다.
7. **Residual SSE에만 의존하면 불필요한 성분이 많이 남는다.** T2의 40개 proposal이 모두 SSE를 줄였는데 상당수는 기존 FWHM 안이었다.
8. **비슷한 PA의 독립 사건은 종종 한 ID를 받았다.** 명확한 gap이 있을 때는 별개 ID가 가능했다.
9. **Temporal continuation은 정당한 새 사건도 흡수하거나 늦출 수 있다.** 분리 PA synthetic에서 birth proxy failure가 있었고 causal 확인은 관측 한 번을 추가로 기다렸다.
10. **자동 birth 기준으로 승인할 간단한 rule은 나오지 않았다.** FWHM+재관측 rule은 이번 실험의 proxy다. Spatial SSE, angular continuity, radial propagation, residual persistence를 분리해 볼 근거는 되지만 production 변경의 근거로는 부족하다.

## 실행 및 재현

최종 `v03`는 53.32초, peak RSS 486.90 MiB였다. Regression 9개가 통과했다. `v01`은 radial record의 argument 이름 충돌로 중단됐고, `v02`에서 수정한 뒤 `v03`에서 warm-up support 및 대표 figure를 보강했다. 이전 산출물은 그대로 보존했다. Protected main `a56e40cf1257cc1b9405b6afaa928c0196bd449f`는 clean이었다. RET HEAD `fdebb6719693cdcd7d5ebabe8d4c53ff3cfac46a`에서 실험했으며 commit/push는 하지 않았다.

```bash
cd /home/aababc/stereo_cor2_ret
export PYTHONPATH=/home/aababc/stereo_cor2_clean:/home/aababc/stereo_cor2_ret
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/e1-mpl
p=/home/aababc/stereo_cor2_clean/.venv/bin/python
"$p" experiments/ret_tracking/run_d7_motion_aware_gaussian.py --run-id repro01
env -u PYTHONPATH "$p" -m pytest -q -p no:cacheprovider \
  tests/test_d7_sequential_gaussian.py tests/test_d6h_height_gaussian.py \
  tests/test_d6_angular_tracker.py tests/test_d5_angular_profile_fitting.py
```

`/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d7_motion_aware_gaussian_fitting/v03/`에 sequential Gaussian, continuation/angular/radial motion, residual birth, hypothesis, synthetic 및 representative CSV, runtime, 대표 GIF·contact sheet, PNG ZIP을 저장했다. 실행 및 regression 로그는 상위 `logs/`에 있다.

```bash
v=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d7_motion_aware_gaussian_fitting/v03
wslview "$v/representative.gif"
wslview "$v/representative_contact_01.png"
wslview "$v/figures/Pair036_temporal_RD.png"
wslview "$v/figures/PA_time_birth_diagnostics.png"
wslview "$v/figures/reference_patch_and_leading_diagnostics.png"
for f in "$v"/figures/Pair036_T*_radial.png; do wslview "$f"; done
explorer.exe "$(wslpath -w "$v")"
```
