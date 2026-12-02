# RET-D34 | Persistent Ridge Competition and Exclusive Gaussian Assignment

## 결론

**기존 모델을 고정한 채 Gaussian을 비교하면 2010-12-12 Pair 037의 연결은 복구됐다. 어떤 지표로 이겼는지가 과학용 patch 결과를 바꿨다.** C1은 정규화 S2가 가장 높은 작은 성분 0을 연결했고, P04는 여전히 0개였다. C2와 C3는 각각 절대 corridor evidence와 motion-aligned Q overlap으로 큰 성분 1을 선택했고, 기존 ID에 과학용 P04 113개를 배정했다. 이 중 reference outer 66개, trailing 42개였다. **세 방법 모두 Pair 038 이후 동일 주 CME의 footprint를 이어가지 못했다.**

다음 연구의 잠정 비교점은 **C2 + P4-1σ + B2/F3-100**으로 둔다. Pair 037에서는 C3와 같은 결과를 더 단순한 지표로 얻었고, ideal fixture의 wrong track 수는 C1/C3보다 하나 적었다. 절대 mass가 강한 오연결을 일반적으로 방지한다는 증거는 부족하다. 기존 C0와 frozen abstention C0-F를 유지해 continuity 손실과 경쟁 해결의 효과를 함께 판단한다. 운영 적용은 보류한다.

## 보존 및 실험 범위

- 작업 경로 /home/aababc/stereo_cor2_ret, branch experiment/ret. 시작 HEAD와 ret-d32-verified는 e0a8dae8ce9855251a9e8ce6723ce95bcfffd5df였다. D33 v01 artifact SHA-256 2,015개, source manifest, primary causal 45건 및 기존 regression 144개를 확인했다. D33 소스, 보고서, config 및 manifests를 로컬 commit 64593b870f32bc34c3302b336a6a4537929b528c 및 annotated tag ret-d33-verified로 보존했다.
- Protected main HEAD 91dc8df242f4e88c6c114acc287bc9d399324477와 canonical renderer hash를 확인했다. D29–D33의 원본 결과를 보존했다. D34는 비커밋 상태이며 원격 push는 수행하지 않았다.
- 실측 339개 관측 및 required warm-up의 D32 B2/F3-100 snapshot을 썼다. RET, 초기 appearance 정책, Gaussian, Q, 기존 P04 및 background-aware O2를 유지했다. 실제 데이터 refit은 수행하지 않았다. 세 날짜에서 B0/F3-100과 B2/F3-200은 C0/C1/C3로 비교했다. ±0.5σ·±2σ sensitivity는 principal 20101212에 한해 C0/C1을 비교했다. 이 범위 외 날짜·방법의 σ sensitivity는 수행하지 않았다.

## 방법

| 방법 | 먼저 확인할 조건 | 여러 객체가 같은 ID를 지지할 때 |
|---|---|---|
| C0 | 원본 D33 P4-1σ, 후보별 refinement 허용 | 원본 ambiguity abstention |
| C0-F | 고정 old model에서 현재 객체 S2 적격 | 모두 abstain |
| C1 | C0-F와 동일 | 최대 old-model S2 |
| C2 | C0-F와 동일 | 최대 old-model absolute corridor evidence |
| C3 | C0-F와 동일 | 최대 model-transported whole-Q overlap |

Frozen model은 ridge PA/속도/physical line/마지막 성공 Gaussian anchor를 고정한다. D33의 circular Gaussian angular kernel σ18°, nominal radial corridor ±2 bins, angular-conditioned mass fraction .10, S2 floor .025, validity/FOV convention을 재사용했다. S2는 각도가 조건화된 radial mass에 대한 nominal corridor mean이며, C2는 같은 corridor의 기존 raw support를 쓴다. 새 Gaussian의 파라미터, 그 후보가 허용하는 최적 line 또는 새로운 물리 penalty는 순위에 사용하지 않았다. 1e−12 이내의 1·2위 차이는 numerical tie로 abstain한다. 여러 track이 한 객체에 claim하면 해당 경쟁에 연결된 track의 후보를 보수적으로 보류한다. 같은 frame에서 track당 최대 하나와 Gaussian당 최대 하나를 적용했다.

C3는 직전 실제로 연결된 Q를 old velocity와 실제 elapsed UTC만큼 radial 방향으로 이동한다. D27 방식의 linear pull이며 PA는 그대로 둔다. 두 source sample과 destination이 valid인 경우만 교집합에 반영하고 wrap을 금지한다. Intersection은 sum(min(transported Q, current Q))다. Union은 **이동 전 Q의 전체 mass + 현재 Q의 전체 mass − intersection**이다. FOV 밖으로 이동하거나 invalid support로 잘려도 분모에서 원래 Q mass를 빼지 않았다. 비교에 쓴 direct overlap도 같은 validity와 full-mass convention이다.

C1–C3는 winner 선택 이후에만 D33의 constrained cumulative refinement를 한 번 수행한다. 이전 accepted Gaussian의 CPA±kσ 안에서 기존 native radius/velocity와 모든 historical witness 적격을 요구하고, old 대비 평균 S2 개선을 비교한다. 개선 후보가 없으면 Gaussian association과 이전 모델을 유지한다. P04 및 contour에는 그 Gaussian의 **전체 Q**를 사용한다. 현재 성공한 뒤에만 anchor를 전환하며 unsupported 상태에서는 model과 anchor를 그대로 둔다. 과학용 predicted patch를 만들지 않는다.

Birth discovery는 원래 D31 full 360×101×100 search와 stationary/inward 비교, 최소 3 UTC를 사용한다. 경쟁 loser는 pending 또는 독립 birth가 될 수 있으며 이미 예약된 historical witness를 재사용하지 못한다. 해결되지 않은 multi-track 또는 tie는 현 frame의 birth에서 보류했다. Primary는 원래 대표 witness 선택을 유지했다. Focus에서만 reserved object를 제거한 별도 native rediscovery를 수행해 탐색 한계를 진단했다.

## D33 audit와 Pair 037의 실제 경쟁

D33 archived P4-1σ의 Pair 033–044 각 object와 track, CPA/σ/mass, old-model support, 현재 UTC 예측, candidate refined model과 historical witness를 재구성했다. Pair 036 주 모델의 anchor는 Gaussian CPA110.706°, σ22.401°, ridge PA109°, 460 km/s였다. Pair 037 old radius는 67.895 px다. 아래는 실제 D34 frozen model 점수다. P1의 참고 점수 대신 동일한 P4 이전 모델로 평가했다.

| 성분 | CPA / σ | Q mass | old S2 | old raw | direct J | aligned J | 적격 |
|---|---|---:|---:|---:|---:|---:|---|
| 0 | 118.465° / 6.028° | 1,133.78 | .029261 | 139.06 | .111637 | .135406 | 예 |
| 1 | 108.207° / 24.851° | 8,488.91 | .026211 | 668.42 | .393648 | .679960 | 예 |
| 2 | 35.699° / 10.126° | 681.93 | .002923 | .015 | .002599 | .005293 | 아니오 |

C1의 S2 우세는 .003050이다. C2의 raw 차는 529.36, C3의 aligned J 차는 .54455다. C0와 C0-F 모두 기권했다. C1은 0을, C2/C3은 1을 선택했다. Winner만 search한 결과 C1은 109°/480 km/s/69.235 px, C2/C3은 108°/480 km/s/69.235 px의 proposal을 받아들였다. 선택된 성분은 바꾸지 않았다.

| Pair 037 | 기존 ID에 연결한 Gaussian | scientific P04 | pending P04 | residual winner | zero-evidence |
|---|---|---:|---:|---:|---:|
| C0 | 없음 | 0 | 32 | 154 | 3 |
| C0-F | 없음 | 0 | 32 | 154 | 3 |
| C1 | 0 | 0 | 151 | 154 | 3 |
| C2 | 1 | 113 | 32 | 41 | 3 |
| C3 | 1 | 113 | 32 | 41 | 3 |

### Patch residual 분해

157개 원래 patch를 실제 Cartesian footprint, bilinear weight 및 valid count로 산출했다. D32의 T3 association을 별도로 넣어 154 residual winner, 3 zero-evidence, 0 scientific을 재현했다. C1에서도 같은 154개가 residual에 졌다. C1 residual winner들의 patch 평균을 합산한 실제 effective residual 중 **89.70%가 미확정 Gaussian Q**, **7.61%가 unexplained**, **2.69%가 fitted background**였고 mass-rejected Q는 0이었다. 미확정 Q는 154개 중 **151개**에서 가장 큰 residual 항이었다. 나머지 2개는 unexplained, 1개는 fitted background 항이 가장 컸다. 따라서 주 원인은 이 patch에서 현재 science track과 경쟁한 다른 Gaussian의 Q였다.

C2/C3에서는 그 큰 Q인 성분 1을 동일 track에 연결하고 원래 allocator를 다시 적용해 113개가 이겼다. 이는 association 지표의 효과다. Background나 residual 수식은 그대로 사용했다. 41 residual winner의 구성은 미확정 Q 75.58%, unexplained 16.49%, background 7.93%였다. 각 patch에 original score, footprint fraction, 모든 Gaussian 항과 총 residual, winning status가 저장돼 있다.

### Pairs 033–044와 이후 관측

모든 주 방법은 Pair 035에서 109°/460 km/s로 확인했고 Pair 036에서 139개 scientific P04와 reference outer 101/102, trailing 34/34, lower 4/35, isolated 0/3을 유지했다. C2/C3은 037에 같은 ID로 outer 66개, trailing 42개를 보존했다. C1은 Gaussian만 연결했다.

Pair 038에서 C1의 anchor는 CPA118.465°/σ6.028°, C2/C3은 CPA108.207°/σ24.851°로 갱신된 상태였다. 두 old 모델 모두 79.373 px를 예측했고, candidate 0의 S2는 .021303/.021252로 .025 미만이었다. 낮은 PA slot 1의 S2는 약 .000013이었다. Frozen 단계에서 모두 제외됐다. Pair 038의 전체 39개 과학 patch는 별도 ID의 소유였다. 따라서 038–044 주 CME 연속성은 회복되지 않았다. 주 track의 마지막 소유는 C0/C0-F의 Pair 036, C1–C3의 Pair 037이었다. 이 ID에는 109°→62° 전환이 없었다. ±1σ의 보호와 frozen gate를 함께 적용했으므로 이 비교에서 두 효과를 완전히 분해할 수 없다.

Pair 049의 PA200–220° 약성분에서 확인된 독립 새 ID를 입증하지 못했다. Pair 049의 별도 competitor slot 2는 원 native representative가 reserved 11-UTC 선을 선택했지만 available-only counterfactual에 3-UTC 선이 있었다. 반면 037의 loser는 대표 5 UTC 중 owned witness를 제거하자 2 UTC까지만 남았다. 대표 선택이 독립 birth를 가릴 수 있는 직접 사례가 있으나 counterfactual을 실제 online publication에 사용하지 않았다. Pair 053–056과 20240503 106–124, 20240510 110–126의 확인 history는 각 날짜의 frames.csv와 model_history에 있다. 20240503 Pair 112와 segment-first 120은 모든 주 방법에서 미확인, 20240510 Pair 113은 370개 scientific P04, Pair 114는 372개로 전 방법에서 일치했다. Pair 120에는 pending 232개와 scientific 0개였다.

## 날짜별 결과와 trade-off

셀은 target-day **birth / 기존 ID continuation / scientific P04 patch-frame**이다. Real-data에는 독립 physical ID label이 없으므로 아래 집계를 정확도로 해석하지 않았다.

| 방법 | 20101212 | 20240503 | 20240510 |
|---|---|---|---|
| C0 | 8/19/1,239 | 9/9/1,343 | 11/27/2,342 |
| C0-F | 9/12/1,173 | 10/5/1,043 | 14/23/2,213 |
| C1 | 8/16/1,287 | 9/8/1,164 | 11/30/2,219 |
| C2 | 8/16/1,400 | 9/8/1,164 | 11/30/2,219 |
| C3 | 8/16/1,400 | 9/8/1,164 | 11/29/2,216 |

C0 frame/track에서 모든 old support는 실패했지만 constrained refined 후보가 있었던 경우가 날짜순 **10 / 14 / 17건**이었다. 모든 경우가 실제로 유효한 continuation이라는 뜻은 아니다. 그러나 C0-F는 continuation이 C0의 19/9/27에서 12/5/23으로 떨어져 stricter eligibility 비용을 보였다. C1–C3는 이 중 일부를 winner 선택으로 보완했다. D33 경쟁 감사에서는 5/9/19개 track-frame에 두 개 이상의 exclusive-conflict 후보가 있었다. 동일 anchor 기준으로 C1/C2는 각 16건, C3는 15건에서 winner를 냈다. 나머지에는 다른 anchor로 갈라진 경우가 포함된다. 정확한 대조는 d33_conflicts_replayed.csv에 있다.

C1/C2/C3 full-sequence의 one-track/multi-object 해결 건수는 20101212 각각 4/4/4, 20240503 2/2/2, 20240510 4/4/6이었다. 20240510 Pair 013의 같은 frozen 상태에서 C1/C3은 slot 0, C2는 slot 3을 골랐다. Pair 130에는 C1/C2가 2를, C3가 0을 골랐다. 이런 차이는 normalized concentration, absolute mass와 complete morphology를 구분하지만 실제 물리 truth를 정해 주지는 않는다. C1이 작은 고농축 구조를 고른 Pair 037처럼 absolute가 큰 객체에 기울 수 있다. C2가 지나치게 큰 구조를 일관되게 골랐다는 근거는 없다. C3의 transport가 실제 radial/PA 형상 변화를 설명하지 못할 수 있지만, 이번 단일 expansion 대조에서는 rank 경쟁이 없었고 세 방법 모두 같은 5개 object-frame을 확인했다. 경쟁 중 expansion 오연결의 빈도는 검증되지 않았다.

20101212에서는 loser가 eventual delayed ID를 얻은 사례가 없었다. 20240503에서는 각 C1/C2/C3에서 loser history를 쓴 birth 2건, 20240510에서는 각 4건이었다. 과거 loser가 독립 역사로 확인될 수 있음을 보여준다. 이미 소유된 witness를 포함한 birth는 suppress했다. 다만 다른 비소유 witness로 같은 물리 현상을 중복 설명할 가능성은 남는다. Synthetic duplicate-birth fixture에서도 별도 증인으로 non-event track이 생겼다.

B0/F3-100, B2/F3-200에서 C1/C3의 과학용 P04는 날짜별 상세표에 있다. 20101212 C1은 σ0.5, 1, 2 모두 1,287개로 유지됐다. 이는 전체 표본의 domain 차이가 무의미하다는 결론은 아니다. Old model을 먼저 요구해 038에서 refinement 기회 자체가 사라졌다.

## Synthetic과 별도 stationary 대조

Ideal 30개 fixture에서 truth event 36개 중 각 방법이 **35개**를 확인했고 빠른 FOV exit 1개를 놓쳤다. Wrong track(C0/C0-F/C1/C2/C3)은 **5/5/6/5/6**, incorrect merge는 모두 0, fragmentation 초과는 **1/2/2/2/2**였다. C1은 작은 concentrated competitor에서 추가 오확인, C3는 near-equal S2 competitor에서 추가 오확인이 있었다. Exact tie는 abstain했다. Competition-loser 독립 fixture에서 confirmed object-frame은 C0 2개, C0-F 5개, C1/C2/C3 6개였다. 합성 background fixture에서 track association과 공간 evidence winner 분리는 확인했으나, 실제 157개 Cartesian patch의 정량 audit는 실자료를 기준으로 했다.

생성 RD 6종은 unchanged D32 positive preprocessing → D1-F1 → B2/F3-100을 사용했다. 각 방법 truth **5/5**, wrong/merge/fragment 0이었다. Truth는 fitting과 ranking이 끝난 뒤 footprint overlap으로 평가했다. 원시 FITS 단계 및 장기 real identity accuracy를 평가한 실험은 아니다.

Primary의 stationary alias는 남았다. C3 첫 stationary 확인 20 km/s의 matched scores는 outward .18530, stationary .19362였다. 60 km/s slow outward는 .18894 대 .12961이었다. 동일 witness와 angular/radial support 대조에서 방향을 구분할 수 있었지만 이 null criterion을 primary 또는 별도 온라인 C3 tracker 변경으로 적용하지 않았다. 기존 최소 velocity도 유지했다.

## Runtime 및 검증

날짜별 full-series 후보 refinement 수는 **C0 100/162/443 → C1 24/37/73**, C2 24/37/73, C3 24/37/72였다. 이는 각각 약 76%, 77%, 84% 감소한 횟수다. 비교 가능한 C0/strict ablation이 보여주듯 candidate refinement 감소에는 frozen eligibility 변화와 winner 이후 실행의 효과가 모두 포함된다. C0-F는 19/34/66회였다. Shared D31 birth search는 그대로 유지했다.

| 날짜 | 전체 비교 및 replays s / peak RSS MiB | Global median/p95/max ms | C3 mode median/p95/max ms |
|---|---:|---|---|
| 20101212 | 21.5 / 645 | 52.3/252.3/767.2 | 1.46/10.10/15.24 |
| 20240503 | 43.2 / 908 | 50.5/197.5/1219.6 | .24/11.03/16.88 |
| 20240510 | 69.4 / 1195 | 83.6/337.5/1147.9 | 2.75/23.62/37.71 |

C3 이전-Q transport median은 .39/0/.57 ms, overlap은 .08/0/.21 ms였다. Active track/object가 없는 프레임에는 0이다. Domain과 score를 포함한 mode time에서 공유 global/Q preparation/patch를 분리했다. Support, absolute evidence, ranking, refinement, birth, scientific/pending, residual별 median/p95/max는 runtime_summary.csv에 있다. 이 결과는 연간 end-to-end 성능 추정이 아니다.

- C0는 primary 339개, secondary 및 20101212 σ sensitivity에서 D33의 해당 archived variant와 exact ID, Gaussian decision, 모델 및 online/pending/delayed P04 parity를 통과했다.
- Primary 다섯 방법 × 세 날짜 × prefix/future mutation/resume **45건**이 exact였다. Model version, decisions, IDs, scientific 및 pending output을 다시 비교했고 checkpoint 이후 delayed map도 일치했다. 비교 전 과거 결과를 overwrite하지 않았다. Visualization은 separate arrays를 읽고 overlay를 만든다.
- **151개** 회귀 테스트가 통과했다. 기존 Numba Python reference type-cast warning 1개가 남았다. Exact ties, candidate order reversal, exclusive overlap, transport FOV, winner-only refinement, unchanged anchor after missing frame과 checkpoint test를 추가했다.
- State-aware RD는 D33과 동일한 opacity pending .40 / confirmed .55, pending outline과 Q contour를 사용했다. Competition ray는 기존 physical model과 predicted point, accepted update를 구분하며 segmentation으로 쓰지 않는다. Q overlap map은 retained grid union을 표시하고 title에 omitted transport mass를 표시한다. Fuzzy J는 full original mass로 계산했다. Residual animation은 C1 decomposition, 모든 방법 수치는 CSV에 저장했다.

날짜별 렌더는 약 88/104/110초였다. 각 5개 GIF의 target-day observation은 날짜순 33/43/43개다. 20240510 QC-excluded 12개를 포함했고 UTC/Pair 순서, GIF frame count, ZIP CRC 및 PNG 원본 byte 일치를 확인했다.

## 재현과 WSL 검토

결과는 /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d34_ridge_competition/v01/ 에 있다. competition.csv에는 전체 graph, score/rank/margin, proposed/accepted model이 있다. resolved_competitions.csv, unresolved_competitions.csv, ranking_disagreements.csv, refinement_only.csv, competition_losers.csv, birth_witness_diagnostic.csv 및 patch_residuals.csv로 원인별 분석이 가능하다. model_history의 T별 CSV와 ownership.npz의 세 가지 view를 분리했다.

```bash
cd /home/aababc/stereo_cor2_ret
PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
export PYTHONPATH="$PWD:/home/aababc/stereo_cor2_clean"
export OPENBLAS_NUM_THREADS=1 NUMBA_CACHE_DIR=/tmp/ret-d31-numba MPLCONFIGDIR=/tmp/ret-d29-mpl MPLBACKEND=Agg
RUN=repro01
D33="$PWD/experiments/ret_tracking/results/ret_d33_persistent_motion_tracking/v01"
P="$PWD/experiments/ret_tracking/results/ret_d34_ridge_competition/$RUN"
(cd "$D33" && sha256sum -c --quiet artifacts.sha256)
"$PY" -m experiments.ret_tracking.d34_audits --run-id "$RUN"
for day in 20101212 20240503 20240510; do
  for cfg in B2-100 B0-100 B2-200; do
    "$PY" -m experiments.ret_tracking.run_d34 --run-id "$RUN" --date "$day" --input "$cfg"
  done
  "$PY" -m experiments.ret_tracking.d34_review --run-id "$RUN" --date "$day"
done
for sigma in .5 2; do
  "$PY" -m experiments.ret_tracking.run_d34 --run-id "$RUN" --date 20101212 --sigma "$sigma"
done
"$PY" -m experiments.ret_tracking.d34_synthetic --run-id "$RUN"
"$PY" -m experiments.ret_tracking.d34_summary summary --run-id "$RUN"
"$PY" -m pytest -q tests/test_d{22_online_evidence,23_static_ablation,24_polarity_fusion,25_causal_gaussian,26_angular,27_volume,28_velocity,29_gaussian,30_ridge,31_global,32_initial,33_model,34_competition}.py tests/test_ret_{pa_time_count,pa_time_overlap,pa_time_loss,pa_time_model,minimal_fuzzy,track_output,region_relationships,velocity_affinity,direct_fuzzy,fuzzy_connectivity,local_motion,region_connectivity}.py tests/test_d{10_motion_masks,9_outward_ridges,8_evidence_volume,7_sequential_gaussian,6h_height_gaussian,6_angular_tracker,5_angular_profile_fitting}.py | tee "$P/regression_after.log"
"$PY" -m experiments.ret_tracking.d34_summary seal --run-id "$RUN"
(cd "$P" && sha256sum -c --quiet artifacts.sha256)
```

```bash
P=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d34_ridge_competition/v01
open_wsl() { explorer.exe "$(wslpath -w "$1")"; }
for day in 20101212 20240503 20240510; do
  for topic in ownership gaussian_rd competition persistent_model residual_ownership; do
    open_wsl "$P/$day/animations/$topic/tracking.gif"
    open_wsl "$P/$day/animations/$topic/tracking.zip"
  done
  open_wsl "$P/$day/figures"
done
for kind in competition residual overlap; do
  open_wsl "$P/20101212/figures/Pair037_${kind}.png"
done
open_wsl "$P/20101212/figures/Pair038_competition.png"
open_wsl "$P/20240503/figures/Pair112_competition.png"
open_wsl "$P/20240510/figures/Pair113_competition.png"
open_wsl "$P/d33_baseline_audit/Pair037_D32_T3_patch_residuals.csv"
```
