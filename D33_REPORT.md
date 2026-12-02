# RET-D33 | Persistent Motion Model Tracking with Gaussian-Constrained Updates

## 연구 결론

**마지막으로 연결된 Gaussian의 ±1σ 범위는 2010-12-12 Pair 038에서 기존 ID가 낮은 PA 구조로 넘어가는 것을 막았다. 반면 원래 CME의 연속 관측이나 patch 소유권은 복구하지 못했다.** Pair 037에서 두 개의 Gaussian이 기존 모델을 지지해 보수적 충돌 처리로 둘 다 미배정됐다. Pair 038에서 P4-1σ는 Pair 036의 anchor를 유지했고, 회복되지 않은 원래 ID는 종료됐다. 이후 낮은 PA 객체는 독립 ridge의 증인으로 새 ID를 얻었다. 제약 없는 P2/P3와 ±2σ는 기존 ID를 낮은 PA로 이동시켰다. 누적 support만으로 그 이동을 막을 수 없었다.

**P4-1σ를 precision-oriented 연구 비교점으로 남긴다.** P1은 고정 기준으로 의미가 있지만 실제 연속성을 더 많이 잃었다. P4-1σ는 잘못된 과거 ID 상속에 대한 보호와 검색량 감소를 보였으나, track fragmentation과 stationary alias가 남았다. 실제 CME identity ground truth가 없어 운영 적용은 보류한다.

## 보존과 고정 입력

RET worktree는 /home/aababc/stereo_cor2_ret, branch는 experiment/ret이다. 시작 HEAD 및 ret-d31-verified는 27d2fb7bb14d14880ba0be977ce9802b1279c6cc였다. D32 v01의 artifact 710개, source manifest, causal check 54건, regression 137개를 확인했다. D32를 로컬 commit e0a8dae8ce9855251a9e8ce6723ce95bcfffd5df 및 annotated tag ret-d32-verified로 보존했다. Protected main HEAD 91dc8df242f4e88c6c114acc287bc9d399324477과 canonical renderer hash를 확인했다. D33 변경은 비커밋 상태이며 원격 push는 수행하지 않았다.

주 입력 B2/F3-100은 D32 저장 Gaussian과 원래 O2로 복원했다. B0/F3-100과 B2/F3-200의 robustness 비교는 P0, P1, P4-1σ만 수행했다. 실제 339개 관측과 off-date history를 사용했다. RET, Gaussian, RD/Science/Beacon 선택, Positive-only, D32 initial splice, Maximum Static, 75분 cutoff, QC 및 원래 P04를 그대로 유지했다. 실측 Gaussian을 refit하지 않았다. Synthetic RD는 기존 RET/Gaussian 방식을 재사용해 계산했다.

## D32 audit와 Pair 037–038의 실제 분기

- **Pair 035–036:** 원본 B2/F3-100/M4는 T3을 PA109°, 460 km/s로 확인했다. Pair 036은 Pairs 033/0·034/0·035/0·036/0의 증인을 사용하고 139개 scientific P04를 배정했다.
- **Pair 037:** archived log에는 component 0이 T3에 연결돼 있다. Track association failure라는 가정은 실제 로그와 맞지 않는다. PA109°, 480 km/s, current radius 69.235 px 궤적의 S2 평균은 .05907이었고, current component score .0301 및 corridor raw 143.21이 적격이었다. 원래 157개 P04 중 154개에서는 effective residual이 승리했고 3개는 zero-evidence라 **scientific 0개**였다. 다른 component 1/2의 5-UTC trajectories(PA124°/400 및 PA58°/200)는 지지 수가 충분했지만, 더 높은 순위의 T3가 같은 과거 객체를 먼저 점유해 exclusive_conflict였다. Pending 151개는 과학 patch로 집계하지 않았다.
- **Pair 038:** component 1에 선택된 궤적은 PA62°, 160 km/s, 48.130 px이다. 직전 PA109° 모델을 같은 UTC에 전파한 79.373 px 대비 **−31.243 px**, PA **−47°**, 속도 **−320 km/s**였다. Pairs 033–036의 T3 객체를 사용하면서 직전 037/0을 버리고 당시 pending이었던 037/2를 사용했다. D31은 역사적 membership에서 하나의 active ID를 찾으면 이를 상속한다. 직전 궤적의 support, angular continuity 및 velocity continuity는 상속 조건에 없었다. 현 component 0의 PA164° 후보는 지지 UTC가 두 개뿐이어서 pending이었다.
- 한 broad Gaussian을 반복해서 쓰는 상이한 ridge가 있었음을 실제 membership으로 확인했다. 이는 suspected identity switch다. 해당 성분들이 서로 다른 물리 CME라는 independent label은 없다. Audit의 모든 후보, 중복 수, per-object CPA/σ, absolute/normalized support 및 patch 상태는 d32_baseline_audit/ 아래에 있다.

## 구현

Model은 (ridge PA, native reference radius, physical velocity km/s, reference UTC ns)로 저장했다. 비교는 같은 실제 UTC에서 전파한 radius 및 shared witness별 최대 radial discrepancy를 사용한다. R☉는 날짜별 8.163 / 8.5192 / 8.5250 px이고 radial grid step은 1.005 px다.

| 방법 | continuation 방식 | refinement PA |
|---|---|---|
| P0 | 원본 D32 M4 global rediscovery | native 전체 |
| P1 | 최초 확인 모델 고정 | 새 모델 없음 |
| P2 | 현재 객체와 전체 accepted history가 모두 지지하는 line | native 전체 |
| P3 | 현재 객체와 최근 6시간 accepted history가 모두 지지하는 line | native 전체 |
| P4 | P2와 같은 누적 witness | 마지막 성공 Gaussian CPA ± kσ |
| P5 | P3와 같은 최근 witness | 마지막 성공 Gaussian CPA ± kσ |

P4/P5 k=0.5, 1, 2를 모두 실행했다. 허용 domain은 circular native PA bins다. kσ≥180°면 전체 circle이다. Angular σ는 물리 오차나 radial/velocity tolerance로 쓰지 않는다. 기존 모델이 새 domain 밖이어도 unchanged 후보로 독립 평가한다. 성공적으로 할당된 뒤에만 anchor를 바꾸고, unsupported/conflict에서는 이전 anchor와 model을 보관한다. 이력에 최초 및 마지막 확인 Gaussian, accepted memberships, model reference 버전과 expiry를 보존한다.

D31 M4와 동일한 circular σ18° angular support, ±2 native radial corridor, angular-conditioned mass ≥ 원래 Q의 .10, nominal corridor mean ≥ .025를 적용했다. Invalid 또는 FOV 밖은 nominal 분모에 남는다. P2–P5는 같은 증인 집합에서 old model과 새 line의 score를 비교한다. Native reference radius와 양의 20–2000 km/s grid에서 모든 증인 적격을 요구하고, 최초·현재 간 최소 한 radial bin 이동을 유지한다. Admit된 후보의 평균 S2를 최대화하고, old가 적격이면 1e−12보다 크게 개선된 경우에만 갱신한다. Continuity는 이전에 실제 확인된 동일 Gaussian 집합을 보존하는 조건으로 구현했다. 별도 old-current 필수 gate나 고정 속도 차 제한은 적용하지 않았다. 이전 모델이 current에서 실패해도 모든 retained witness를 다시 설명하면 P2–P5에서 갱신 가능하다. 이것이 broad history에서 이동을 허용할 수 있는 이유다.

각 frame에서 기존 track/object edge를 평가하고 다중 claim은 보수적으로 abstain한다. Unsupported track은 75분 expiry까지 유지하되 predicted P04를 publish하지 않는다. 새 후보 discovery에는 기존 full D31 native 360×101×100 grid와 distinct 3 UTC를 사용한다. 생성한 line이 이미 확인된 객체를 재사용하거나 해결되지 않은 current conflict에 해당하면 새 ID 생성에서 제외한다. 동시 기존 트랙이나 여러 Gaussians를 강제로 병합하지 않는다. 모든 birth membership 조합을 재검색하지 않고 D31에서 각 시점의 대표 객체를 고른 상태를 재사용하므로, 이미 예약된 대표 객체가 대안 birth를 가리는 경우는 남는다.

Confirmed Q 전체로 P04를 할당했다. Front/trailing corridor로 공간 evidence를 잘라내지 않았다. Pending은 diagnostic만 유지하고 scientific 우선순위를 적용했다. Online mask는 매 시각 저장하고 delayed event-history mask에서만 과거 증인을 복원했다.

## 직접 비교

표의 형식은 target-day **birth / continuation / scientific P04 patch-frame**이다. 20240510은 valid target 31개를 집계했다.

| 방법 | 20101212 | 20240503 | 20240510 |
|---|---|---|---|
| P0 | 5/30/1,841 | 6/19/1,966 | 8/43/2,651 |
| P1 | 10/11/1,170 | 10/5/1,043 | 16/19/2,040 |
| P2 | 8/19/1,452 | 8/7/1,275 | 11/28/2,476 |
| P3 | 7/20/1,435 | 8/7/1,275 | 11/28/2,476 |
| P4-0.5 | 8/19/1,239 | 9/6/1,057 | 11/27/2,342 |
| P4-1 | 8/19/1,239 | 9/9/1,343 | 11/27/2,342 |
| P4-2 | 8/20/1,452 | 9/5/1,263 | 11/27/2,342 |
| P5-0.5 | 8/19/1,239 | 9/6/1,057 | 11/27/2,342 |
| P5-1 | 8/19/1,239 | 9/9/1,343 | 11/27/2,342 |
| P5-2 | 7/21/1,509 | 9/5/1,263 | 11/27/2,342 |

### 주 CME의 실제 연속성

모든 방법이 Pairs 033–035의 appearance 지지로 Pair 035에 109°/460 km/s를 확인했다. Pair 036에 139개 scientific P04, reference outer 101/102, trailing 34/34, lower 4/35, isolated 0/3을 유지했다. 고정 모델 P1에서는 Pair 037의 현재 slot 0·1이 각각 .028975/.026032로 기준 이상이어서 둘 다 conflict였다. P4-1σ도 slot 0·1의 허용 line이 있어 동일하게 abstain했다. 037에서 anchor를 갱신하지 않았다.

Pair 038의 P4-1σ anchor는 Pair 036 Gaussian CPA110.706°, σ22.401°이고 45개 native PA bin을 허용했다. 이전 모델에서 slot 0은 S2=.02073, slot 1은 .000052이면서 angular-coverage gate에서 탈락했다. ±0.5σ(22 bins)와 ±1σ에서는 전체 witness를 보존하는 적격 line이 없었다. P2/P3는 모두 61°/200 km/s로 바꾸고 같은 시각 radius를 27.47 px 줄여 기존 ID를 넘겼다. P4-2σ(90 bins)에는 66°/220 km/s line이 남아 radius가 26.47 px 줄었다. Group ID 보존만으로 identity를 검증할 수 없는 사례다.

P4-1σ 최초 ID는 마지막 실제 소유 Pair 036 이후 037–038을 unsupported로 지나 Pair 039에서 만료됐다. 새 13°/180 km/s ID가 Pair 038의 낮은 PA 구조를 별도로 확인했다. 따라서 Pair 038의 전체 39개 scientific patch 수가 P0와 같아도 **이전 물리 CME가 회복된 것으로 볼 수 없다.** Pair 039에 그 새 ID는 lower-PA reference 41개, outer 1개, trailing 0개를 얻었다. Pair 043–044에서 P4-1σ의 scientific P04는 0이었고 P0에는 127/162개가 있었다. 엄격한 identity constraint의 실제 coverage 비용이다.

### 추가 관측과 robustness

- 20101212 Pairs 047–049의 PA200–220° 약성분은 전반적으로 짧은 witness 상태에 머물렀다. P4-1σ가 Pair 049의 다른 confirmed ID를 예전 ID로 바꾸어 해당 성분을 보존했다는 증거는 없다. 053–055 초기 appearance에서는 P0/P1/P2/P4-1σ가 Pair 055에 149°/380 km/s로 확인, 056에서 이어갔다.
- 20240503 Pair 112의 fixed B2/F3 후보는 P0/P1/P2/P4-1σ에서 미확인이다. Pair 120 초기 appearance도 주요 비교의 해당 관측 및 바로 뒤 공통 관측에서 확인되지 않았다. 이는 독립 noise truth 검증이 아니다.
- 20240510 Pair 113의 강한 Gaussian은 P0/P1/P2/P4-1σ에서 305°/480 km/s로 확인하고 114까지 유지했다. P0만 Pair 114에서 500 km/s로 재추정했다. 115에 해당 ID가 이어지지 않았다. 120 이후 여러 신규 ridge가 기존 discovery로 확인됐고 P4-1σ의 122 및 123의 별도 candidate birth가 보존됐다.
- P4-1σ scientific P04는 B0-100에서 날짜순 1,476/1,343/2,248, B2-200에서 1,184/902/2,374였다. 주 입력에서는 1,239/1,343/2,342다. 초기 input 변경은 전체 coverage를 한 방향으로 바꾸지 않았다. 조건별 exact P0 parity가 보존됐다.

## Drift, synthetic, stationary alias

Full-series max angular drift는 P2/P3 모두 날짜순 51°/72°/51°였다. P4-1σ와 P5-1σ는 모두 33°/30°/52°였다. Cumulative나 local σ domain은 절대 drift cap이 아니다. Recent history로 바꿔도 이 세 날짜에서는 max drift가 커진 증거가 없었으나 일부 mode의 update 수와 coverage는 달랐다. P4-1σ에서 과거 accepted ridge가 새 domain 밖인 track-frame은 22/76/111회였고 unchanged model을 후보로 남겼다. Unsupported 이후 association 회복은 full-series P4-1σ 3/2/6회, P1 1/0/2회였다. 해당 count는 truth continuity가 아닌 동일 내부 ID의 회복이다.

28개 ideal fixture에서 truth event 33개 중 전 방법이 32개를 확인하고 공통으로 빠른 FOV exit 1개를 놓쳤다. P0는 abrupt-unrelated 및 same-PA/different-radial에서 각각 incorrect merge 1개를 만들었다. P1–P5에는 두 merge가 없었다. ID fragmentation 초과는 P0 1, P1 3, P2–P5 2였다. 각 주 방법에 stationary false confirmation 1개가 있었다. Synthetic RD 6종에서는 **B2/F3-100**을 그대로 적용했고 실제 RET/F3를 통과한 truth 5개를 비교한 P0/P1/P2/P4-1/P5-1 및 별도 null 시험 모두 확인했다. 본 비교에서 wrong/merge/fragment는 0이었다. 이 fixture는 생성 RD부터 수행한다.

별도 P1-null ablation은 같은 Gaussian 증인, 같은 angular corridor, 동일 valid-support와 nominal 분모에서 outward와 최적 stationary/inward를 비교했다. Ideal stationary alias의 outward .18530은 stationary .19362보다 .00832 낮았고 억제됐다. 60 km/s의 실제 outward fixture에서는 .18894 대 .12961(+.05933)로 유지됐다. 속도 최저값을 바꾸지 않았다. Null gate는 주 실측 P0–P5에 적용하지 않았다. 기존 RET의 temporal accumulation이 물리 방향을 항상 식별해 주는 것은 아니며 이 실험에서 별도의 current RD motion criterion은 적용하지 않았다.

## 계산 및 산출물

P2 native refinement의 실제 검사 line 합계는 날짜순 3.855M / 7.107M / 11.179M, P4-1σ는 1.107M / 2.113M / 3.673M였다. P4-0.5σ는 .547M / 1.083M / 1.940M, P4-2σ는 1.854M / 3.779M / 6.522M였다. 이 수는 적격 angular/current support 이후 native radius×velocity line 방문 수이며 전체 trajectory search 변경과 경쟁 결과를 함께 반영한다. Birth grid는 동일하게 3,636,000개 outward 좌표의 상한을 유지한다. D31 birth 쪽의 로그에는 적격 후보 수와 실제 projection을 남겼으며 pruned cell을 포함한 정확한 방문 수는 따로 계측하지 않았다.

| 날짜 | 전체 비교 및 replays s / RSS MiB | 공유 global median ms | P2 mode median/p95/max ms | P4-1σ mode median/p95/max ms |
|---|---|---:|---|---|
| 20101212 | 43.2 / 753 | 84.9 | 14.7/34.7/68.7 | 8.8/28.8/37.8 |
| 20240503 | 80.0 / 1137 | 69.0 | 4.1/34.9/94.9 | 0.3/30.1/42.1 |
| 20240510 | 127.6 / 1397 | 117.0 | 10.8/88.1/125.1 | 8.8/75.2/100.9 |

공유 birth search 및 witness transform은 mode별 시간에서 제외했다. Runtime summary에는 support, angular domain, refinement, assignment, scientific/pending patch와 각 median/p95/max가 따로 있다. Process-level RSS에는 replay 파일과 state가 포함된다. 위 결과를 연간 end-to-end 비용으로 외삽하지 않았다.

결과 root는 /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d33_persistent_motion_tracking/v01 이다. decisions.jsonl.gz는 accepted/rejected old·new model, actual supporting slots, common-UTC deltas 및 angular PA domain을 담는다. Focus에서는 PA별 best qualified refinement score와 birth native grid를 저장했다. model_history에는 confirmed Txxx별 CSV, ownership.npz에는 online/pending/delayed 배열이 분리 저장돼 있다. methods_summary.csv와 focused_update_details.csv는 비교표, model별 support, rejection을 요약한다.

P0는 모든 세 날짜 및 세 input에서 D32 ID, decision log, online/pending/delayed patch mask가 정확히 일치했다. 주 입력 main 세 날짜에서 P0/P1/P2/P4-1/P5-1의 **45개 causal 검사**가 통과했다. Prefix truncation, future evidence/UTC mutation, checkpoint suffix replay와 online ownership을 검증했다. Suffix의 delayed mapping도 일치했다. Other σ sensitivity에는 전체 independent replay를 수행하지 않았다. Snapshot은 신뢰할 수 있는 실험 pickle로 저장했다. 회귀는 **144개**가 통과했고 기존 Numba Python reference 경고 1건이 남았다.

시각화는 D32의 signed north-up RD, pending 0.40, confirmed 0.55, pending outline, 실제 Q의 solid/dashed contour를 재사용했다. Predicted trajectory는 radius–time 진단이고 과학 patch를 만들지 않는다. Anchor panel의 ray와 ±kσ domain은 각도 제약이며 CME 점유 영역으로 채우지 않았다. 프레임 시점의 모델 버전만 그렸다. Birth score projection과 persistent eligible-PA score는 실제 계산값이다. 3D birth visualization 전체를 별도 애니메이션으로 렌더링하지 않았으며 focused full grid를 공유한다.

날짜별 렌더링은 약 105/119/129초였다. 날짜별 5개 animation의 target-only frame 수는 각각 33/43/43개이며 20240510의 QC-excluded 12개를 포함했다. UTC 순서, Pair 순서, GIF frame count, ZIP CRC 및 원본 PNG bytes 일치를 검사했다.

## 재현 및 WSL 명령

Archive와 이 보고서의 source hash를 사용한다. 기존 v01을 보존하고 새 run ID를 선택한다.

```bash
cd /home/aababc/stereo_cor2_ret
PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
export PYTHONPATH="$PWD:/home/aababc/stereo_cor2_clean"
export OPENBLAS_NUM_THREADS=1 NUMBA_CACHE_DIR=/tmp/ret-d31-numba MPLCONFIGDIR=/tmp/ret-d29-mpl MPLBACKEND=Agg
RUN=repro01
P="$PWD/experiments/ret_tracking/results/ret_d33_persistent_motion_tracking/$RUN"
D32="$PWD/experiments/ret_tracking/results/ret_d32_initial_evidence_preservation/v01"
(cd "$D32" && sha256sum -c --quiet artifacts.sha256)
"$PY" -m experiments.ret_tracking.d33_inputs --run-id "$RUN"
for day in 20101212 20240503 20240510; do
  for cfg in B2-100 B0-100 B2-200; do
    "$PY" -m experiments.ret_tracking.run_d33 --run-id "$RUN" --date "$day" --input "$cfg"
  done
  "$PY" -m experiments.ret_tracking.d33_review --run-id "$RUN" --date "$day"
done
"$PY" -m experiments.ret_tracking.d33_synthetic --run-id "$RUN"
"$PY" -m experiments.ret_tracking.d33_summary summary --run-id "$RUN"
"$PY" -m pytest -q tests/test_d{22_online_evidence,23_static_ablation,24_polarity_fusion,25_causal_gaussian,26_angular,27_volume,28_velocity,29_gaussian,30_ridge,31_global,32_initial,33_model}.py tests/test_ret_{pa_time_count,pa_time_overlap,pa_time_loss,pa_time_model,minimal_fuzzy,track_output,region_relationships,velocity_affinity,direct_fuzzy,fuzzy_connectivity,local_motion,region_connectivity}.py tests/test_d{10_motion_masks,9_outward_ridges,8_evidence_volume,7_sequential_gaussian,6h_height_gaussian,6_angular_tracker,5_angular_profile_fitting}.py | tee "$P/regression_after.log"
"$PY" -m experiments.ret_tracking.d33_summary seal --run-id "$RUN"
(cd "$P" && sha256sum -c --quiet artifacts.sha256)
```

```bash
P=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d33_persistent_motion_tracking/v01
open_wsl() { explorer.exe "$(wslpath -w "$1")"; }
for day in 20101212 20240503 20240510; do
  for topic in ownership gaussian_rd persistent_model angular_constraint motion_history; do
    open_wsl "$P/$day/animations/$topic/tracking.gif"
    open_wsl "$P/$day/animations/$topic/tracking.zip"
  done
  open_wsl "$P/$day/figures"
done
for pair in 036 037 038; do
  open_wsl "$P/20101212/figures/Pair${pair}_dashboard.png"
  open_wsl "$P/20101212/figures/Pair${pair}_angular.png"
done
open_wsl "$P/20101212/figures/Pair038_search.png"
open_wsl "$P/20240503/figures/Pair112_dashboard.png"
open_wsl "$P/20240510/figures/Pair113_dashboard.png"
open_wsl "$P/d32_baseline_audit/association.csv"
```
