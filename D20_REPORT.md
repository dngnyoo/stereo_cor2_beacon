# RET-D20 | Overlap-regularized Gaussian fitting

## 보존과 범위

D19 artifact SHA-256 1,400개와 회귀 테스트 56개를 재검증했다. D19 source, report, configuration과 manifest는 로컬 checkpoint `dc3037178906540e132212241dc6a2bb78ec7221`, annotated tag `ret-d19-verified`에 보존했다. Protected main은 `91dc8df242f4e88c6c114acc287bc9d399324477`이며 canonical renderer 두 파일의 SHA-256이 일치했다. GitHub push는 없었다.

세 날짜의 D8 v02 원본에서 PA–Time sum/max와 valid radial support를 재계산한 축 reduction으로 원본 projection과 정확히 대조했다. D18 observation segmentation이 일치했다. D18 M1/M2, 원본 evidence와 valid support, circular PA, elapsed UTC, D19 bounds와 D2-I patch scoring을 유지했다. 각 K에서 보존된 D19 L0 parameters로 기존 objective, reconstruction과 P04 ownership을 복원해 **정확한 adapter parity**를 확인한 뒤 D20을 최적화했다. RET와 detection은 재실행하지 않았다. 첫 M1 Max parity 검사에서는 float32 zero-model 에너지의 합산 오차가 드러났다. 값을 변경하지 않고 D19와 같은 float64 합산으로 맞춘 뒤 exact reconstruction·owner 및 엄격한 objective parity를 확인했다.

Primary는 세 날짜의 모든 accepted segment, M1 Sum, K=0–8, λ=0 / .0001 / .0003 / .001 / .003 / .01 / .03 / .1 / .3 / 1의 두 penalty path다. λ=0은 shared reconstruction control이다. Secondary M1 Max와 M2 Sum도 전 날짜·segment·K를 처리하되 계산량을 줄이기 위해 λ=0/.003/.03/.3으로 제한했다. 생략한 secondary λ는 .0001/.0003/.001/.01/.1/1이며 M2 Max 조합은 실행하지 않았다. 이 grid는 낮음·중간·높음 영역을 로그 간격으로 비교하는 민감도 설계다. L1, square-root, log는 D19 archive에서 비교했다.

## 목적함수와 최적화

`R = Σ_valid(Y − ΣG)^2 / Σ_valid Y^2`를 사용했다. 세 비교는 R 단독(A), `R + λ Σ_(i<j) Σ_valid min(G_i,G_j)/Σ_valid Y`(B), `R + λ Σ_(i<j) cosine_valid(G_i,G_j)`(C)다. 모든 항이 원래 valid 영역에 걸쳐 있고 관측 0도 포함된다. 빈 evidence의 reconstruction loss는 0이며 zero model을 유지할 수 있다. P_min은 동일 evidence의 여러 pair에 중복 비용을 부과할 수 있다. P_cos는 pair당 0–1이며 전체 합이 1을 넘을 수 있다. 두 penalty의 같은 λ는 같은 제약 강도가 아니다.

D19와 동일한 nested feasible-search 방식에 penalty를 추가했다. 이전 K의 zero-amplitude embedding, residual 최대값에서 시작한 추가 성분, 동일 K의 기존 D19 L0, 직전 λ의 동일 K를 후보로 넣었다. L-BFGS-B의 analytic gradient와 후보당 110 iteration 상한을 모든 비교에 사용했다. 초기점과 최적화 종료점을 exact objective로 다시 평가해 보존했다. 기존 K embedding은 항상 후보이므로 K가 커질 때 J의 증가는 허용하지 않는다. R 단독의 monotonicity는 regularized fit에 요구하지 않았다. λ=0의 zero-control은 min/cos에서 동일한 최적화 결과를 공유한다. A에서 D19보다 개선된 경우에는 regularization 효과와 분리했다.

P_min은 exact minimum의 선택적 미분과 tie에서 양쪽 1/2 subgradient를 사용했다. 대표 K4에서 λ .003/.03/.3의 exact 재시작과 상대 단위 ε=1e−6/1e−5의 smooth-min 재시작을 비교했다. Smooth 식은 `(hypot(Gi+Gj,ε)−hypot(Gi−Gj,ε))/2`이며 비교는 모두 exact J로 재평가했다. 세 λ에서 exact 재시작과 smooth 검증의 exact J 차이는 2e−12 이하였다. 이 검사는 해당 K4에서 kink 처리의 민감도를 확인한 것이다. 다른 시작점의 수렴 또는 전역 최적을 보장하지 않는다.

P_cos에서는 양수 amplitude의 shape cost가 amplitude와 무관하고 exact-zero norm에서 cost가 0이다. Analytic shape gradient의 amplitude 항을 active 부분에서 0으로 놓고, 시작의 exact-zero slot은 고정했다. Residual 초기화가 새 성분을 활성화하며 최적화 뒤 exact-zero removal 후보도 명시적으로 평가했다. 별도의 amplitude cutoff를 추가하지 않았다. 양수 amplitude를 1e−90으로 축소한 겹치는 두 shape의 cosine은 1, 0으로 만들면 0임을 테스트했다. 따라서 매우 작은 양수 성분과 비활성 성분은 solver가 서로 다른 상태로 취급한다.

Solver success, iteration, function evaluation, gradient norm과 original-domain objective는 각 후보에서 기록했다. `optimizer.csv`의 `embedded`는 해당 시작점을 최적화한 후보일 수 있다. **이전 K parameters와 exact-zero slot을 그대로 유지한 fallback**은 별도 exact equality 검증으로 식별한다. Solver success는 feasible retention의 보증과 구분했다. 최적화 종료 후 `J_K + αK`의 정확한 lower envelope를 계산하고 파라미터를 재적합하지 않았다.

## 2010년 대표 구간

Pairs 033–049를 포함하는 segment의 M1 Sum 결과다. Pair 036의 reference outer/trailing/lower-PA는 102/34/35개이며, isolated P04 3개는 별도 진단 그룹이다. 표의 ownership 열은 outer를 가장 많이 소유한 단일 주 ID가 각 reference에서 소유한 수다.

| Penalty | λ | K | Active | R | P | J | Pair 036 outer/trailing/lower | Pair 049 PA 200–220° 재구성 |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| Control | 0 | 3 | 3 | .0646 | — | .0646 | 101 / 34 / 3 | 약 0 |
| Control | 0 | 4 | 4 | .0524 | — | .0524 | 101 / 34 / 3 | 779.7 |
| Control | 0 | 5 | 5 | .0429 | — | .0429 | 62 / 29 / 0 | 677.8 |
| Control | 0 | 8 | 8 | .0356 | — | .0356 | 67 / 32 / 0 | 786.2 |
| P_min | .3 | 5 | 5 | .0475 | .0400 | .0595 | 101 / 34 / 3 | 779.7 |
| P_min | .3 | 8 | 5 | .0475 | .0400 | .0595 | 101 / 34 / 3 | 783.8 |
| P_cos | .1 | 5 | 4 | .0544 | .0747 | .0619 | 101 / 34 / 3 | 775.6 |
| P_cos | .1 | 8 | 4 | .0544 | .0747 | .0619 | 101 / 34 / 3 | 775.6 |
| P_cos | 1 | 5 | 4 | .0739 | .0198 | .0937 | 101 / 34 / 1 | 777.1 |

Pair 049 observed sum은 **775.94**다. D19 L0 K4의 **603.36**이 λ=0 control에서 **779.7**로 개선됐으므로, 해당 약대역 재구성을 overlap penalty의 공으로 돌릴 수 없다. 두 penalty에서 K3는 표의 조건에서 그 대역을 놓치고 낮은 PA를 여러 성분이 소유하는 문제가 남았다. 높은 λ에서 K5–8의 주 구조 분할이 줄었다. 다만 P_min λ=.3 K5에는 PA 120°에 폭 2.98°인 작은 성분이 추가됐다. P_cos λ=.1 K5의 다섯 번째 slot은 정확히 0이었다. P_cos를 .1에서 1로 높이면 주 성분의 PA 중심은 109.61°에서 110.55°, σ는 22.29°에서 20.47°로 변했고 낮은 PA 성분 하나는 6.43°에서 4.98°로 좁아졌다.

Pair 036에서 P_min .3 K5의 isolated P04 배정은 0/3, P_cos .1 K5는 1/3이었다. 두 설정 모두 전체 164/175개를 배정했고, Pair 034는 두 설정 모두 90/95였다. P_cos 1 K5의 Pair 034는 89/95였고 Pair 040은 P_cos .1의 97/105에서 75/105로 감소했다. P_min .3 K5의 Pairs 038/040/042/044/049 전체 배정은 110/100/118/189/100, P_cos .1 K5는 110/97/121/191/100이었다. Pair 036의 lower 구조는 두 설정에서 세 양수 owner에 걸쳐 있었다. Table의 대표 ID와 patch-level conservation은 물리적 identity accuracy를 뜻하지 않는다.

K4가 lower envelope에 있는 α 구간은 control에서 약 [.00944,.01220], P_min .3에서 [.00271,.01222], P_cos .1에서 [4.14e−9,.01229]였다. P_cos .1에서 K5는 약 [3.43e−9,4.14e−9]에만 들어갔고 실제 active count는 4였다. Active count와 requested-slot penalty는 구별해야 한다.

## 합성 대조와 실패 사례

K2에서 truth cosine이 0.563인 PA 24° separation 사례는 λ=0에서 두 active 성분으로 적합했다. P_min 또는 P_cos의 λ=.3에서는 active 성분이 하나로 줄었고, 같은 성분이 secondary 92.8%와 primary 93.3%를 모두 가져갔다. 낮은 overlap은 이 경우 독립 구조가 합쳐진 결과다. λ=.03 P_cos는 두 active 성분을 유지했지만 secondary capture가 70.9%에서 54.8%로 감소했다. PA 96° separation에서는 λ=1에도 두 성분이 남았고 secondary capture가 약 96%였다. 같은 PA의 순차 사건에서는 λ=1에도 두 성분이 남았지만 capture는 낮아졌다. 내부 substructure와 2% 약신호를 함께 넣은 K2 합성에서는 높은 λ가 약신호를 분리하지 못하고 한 성분으로 축소했다. 동일 PA–Time projection의 동시 radial events는 두 penalty 모두로 식별할 수 없다.

## D19 incremental renderer 교정

저장 `residual[k]`가 original projection − reconstruction과 elementwise 일치했다. 대표 panel마다 finite 데이터는 **7,200 cells**였다. D19는 `pcolormesh`에 Matplotlib의 숫자 날짜를 전달하고 scatter에는 Pandas `Timestamp`를 넘겼다. 실제 재현에서 scatter 뒤 xlim이 약 10시간에서 약 1,606일로 넓어져 heatmap이 거의 한 줄이 되고 날짜 tick이 1월 1일에 맞춰졌다. D20 교정은 scatter에 같은 numeric date를 사용하고 x/y limits를 되돌린다. 완전한 previous-K residual을 읽고, mesh array 및 표시 범위가 원본과 일치하는지 검사했다. D19 원래 수치와 그림은 그대로 보존했다.

## 재현 및 WSL 검토

결과는 `experiments/ret_tracking/results/ret_d20_overlap_regularization/v01/`에 있다. 경로 `<DATE>/<projection>/<model>/segment_<ID>/<min|cos>/<lambda>/`에는 K=0–8 전체의 objective, optimizer, Gaussian parameters, pairwise intersection/cosine/soft IoU, α-path와 patch tables가 있다. `fit.npz`의 `weights[k,component,t,PA]`와 residual fraction을 원래 D8 V에 곱하면 각 radial evidence allocation을 복원한다. `Pair036_summary.csv`에는 주 ID, 두 reference의 소유 수, 낮은 PA 흡수와 별도 owner 수, 미배정 수, isolated patch 배정을 정리했다. 대표 애니메이션은 M1 Sum의 P_min .3 K5, P_cos .1 K5를 시각 대조용으로 사용한다. 모든 PA–Time 애니메이션 배경은 retrospective다.

```bash
cd /home/aababc/stereo_cor2_ret
export PYTHONPATH="$PWD:/home/aababc/stereo_cor2_clean"
export MPLBACKEND=Agg MPLCONFIGDIR=/tmp/ret-d20-mpl OPENBLAS_NUM_THREADS=1
export NUMBA_CACHE_DIR=/tmp/ret-d17-numba
PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
run() { "$PY" -m experiments.ret_tracking.run_d20_overlap --run-id repro01 "$@"; }
run setup
run focus
run synthetic
run minimum_check
for DAY in 20101212 20240503 20240510; do
  run day --date "$DAY" --projection sum --model M1
  run day --date "$DAY" --projection max --model M1
  run day --date "$DAY" --projection sum --model M2
  run render --date "$DAY" --penalty min --lam .3 --k 5
  run render --date "$DAY" --penalty cos --lam .1 --k 5
done
run figures
"$PY" -m pytest -q \
  tests/test_ret_{pa_time_overlap,pa_time_loss,pa_time_model,minimal_fuzzy,track_output,region_relationships,velocity_affinity,direct_fuzzy,fuzzy_connectivity,local_motion,region_connectivity}.py \
  tests/test_d{10_motion_masks,9_outward_ridges,8_evidence_volume,7_sequential_gaussian,6h_height_gaussian,6_angular_tracker,5_angular_profile_fitting}.py \
  > experiments/ret_tracking/results/ret_d20_overlap_regularization/repro01/regression.log
"$PY" -m experiments.ret_tracking.verify_d20_overlap --run-id repro01
run assemble
```

```bash
OUT=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d20_overlap_regularization/v01
open_wsl() { explorer.exe "$(wslpath -w "$1")"; }
for P in min cos; do
  for FIG in regularization_path K3_components K4_components residuals \
             objective_decomposition Pair036_ownership tradeoff; do
    open_wsl "$OUT/diagnostics/${P}_${FIG}.png"
  done
done
for L in L0 L1 L2 L3; do
  open_wsl "$OUT/diagnostics/D19_${L}_incremental_corrected.png"
done
open_wsl "$OUT/synthetic/overlap_separation.png"
open_wsl "$OUT/Pair036_summary.csv"
for DAY in 20101212 20240503 20240510; do
  for NAME in min_0.3_K5 cos_0.1_K5; do
    for F in tracking.gif tracking.zip; do
      open_wsl "$OUT/$DAY/sum/M1/renders/$NAME/$F"
    done
  done
done
(cd "$OUT" && sha256sum -c --quiet artifacts.sha256)
```

## 전체 날짜 검토

아래는 M1 Sum K5에서 실제 배정된 target-day P04 instances다. 괄호는 warm-up을 포함한 전체 segment의 active Gaussian 수 합이며 물리 사건 수와 다르다.

| 날짜 | 검출 P04 | λ=0 control | P_min .3 | P_cos .1 |
|---|---:|---:|---:|---:|
| 20101212 | 4,697 | 3,859 (35) | 3,793 (31) | 3,790 (25) |
| 20240503 | 10,209 | 5,368 (9) | 4,078 (8) | 4,942 (8) |
| 20240510 | 7,960 | 7,322 (15) | 7,008 (14) | 6,627 (12) |

두 penalty는 이 예시에서 소유 patch를 줄였고, 감소 크기는 날짜별로 달랐다. P_cos는 2010년 추가 slot의 활성화를 특히 많이 억제했다. 2024-05-03의 P_min 배정 감소 1,290개와 2024-05-10의 P_cos 감소 695개를 물리적으로 잘못된 patch 제거량으로 해석하지 않았다. 2010년의 개선은 reference footprint를 같은 모델이 더 많이 소유했다는 진단이며, 겹치는 독립 synthetic 구조에서는 같은 제약이 두 성분을 한 성분으로 합쳤다. 최종 λ, α, K는 미선정 상태로 유지했다.

실행 시간은 Focus 86.70초, 합성 44.78초였다. 날짜별 M1 Sum 전체는 308.77/479.78/667.11초였고 M1 Max는 160.20/214.65/229.36초, M2 Sum은 154.45/204.69/262.66초였다. 이 값은 각 병렬 process의 단계별 wall time이므로 합산 실행 경과와 다르다. Fit process의 최대 RSS는 404.6 MiB, 정적 진단 렌더까지 포함한 최대 RSS는 742.4 MiB였다. 3개 날짜의 개별 대표 GIF 내보내기는 약 7–14초였다. 애니메이션의 작은 PA–Time 패널에서 끝쪽 UTC tick 일부가 잘릴 수 있다. 현재 Pair와 UTC는 상단에 전체 표기했고 정적 그림에는 축 전체를 제공했다.

회귀 테스트 **61개**가 통과했다(4.69초). Stage C **432개**, Focus **20개**의 K=0–8 curve에서 retained J의 비증가성과 R+λP 분해를 확인했다. 모든 3,616개 K≥1 유지 결과 중 solver success는 **1,705개**, 이전 parameters와 zero slot을 정확히 보존한 fallback은 **21개**였다. 저장 fractions의 비음수와 합 1, K0 및 검출 밖 patch 무배정, UTC 일치도 확인했다. GIF 6개, PNG 678개, PNG ZIP CRC 및 전체 artifact SHA-256 **5,300개**가 일치했다.
