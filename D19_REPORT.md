# RET-D19 | Loss-driven Gaussian model selection

## 보존과 실험 범위

D18 v01의 SHA-256 1,658개를 검증하고 회귀 50개를 다시 통과했다. D18 source, configuration, report, manifest의 로컬 보존점은 `44fcf1b59f15e484a4238031fe75c7023a47789e`, annotated tag는 `ret-d18-verified`다. D17과 raw projection checkpoint를 그대로 유지했다. Protected main HEAD는 `91dc8df242f4e88c6c114acc287bc9d399324477`이며 canonical renderer 두 파일의 hash가 일치했다. GitHub push는 없었다.

D8을 radial reduction하여 sum, max, valid counts를 원래 projection과 수치상 정확히 대조했다. QC, unavailable 및 실제 UTC gap의 D18 segmentation을 다시 계산해 보존 table과 일치시켰다. D18 M1/M2, circular PA, 시간 단위·폭·중심 bounds, 원본 magnitude 및 관측 0을 유지했다. M3는 D18 archive에 남겼다. RET와 P04는 재계산하지 않았다. 모든 fit은 retrospective이며 동일 segment의 valid support 전체를 사용했다.

## Loss, 최적화와 모델 수

L0는 ordinary SSE, L1은 exact absolute error, L2는 square-root squared error, L3는 log1p squared error다. L2/L3는 개별 Gaussian을 더한 값에 변환을 적용했다. L1 최적화에는 평활 근사를 쓰지 않고 L-BFGS-B에 subgradient를 전달했다. 정확히 0인 residual의 subgradient는 0으로 잡았다. L2에서는 objective에 floor를 넣지 않았다. 부동소수점 underflow에서만 미분 분모를 float64 최솟값의 제곱근으로 제한했다. solver conditioning은 하나의 amplitude 배율과 zero-model loss 분모이며 raw objective를 보고한다.

K=0–8에서 각 segment, projection, 모델, loss를 독립 실행하고, K+1 후보에 기존 K solution과 정확히 0인 amplitude 한 개를 포함했다. Raw residual 최고점, loss-domain residual 최고점, 고정 seed로 뽑은 대체 residual maximum에서 joint optimization을 재시작했다. 동일 시작점은 최적화 실행을 공유했다. L0의 K=1–4에는 D18의 세 독립 시작에서 얻은 최종 parameters도 추가 시작으로 제공했다. 시작점의 local maxima는 최적화 초기화 전용이다. K+1의 objective가 더 작지 않으면 embedded solution을 보존했다. Nonzero count는 solver 결과가 strict positive amplitude인 성분 수이며 physical event 수가 아니다. Iteration 한도는 full fit 145, held-out fit 80이다. Gradient norm은 conditioning된 raw analytic gradient의 무한 노름이다. Bound-active 또는 L1 kink에서 최적성 증명으로 해석하지 않는다. Lost stationarity나 한도 종료는 성공으로 표시하지 않았다.

S0는 전체 loss curve, S1은 `normalized loss + λK`의 정확한 lower envelope다. λ=0의 tie나 길이 0인 구간도 CSV에 남긴다. S2의 L0 AIC/BIC는 독립·동분산 Gaussian residual, 평균 모델의 파라미터 전부와 추정 variance 하나를 가정했다. 0 SSE 등 로그가 정의되지 않는 영역은 결측이다. 상관이 있는 RET에서는 nominal observation count의 AIC/BIC를 탐색 진단으로만 사용했다. Held-out은 PA 8-bin stride, PA 96–111° 연속 블록, 각 4-frame 이상 segment 내부의 연속 시간 블록이며, 각 제외 조건마다 training cells만 사용해 초기화부터 다시 적합했다. Temporal block은 내부 구간의 보간 진단이며 forecasting 평가와 다르다.

## Ownership과 시각화

O2는 원래 단위의 `G_k/max(Y,ΣG)`를 원래 radial evidence에 곱한다. 관측 0이나 unavailable 위치에는 evidence를 만들지 않고 residual을 유지했다. Max에서 얻은 fraction도 원래 radial volume에 적용하는 proportional ownership이다. 각 K별 factorized 3D fractions, unassigned residual과 detected P04 owner를 저장했다. D2-I bilinear footprint의 좌표와 가중치를 미리 저장하고 P04에서만 계산했다. D18 full-raster sampler와 점수 및 owner parity를 테스트했다. Recovery, tracking gates, post-hoc grouping은 적용하지 않았다.

대표 시각화는 고정 비교용 M1 sum K3 L0와 K4 L3이다. 각 날짜마다 두 설정의 전체 GIF 및 PNG ZIP을 생성한다. D18 O2 K3와 UTC 동기화했고, Pair 036 matrix는 4 loss × 8 K를 모두 보여 준다. Sum/max 비교에서 projection별 raw와 reconstruction은 0부터 공동 최댓값까지 동일 scale, signed residual은 대칭 zero-centered diverging scale, positive residual은 별도의 sequential panel이다. 이 그림으로 D18의 색 스케일 문제를 교정했으며 이전 파일을 그대로 유지했다.

## 2010-12-12 대표 segment

Pairs 033–049를 포함하는 segment 5의 16개 조합에서 K=0–8 retained loss가 비증가했다. 아래 값은 각 loss를 자신의 zero-model loss로 나눈 값이다.

| Projection / 모델 | L0 K3→K8 | L1 K3→K8 | L2 K3→K8 | L3 K3→K8 |
|---|---:|---:|---:|---:|
| Sum M1 | .0646→.0358 | .3593→.3347 | .0649→.0534 | .0610→.0449 |
| Sum M2 | .0585→.0353 | .3575→.3174 | .0669→.0523 | .0614→.0380 |
| Max M1 | .1088→.0621 | .4045→.3664 | .0835→.0724 | .0892→.0830 |
| Max M2 | .1426→.0470 | .4304→.3822 | .1193→.0527 | .1217→.0630 |

### 약한 구조와 주 CME의 분할

Pair 049의 PA 200–220° observed sum은 **775.94**였다. M1 sum의 동일 범위 재구성은 다음과 같다.

| Loss | K3 | K4 | K8 | 추가 성분 진단 |
|---|---:|---:|---:|---|
| L0 | 0.005 | 603.36 | 733.74 | K4에서 약 210.1° 성분. K5/K6은 주 대역을 분할 |
| L1 | 209.13 | 201.44 | 198.02 | K3에서 172.7°의 넓은 성분으로 일부 설명 |
| L2 | 261.34 | 251.88 | 470.13 | K3 transformed peak 212°, 최종 중심 212.5°, 폭 87.8° |
| L3 | 180.32 | 355.10 | 923.84 | K4 transformed peak 213°, 최종 중심 212.7°, K8에서 구간 합 과대 |

L3가 약구조 쪽에 성분을 배치한 예가 있었지만, **L0도 K4에서 더 높은 해당 PA 구간 재구성**을 얻었다. Loss만으로 어떤 추가 성분이 독립 CME인지 결정할 수 없다.

Pair 036에서 M1 sum L0 K3와 K4의 주 ID는 outer 101/102, trailing 34/34, 낮은 PA 3/35개를 소유했다. K8에서는 outer 중 25개와 67개가 서로 다른 주 대역 모델로 갈라졌다. M1 sum L3 K4의 주 ID는 각각 59/102, 26/34, 3/35개였으며 outer 42개와 trailing 8개는 미배정이었다. 약한 구조 설명이 주 CME coverage의 개선으로 이어지지 않았다.

M1 sum의 K4 penalty interval은 L0 [0.00974, 0.01149], L1 [0.00302, 0.01259], L2 [0.00226, 0.00243], L3 [0.00304, 0.00554]였다. 이 구간은 reconstruction과 요청 K의 lower envelope에 대한 값이다. 물리적 해석에 맞추어 λ를 선택하지 않았다. M1 sum L0 K3의 세 held-out normalized loss는 angular stride 0.0972, angular block 0.0840, temporal block 0.0666이었다. 동일 L3 값은 0.0857, 0.0436, 0.1028이며 각 loss 고유의 분모를 사용한다.

## 합성 대조

M1 K2에서 같은 강도의 독립 사건은 네 loss 모두 약 99.9%의 secondary evidence를 한 모델에 담았다. Broad CME 내부 substructure와 **2% 진폭의 약한 독립 구조**가 같이 있으면 L0/L1/L3는 그 약한 구조의 약 2.5/2.4/2.1%만 잡았고, 대응 모델은 주 CME evidence의 약 97%도 같이 담았다. L2는 이 제어에서 77.8%를 잡으며 주 CME 혼입은 반올림하면 0%였다. 진폭비 10%에서는 네 loss가 모두 88.8–98.0%를 잡았다. 이 결과는 합성 입력 조건에 한정된다. Diffuse background와 isolated noise의 residual, adjacent/sequential 사건, asymmetric tail, wraparound, 결측 사례도 저장했다. 동일 PA–Time projection을 갖는 동시에 다른 반경의 구조에 대해서는 기존 D18과 같이 projection만으로 물리 identity를 구별할 수 없다.

Pair 034의 전체 배정은 L0 K3 **90/95**, L3 K4 **39/95**였다. Pairs 038/040/042/044의 전체 배정은 L0 K3 **110/102/121/190**, L3 K4 **91/94/122/195**였다. L0의 같은 주 ID는 이 네 관측에서 trailing **44/19/12/32**, L3는 **44/19/12/27**을 보유했다. Pair 049는 L0 K3 **90/172**, L3 K4 **123/172**였으며, 늘어난 배정은 물리 판정과 별개다. Pair 036 RD에서 시각적으로 고립된 세 patch는 원래 grid (row,col) (8,48), (8,49), (9,48)로 따로 확인했다. 해당 세 patch를 대상으로 9개 K의 27건 중 배정된 것은 M1 sum에서 L0/L1/L2/L3 각각 **13/5/21/24건**이었다. 고립 patch가 잡음인지 여부는 이 진단에서 확정하지 않는다.

Nominal AIC와 BIC는 대표 segment M1 sum L0에서 모두 K8을 골랐다. K3 residual의 lag-1 PA/시간 Pearson 상관은 각각 **0.970/0.829**로 높았다. 이 표본에서는 IID 채널 수를 사용한 conventional BIC에 물리 사건 수 선택을 맡길 근거가 부족하다.

## 재현 및 WSL 열기

결과 경로는 `experiments/ret_tracking/results/ret_d19_loss_model_selection/v01/`이다. `focus/`에 2010 Stage A, `synthetic/`에 합성 표, 날짜별 `sum|max/M1|M2/L0..L3/`에 전체 K의 parameter, loss, held-out score, optimizer 및 addition history, ownership arrays와 patch table이 있다. `fit_and_ownership.npz`에는 `weights[k,component,t,PA]`와 residual fraction을 저장했다. 각각 원본 D8 V의 각 radius bin에 곱하면 component당 3D evidence가 복원된다. 양수 model ID는 `segment*8 + component index`이며 다른 K, loss, projection 사이에서 물리적 대응을 보장하지 않는다. 추가 Gaussian의 diagnostic matching은 association으로 사용하지 않았다.

```bash
cd /home/aababc/stereo_cor2_ret
export PYTHONPATH="$PWD:/home/aababc/stereo_cor2_clean"
export MPLBACKEND=Agg MPLCONFIGDIR=/tmp/ret-d19-mpl OPENBLAS_NUM_THREADS=1
export NUMBA_CACHE_DIR=/tmp/ret-d17-numba
PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
run() { "$PY" -m experiments.ret_tracking.run_d19_loss_selection --run-id repro01 "$@"; }
review() { "$PY" -m experiments.ret_tracking.d19_review_figures --run-id repro01 "$@"; }
run setup
run focus
run synthetic
for DAY in 20101212 20240503 20240510; do
  run day --date "$DAY" || break
  run render --date "$DAY" --projection sum --model M1 --loss L0 --k 3
  run render --date "$DAY" --projection sum --model M1 --loss L3 --k 4
done
run diagnostics
review focus
review segments
"$PY" -m pytest -q \
  tests/test_ret_{pa_time_loss,pa_time_model,minimal_fuzzy,track_output,region_relationships,velocity_affinity,direct_fuzzy,fuzzy_connectivity,local_motion,region_connectivity}.py \
  tests/test_d{10_motion_masks,9_outward_ridges,8_evidence_volume,7_sequential_gaussian,6h_height_gaussian,6_angular_tracker,5_angular_profile_fitting}.py \
  > experiments/ret_tracking/results/ret_d19_loss_model_selection/repro01/regression.log
run assemble
```

```bash
OUT=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d19_loss_model_selection/v01
open_wsl() { explorer.exe "$(wslpath -w "$1")"; }
for F in Pair036_ownership_matrix.png event_comparisons.png loss_curves.png \
         synthetic_weak_ratio.png weak_structure_log_display.png; do
  open_wsl "$OUT/diagnostics/$F"
done
for LOSS in L0 L1 L2 L3; do
  for F in incremental components sum_max_comparison; do
    open_wsl "$OUT/diagnostics/${LOSS}_${F}.png"
  done
done
for DAY in 20101212 20240503 20240510; do
  for R in sum_M1_L0_K3 sum_M1_L3_K4; do
    open_wsl "$OUT/$DAY/renders/$R/tracking.gif"
    open_wsl "$OUT/$DAY/renders/$R/tracking.zip"
  done
done
(cd "$OUT" && sha256sum -c --quiet artifacts.sha256)
```

## 전체 날짜 검증과 해석

| 날짜 | Segment 수 | D18 O2 M1 sum K3 | D19 M1 sum L0 K3 | D19 M1 sum L3 K4 | 검출 P04 |
|---|---:|---:|---:|---:|---:|
| 20101212 | 7 | 3,737 | 3,773 | 3,559 | 4,697 |
| 20240503 | 2 | 4,962 | 4,962 | 6,370 | 10,209 |
| 20240510 | 3 | 6,501 | 6,810 | 6,366 | 7,960 |

대상일 P04 instances의 집계다. 두 D19 시각화 설정은 K도 다르므로 표는 loss의 단독 효과를 추정하지 않는다. 같은 K에서의 loss 비교는 전체 CSV와 Pair 036 matrix에 있다. 어느 날짜에서도 배정량을 정확도로 해석하지 않았다.

전체 날짜의 **192개** full-data loss curve와 각 holdout training curve의 비증가성을 확인했다. Full-data K≥1의 1,536개 유지 결과 중 **672개**는 solver success, **864개**는 success 없이 유지됐다. 그중 **16개**는 zero-amplitude embedding fallback이었다. Primary stage의 비증가성은 feasible objective 보존을 뜻하며 개별 최적화가 수렴했다는 보장은 아니다. 64개 ownership bundle에서 fractions의 비음수와 합 1, K0 무배정, QC/unavailable 무배정, 원 검출 P04 밖 무배정을 확인했다.

회귀 테스트 **56개**가 통과했다(2.55 s). Focus의 fit·ownership은 36.66 s, 전체 날짜 실행은 106.15/145.33/163.57 s였다. 최대 peak RSS는 366.7 MiB였다. GIF 6개, 개별 PNG 678개와 archive CRC, artifact SHA-256 1,400개를 확인했다. 대표 Pair 036 overlay와 corrected sum/max 그림을 확인했다.

Nested 최적화는 K에 따른 수치적 비단조 문제를 해결했다. Loss 변환은 일부 약한 독립 입력의 회복을 앞당겼지만, 실제 자료에서는 주 구조의 분할·미배정, diffuse/isolated ownership, 초기 점수 변화와 함께 나타났다. 모델 수와 loss 및 penalty는 시각 검토를 위해 미선정 상태로 유지했다.
