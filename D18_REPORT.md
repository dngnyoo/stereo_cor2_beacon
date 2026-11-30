# RET-D18 | Direct PA–Time model fitting

## 입력과 보존

D8 v02의 절대 RET와 raw projection v01을 사용했다. D8을 직접 radial reduction하여 세 날짜의 PA–Time sum, max와 valid radial count를 저장된 입력과 정확히 대조했다. RET, detection 및 다른 tracker는 다시 실행하지 않았다. 원본 투영 artifact 411개를 검증하고 report, source, configuration, manifest를 local checkpoint `a9bbf035248bc79d85601684654c2f389c032035`와 annotated tag `ret-raw-evidence-verified`로 보존했다. D17은 기존 `26cfae5988fc617502205d34109656ecf35cad81` 및 `ret-d17-verified` 상태다. Protected main의 HEAD는 `91dc8df242f4e88c6c114acc287bc9d399324477`이며 canonical renderer hashes가 일치했다.

Accepted observation의 연속 구간을 각각 적합했다. QC 제외, unavailable, 또는 archive median cadence의 1.5배를 넘는 UTC 간격에서 segment를 끊었다. PA는 최단 circular difference, 시간은 elapsed hours다. 유효 위치 전체와 관측된 0을 SSE에 넣고 support가 없는 위치는 제외했다. P04, E1 IDs, D13 및 D17 masks는 적합 이후에만 비교에 사용했다. 결과는 **retrospective**다.

## 모델과 평가 방법

- **M1**은 circular angular Gaussian과 symmetric temporal Gaussian의 곱이다. 모델당 amplitude, PA center/width, time center/width의 파라미터 5개를 썼다.
- **M2**는 같은 temporal center 양쪽에 separate rise/decay width를 썼다. Center에서 연속이며 모델당 파라미터는 6개다.
- **M3**는 각 segment의 angular center/width를 공유하고 각 유효 관측의 amplitude를 비음수로 공동 최적화했다. 모델당 파라미터는 `2 + 관측 수`다. Amplitude의 독립 시간 변화를 허용하며 누락 프레임을 amplitude 0 관측으로 넣지 않았다.

모든 모델은 additive ordinary SSE를 사용했다. Angle width는 1–180°, temporal center는 해당 segment 내, temporal width 하한은 cadence/4와 0.025 h 중 큰 값이고 상한은 segment 길이의 두 배와 1 h 중 큰 값이다. Analytic gradient를 사용한 L-BFGS-B로 적합하고 모든 시작점의 수렴·SSE를 저장했다. Amplitude는 비음수다. 전체 fit에 단일 수치 conditioning factor를 사용하고 모델을 원래 절대값으로 환산했다. 관측별 정규화는 적용하지 않았다.

K=1–4에 대해 residual maximum 시작(seed 0)과 squared residual에 비례해 뽑는 확률적 초기화 두 개(seed 11/29)를 사용했다. 각 조합에서 가장 낮은 SSE의 시작을 대표로 저장했다. 시작점 간 component cosine은 최적 일대일 대응으로 계산했다. K=3은 고정 시각화 예시이며 더 작은 K와 더 큰 K의 모델 파라미터, reconstruction과 오류를 함께 저장했다. Held-out은 PA가 8의 배수인 각도 bin을 전 관측에서 제외하고 재적합하는 동일한 조건이다. 인접 각도 정보가 남아 있으므로 CME event-level 또는 미래 관측 검증으로 해석하지 않는다. M1/M2 temporal center도 onset을 뜻하지 않는다.

## 3D evidence와 P04

O1은 `G_k / ΣG`를 곱하고 `ΣG ≤ 1e−12`에서 evidence를 전량 residual로 남겼다. O2는 양수 관측 위치에서 `G_k / max(A,ΣG)`를 원래 radial evidence에 곱했다. O2에서 양수 A와 model support가 없으면 할당량은 0이며 residual은 원래 evidence다. 모든 frame에서 component와 residual의 합이 원본 V를 복원하는지 검사했다. Max 실험은 max에서 얻은 fraction을 radial evidence 전체에 적용하는 proportional ownership이다. 이 경우 2D score를 radial-sum 단위의 설명량으로 해석할 수 없다. 같은 PA와 시간에서의 모든 반경에 같은 fraction을 적용하므로, 그 위치의 서로 다른 radial structures는 이 모델만으로 분리할 수 없다.

D2-I `PatchSampling`, `patch_scores`, `assign`을 직접 재사용했다. Circular bilinear sampling, RD·polar 공통 validity와 4×4 footprint 평균을 유지한다. O1은 유일한 최고 양수 model에 배정하며 O2에서 residual도 같은 score로 경쟁한다. Tie와 unsupported patch는 미배정한다. E1 OFF만 기존 gate 후 union이며 D18에는 recovery, segmentation, birth/size/persistence gate나 별도 association이 없다. 3D NPZ에는 원본 V와 곱해 재구성 가능한 정확한 fraction과 voxel 우세 label이 함께 있다.

## 정량 결과

다음 normalized SSE는 날짜 전체의 valid SSE를 해당 원본 projection squared energy 합으로 나눈 값이다. Sum과 max는 서로 다른 관측량이므로 절대 SSE를 교환해 비교할 수 없다. 독립 시작의 최소값을 사용했으며, 전역 최적값을 보증하지 않는다.

| 날짜 | Projection | 모델 | K1 / K2 / K3 / K4 normalized SSE | K3 held-out | K3 전체 파라미터 |
|---|---|---|---|---:|---:|
| 20101212 | Sum | M1 | .4034 / .1186 / .0744 / .0733 | .0855 | 105 |
| 20101212 | Sum | M2 | .3964 / .1115 / .0689 / .1082 | .0794 | 126 |
| 20101212 | Sum | M3 | .3927 / .1067 / .0586 / .0492 | .0986 | 231 |
| 20101212 | Max | M1 | .4483 / .1876 / .1145 / .1139 | .1285 | 105 |
| 20101212 | Max | M2 | .4351 / .1573 / .1458 / .0768 | .1298 | 126 |
| 20101212 | Max | M3 | .4297 / .1520 / .1402 / .0635 | .1202 | 231 |
| 20240503 | Sum | M1 | .5023 / .3408 / .2319 / .2148 | .2806 | 30 |
| 20240503 | Sum | M2 | .5009 / .3392 / .2308 / .2122 | .2297 | 36 |
| 20240503 | Sum | M3 | .4205 / .2130 / .1262 / .1107 | .1278 | 426 |
| 20240503 | Max | M1 | .5542 / .4038 / .3303 / .2520 | .3277 | 30 |
| 20240503 | Max | M2 | .5432 / .3896 / .3158 / .2312 | .3125 | 36 |
| 20240503 | Max | M3 | .4565 / .2514 / .1655 / .1139 | .1628 | 426 |
| 20240510 | Sum | M1 | .3746 / .2365 / .1820 / .1520 | .1829 | 45 |
| 20240510 | Sum | M2 | .3545 / .2289 / .1741 / .1549 | .1798 | 54 |
| 20240510 | Sum | M3 | .2888 / .1256 / .0959 / .0739 | .1019 | 396 |
| 20240510 | Max | M1 | .4721 / .3146 / .2891 / .2016 | .3481 | 45 |
| 20240510 | Max | M2 | .4518 / .3036 / .2617 / .2309 | .3268 | 54 |
| 20240510 | Max | M3 | .4047 / .2053 / .1422 / .1145 | .2638 | 396 |

2010 K3 sum의 2D explained evidence 비율은 M1/M2/M3 76.76/78.74/80.25%다. M3는 training SSE가 가장 낮지만 같은 날짜 held-out에서는 M2가 더 낮았다. 독립 초기화에 따른 날짜·projection별 최소 matched shape cosine은 2010에서 0.201/0.226, 20240503에서 사실상 0/0, 20240510에서 사실상 0/0.359였다. 시작점에 따라 component 해석이 달라졌다. 선택된 fit의 optimizer 미수렴은 sum/max별 34/37건(각 84개), 10/11건(각 24개), 19/20건(각 36개)이었다. 특히 2010 M2 sum의 K4가 K3보다 SSE가 컸다. 더 큰 모델이 표현상 더 나쁘다는 증거로 해석하지 않는다. 각 시작점의 종료 메시지, params와 overlap, signed residual은 CSV 및 NPZ에 보존했다.

| 날짜 | 검출 P04 | D18 sum K3 O1 / O2 M1 | M2 | M3 | E1 B2 pre / OFF | D13-L R / C | D17 0.3 R / C |
|---|---:|---:|---:|---:|---:|---:|---:|
| 20101212 | 4,697 | 4,473 / 3,737 | 4,481 / 3,849 | 4,433 / 3,863 | 2,773 / 1,645 | 1,666 / 1,249 | 3,819 / 3,591 |
| 20240503 | 10,209 | 8,085 / 4,962 | 8,495 / 4,692 | 10,091 / 5,551 | 2,363 / 2,363 | 811 / 433 | 7,215 / 6,425 |
| 20240510 | 7,960 | 7,835 / 6,501 | 7,835 / 6,532 | 7,903 / 6,818 | 6,058 / 4,955 | 2,664 / 1,705 | 6,499 / 6,010 |

표의 수는 matched UTC의 target P04 instances다. D13/D17 R/C는 각각 retrospective/causal이다. E1 OFF는 gate 후 union을 별도 기재했다. M1 sum O2의 original 3D residual mass 비율은 날짜별 23.7/48.0/18.8%였고, O1은 0.4/20.6/0.7%였다. O1의 높은 coverage는 낮은 양수 tail의 우승을 허용한 결과도 포함한다.

## 2010 대표 구간

Pair 034에서 M1 sum O2는 95개 중 90개, E1 B2는 77개, D13-L retrospective/causal은 52/0개, D17은 74/42개였다. D18은 이후 시각까지 함께 본 결과이므로 초기 실시간 성능의 우위를 의미하지 않는다.

Pair 036의 외곽 T7/T8 reference patch 102개, trailing T9 34개, 낮은 PA T10 35개에서 적합 뒤 교차를 계산했다. 모든 ID는 각 모델·projection 내부 번호다.

| K3 O2 | 주 ID | Outer 소유 | Trailing 소유 | Lower-PA 소유 |
|---|---:|---:|---:|---:|
| M1 sum | 18 | 101/102 | 34/34 | 3/35 |
| M2 sum | 18 | 101/102 | 34/34 | 1/35 |
| M3 sum | 18 | 101/102 | 34/34 | 8/35 |
| M1 max | 18 | 101/102 | 34/34 | 1/35 |
| M2 max | 17 | 99/102 | 34/34 | 0/35 |
| M3 max | 18 | 62/102 | 31/34 | 0/35 |

예를 들어 M1 sum O2의 ID 18은 세 reference footprint에 각각 **4,376.43 / 711.48 / 42.88**의 valid RD pixel-sampled evidence mass를 받았다. Residual은 **984.64 / 41.56 / 29.17**이었다. O1의 같은 ID는 outer 101, trailing 34, lower-PA 3개를 배정했고 sampled mass는 **5,361.06 / 753.04 / 46.23**이었다. O2가 약한 배정을 억제해도 이 조합에서는 인접 구조 흡수가 일부 남았다. M2 max 표의 lower-PA 0은 주 ID 기준이며, 35개 중 30개는 다른 ID, 5개는 미배정이었다. M3 max는 외곽을 다시 여러 ID로 나눴다.

M1 sum O2의 같은 ID 18은 Pair 038/039/040/042/044에서 trailing **44/30/19/12/32**개를 계속 소유했다. Outer reference 자체는 같은 시각에 **3/10/8/2/0**개로 감소했고, ID 18에 남은 것은 **3/3/2/1/0**개였다. PA 200–220°의 약한 신호는 Pair 049에서 raw angular sum 약 775.94였지만 M1 sum K3의 같은 범위 fit은 반올림하면 0.00이었다. 따라서 주 구조의 continuity와 낮은 PA 분리는 가능해 보이지만, 독립 약신호와 후반 외곽 footprint를 포괄하는 능력은 제한적이다.

## 합성 대조

두 radial structures가 같은 PA–Time profile이면 한 모델이 두 반경을 함께 설명한다. 동일 3D evidence에 한 CME 또는 동시 독립 두 CME라는 해석을 붙이면 sum과 max가 모두 정확히 같다. Projection에서 버린 radial identity를 복원할 수 없다. 같은 PA의 두 **순차** 독립 사건에서는 M3 K1 normalized SSE가 거의 0인 반면 M1 K1은 0.124, K2는 거의 0이었다. 자유 amplitude가 순차 사건을 하나의 후보로 흡수할 수 있음을 직접 보여준다. Asymmetric control에서 M1 K1은 0.0458, M2 K1은 거의 0이었지만 실제 자료의 identity 우위를 뜻하지 않는다. 다른 PA, angular sub-peaks, wraparound, 관측 공백, diffuse background도 합성 표에 저장했다.

## 결과 열기와 재현

`v01/<DATE>/<M1|M2|M3>/`에 sum의 전체 GIF·PNG ZIP과 해당 날짜의 모델 figure가 있다. Max는 별도 적합, 잔차, 3D 및 patch ownership 배열을 제공하며 애니메이션은 primary sum으로 통일했다. Baseline 동기화 GIF의 D18 패널은 비교를 위한 M1 sum K3 예시다. E1 OFF는 원래 gate 후 P04 union으로 표시했다. Model-membership 패널의 색은 각 PA에서 가장 큰 모델을 보이며 모델 tail에도 색이 생긴다. 그 색을 evidence support 또는 확정 ownership으로 읽으면 안 된다. 실제 배정은 O1/O2 RD 패널과 표에 별도로 있다. Fit figure에는 질량이 큰 최대 6개 component를 표시했고 전체 component는 NPZ에 있다.

```bash
cd /home/aababc/stereo_cor2_ret
export PYTHONPATH="$PWD:/home/aababc/stereo_cor2_clean"
export MPLBACKEND=Agg MPLCONFIGDIR=/tmp/ret-d18-mpl OPENBLAS_NUM_THREADS=1
export NUMBA_CACHE_DIR=/tmp/ret-d17-numba
PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
run() { "$PY" -m experiments.ret_tracking.run_d18_pa_time_fitting --run-id repro01 "$@"; }
run setup
run synthetic
for DAY in 20101212 20240503 20240510; do
  run fit --date "$DAY" && run render --date "$DAY" || break
done
"$PY" -m pytest -q \
  tests/test_ret_{pa_time_model,minimal_fuzzy,track_output,region_relationships,velocity_affinity,direct_fuzzy,fuzzy_connectivity,local_motion,region_connectivity}.py \
  tests/test_d{10_motion_masks,9_outward_ridges,8_evidence_volume,7_sequential_gaussian,6h_height_gaussian,6_angular_tracker,5_angular_profile_fitting}.py \
  > experiments/ret_tracking/results/ret_d18_pa_time_model_fitting/repro01/regression.log
run assemble
```

```bash
OUT=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d18_pa_time_model_fitting/v01
open_wsl() { explorer.exe "$(wslpath -w "$1")"; }
for DAY in 20101212 20240503 20240510; do
  open_wsl "$OUT/$DAY/baseline_comparison/comparison.gif"
  for M in M1 M2 M3; do
    for F in tracking.gif tracking.zip pa_time_model_fit.png model_count_comparison.png \
             sum_max_comparison.png model_ownership_3d.png max_ownership_3d.png; do
      open_wsl "$OUT/$DAY/$M/$F"
    done
  done
done
open_wsl "$OUT/20101212/baseline_comparison/frames/Pair036.png"
open_wsl "$OUT/synthetic/synthetic_controls.png"
(cd "$OUT" && sha256sum -c --quiet artifacts.sha256)
```

회귀 테스트 50개가 통과했다(4.37 s). 36개 ownership bundle에서 저장 fractions의 conservation과 비음수를 확인했다. 모든 source/input hash, GIF 12개, PNG 1,356개, ZIP CRC, artifact SHA-256 1,658개가 일치했다. 2010 Pair 036의 D18 및 archived baseline RD 비교 PNG를 직접 확인했다. 날짜별 fit·diagnostic은 65.76/70.22/72.02 s, 렌더는 32.74/69.03/68.53 s였다. 최대 process RSS는 637.6 MiB였다. Protected main은 clean 상태였고 GitHub push는 없었다.

**해석.** PA–Time 직접 적합은 한 후보에 outer와 trailing을 유지할 수 있는 retrospective 표현이다. 같은 PA의 순차 사건과 동시 radial 독립 구조는 이 표현에서 쉽게 합쳐지고, 약한 구조 누락 및 시작점 민감도가 남는다. 최종 K, 모델 유형 및 ownership 방식은 시각 검토를 위해 미선정으로 유지했다.
