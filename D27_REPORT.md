# RET-D27 | Gaussian-guided temporal and 3D evidence tracking

## 결론

**T2가 이번 비교에서 가장 단순한 실용적 후보였다.** Pair 036에서 T2와 T3 모두 outer **102/102개**와 trailing **34/34개**를 같은 ID에 배정했다. T3는 Pair 037의 미배정 뒤 Pair 038에서 기존 ID를 복원했지만, 합성에서는 같은 PA에서 새로 나타난 독립 사건까지 옛 ID로 연결했다. T3가 더 신뢰할 만한 물리 event tracker라는 근거는 확보하지 못했다. T2도 많은 짧은 provisional track을 만들었으므로 이번 결과로 production 기본값을 변경하지 않았다.

## 보존과 입력

D26의 SHA-256 596개와 회귀 95개를 다시 검증했다. Source, config, 보고서, manifest를 로컬 commit `59b3c1592d8a2a63cf5c72898745469299f8743a`와 annotated tag `ret-d26-verified`에 보존했다. Protected main은 `91dc8df242f4e88c6c114acc287bc9d399324477`이며 canonical RD/detection renderer의 해시를 확인했다.

D24 F0 / D23 S0-P의 positive Z-score, 6 h trailing history, τ=3 h, matched maximum static, effective support, 기존 velocity/validity/QC, D4 및 P04 footprints를 사용했다. RET score를 재계산하지 않았다. T0는 원 D26 G2의 immutable ownership이다. T1–T3는 D26 G1의 독립 cold fit을 공유하며, 날짜별 PA Sum, UTC, fitted reconstruction을 기존 archive와 정확히 비교했다. Zero-amplitude slot은 공간 객체로 넘기지 않는다. Common fit은 circular 1D Gaussian, normalized SSE, α=.01, A2 및 K8이다. 2024-05-10의 QC 제외 관측은 기존 RET history 계약을 따르지만 D27의 publication 또는 graph node가 되지 않는다.

## Evidence factorization과 association

각 슬롯의 angular fraction은 `W_k=G_k/max(Y,ΣG)`이며 `Q_k=VW_k`이다. 원 valid mask 위에서 모든 Q와 O2 residual이 V를 재구성함을 확인했다. Temporal association에서 ID가 결정되지 않은 Q는 residual에 더했다. 같은 ID의 여러 슬롯이 있으면 Q를 합산한 뒤 기존 D2-I의 Cartesian 4×4 patch footprint를 동일 조건에서 비교한다. Result는 실제 P04 mask다.

- **T1**은 바로 앞 관측과 circular unit-peak Gaussian의 fuzzy Jaccard `Σ min / Σ max`를 비교한다. 원 evidence와 amplitude에는 이 단위 peak 변환을 적용하지 않는다.
- **T2**는 바로 앞 관측의 PA–radius Q를 0 displacement 및 기존 100개 양의 속도 가설로 radial linear interpolation한다. 간격은 실제 UTC 차이다. 이전 interpolation과 현재 위치가 모두 valid인 셀에서 intersection을 적분한다. 선택 점수는 `intersection/(old full mass + current full mass − intersection)`이다. FOV에서 사라지거나 valid domain 밖으로 이동한 질량도 분모에 남겨, 아주 작은 공통 support의 높은 IoU를 억제한다. Common-domain IoU, direct score, 선택 속도와 radial displacement를 별도로 보존했다. 선택 속도는 pair alignment 가설이며 CME 전체 속도 측정값으로 쓰지 않았다.
- **T3**는 같은 spatial score의 새 edge를 최신 6 h의 causal PA–radius–time node들에 추가한다. Node는 관측 한 장의 Gaussian-guided soft field 전체다. 바로 앞 관측의 edge가 없으면 같은 기존 ID를 가리키는 서로 다른 두 prior UTC의 admissible edge가 필요하다. Unavailable observation이나 75 min 초과 gap에서는 graph state를 끊는다. 유효하지만 evidence가 없는 관측은 남겨, 이후 두 prior witness로 이어질 수 있다. 이 구현은 full-resolution voxel field를 사용하는 component graph다. Voxel마다 별도 ID를 추적하거나 radial peak를 새 객체로 추출하지 않는다.

Primary score cutoff .25와 synthetic sensitivity .15/.25/.35를 세 날짜에 동일하게 적용했다. Synthetic grid를 먼저 확인했고 한 관측에서 cutoff를 조정하지 않았다. Spatial 비교에서는 PA별 total mass의 min 합으로 optimistic upper bound를 계산한다. Upper bound가 .15 미만이면 direct만 계산하고 `pruned`로 표시했다. 이 경우 저장된 `aligned`는 실제 최적 shift 점수의 보고값으로 해석하면 안 된다.

둘 이상의 prior ID가 admissible하거나 하나의 anchor를 여러 현재 객체가 요구하면 보류했다. T3에서 복수 현재 객체가 같은 ID를 유지하려면 distinct anchor와 복수 prior timestamp의 지지가 필요하다. 미해결 객체는 residual에 남으며 기존 physical ID를 강제로 합치지 않는다. 후보가 없으면 provisional ID를 생성한다. ID는 각 방법에서 증가하며 재사용하지 않는다. 별도 amplitude/persistence gate는 적용하지 않았다. `object_support.csv`에는 amplitude, angular/spatial mass, G1 P04 support, tracked P04 count, temporal coverage가 있다. `tracks.csv`에는 first/last UTC, duration, node 수와 종료 관측 여부가 있다.

## Synthetic 검증

21개 clean/noisy, outward/non-outward, single/multi-event control을 평가했다. 동일한 synthetic angular fits를 세 tracker에 전달했고 known identity는 평가 때만 사용했다. 인접 frame의 193개 same-dominant-reference edge에서 angular/direct/aligned median은 **1.000/.253/.877**이었다. 나머지 91개 edge의 median은 **.421/.146/.149**였다. Aligned same-reference p10은 .678이었으나 other/no-reference p90은 .540이었다. 이 분포에서는 단일 cutoff로 완전 분리가 불가능하다. 아래 결과 중 gap과 same-PA 실패는 세 cutoff에서 유지됐다.

| Control | T1 | T2 | T3 |
|---|---|---|---|
| Clean single outward, expanding, drift, wrap | 각 1 ID | 각 1 ID | 각 1 ID |
| Valid frame에서 일시적으로 evidence가 사라짐 | 2 IDs | 2 IDs | 기존 1 ID 유지 |
| Unavailable frame | 2 IDs | 2 IDs | 2 IDs |
| Same-PA 순차 독립 사건 | 같은 ID | 2개의 분리 ID | 2개 생성에도 이전 ID가 후속 사건에 다시 연결됨 |
| Same-PA 동시 독립 사건 | 한 angular slot/ID | radial field에 두 ridge가 있으나 같은 ID | 같은 ID |
| 한 CME의 outer+trailing | 1 ID | 1 ID | 1 ID |
| 한 CME의 두 angular peaks | 2 IDs | 2 IDs | 2 IDs |
| Numerical background / isolated transient | 각각 1 provisional ID | 각각 1 provisional ID | 각각 1 provisional ID |
| Random noise | 10 IDs | 5 IDs | 4 IDs |
| Stationary/inward contamination | 1 ID | 1 ID | 1 ID |

Synthetic event latency, dominant-reference IDs 및 switches는 `synthetic/metrics.csv`에 있다. Same-PA 순차 case의 첫 배정에 지연은 없었으나 T1의 기존 ID 유지나 T3의 재연결은 별도 사건 검출로 볼 수 없다. 일부 overlapping/different-velocity 입력에서 G1이 angular object를 하나만 생성했다. Radial soft field에 분리된 ridge가 남아도 이 실험의 association은 하나의 slot을 두 사건으로 나누지 못한다. 반대로 두 angular peak가 있는 하나의 CME는 duplicate track을 만들 수 있다. Noise와 inward leakage는 track 생성만으로 physical CME 존재를 판단할 수 없음을 보여 준다.

## 2010-12-12 Pairs 033–049

Pair 033에서 T1–T3는 두 near-zero 객체를 각각 birth로 등록했다. Pair 034에서 T1은 기존 numerical-background ID 39를 주 구조에 이어 붙였다. T2와 T3는 새 주 ID 61과 59를 만들었다. 이 경우 radial mass/continuity 비교가 numerical ID의 재사용을 막았지만, numerical birth 자체는 남았다.

| Pair 036 방법 | 주 ID | Outer / trailing / lower 주 ID 배정 | Isolated 배정 | 총 배정 / 미배정 |
|---|---:|---|---:|---|
| T0 | 26 | 101 / 34 / 1 | 0 | 162 / 13 |
| T1 | — | 0 / 0 / 0 | 0 | 0 / 175 |
| T2 | 61 | 102 / 34 / 9 | 0 | 145 / 30 |
| T3 | 59 | 102 / 34 / 9 | 0 | 145 / 30 |

표의 reference 전체는 outer 102, trailing 34, lower 35, isolated 3이다. T1은 같은 부모 후보를 두 현재 슬롯이 요구해 보류했다. T2와 T3는 Pair 034에서 시작한 ID를 유지하고 outer/trailing에 별도 ID를 강제하지 않았다. Pair 035→036의 주 link는 direct **.320**, aligned **.617**, 선택 **500 km/s**, Δr **10.56 px**였다. 다만 주 ID의 lower-PA 흡수는 T0 1개에 비해 T2/T3 9개였다. Pair 036의 별도 약한 Gaussian birth에도 불구하고 outer reference는 한 ID가 모두 맡았다.

Pair 037에서는 T2/T3 모두 경쟁하는 두 slot을 보류했다. Pair 038에서 T2는 새 ID 65로 주 trailing을 맡겼지만 T3는 이전 ID 59를 복원해 **44개 trailing**을 배정했다. 이 복원에 두 prior timestamp의 지지가 있었다. 이후 PA가 달라지는 별도 구조에서도 기존 ID가 계속 쓰인 사례가 있어, 한 번의 복원이 전 구간의 물리 identity 보존을 보증하지 않는다.

Pair 047에서 약한 PA 210.1° 성분은 T2 ID 67과 T3 ID 64로 새로 시작했고 Pair 049의 PA 213.2°까지 유지됐다. Pair 048/049에서도 primary ID와 분리됐다. T3의 다른 Pair 047 성분은 두 ID 후보가 충돌해 residual로 남았다. 약한 대역의 angular fit과 별도 track 형성은 확인했지만 실제 별개의 CME인지는 확인할 독립 자료가 없다.
## 세 날짜의 대상일 비교

| 날짜 / 방법 | 공통 객체 수 | 새 ID | 종료 기록 | 계속 | Split / merge 미해결 객체 | 배정 / 검출 patch-frame | residual evidence | T0 mask IoU |
|---|---:|---:|---:|---:|---|---|---:|---:|
| 20101212 / T0 | — | 16 | — | — | — | 4,257 / 4,697 | 33,020 | — |
| 20101212 / T1 | 95 | 29 | 26 | 61 | 2 / 3 | 3,921 / 4,697 | 53,551 | 0.885 |
| 20101212 / T2 | 95 | 34 | 31 | 58 | 2 / 1 | 4,021 / 4,697 | 45,062 | 0.905 |
| 20101212 / T3 | 95 | 30 | 30 | 61 | 2 / 2 | 3,975 / 4,697 | 45,789 | 0.895 |
| 20240503 / T0 | — | 8 | — | — | — | 9,265 / 10,209 | 8,789 | — |
| 20240503 / T1 | 128 | 47 | 49 | 70 | 2 / 9 | 7,276 / 10,209 | 16,443 | 0.721 |
| 20240503 / T2 | 128 | 68 | 72 | 56 | 0 / 4 | 8,061 / 10,209 | 13,917 | 0.797 |
| 20240503 / T3 | 128 | 65 | 74 | 59 | 0 / 4 | 8,061 / 10,209 | 13,917 | 0.797 |
| 20240510 / T0 | — | 13 | — | — | — | 7,519 / 7,960 | 25,426 | — |
| 20240510 / T1 | 119 | 40 | 42 | 69 | 6 / 4 | 7,031 / 7,960 | 34,423 | 0.869 |
| 20240510 / T2 | 119 | 43 | 45 | 74 | 0 / 2 | 7,391 / 7,960 | 30,302 | 0.925 |
| 20240510 / T3 | 119 | 41 | 47 | 76 | 0 / 2 | 7,391 / 7,960 | 30,302 | 0.925 |

종료는 원래 causal 상태에서 ID가 만료된 frame을 기준으로 집계했다. 마지막 frame에서 아직 가용한 track은 종료 수에 포함하지 않았다.

| 날짜 | G1 최대 objects/frame | T1/T2/T3 median duration h (대상일 접촉 ID) | 대상일 valid P04 frame 중 배정 0 (T1/T2/T3) | T3 즉시 선행 edge 없는 continuation | T3 same-ID 다중 객체 frame |
|---|---:|---|---|---:|---:|
| 20101212 | 5 | 0.00 / 0.00 / 0.00 | 1 / 1 / 1 | 4 | 0 |
| 20240503 | 6 | 0.00 / 0.00 / 0.00 | 2 / 0 / 0 | 3 | 0 |
| 20240510 | 6 | 0.50 / 0.00 / 0.00 | 0 / 0 / 0 | 2 | 0 |

Duration은 first–last observation 간격이다. 여러 node가 이어진 경우가 동일 물리 사건인지 확인할 독립 label은 없다.

## 비용

| 날짜 | T1–T3 combined median / max update (s) | association median (s) | 전체 run + replay (s) | peak RSS (MiB) | 시각화 (s) |
|---|---|---:|---:|---:|---:|
| 20101212 | 0.175 / 1.826 | 0.171 | 29.8 | 381 | 30.7 |
| 20240503 | 0.229 / 1.810 | 0.223 | 92.7 | 460 | 47.3 |
| 20240510 | 0.286 / 1.795 | 0.280 | 99.7 | 458 | 41.5 |

## 연구 판단

1. **Retained-slot accumulation.** 독립 G1 fitting으로 이전 Gaussian slot 개수가 새 관측의 K 하한이 되지 않는다. 관측당 최대 객체는 5/6/6이었다. 그 대신 T2/T3는 T0보다 더 많은 짧은 provisional ID를 생성했다.
2. **PA-only.** Clean angular drift/wrap은 처리했지만 Pair 036의 경쟁과 same-PA 순차 사건에서 실패했다.
3. **Pairwise radial alignment.** Pair 036의 동일 ID 연속성과 same-PA 순차 control의 분리를 개선했다. Lower-PA 흡수, brief gap에서 새 birth, 동시 same-PA conflation은 남았다.
4. **Multi-observation T3.** 바로 앞 관측의 같은-ID admissible edge가 없던 대상일 continuation이 날짜별 4/3/2개였다. Pair 038과 valid-gap synthetic에서는 T2가 제공하지 못한 continuity를 얻었다. T3는 실자료에서 같은 시각 복수 angular slot을 하나의 ID로 실제 배정한 경우가 없었다.
5. **Radial identity 분리.** 순차적으로 반경이 크게 재시작되는 control은 T2에서 분리됐다. 동시에 같은 PA인 두 구조는 분리된 radial 신호가 있어도 하나의 Gaussian-guided graph node로 들어갔다.
6. **Outer/trailing.** 단일 CME synthetic과 Pair 036의 주요 두 radial 구조를 T3가 별도 ID로 강제하지 않았다. Angular peak가 여러 개면 별도 provisional ID가 남기도 했다.
7. **잘못된 연결.** T3의 longer edge는 same-PA 독립 순차 사건을 이전 ID로 재연결했다. 두 이미 성립한 ID를 통합하는 대신 경쟁을 미해결로 남겼지만, 이 정책으로 새 독립 사건의 잘못된 continuation까지 막지는 못했다.
8. **비용.** 세 방법을 함께 비교한 CPU update median은 .175–.286 s, 최대 1.826 s였다. Archive retrieval, 기존 RET 계산 및 rendering과 별개인 실험 측정이다. History node 수와 component 쌍이 늘면 비용도 늘어난다.
9. **선택.** 이 범위에서는 T2가 유용한 radial 분리와 적은 association history를 제공했다. T3는 비교군으로 유지할 근거가 있지만 물리 identity를 더 잘 만든다는 근거는 부족했다.

## 검증

- 원 339개 관측의 frozen F0와 D26 fits를 사용했다. 세 날짜에서 independent prefix truncation, checkpoint resume, 이후 evidence·UTC mutation을 각각 재실행했고 **9개** 비교가 edges, causal window, IDs, ownership과 patch score digest까지 일치했다. 이 검증은 재사용한 G1 snapshot 이후의 tracking/O2에 해당한다.
- 기존 회귀 **95개**, 신규 포함 **100개**가 통과했다. D27 결과 파일 **355개 SHA-256** 및 source·input·canonical renderer checksums를 확인했다.
- GIF와 PNG ZIP은 각각 6개다. 날짜별 프레임 수는 **33/43/43**, 날짜 밖 제외 수는 30/95/95다. 2024-05-10의 대상일 QC 제외 12개는 유지했다. UTC와 pair 순서, ZIP CRC, 원 PNG bytes를 확인했다. Causal 3D 화면은 각 현재 UTC까지의 6 h window만 사용한다. 표시마다 최대 1,800 strongest cells 및 intensity opacity를 사용했으며 tracking에는 해당 표시 clipping을 적용하지 않았다.
- Protected main 작업 내용과 HEAD는 유지됐다. D27은 로컬 작업 상태이며 push는 없었다.

## 새 결과 폴더에서 재현

```bash
cd /home/aababc/stereo_cor2_ret
export PYTHONPATH="$PWD:/home/aababc/stereo_cor2_clean"
export MPLBACKEND=Agg MPLCONFIGDIR=/tmp/ret-d27-mpl OPENBLAS_NUM_THREADS=1
export NUMBA_CACHE_DIR=/tmp/ret-d27-numba
PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
RUN=repro01
OUT="experiments/ret_tracking/results/ret_d27_gaussian_volume_tracking/$RUN"
mkdir "$OUT"
"$PY" -m experiments.ret_tracking.d27_review synthetic --run-id "$RUN"
for DAY in 20101212 20240503 20240510; do
  "$PY" -m experiments.ret_tracking.run_d27_volume --run-id "$RUN" --date "$DAY"
  "$PY" -m experiments.ret_tracking.d27_review review --run-id "$RUN" --date "$DAY"
done
"$PY" -m pytest -q tests/test_d{22_online_evidence,23_static_ablation,24_polarity_fusion,25_causal_gaussian,26_angular,27_volume}.py \
  tests/test_ret_{pa_time_count,pa_time_overlap,pa_time_loss,pa_time_model,minimal_fuzzy,track_output,region_relationships,velocity_affinity,direct_fuzzy,fuzzy_connectivity,local_motion,region_connectivity}.py \
  tests/test_d{10_motion_masks,9_outward_ridges,8_evidence_volume,7_sequential_gaussian,6h_height_gaussian,6_angular_tracker,5_angular_profile_fitting}.py \
  > "$OUT/regression.log"
"$PY" -m experiments.ret_tracking.d27_review verify --run-id "$RUN"
(cd "$OUT" && sha256sum -c --quiet artifacts.sha256)
```

## WSL에서 그림과 영상 열기

```bash
OUT=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d27_gaussian_volume_tracking/v01
open_wsl() { explorer.exe "$(wslpath -w "$1")"; }
open_wsl "$OUT/synthetic/score_audit.png"
open_wsl "$OUT/synthetic/identity_examples.png"
for DAY in 20101212 20240503 20240510; do
  for KIND in tracking causal_volume; do
    open_wsl "$OUT/$DAY/animations/$KIND/tracking.gif"
    open_wsl "$OUT/$DAY/animations/$KIND/tracking.zip"
  done
  for FIG in T1_pa_time T2_alignment T3_volume T3_orthogonal; do
    open_wsl "$OUT/$DAY/figures/$FIG.png"
  done
done
open_wsl "$OUT/20101212/figures/Pair033_angular.png"
open_wsl "$OUT/20101212/figures/Pair036_angular.png"
open_wsl "$OUT/20101212/figures/Pair049_angular.png"
```
