# RET-D13 | Motion-aware 3D Fuzzy Connectedness

## 요약

Fuzzy connectedness는 D12에서 이진 처리했던 temporal 관계의 강도를 남기고, 같은 voxel graph에서 어느 affinity 수준에 region이 분리되는지 보여준다. 2010-12-12에서 Jaccard 기반 hierarchy는 넓은 낮은-affinity plateau를 보였다. 이 구간에서는 Pair 36의 outer/trailing을 한 후보에 유지했지만 Pair 39–40 outer reference가 T10의 dominant ID와 겹치는 현상도 유지됐다. 높은 수준에서는 두 reference의 ID가 달라졌지만, 기존 outer track과의 continuity 역시 끊겼다. Competitive membership은 모호한 경계를 드러냈고 seed 조건에 민감했다. 운영 affinity나 seed 규칙은 선택하지 않았다.

## 보존과 입력

RET branch experiment/ret에서 D12 source **52458b58b330ee05d035af87b1cac835edf7c2f9**를 확인했다. D12 v02의 **136개** SHA-256과 구현 전 regression **22개**를 확인했다. D12 보고서 및 manifest를 checkpoint **eb7db2dbacbd6c2dfd3a5a1c1f47cf51c51e8421**에 보존했고 annotated tag **ret-d12-verified**가 이를 가리킨다. D13 v02 source는 **8365d3d150eeb62d309600855f9e7587252c575e**다. Protected main은 **91dc8df242f4e88c6c114acc287bc9d399324477**이고 renderer 및 tracking comparison hashes는 D11 checkpoint 기록과 일치했다. [D12 checkpoint](experiments/ret_tracking/docs/RET_D12_CHECKPOINT.md)

D8 v02 absolute RET volume, D9 v01 R1 observations, D10 v04 height 2 M2A1/M2B, D11 v02 graph, D12 v02 edge diagnostics, ST0와 원본 RD/P04를 재사용했다. q는 D12의 기존 진단이지만 D13 affinity에 추가하지 않았다. 모든 PA 및 원래 validity, UTC, calibration, QC/availability, graph segment를 유지했다. RET 재계산, evidence normalization, interpolation, smoothing을 실행하지 않았다. F0에서 D11 C1_neighborPA/C2_core/C2_hybrid와 D12 L1 local top-3, L3 joint, L3 coherence-supported radial identity, L4 coverage의 retrospective membership을 확인했다. D11 edge coordinate와 category 순서, D12 temporal edge coordinate가 정확히 일치했다. F0는 별도 baseline CSV에 보존했다.

## Affinity와 hierarchy

- **Temporal** F1은 기존 5×5 validity-aware Jaccard다. Raw와 intersection 2개 미만을 measured zero로 만드는 F1을 비교했다. F2는 distinct source의 D12 collective displacement fraction이며 분모는 neighborhood의 active source voxel 수다. F3는 min(Jaccard, collective fraction)이다. Local cosine은 보조 진단이다.
- **Spatial** S0는 unit affinity, S1은 min(V₁,V₂)/max(V₁,V₂)다. S2는 각 endpoint의 incoming temporal consensus 상한 두 개의 최솟값이다. 측정 가능한 incoming edge가 없으면 NA다. 각 endpoint에서 서로 다른 local velocity가 가능하다. 동일 endpoint의 max는 지원 가능한 edge 존재를 반영하므로 같은 개별 edge가 두 endpoint를 같이 지지했음을 보증하지는 않는다.
- **Radial identity** R0는 사용하지 않는다. R1의 angular support는 인접 두 PA 중 같은 시각에 motion core가 있는 PA를 분모로 하고, 두 center가 각각 1 bin 이내인 원래 같은-frame radial identity의 수를 분자로 한다. Temporal repeat support는 같은 segment와 PA의 관측 가능한 인접 timestamp를 분모로 하고 비슷한 separation(±2 bins)의 두 center가 있는 비율을 사용한다. Causal에서는 직전 시각만 사용한다. 하나가 미측정이면 이용 가능한 다른 값, 둘 다 측정되면 최솟값이다. R2는 D12 coherence pass가 있는 관계에만 R1 및 두 endpoint의 측정된 motion support의 최솟값을 준다. Failed coherence는 0이며 undefined output은 NA다. 이 관계들은 coexisting trajectory의 반복을 장려하는 진단이다. 동일 물리 event에 대한 직접 증거는 아니다.

Strictly positive, finite edges만 forest에 들어간다. Level 0에서도 zero와 NA를 연결하지 않는다. Descending Kruskal forest는 최대 bottleneck 값을 보존한다. Vertex birth는 1이며 merge는 forest edge affinity와 두 prior component 크기로 재현한다. 0–1을 0.1 간격으로 sweep했고 대표 primary graph에서 가장 긴 plateau의 실제 merge 경계도 추가했다. 모든 supported voxel은 hierarchy에서 singleton일 수 있어 threshold 증가로 retained total mass가 줄지는 않는다. Region별 mass, angular extent, UTC duration과 reference dominant overlap을 따로 기록했다.

Seed-independent hierarchy를 계산한 뒤, primary F1_S1_R2에서 level 0.8/0.9 및 최소 12/30 voxels, 최소 3 observations를 sensitivity로 사용했다. Truth/reference ID는 seed 입력에서 제외했다. Forest에서 각 seed component를 출발점으로 widest path membership을 구했다. 최고 membership ≥0.2를 absolute support, second가 양수이고 margin ≤0.05인 영역은 ambiguous로 저장하고 competitive owner는 보류했다. 값의 합을 1로 제약하지 않았다. Hybrid는 core candidate를 바꾸지 않는다. 한 ID만 가진 basin run에 추가 positive occupancy를 줄 때 같은 ID의 최소 core membership을 사용하며, multi-ID 및 unresolved core가 있는 run의 추가 voxel은 보류했다.

Causal은 D10 causal mask와 archive의 causal D12 edge statistics를 사용한다. F1_S1_R2의 0.2/0.5/0.8에서 target timestamp 단위로 edge를 공개해 published ID와 뒤늦은 연결을 기록했다. 이전 label은 다시 쓰지 않는다. 자동 causal seed design은 승인하지 않았으므로 retrospective membership을 causal snapshot으로 재사용하지 않았다.

## 합성과 graph controls

D12 28개 사례에 9개의 작은 graph를 더했다. Full graph와 maximum forest의 every-source widest result가 작은 graph에서 일치했다. 한 weak bridge의 region 간 bottleneck은 0.20이었다. Redundant route가 있는 control에서는 더 강한 0.35 route가 결정했다. Misleading strong bridge는 0.92의 region 간 bottleneck을 만들어 높은 cutoff에서도 잘못된 결합을 유발했다. Equal-membership control에는 margin 0인 voxel을 남겼다. Gap control은 가짜 edge 없이 분리됐다.

| 합성 case, level 0.5 | F1 S1 R2 regions / false merges | F2 S0 R0 | F3 S1 R2 |
|---|---:|---:|---:|
| Fast / slow repeated-bin | 1 / 0 각각 | 1 / 0 각각 | 1 / 0 각각 |
| Angular expansion | 2 / 0 | 1 / 0 | 2 / 0 |
| Outer and trailing | 1 / 0 | 2 / 0 | 1 / 0 |
| Same-PA simultaneous independent | 1 / 1 | 2 / 0 | 1 / 1 |
| Same-PA sequential independent | 1 / 1 | 1 / 1 | 1 / 1 |
| Nearby independent | 1 / 1 | 1 / 1 | 1 / 1 |
| Single weak bridge | 1 / 1 | 1 / 1 | 3 / 1 |
| Redundant bridges | 1 / 1 | 1 / 1 | 1 / 1 |
| Isolated / correlated noise | 22 / 0, 5 / 0 | 22 / 0, 4 / 0 | 22 / 0, 5 / 0 |

Nearby independent에서 F1 same-truth center-edge median은 0.800이고 cross-event median은 0.263이었다. Same-PA simultaneous 또는 sequential pair에서는 두 median이 모두 0.500이었다. F2는 이 controls에서 양측 median이 0인 사례가 있어 더 강한 전반적 분리로 볼 수 없다. 개별 edge가 낮더라도 같은-frame spatial edge와 더 강한 연결을 지나는 경로가 남을 수 있다. False merge는 서로 다른 두 truth가 한 ID에 닿은 경우다. Noise에는 truth가 없으므로 false-merge count가 0이어도 남은 후보는 허위 사례다. Weak-near-strong의 약한 구조는 fixed mask의 누락을 상속했다. [합성 정량 결과](experiments/ret_tracking/results/ret_d13_fuzzy_connectedness/v02/synthetic/synthetic_validation.csv) · [Graph controls](experiments/ret_tracking/results/ret_d13_fuzzy_connectedness/v02/synthetic/fuzzy_graph_controls.png)

## 실관측 hierarchy와 membership

| 날짜 및 방법 | Level 0 | 0.5 | 0.8 | 0.9 |
|---|---:|---:|---:|---:|
| 20101212 F1 S0 R0 | 7 | 13 | 63 | 85 |
| 20101212 F1 S1 R2 | 7 | 13 | 82 | 335 |
| 20101212 F2 S0 R0 | 8 | 36 | 88 | 114 |
| 20101212 F3 S0 R0 | 8 | 42 | 113 | 141 |
| 20101212 F3 S1 R2 | 8 | 40 | 172 | 532 |
| 20101212 F1 S2 R0 | 7 | 129 | 2,730 | 5,585 |
| 20240503 F1 S1 R2 | 12 | 18 | 56 | 126 |
| 20240510 F1 S1 R2 | 13 | 26 | 103 | 303 |

Hierarchy에서 level은 membership threshold와 같지 않다. Core voxel은 전부 존재하며 작은 isolated component도 포함된다. 2010 primary의 정확한 첫 plateau는 0에서 약 0.3333까지 7 components였다. 다음 merge boundary는 0.3889와 0.4286이었다. F1 raw와 min-two가 이 날짜의 정규 sweep에서 같은 component count를 보였어도 개별 edge는 달랐다. Primary temporal Jaccard P10/median/P90은 0.217/0.500/0.765다. Consensus는 135,519개 중 107,111개가 0이었다. Cosine P10/median/P90은 0.974/0.996/0.999다. Spatial S1 median은 0.953이고 S2는 약 0.375였다. S2에서는 21,117개 spatial edge 중 1,345개가 해당 시점의 incoming support 미측정이었다. S0는 temporal affinity가 강한 경우에도 같은-frame chain을 유지한다. S2도 spatial coherence에 대한 강한 제약을 도입해 높은 threshold에서 과하게 분절했다. [2010 hierarchy](experiments/ret_tracking/results/ret_d13_fuzzy_connectedness/v02/20101212/connectivity_hierarchy.png)

### 2010-12-12 대표 구조

- **Pair 15와 Pair 32→33.** Pair 15는 core가 비었다. Pair 32 이전에 별도 warm-up support가 존재하지만 4.5시간 gap을 잇는 edge는 없었다. 모든 날짜에서 segment 경계를 가로지른 fuzzy edge가 0개였다.
- **Pairs 34–38.** F1_S1_R2 level 0.8에서 대표 outer는 region 8이었다. Pair 36에는 trailing도 8에 있었고 T10은 9였다. 이 결과는 여러 angular maxima와 radial components를 갖는 한 candidate와 양립한다.
- **Pairs 39–40.** Level 0.8에서 outer의 dominant overlap이 region 9로 이동했고 trailing은 8에 남았다. Region 8과 9 사이에는 positive direct bridge가 없고 level 0에서도 두 별개 component가 존재한다. 따라서 이 결과에는 새로운 component merge가 필요하지 않았다. Early outer reference support 감소와 후기 outer reference가 이웃 후보 footprint와 겹치는 현상을 구분해야 한다. Level 0.9에서는 39–40의 outer가 ID 34, T10은 24로 분리됐으나 초기 outer는 ID 21이고 Pair 41 trailing도 별도 조각 122가 됐다. 335개 후보에서 일부 분리가 개선된 결과로 전체 추적을 승인할 수 없다.
- **Late trailing과 Pair 49.** PA 110°의 Pair 42/44에서 각각 18/12개 core voxel이 default seed 3에 유지됐다. Pairs 42–43의 retrospective T9 patch와 core 교차는 0이었다. 누적 evidence의 membership으로 실제 trailing 관측을 확정할 수 없다. Pair 49, PA 46°, bin 32↔82 radial identity의 F1_S1_R1 및 R2 affinity는 모두 0이었다. 높은 intensity ratio에도 주변 PA·시간 반복이 연결을 지지하지 않았다. [Pair 36](experiments/ret_tracking/results/ret_d13_fuzzy_connectedness/v02/20101212/Pair036_review.png) · [Pair 39](experiments/ret_tracking/results/ret_d13_fuzzy_connectedness/v02/20101212/Pair039_review.png)

| 2010 seed 설정 | Seeds | Ambiguous | Unassigned |
|---|---:|---:|---:|
| 0.8, 12 voxels | 8 | 177 / 7,886 | 177 |
| 0.9, 12 voxels | 10 | 1,212 / 7,886 | 1,212 |
| 0.8, 30 voxels | 6 | 0 / 7,886 | 18 |

0.8/12와 0.9/12의 absolute support는 각각 모든 core voxel에서 0.2 이상이었다. Competitive margin으로 일부를 보류했으며 exact ties는 각각 174/1,097개였다. 넓은 seed가 적으면 ambiguity는 줄지만 seed가 도달하지 못한 곳이 늘 수 있다. 0.8/12의 core는 outer **24.2% / 128 of 405**, trailing **18.0% / 34 of 256**, T10 **27.3% / 154 of 417**의 original reference mass/patch에 닿았다. Hybrid는 각각 **95.7% / 322**, **78.2% / 150**, **90.3% / 334**였고 7개 basin conflicts가 있었다. Percentage는 original positive RET mass, patch는 valid positive 샘플이 있는 원본 4×4 ID 단위다. Hybrid retention을 physical identity accuracy로 보지 않았다.

Causal F1_S1_R2의 0.2/0.5/0.8 모두 Pair 36에서 outer 453과 trailing 435가 분리됐고 Pair 37에서 348을 공유했다. 이 예에서 D11 causal baseline 대비 추가 association 지연은 0 observations였고 D12의 엄격한 L3 replay보다 약 30분 빨랐다. D10 motion confirmation은 약 60분으로 별개다. Whole-sequence conflict는 수준별 7/22/22건이었다. Same-ID 출현을 operational fuzzy seed confirmation으로 해석하지 않았다.

### 2024 controls

20240503 PA 110°의 Pairs 100/121/124는 inherited D10 support가 없어 fuzzy classification이 불가능했다. Default seeds 12개는 3,260개 core 전체에 owner를 제시했고, 0.9/12에서는 131개가 unassigned였다. 20240510 PA 24°의 retrospective Pair 132/134/137에서는 0.8/12 seed 10이 유지됐다. Pair 120 gap 직후 motion mask는 비었고, causal level 0.5는 Pair 132/137 ID 6566을 보존했지만 Pair 134의 해당 PA에는 inherited causal support가 없었다. 20240510 core 12,373개 중 default ambiguous는 151개, unassigned는 160개였다. 0.9/12에서는 333개와 414개였다. [NE membership](experiments/ret_tracking/results/ret_d13_fuzzy_connectedness/v02/20240510/competitive_membership_3d.png)

## 연구 질문에 대한 답

1. **일부 genuine motion은 더 높은 affinity를 보였다.** Nearby synthetic에서 Jaccard median 0.800 대 0.263이었지만 same-PA controls에서는 차이가 없었다.
2. **Jaccard는 hierarchy의 유용한 입력이다.** 느린 것과 빠른 것을 같은 설정으로 연결하는 사례가 있었다. Peak neighborhood의 모양이 비슷한 다른 구조와는 모호하다.
3. **Collective fraction이 전반적으로 더 좋은 판별은 아니었다.** 많은 실제 edge가 0이어서 다른 속도와 angular expansion에서 충분한 support를 구하기 어렵다.
4. **Minimum은 일부 사례에서 더 분절했다.** 2010 level 0.5에서 S0 기준 F1 13, F2 36, F3 42 components였다.
5. **Spatial edge가 temporal filter를 우회할 수 있다.** Unit affinity의 영향을 S1/S2와 비교했고, 강한 S2 제약은 대신 실제 구조를 과도하게 나눴다.
6. **Outer/trailing은 한 후보에 유지될 수 있다.** 2010 Pair 36과 synthetic에서 확인했다. 동일 PA의 독립 synthetic에도 같은 경로가 나타났다.
7. **T10과 분리되는 구간이 있었지만 전 기간 continuity는 확보되지 않았다.** 높은 cutoff에서는 후기 outer가 별도 ID로 이동했다.
8. **Stable intervals는 있었다.** 2010 primary의 0–0.3333 plateau가 대표적이며 temporal continuity와 physical identity의 정당성은 각각 별도다.
9. **Competitive margin은 ambiguity를 드러냈다.** 2010 0.8/12에서 177개 보류 중 174개는 exact tie였다.
10. **Seed 추출에 민감했다.** 0.9/12에서 ambiguous가 1,212개로 늘었고 0.8/30에서는 18개가 seed와 닿지 않았다.
11. **Misleading strong bridge는 남는다.** 합성 정답을 모르는 그래프에서 0.92 bottleneck을 physical association으로 검증할 수 없다.
12. **Slow NE 및 반복 bin은 유지됐다.** 고정 D10 mask 밖에서 사라진 weak support는 복원하지 못했다.
13. **대표 co-ID 추가 지연은 이 수준에서 없었다.** 자동 causal seeds의 독립적인 추가 지연은 측정하지 않았다.
14. **Projected same-PA independence, spatial bypass, 이전 RET evidence persistence와 실제 current observation의 구분은 미해결이다.** Membership은 calibrated probability가 아니다.

## 실행·검증

구현 후 regression **24개 통과**, stage time 합계 **70.22초**, peak RSS **781.54 MiB**. Synthetic 10.23초, 날짜별 27.36/10.82/21.81초였다. 병렬 stage가 있어 전체 경과 시간과 합산 값은 다르다. 최종 v02의 **138개 SHA-256**, configuration source/input hashes, baseline parity, affinity 범위와 forest의 positive-only 조건, causal graph segment, ambiguous owner 보류를 확인했다. 날짜별 GIF는 14/3/4 frames이고 PNG ZIP 및 전체 42 PNG archive CRC에 통과했다. v01은 개발 시 확인용이며 최종 run과 분리했다. Protected main은 같은 revision에서 clean 상태였다. 원격 push는 없었다.

    cd /home/aababc/stereo_cor2_ret
    export PYTHONPATH="$PWD:/home/aababc/stereo_cor2_clean"
    export MPLBACKEND=Agg MPLCONFIGDIR=/tmp/ret-d13-mpl
    RET_PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
    "$RET_PY" -m pytest -q tests/test_ret_{fuzzy_connectivity,local_motion,region_connectivity}.py tests/test_d{10_motion_masks,9_outward_ridges,8_evidence_volume,7_sequential_gaussian,6h_height_gaussian,6_angular_tracker,5_angular_profile_fitting}.py
    for STAGE in synthetic 20101212 20240503 20240510 assemble; do
      "$RET_PY" -m experiments.ret_tracking.ret_experiment regions --policy fuzzy --run-id repro01 --stage "$STAGE" || break
    done

WSL 명령으로 주요 그림과 GIF를 연다. 3D graph는 표시용 subsampling을 사용한다. Exact edge, forest, membership values, ambiguity, basin representation은 sparse NPZ에 있다. Interactive 3D viewer는 이 run에 포함하지 않았다.

    OUT=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d13_fuzzy_connectedness/v02
    for DAY in 20101212 20240503 20240510; do
      for FIG in affinity_graph_3d.png connectivity_hierarchy.png competitive_membership_3d.png threshold_sweep.png representative.gif representative_contact_01.png representative.zip; do
        explorer.exe "$(wslpath -w "$OUT/$DAY/$FIG")"
      done
    done
    for PAIR in 036 038 039 040 049; do
      explorer.exe "$(wslpath -w "$OUT/20101212/Pair${PAIR}_review.png")"
    done
    for FILE in "$OUT"/synthetic/*.png "$OUT/diagnostic_pngs.zip"; do
      explorer.exe "$(wslpath -w "$FILE")"
    done
    (cd "$OUT" && sha256sum -c --quiet artifacts.sha256)

[정량 결과 및 sparse arrays](experiments/ret_tracking/results/ret_d13_fuzzy_connectedness/v02/) · [Regression log](experiments/ret_tracking/results/ret_d13_fuzzy_connectedness/v02/regression.log) · [PNG ZIP](experiments/ret_tracking/results/ret_d13_fuzzy_connectedness/v02/diagnostic_pngs.zip)
