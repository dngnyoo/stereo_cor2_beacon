# RET-D16 | Region-level Merge/Split Analysis

## 보존과 범위

RET branch experiment/ret에서 D15 source **1fda0e983056dd83d4042e1ba6a970f7ee9b7c3e**와 v03의 79개 SHA-256, 기존 회귀 31개를 검증했다. D15 report/configuration/manifest를 **86daded3b736efbcee52acb723eb13c9b825709b**에 보존했고 annotated tag **ret-d15-verified**가 이 commit을 가리킨다. D16 최종 실행 source는 **38677dbe65a008242b735c7c97daf2244b182c5b**다. Protected main은 91dc8df242f4e88c6c114acc287bc9d399324477였다. Canonical visualization 및 tracking comparison SHA-256은 이전 checkpoint와 같았다. [D15 보존 기록](experiments/ret_tracking/docs/RET_D15_CHECKPOINT.md)

D8 v02 absolute evidence, D9 archived R1, D10 M2A1 height 2/M2B, D11 sparse voxel graph, D12 local motion, D13 F1_S1_R2 forest, D14 audit 및 graph storage, D15 진단, original RD/P04/ST0를 재사용했다. RET나 q를 재계산하지 않았다. All-positive D14는 Pair 036 merger의 역추적에만 사용했다. D13 saved affinity 및 original labels를 재현했고 competitive seed는 processing에 쓰지 않았다. 실제 geometry는 (UTC, PA, radius) 원래 voxel 그대로다.

## 방법

Dense arrays는 그리기와 frame별 mask 평가에 사용했다. 저장 candidate는 sparse coordinates, absolute evidence와 level별 labels를 제공한다. Global circular centroid는 absolute weights의 sin/cos mean, angular extent는 실제 bins를 포함하는 최단 원호다. 각 관측의 occupied PA list와 circular runs를 저장했고 사이의 빈 PA를 채우지 않았다. M2B extent는 D13 hybrid와 같이 한 core ID가 지지하는 basin run만 추가했다.

0.3/0.5/0.7/0.8/0.9 및 2010 첫 실제 merge levels를 썼다. 한 단계 낮은 hierarchy parent를 공유하는 children은 candidate subdivision이다. Parent가 다른 component도 관측 구간이 겹치거나 인접하고 같은 segment인 경우 competing pair로 기록했다. 두 voxel 미만 component는 region 정의에는 남기고 pair descriptor 비교에서는 제외했다. Pair 후보에서 reference ID를 사용하지 않았다.

Angular occupancy는 각 common frame마다 intersection/union Jaccard와 intersection/min(size) overlap을 계산했다. Absolute angular mass는 각 PA의 RET radial sum이며 weighted overlap은 min profiles 합을 max profiles 합 또는 total mass의 작은 쪽으로 나눴다. Temporal overlap은 관측 집합에서 계산하고 actual UTC onset, duration, interval gap을 별도로 남겼다. 공동 관측이 없는 값은 NA로 저장했다.

Angular valley는 두 PA sets를 잇는 가장 짧은 circular arc의 내부 bins다. 먼저 양 component의 supported radial range 교집합에 제한하고 전체 radial envelope 결과도 기록했다. Radial valley는 공동 PA에서 radial bounds가 겹치지 않을 때 두 bounds 사이의 valid bins다. Valley ratio는 해당 gap의 median absolute RET를 두 component의 median absolute RET 중 작은 값으로 나눴다. Invalid samples와 geometry가 없는 값은 NA로 남겼다. Region을 median 위치로 축약하지 않았다. Shared PA에서 radial quantiles와 signed ordering, FOV boundary hit, 실제 UTC를 갖는 R1 step 통계를 별도로 저장했다.

Strongest connection은 D13 original maximum spanning forest의 merge tree에서 정확히 질의했다. 서로 다른 threshold component 내부의 paths는 모두 현재 cut 이상이므로 각 component에서 대표 한 voxel을 선택해도 cross-region bottleneck은 같다. 직접 edge는 spatial/temporal/radial로 분리했다. Unique source와 target은 cross-region 방향을 통일해 중복을 제거했다. Coverage 분모는 각 측 **가능했던 직접 cross-edge의 고유 endpoint**다. 넓은 경계의 전체 surface를 분모로 한 값과 다르다. Internal/cross affinity 분포 및 strongest indirect path를 분리했다.

D14 BFS는 v02에 저장된 Pair 036 E4B/E4C level 0.5 IDs에서 D13 .5 IDs 3/4가 공유하는 D14 component를 먼저 확인했다. D14 code와 같은 8-neighbor spatial ratio, E4C endpoint minimum 및 archived best-source temporal edges에서 정확한 최단 edge-count path 하나를 재구성했다. Temporal edges는 D14 retrospective component와 같이 undirected traversal을 허용했다. Duration과 path order는 혼동하지 않았다. 이 BFS witness의 bottleneck은 해당 경로에서의 값이며 전체 graph의 최대 bottleneck을 뜻하지 않는다.

## 2010-12-12 whole-region comparison

Pair 036의 D13 level 0.5는 ID **3에 288개, 4에 30개**였고 default competitive ambiguity 0개를 다시 확인했다. Level 0.8의 같은 두 footprint는 ID 8/9다. Level 0.9에서는 region 조각이 추가됐지만 Pair 036의 대표 outer와 trailing은 여전히 ID 21이었다. T10의 dominant ID는 24였다. 따라서 hierarchy 고수준이 의미 있는 outer/trailing subdivision을 반드시 제공하지 않는다.

| Level 0.5 region 관계 | 결과 |
|---|---|
| ID 3 / ID 4 전체 core | 3,752 / 3,211 voxels |
| Global circular extent | 75° / 43° |
| Region 내 R1 median outward radial step | 18 / 14 bins per hour |
| 공통 관측 / temporal Jaccard / overlap | 9 / 0.474 / 0.818 |
| 공동 관측마다 occupied PA overlap | 모두 0 |
| Nearest occupied PA 거리 | Pair 36에서 30°, Pair 38에서 7°, 전체 중앙값 15° |
| Measured positive direct connections / strongest forest path | 0 / 0 |
| Internal direct edge affinity 중앙값 | 0.545 / 0.522 |
| Shared-radial angular valley | 측정 가능한 Pairs 38–44에서 region-normalized median 약 0.265 |

Pair 36–37은 두 regions 사이의 공유 radial 범위가 없어 shared-range angular valley는 NA였다. Combined-envelope median ratio는 거의 0이었다. 두 값의 차이는 "valley가 관측되었다"와 "공유 radius geometry가 없다"를 구분해야 한다는 예다. Pairs 38–44에서는 shared-radius valley ratio가 약 0.246–0.306이었다. Temporal overlap만 보면 두 region이 강하게 함께 보이지만 PA occupancy, valley 및 graph는 분리를 지지한다. 이는 대표 후보의 retrospective 진단이며 물리적으로 독립임을 확정하는 규칙은 아니다. [Pair 036 관계](experiments/ret_tracking/results/ret_d16_region_merge_split/v03/20101212/Pair036_region_relationships.png) · [시간별 관계](experiments/ret_tracking/results/ret_d16_region_merge_split/v03/20101212/region_overlap_timeseries.png)

Pair 15의 representative core는 비었고 Pair 32→33 gap에서 연결은 없었다. Pair 38–40에 원본 outer reference mass는 139.01/258.71/237.13였고 core retained mass는 48.80/79.08/86.95였다. Dominant ID는 38의 3에서 39–40의 4로 바뀌었지만 graph에서 실제 component간 path는 없었다. Pair 42에서 두 outer/trailing references는 core와 겹치지 않았다. Pair 44에서 trailing reference의 295.34 original mass 중 2.74가 ID 3과 겹쳤다. 이는 support 약화와 retrospective footprint overlap 결과이며 physical identity switch의 증거로 단정하기 어렵다. Pair 49의 PA 46°, bin 32↔82는 D13의 R2 measured zero에서 그대로 제외됐다.

## D14 exact merger witness

| D14 level 0.5 | D14 archived component ID | Path nodes | Spatial / temporal | Visits | Path bottleneck | Absolute evidence min–max |
|---|---:|---:|---:|---|---:|---:|
| E4B overlap | 824459 | 31 | 28 / 2 | Pairs 35–36 | 0.518815 | 0.2605–3.0435 |
| E4C joint | 822662 | 37 | 30 / 6 | Pairs 35–38 | 0.500139 | 1.0006–3.5092 |

두 witness 모두 Pair 036의 PA 70° r=42.10 px인 D13 ID 3에서 시작해 같은 Pair의 PA 40°인 D13 ID 4로 돌아왔다. E4B는 27.03–42.10 px, E4C는 32.05–47.13 px를 지났다. E4B는 낮은 절대 RET를 가진 spatial로 연속적인 voxel도 연결했다. E4C의 path는 endpoint membership ≥0.5 때문에 absolute RET 1 이상이었지만 연속 timestamp를 오가는 다른 경로가 남았다. Edges는 archived graph 조건을 만족했다. D14 merger가 동일-frame의 한 강한 bridge에 의해 생겼다고 볼 수 없다. 이 결과는 exact stored top-1 graph에 대한 연결 증명이며, unrestricted temporal graph에 대한 추정이나 실제 CME의 연속성 주장과 구분된다. [D14 path 3D 그림](experiments/ret_tracking/results/ret_d16_region_merge_split/v03/d14_path/Pair036_d14_merge_path.png) · [전체 path vertices](experiments/ret_tracking/results/ret_d16_region_merge_split/v03/d14_path/d14_path_vertices.csv)

## Synthetic discrimination과 group consistency

기존 pre-mask synthetic 28개에 narrow trailing과 delayed trailing을 추가했다. 30개 중 24개가 hierarchy-derived relationship row를 냈다. 후보 관계 864개 중 두 component에 각각 고유 truth label이 남은 관계는 same 30개와 independent 5개뿐이었다. 다른 829개는 truth center가 한쪽에 없거나 candidate 안에 섞여 있어 이 비교에서 ambiguous로 분류했다. 이 829개가 모두 물리적으로 식별 불가능하다는 뜻은 아니다. 동일 PA에 겹친 독립 case처럼 hierarchy가 두 valid children을 내지 못한 예는 descriptor의 성공 사례로 세지 않았다.

| Synthetic comparison | Same-event | Independent |
|---|---:|---:|
| Angular Jaccard의 P10 / median / P90 | 0 / 0 / 0.273 | 0 / 0 / 0 |
| Angular overlap coefficient P10 / median / P90 | 0 / 0 / 1 | 0 / 0 / 0 |
| Temporal overlap median | 1 | 1 |
| Shared-radius angular valley가 정의된 수 | 9 | 5 |
| Radial valley가 정의된 수 | 4 | 0 |

Overlap coefficient는 nested PA support에 유리하다. 예를 들어 작은 occupied set이 큰 집합 안에 전부 있으면 O=1이고 Jaccard는 작은 set의 상대 크기다. 하지만 same-event의 PA가 분절된 pair도 angular overlap 0이다. Independent 5개는 separated independent의 반복 level 3개, weak/redundant bridge의 한 level씩이다. 인접 independent, same-PA independent에서 clean pair가 없었던 건 비교할 subdivision의 한계다. 따라서 이 표의 분포 차이로 operational threshold를 보정하지 않았다. [Synthetic distributions](experiments/ret_tracking/results/ret_d16_region_merge_split/v03/synthetic/synthetic_region_discrimination.png)

분포를 확인한 뒤에만 simple pair stress-test를 적용했다. Merge 제안은 common observations ≥2, 전 관측의 O>0 및 median O≥0.5에 한정했다. Split 제안은 common observations ≥2, median O=0 및 median occupied-bin separation ≥2다. 실제 q/실관측 reference로 값을 튜닝하지 않았다. Synthetic에서 onset/common obs 및 median 기반 split 제약을 평가했을 때 independent 5개와 same 9개가 모두 통과했다. 즉 angular separation만으로 결정을 자동화하면 실제 같은 case도 잘못 split할 수 있다. Synthetic group-chain A–B, B–C에는 merge 제안, A–C에는 split 제안을 주었고 union 후보 전체를 **unresolved**로 남겼다.

Real diagnostic graphs의 제안 group 중 all-pairs 매칭을 만족한 수는 날짜별 6/2/5, unresolved는 5/0/4였다. 명시적 split conflict가 포함된 group은 2010과 20240510에서 각 1개였다. 미검증 또는 non-merge pair가 하나라도 있는 group은 unresolved로 두었다. Graph level actual IDs는 변경하지 않았다. Group consistency는 transitive contradiction을 차단했으나 충분한 physical group evidence를 만들지는 못했다. [Group consistency](experiments/ret_tracking/results/ret_d16_region_merge_split/v03/group_audit/group_consistency.csv)

## Benchmark 비교

| Date | Candidate pairs | Common observation이 있는 pairs | Angular valley 측정 가능 | Radial valley 측정 가능 | Level 0.5 / 0.8 / 0.9 component 수 |
|---|---:|---:|---:|---:|---:|
| 20101212 | 13,091 | 3,613 | 444 | 285 | 13 / 82 / 335 |
| 20240503 | 1,568 | 852 | 214 | 58 | 18 / 56 / 126 |
| 20240510 | 4,857 | 2,081 | 443 | 160 | 26 / 103 / 303 |

높은 affinity에서 작은 후보가 많아 전체 pair 수가 증가했다. 이 수치로 정확도나 event count를 주장할 수 없다. 20240503 PA 110°의 대표 Pair 100/121/124에서 inherited core는 비었다. D16의 region association failure로 세지 않았다. 20240510 PA 24°에서는 Pair 120 gap 직후 core가 없었고 Pair 132/134/137의 support가 level 0.5 ID 20, level 0.9 ID 249로 각각 이어졌다. 높은 cut에서도 그 세 관측의 slow NE local identity는 유지됐다. 전체 date의 다른 후보까지 안정적이라고 일반화할 수 없다.

## 연구 질문에 대한 답

1. Occupied PA overlap은 Pair 036의 주 영역과 인접 lower-PA 후보를 설명하는 데 유용했다. Synthetic same-event subdivisions에도 overlap 0이 자주 나왔다.
2. Nested footprint에는 overlap coefficient가 Jaccard보다 보존적이다. 단독 physical classifier로는 충분하지 않다.
3. Temporal coexistence는 비교 가용성과 delayed onset을 설명한다. 대표 독립 후보의 overlap도 0.818이고 synthetic 두 집단 median도 1이었다.
4. Persistent angular valley는 대표 분리를 보조한다. Radial 공유 범위가 없을 때는 같은 의미의 수치가 아니다.
5. Radial valley는 한 CME의 outer/trailing working hypothesis와 양립한다. 그 자체로 split 기준을 얻지 못했다.
6. Whole-region support는 한 연결이 얼마나 좁고 중복됐는지 보여준다. Direct/indirect, endpoint coverage와 내부 affinity를 분리해 보는 것이 중요하다.
7. D14 merger를 실제 archive에서 재현했다. E4B와 E4C 모두 여러 spatial edges와 다른 관측을 왕복하는 temporal bypass를 갖는다.
8. D13 nested hierarchy로 subdivision을 평가할 수 있었다. 관련 truth를 둘 다 보존하는 candidate가 적어 hierarchy 자체의 coverage 한계도 확인했다.
9. 일부 nearby 구조는 D13 core에서 분리됐고 Pair 036 outer/trailing은 같은 후보였다. 일반적인 independent 분리와 outer/trailing 보존은 동시에 입증되지 않았다.
10. All-pairs guard는 알려진 transitive contradiction을 unresolved로 남겼다. 일관된 pair 제안도 physical identity를 증명하지는 않는다.
11. Actual PA occupancy, 두 공간 방향을 구분한 valley, graph endpoint coverage와 bottleneck이 상호 보완적이다. Temporal overlap 또는 단일 affinity에 의존할 수 없다.
12. Same-PA 독립 사건과 같은 CME의 내부 구조, weak/late evidence의 실제 소속, 적절한 hierarchy subdivision이 없는 경우가 남는다.
13. 현재 실패가 parametric fitting으로 해소된다는 근거는 없다. Evidence 약화, graph bypass, candidate hierarchy의 한계를 먼저 구별해야 한다.

## 재현 및 검증

최종 run은 v03이다. 회귀 테스트 **36개 통과**, stage runtime 합 **42.40초**, process peak RSS **578.71 MiB**였다. Synthetic 5.76초, D14 path 1.42초, group audit 0.10초, 날짜별 16.30/7.24/11.57초였다. 일부 날짜는 병렬로 실행했다. v01/v02는 최적화와 실행 확인용이며 최종 결과와 분리했다. v03의 102개 SHA-256 및 설정의 source/input hashes, 세 날짜의 D13 baseline parity, D14 witness의 endpoints/component IDs와 affinity threshold를 검증했다. 날짜별 GIF는 11/3/4 frames이고 해당 PNG ZIP frame 수와 일치했다. 전체 36 PNG ZIP의 CRC도 확인했다. Protected main의 HEAD 및 clean status는 유지됐고 원격 push는 수행하지 않았다.

    cd /home/aababc/stereo_cor2_ret
    export PYTHONPATH="$PWD:/home/aababc/stereo_cor2_clean"
    export MPLBACKEND=Agg MPLCONFIGDIR=/tmp/ret-d16-mpl NUMBA_CACHE_DIR=/tmp/ret-d16-numba OPENBLAS_NUM_THREADS=1
    RET_PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
    "$RET_PY" -m pytest -q tests/test_ret_{region_relationships,velocity_affinity,direct_fuzzy,fuzzy_connectivity,local_motion,region_connectivity}.py tests/test_d{10_motion_masks,9_outward_ridges,8_evidence_volume,7_sequential_gaussian,6h_height_gaussian,6_angular_tracker,5_angular_profile_fitting}.py
    for STAGE in 20101212 bridge synthetic 20240503 20240510 group_audit assemble; do
      "$RET_PY" -m experiments.ret_tracking.ret_experiment regions --policy relationships --run-id repro01 --stage "$STAGE" || break
    done

Reproduction은 비어 있는 run ID에서 시작한다. WSL에서는 다음 명령으로 실제 region colors, 3D path, synthetic diagnostics와 대표 GIF를 연다.

    OUT=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d16_region_merge_split/v03
    for FIG in "$OUT/20101212/Pair036_region_relationships.png" "$OUT/d14_path/Pair036_d14_merge_path.png" "$OUT/synthetic/synthetic_region_discrimination.png" "$OUT/diagnostic_pngs.zip"; do
      explorer.exe "$(wslpath -w "$FIG")"
    done
    for DAY in 20101212 20240503 20240510; do
      for FILE in region_relationships_3d.png region_overlap_timeseries.png region_valley_diagnostics.png merge_split_comparison.png representative.gif representative_contact_01.png representative.zip; do
        explorer.exe "$(wslpath -w "$OUT/$DAY/$FILE")"
      done
    done
    (cd "$OUT" && sha256sum -c --quiet artifacts.sha256)

[Region masks·descriptor CSV·GIF](experiments/ret_tracking/results/ret_d16_region_merge_split/v03/) · [Configuration](experiments/ret_tracking/results/ret_d16_region_merge_split/v03/configuration.json) · [Regression](experiments/ret_tracking/results/ret_d16_region_merge_split/v03/regression.log) · [PNG ZIP](experiments/ret_tracking/results/ret_d16_region_merge_split/v03/diagnostic_pngs.zip)
