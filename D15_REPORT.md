# RET-D15 | Velocity-aware Fuzzy Association

## 보존과 입력

RET branch experiment/ret에서 D14 실행 source f16db4e0427bd1430634741b1a31fddb3a99efdc, D14 v02 산출물 144개 SHA-256 및 선택 regression 27개를 확인했다. 보고서, configuration 및 artifact manifest를 **4db8c9ecf4243572c4f45de339b51a1c2ed673d6**에 보존했고 annotated **ret-d14-verified**가 이를 가리킨다. D15 최종 run의 실행 source는 **1fda0e983056dd83d4042e1ba6a970f7ee9b7c3e**다. Protected main은 91dc8df242f4e88c6c114acc287bc9d399324477였고 renderer와 tracking comparison hashes가 이전 checkpoint와 일치했다. [D14 checkpoint](experiments/ret_tracking/docs/RET_D14_CHECKPOINT.md)

D13 F1_S1_R2의 M2A1 height-2 core와 M2B basin을 사용했다. D8 absolute RET, D9 qualified R1, D11 voxel graph, D12 affinities, D13 hierarchy 및 competitive memberships, D14 velocity diagnostics, original ST0/RD/P04와 q archive를 재사용했다. RET와 q는 재계산하지 않았다. PA wrap, radial calibration, actual UTC, validity, gap/QC를 유지했다. T7/T8/T9/T10은 retrospective reference 비교에만 사용했다.

## Phase A | Pair 036

Pair 036은 2010-12-12 06:54:24 UTC다. D13의 core coordinates, primary weights와 저장 forest의 hierarchy를 대조했고 저장 levels의 원래 ID를 정확히 재현했다. 세 seed 설정의 highest, second, winner, tie, ambiguous, assigned owner, basin addresses, basin owner 및 memberships가 저장 D13과 일치했다.

| Hierarchy | Pair 036 components 및 voxel 수 |
|---|---|
| Levels 0 및 0.5 | ID 3에 288개, ID 4에 30개 |
| Level 0.8 | ID 8에 288개, ID 9에 30개 |
| Level 0.9 | ID 21/23/24/25/26/27에 각각 276/1/29/3/6/3개 |

0.5의 ID 3에는 outer와 trailing이 함께 있었고 인접 PA 40° T10은 ID 4였다. Full volume에서 0.8/12 sensitivity를 사용하면 ID 3에 두 seed component가 속했지만 동일 connected component에 여러 seed가 있다는 사실만으로 해당 frame에서 tie가 난 것은 아니다. Actual merge levels 약 0.333333, 0.388889, 0.428571와 요청된 regular levels를 함께 그렸다. PA와 Cartesian RD는 actual ID마다 독립 색과 번호를 사용한다.

| Seed 조건 | Exact ties | Ambiguous core | Unassigned core | Conflict로 보류된 basin 추가 voxel | Ambiguous core 때문에 보류된 basin 추가 voxel |
|---|---:|---:|---:|---:|---:|
| 0.8 / 12 | 0 | 0 | 0 | 0 | 0 |
| 0.9 / 12 | 7 | 13 | 13 | 0 | 116 |
| 0.8 / 30 | 0 | 0 | 0 | 0 | 0 |

분모는 Pair 036 motion core 318개다. 0.9/12의 exact-tie fraction은 2.20%이며 전체 ambiguous는 4.09%다. D13 기본 그림에서 **넓은 연노랑 영역은 inferno 컬러맵에서 높은 membership**이다. 실제 ambiguity는 별도의 노란 × 레이어다. 기본 seed의 이 frame에는 그 표식에 해당하는 voxel이 0개였다. RD panel은 보류 적용 이후의 hybrid owner 색이고 polar panel은 continuous membership scale다. 두 패널은 다른 quantity를 보여준다. 0.9/12에서는 일부 voxel이 경쟁에서 보류됐으나 이것도 physical boundary의 검증은 아니다.

| Pair 036 기준 | Outer patches | Trailing patches | T10 patches | Core / hybrid absolute mass |
|---|---:|---:|---:|---:|
| V0 0.5 core | 36/102 | 6/34 | 6/35 | 1492.39 / — |
| V0 0.5 hybrid | 93/102 | 25/34 | 13/35 | — / 8426.30 |
| V1 0.8/12 core 및 hybrid | 36 / 93 | 6 / 25 | 6 / 13 | 1492.39 / 8426.30 |
| V1 0.9/12 core 및 hybrid | 34 / 91 | 6 / 25 | 6 / 12 | 1461.28 / 8278.36 |

Original patch ID는 frame에서 한 번만 세며 positive polar samples가 있는 reference footprint를 분모로 했다. 기본 V1은 이 frame에서 별도 physical separation을 더하지 않았다. [Hierarchy](experiments/ret_tracking/results/ret_d15_velocity_aware_association/v03/audit/Pair036_hierarchy_comparison.png) · [Seed ambiguity](experiments/ret_tracking/results/ret_d15_velocity_aware_association/v03/audit/Pair036_seed_ambiguity.png) · [Full/focused 비교](experiments/ret_tracking/results/ret_d15_velocity_aware_association/v03/audit/)

## Phase B | q archive

q_out은 (360 PA, 101 radial bins, 100 outward velocities), 20–2000 km/s의 20 km/s grid다. 원래 RET D1-F1 outward-minus-best-static differential의 positive part이며 clipped negative는 복원할 수 없다. 저장 max over v는 D8의 valid voxel과 정확히 일치했다. Radial scale은 date별 archived Rsun/px와 695,700 km/Rsun을 사용했다. q magnitude와 normalized ratio는 probability가 아니다.

| Date | q frames | Same-segment transitions의 both / source-only / target-only / neither |
|---|---:|---:|
| 20101212 | 31 | 29 / 0 / 0 / 27 |
| 20240503 | 3 | 0 / 3 / 3 / 130 |
| 20240510 | 4 | 0 / 4 / 4 / 115 |

2010 Pair 33 q는 prior gap을 연결하는 source가 되지 않는다. 2024 두 날짜에는 both-endpoint same-segment q가 없으므로 source/destination local diagnostics만 했다. 실제 UTC, availability 및 q 위치는 CSV에 있다.

Pair 036의 selected absolute peaks는 outer PA 100° r≈65.2 px에서 580 km/s, trailing PA 110° r≈43.1 px에서 200 km/s, nearby PA 40° r≈36.1 px에서 200 km/s였다. Outer와 trailing의 secondary modes는 각각 1420/500 km/s였다. Half-max 채널은 outer 6, trailing 7이었다. 인접 ±1° 및 ±1 radial bin profile을 같이 그려 local variation을 검사했다. 서로 다른 radial structures에 동일 speed를 요구하지 않으며, 두 local structures가 200 km/s라고 같은 physical identity로 판단하지 않는다. [q slices](experiments/ret_tracking/results/ret_d15_velocity_aware_association/v03/q_audit/20101212/Pair036_velocity_slices.png) · [전체 velocity profiles](experiments/ret_tracking/results/ret_d15_velocity_aware_association/v03/q_audit/20101212/Pair036_velocity_profiles.png)

## Phase C | Affinity 정의

Required speed는 Δr_px × 695700 / (Rsun_px × Δt_s)다. V2는 source/target dominant speed와의 signed·absolute difference 및 20 km/s channels 단위를 보존했으며 별도 tolerance를 선택하지 않았다. V3은 raw q의 fuzzy Jaccard와 각 local profile peak를 1로 바꾼 shape-only Jaccard다. 양쪽 모두 finite positive support를 요구한다.

V4 nearest는 required speed가 archive grid [20,2000] 안일 때만 제공한다. Band integration은 ±0.5 radial bin이 만드는 실제 Δt velocity envelope와 각 channel의 midpoint cell의 교집합 길이를 가중한 평균 q다. Grid 양끝에서 외삽하지 않는다. Measured zero와 unavailable을 구분한다. Δbin 0이어도 upper bound가 20 km/s에 도달하는 경우 lowest positive channel 일부가 band에 포함될 수 있다. V4 source/target은 독립적으로 측정하고 joint는 두 measured support의 min이다. Absolute sampled q도 함께 저장했다.

V5A는 velocity measure, V5B는 min(J,Cv)이며 각 measure에서 똑같이 availability로 제한한 V0 matched baseline과 비교했다. V5C는 source별 Jaccard top-1에서 velocity affinity로 동률을 해소하고 같은 제한의 J-only top-1을 control로 사용했다. V5B fallback의 unavailable q edge에만 원래 D13 Jaccard를 유지했다. Measured zero는 zero다. Spatial affinity와 radial identity affinity는 원래 D13을 그대로 두었다. 모든 설정은 같은 provisional component 형성과 strictly positive cutoff를 사용하며 unsupported voxel을 만들지 않았다.

Causal 비교는 archived D10 causal core 및 D13 causal affinity를 사용했다. Source q와 관측 시점에 도착한 target q만 썼고 이전 label은 다시 쓰지 않았다. Target q와 source q는 trailing hypothesis score이며 순간 속도 측정으로 해석하지 않는다.

## Phase D | Synthetic controls

D13의 28개 pre-mask case를 재생성하고 multi-peak, weak true velocity, missing q, strong q background, similar velocity independent를 추가했다. Simulator의 triangular peaks는 synthetic displacement를 따라 이동하며 일부 case는 강한 competing mode와 폭넓은 background를 포함한다. 알고리즘은 simulator가 만든 sampled spectrum을 받는다. 아래 결과는 ground-truth-informed velocity response의 controlled stress test이며 실제 q의 관측 오차나 blind detection accuracy를 추정하지 않는다.

| Level 0.5 | V0 matched joint-band components / false merge | V5B joint-band | 차이 |
|---|---:|---:|---|
| Constant / rapid outward | 1 / 0 각각 | 1 / 0 각각 | True center links 유지 |
| Acceleration / deceleration | 1 / 0 각각 | 1 / 0 각각 | Temporal links는 297→261 / 273 |
| Slow repeated radial bins | 1 / 0 | 1 / 0 | Edges 261→243, true center 63개 유지 |
| Outer + trailing 한 CME | 1 / 0 | 1 / 0 | Edges 885→570 |
| Same-PA simultaneous independent | 1 / 1 | 1 / 1 | Direct cross-event center edges 63→0, 다른 경로로 merge |
| Sequential same PA independent | 1 / 1 | 2 / 0 | True center 56개 유지, cross-event center 7→0 |
| Nearby independent | 1 / 1 | 1 / 1 | Misassociation 지속 |
| Similar velocity independent | 1 / 1 | 1 / 1 | Similar q 만으로 분리 실패 |
| Weak true velocity + stronger mode | 1 / 0 | 10 / 0 | True center 63→0, truth fragmentation 9 |
| Missing archive | 10 / 0 | 10 / 0 | 양쪽 q가 없어서 matched scope에서 edge 0, 명시적 J fallback은 1개 |
| Strong q background | 22 / 0 | 22 / 0 | q-only variant는 원래 없던 temporal edges 5개를 승인 |

Absolute와 shape-only profile affinity는 synthetic sequential case의 false merge를 제거했지만 nearby 및 simultaneous same-PA cases는 그대로 결합했다. Profile 자체의 유사성은 필요한 Δr을 보장하지 않는다. Same-PA 동일 projected evidence/velocity 방식을 실제 물리 가정에서 구별할 수 없다. [Synthetic diagnostics](experiments/ret_tracking/results/ret_d15_velocity_aware_association/v03/synthetic/synthetic_validation.csv)

## 2010-12-12 association

| Level 0.5 retrospective | Measurable edges | Retained temporal edges | Components | Max destinations |
|---|---:|---:|---:|---:|
| V0 full D13 | 135,519 | 69,668 | 13 | 49 |
| V0 matched joint band | 124,679 | 62,687 | 29 | 49 |
| V5A joint band | 124,679 | 24,214 | 39 | 15 |
| V5B source band | 124,679 | 18,157 | 60 | 13 |
| V5B target band | 124,679 | 20,514 | 59 | 14 |
| V5B joint band | 124,679 | 17,893 | 60 | 13 |
| V5B joint nearest | 122,212 | 17,817 | 60 | 13 |
| V5B absolute profile | 124,679 | 36,971 | 52 | 26 |
| V5B shape-only profile | 124,679 | 38,239 | 51 | 25 |
| V5B joint band + explicit J fallback | 135,519 | 24,874 | 44 | 37 |

V5C와 matched J-only top-1의 edge 수는 양쪽 6,339, components는 31이었다. Velocity tie-break는 level 0.5에서 실제 선택된 destination 335개를 바꿨다. Count가 같아도 edge identity는 달라질 수 있다. 이는 association 정확도 향상에 직접 대응하지 않는다.

**Pair 38→39.** 10,803 temporal candidates의 required velocity P10/median/P90은 237.9/523.4/1522.7 km/s였다. Source 및 target dominant와의 absolute difference median은 153.1/120.7 km/s였다. 70개의 zero-bin displacement는 nearest에서 unavailable, band에서는 평가 가능했다. Joint band 0은 5,903개였다. Matched J baseline은 5,484개 edge를 level 0.5에 유지했고 joint band conjunction은 1,801개였다. Absolute/shape-only profile conjunction은 3,647/3,697개를 유지했다. Profile similarity median은 0.467/0.477이었고 shape normalization은 높은 tail을 더 늘렸다. q support는 허용 속도 상한보다 더 세분된 진단을 제공하지만, ground-truth edge label이 없는 이 자료에서 배제된 edge 전체를 오탐으로 셀 수 없다. [Pair 38→39](experiments/ret_tracking/results/ret_d15_velocity_aware_association/v03/20101212/Pair038_039_velocity_links.png)

**Reference sequence.** Level 0.5에서 V0 및 matched V5B 모두 Pair 34–38의 대표 outer를 유지했고, Pair 36에서는 outer/trailing을 함께 두면서 T10과 분리했다. Pair 39–40의 outer reference는 여전히 T10의 dominant component와 가장 많이 겹쳤다. 이 현상은 representative region과 T10이 새로 merge되었다는 뜻이 아니다. D14의 원본 reference mass는 Pair 37의 3203에서 38–40의 139/259/237로 떨어졌고 Pair 41–43에는 거의 남지 않았다. 약화된 footprint와 late cross-reference overlap이 섞여 있으며 추가 velocity affinity가 이를 해결하지 못했다. Pair 44에는 trailing reference가 같은 retrospective region에 남았지만 Pair 42–43의 D13 core reference는 비었다.

Pair 49, PA 46°, bin 32↔82는 temporal link가 아닌 별도 radial identity link다. D13의 primary R2 affinity 0을 그대로 유지했다. 따라서 그 link의 제외는 D15 q의 효과가 아니다. q를 적용한 형상이 소실된 original evidence를 복구하지는 않는다.

**Causal.** Level 0.5에서 V0 matched는 16,977 temporal edges, 32 components, 21 prior-ID conflicts였다. V5B joint band는 5,886개, 82개, 21건이었다. Explicit fallback도 67 components로 V0 full의 17개보다 많았다. V0에서 outer/trailing이 Pair 37에 published ID 348을 공유했지만 V5B에서는 Pair 37의 outer 348과 trailing 435가 이 비교 구간에서 함께 붙지 않았다. Retrospective association은 후속 관측을 사용해 두 구조를 같은 candidate에 놓을 수 있었다. 실시간 improvement는 확인되지 않았다. [3D 비교와 animation](experiments/ret_tracking/results/ret_d15_velocity_aware_association/v03/20101212/)

### 2024 local q controls

20240503에는 q가 Pair 17/103/137, 20240510에는 Pair 125/132/134/137에만 있었다. Level 0.5 q-source matched temporal edges는 20240503에서 J 1,946→V5B 1,098, 20240510에서 1,960→1,039였다. q-target은 각각 1,929→1,266 및 2,116→1,221이었다. Joint edge는 두 날짜 모두 unavailable이다. 기존 D13 full-date baseline을 유지했으며 이 local comparison으로 full-day velocity-aware tracking 성능을 주장하지 않는다.

## 연구 질문에 대한 답

1. **Pair 036의 seed-independent 구조는 일관됐다.** Level 0–0.8의 대표 관측에서 outer/trailing과 lower-PA의 T10이 각각 한 core 후보에 있었다.
2. **넓은 노랑은 high membership 표시였다.** D13 기본 설정에서 이 frame의 ambiguous core는 0개였다. 실제 tie 및 ambiguity는 0.9/12 sensitivity에서 발생했다.
3. **기본 competitive 설정은 대표 분리를 개선하지 않았다.** V0 level 0.5와 reference patch coverage가 같았다. 0.9/12는 일부 genuine reference와 basin을 보류했다.
4. **두 radial 성분은 seed 없이 한 후보를 이룰 수 있다.** Pair 036에서 확인했다. 높은 level에서는 candidate의 다른 부분을 나누는 비용이 생긴다.
5. **Local q는 서로 다른 운동을 드러낸다.** Pair 036 outer 580 km/s와 trailing 200 km/s가 사례이며 T10도 200 km/s였다.
6. **Displacement-specific q는 permissive feasibility보다 더 많은 정보를 제공했다.** 필요한 속도에서 zero가 흔했고 synthetic sequential edge 오류를 제거했다. Real edge precision은 측정하지 않았다.
7. **Full profile은 mode의 폭과 유사성을 비교할 수 있다.** Shape-only는 약한 구조에도 높을 수 있고 required speed의 지원 여부를 직접 검증하지 않는다.
8. **전반적인 개선은 입증되지 않았다.** Joint conjunction에서 edge가 크게 감소했지만 실제 component 수가 29→60이었고 causal outer/trailing 결합도 지연 또는 누락됐다.
9. **독립 nearby 구조의 양호한 일부 분리는 유지됐다.** Nearby synthetic에서는 다른 spatial/transitive 경로를 통해 false merge가 남았다.
10. **하나의 provisional CME ID에 여러 local velocities가 존재할 수 있다.** 속도 제약은 temporal continuation에만 적용했다.
11. **Pair 39–40에는 evidence loss와 reference overlap 변화가 함께 있다.** 원본 outer signal이 이미 약해졌다. q를 추가해도 late dominant overlap은 해소되지 않았다.
12. **전체 q archive 재생성의 근거는 아직 부족하다.** 후속 검증이 필요하다면 우선 adjacent q가 없는 2024 matched intervals와 evidence가 충분한 2010 비교에서 사전에 정의한 edge 진단을 재평가할 수 있다. 이번 실험에서는 q 재생성을 하지 않았다.

## 재현 및 검증

최종 결과는 v03다. v01과 v02는 development runs로 분리했다. 구현 후 선택 regression **31개 통과**, stage wall time 합계 **62.31초**, 개별 process peak RSS **948.18 MiB**였다. 2010 evaluation은 32.57초, 20240503/20240510 local diagnostics는 각각 4.47/5.96초였다. 병렬 stage가 있어 stage 합계와 elapsed time은 다를 수 있다.

최종 검증에서 **79개 SHA-256**, configuration source/input hashes, D13 baseline, 모든 q parity, no-gap edge 시간 순서, joint support의 endpoint availability, zero-bin nearest의 NA, 11-frame GIF/PNG ZIP 및 전체 24 PNG ZIP의 CRC를 확인했다. Protected main은 시작과 같은 HEAD에서 clean이었다. 이전 research outputs를 보존했고 원격 push는 수행하지 않았다.

빈 run ID를 사용한다. Pair 036 audit, q audit, synthetic controls 순으로 완료한 뒤 날짜별 계산을 진행한다.

    cd /home/aababc/stereo_cor2_ret
    export PYTHONPATH="$PWD:/home/aababc/stereo_cor2_clean"
    export MPLBACKEND=Agg MPLCONFIGDIR=/tmp/ret-d15-mpl NUMBA_CACHE_DIR=/tmp/ret-d15-numba OPENBLAS_NUM_THREADS=1
    RET_PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
    "$RET_PY" -m pytest -q tests/test_ret_{velocity_affinity,direct_fuzzy,fuzzy_connectivity,local_motion,region_connectivity}.py tests/test_d{10_motion_masks,9_outward_ridges,8_evidence_volume,7_sequential_gaussian,6h_height_gaussian,6_angular_tracker,5_angular_profile_fitting}.py
    for STAGE in audit q_audit synthetic 20101212 20240503 20240510 assemble; do
      "$RET_PY" -m experiments.ret_tracking.ret_experiment regions --policy velocity --run-id repro01 --stage "$STAGE" || break
    done

WSL에서 주요 확인용 figure와 GIF를 연다. 3D에서는 display subsampling을 적용했다. 실제 region color는 method마다 독립적인 numerical ID다. Method 사이 같은 색을 identity correspondence의 증거로 읽지 않는다.

    OUT=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d15_velocity_aware_association/v03
    for FIG in "$OUT"/audit/Pair036*.png "$OUT"/q_audit/*/*.png       "$OUT/20101212/Pair036_method_comparison.png" "$OUT/20101212/Pair038_039_velocity_links.png"       "$OUT/20101212/comparison_3d.png" "$OUT/20101212/representative.gif"       "$OUT/20101212/representative_contact_01.png" "$OUT/20101212/representative.zip" "$OUT/diagnostic_pngs.zip"; do
      explorer.exe "$(wslpath -w "$FIG")"
    done
    (cd "$OUT" && sha256sum -c --quiet artifacts.sha256)

[정량 및 membership arrays](experiments/ret_tracking/results/ret_d15_velocity_aware_association/v03/) · [Configuration](experiments/ret_tracking/results/ret_d15_velocity_aware_association/v03/configuration.json) · [Regression](experiments/ret_tracking/results/ret_d15_velocity_aware_association/v03/regression.log) · [PNG ZIP](experiments/ret_tracking/results/ret_d15_velocity_aware_association/v03/diagnostic_pngs.zip)
