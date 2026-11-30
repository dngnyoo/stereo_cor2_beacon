# RET-D12 | Local Motion Coherence Tracking

## 결론

Local motion matching은 D11의 과도한 temporal fan-out을 크게 줄였다. 2010년 전체에서 L0의 temporal edge 135,519개는 L1 local top-3에서 21,587개, L3 joint에서 3,338개였다. L3 coherence-supported radial identity는 Pair 49의 장거리 radial link를 제외하면서 Pair 36의 outer/trailing을 한 후보에 유지했다. 다만 Pair 39–40에서 outer의 dominant reference overlap이 T10 쪽 후보로 옮겨가는 문제는 남았다. 더 엄격한 L4 coverage는 해당 두 frame에서 outer와 T10을 다른 ID로 분리했지만, trailing fragmentation이 증가했다. 현재 결과로 운영 설정을 선택할 근거는 부족하다.

## 보존 및 입력

D11 v02의 105개 SHA-256과 D11 관련 regression 19개를 검증한 뒤 D11 report와 manifest를 commit **91e7c6b2fab5d3d393a5daabf71a0a34db8c7d03**에 보존했다. Annotated tag **ret-d11-verified**는 이 commit을 가리킨다. D11의 실제 source는 **baf7d51dc47af1dd5aaadac94ba5c1434ca52c5f**, D12 v02의 source는 **52458b58b330ee05d035af87b1cac835edf7c2f9**다. Protected main **91dc8df242f4e88c6c114acc287bc9d399324477**에서 관련 renderer 및 tracking comparison source의 SHA-256을 기록했다. [D11 보존 기록](experiments/ret_tracking/docs/RET_D11_CHECKPOINT.md)

D8 v02 absolute volume, D9 v01 R1, D10 v04 height 2 M2A1/M2B, D11 v02 labels 및 edges, archived ST0/RD/P04와 available q를 읽었다. UTC, circular PA, radius, QC, observation segment와 validity를 검증했다. RET를 재계산하거나 보간하지 않았다. L0는 세 날짜에서 D11 C1_neighborPA, C2_core, C2_hybrid의 mask와 membership을 재현했다. Archived C2 graph의 source/target/edge-kind 순서도 일치했다. C1은 동일 graph에서 kind 2만 제외하며 hybrid는 C2의 edge를 공유한다. [Baseline equivalence](experiments/ret_tracking/results/ret_d12_local_motion_coherence/v02/baseline_equivalence.csv)

## 방법

모든 후보는 D11 허용 edge에서 시작했다. Temporal displacement는 같은 segment의 연속 관측에서 D9의 0–2000 km/s 과거 convention과 실제 UTC로 계산하고 ΔPA는 −1/0/+1°다. Same-frame spatial edges는 그대로 유지했다. Radial identity edge는 별도 kind로 보존했다. Temporal filtering은 core voxel 자체를 제거하지 않는다. Hybrid는 core ID를 고정하고 같은 frame/PA에서 basin run을 확장한다. 두 core ID 이상의 basin support는 conflict로 기록하고 여분 voxel을 보류했다.

| 설정 | 규칙 |
|---|---|
| L1 R1/q top-1·3 | Source에서 가장 가까운 1-bin 이내의 R1 center가 같은 transition에서 움직인 Δbin 또는 source의 archived dominant q displacement를 사용. ±1 bin 이내 preference. Estimate가 없으면 abstain |
| L1 local top-1·3 | 5×5 translated binary support에서 intersection ≥2인 edge를 Jaccard로 순위 지정 |
| L2 strict/mutual top-k | Source 및 destination 양쪽 ranking에 들 때 채택. Neighborhood variant는 인근 preferred translation ≥3개가 ≥2 PA bins에서 일치하면 reciprocal top-3 밖의 edge도 허용 |
| L3-A | 3×3/5×5/7×7, common valid cell만 비교. Intersection ≥2 및 Jaccard ≥0.25에서 source top-3 |
| L3-B | Absolute RET pattern의 local cosine ≥0.8과 support intersection ≥2에서 source top-3 |
| L3-C | 5×5에서 서로 다른 source의 top-1 translation이 해당 ΔPA/Δr과 일치하는 횟수 및 비율. ≥3 및 ≥1/3 또는 ≥5 및 ≥1/2. 분모는 neighborhood 내 active source voxels이며 estimate 없는 source도 포함 |
| L3 joint | L3A_5, L3B_5, L3C_3의 교집합 |
| L3 radial identity | Joint와 별도로 identity 없음, original D11 radial links, coherence-supported radial links 비교. 마지막은 ±1° 이웃의 두 radial centers가 ±1 bin 안에 대응하고 두 center에 각각 local predecessor가 있을 때만 원래 link를 허용 |
| L4 count / coverage | Same-frame spatial components 사이의 L3 joint votes. Count는 고유 source와 destination 각각 ≥3. Coverage는 각 측의 admissible candidate boundary endpoints 대비 accepted unique endpoints ≥25%, 각 측 PA bins ≥2도 요구 |

3/5/7 bins는 PA 방향 3/5/7° cell 폭, radius 방향 약 3.02/5.03/7.04 px 폭이다. Sample-center span은 각각 2/4/6 spacing이므로 2/4/6°와 약 2.01/4.02/6.03 px다. Local overlap의 source/destination coverage 분모는 mutually observable cells에 있는 각 측 support 수다. Cosine은 양쪽 norm이 양수일 때만 정의된다. Constant positive neighborhoods는 cosine이 높아도 구별력이 낮고, source와 destination 모두 single support인 경우 intersection 조건으로 제외한다. Tie는 endpoint 순으로 결정했다. Consensus에서는 한 source가 한 번만 투표하며 정확히 같은 translation의 destination은 서로 다르다. PA 변화와 radial displacement의 불일치가 생기면 경계가 좁아지는 trade-off가 있다.

L4의 causal gate는 한 transition 내에서 계산하며 future component를 이용하지 않는다. 여러 transition에서 strict-mutual subregions 사이에 동일 relationship이 반복되는지는 retrospective CSV로 별도 저장했다. 여기서는 추가 merge gate로 사용하지 않았다. Rank와 votes를 단일 가중 loss로 합치지 않았다. Q-only는 archive가 없는 곳에서 후보를 만들지 않으므로, q agreement 상승은 적용 범위가 바뀐 조건부 지표다.

Causal replay는 archived causal M2A1 및 해당 target timestamp까지의 R1 step을 사용했다. Ranking과 backward check는 같은 두 관측에만 의존한다. D11과 같은 chronological union을 사용해 과거에 공개한 label을 보존했다. D10의 first motion confirmation과, D12 graph에서 reference가 같은 published ID에 놓이는 시점을 별도로 비교했다.

## 합성 검증 28개 case

D11의 20개 case에 accelerating, decelerating, 시간상 brightness decay/increase, weak-near-strong, redundant bridge, correlated noise, persistent tails를 추가했다. Evaluation용 truth는 graph 입력에서 제외했다. Centerline ID overlap으로 fragmentation과 false merging을 분리했고, ±2 radial bins에서 truth evidence retention을 계산했다. Displacement error는 truth center에서 출발하여 동일 event의 target PA/time center를 참조할 수 있는 edge만 집계했다. Center label이 없는 edge는 실제 false로 간주하지 않았다.

| Case | L0 C2 | L2 strict mutual | L3 joint | L3 coherent identity | L4 coverage |
|---|---:|---:|---:|---:|---:|
| Rapid outward | 1 | 1 | 1 | 1 | 1 |
| Slow repeated-bin | 1 | 1 | 1 | 1 | 1 |
| Angular expansion | 1 | 1 | 2 | 2 | 2 |
| Fast outer + slow trailing | 1 | 11 | 2 | 1 | 2 |
| Same-PA simultaneous independent | 1* | 11 | 2 | 1* | 2 |
| Same-PA sequential independent | 1* | 1* | 1* | 1* | 1* |
| Nearby independent | 1* | 1* | 1* | 1* | 1* |
| Single weak bridge | 1* | 1* | 1* | 1* | 2* |
| Redundant bridges | 1* | 1* | 1* | 1* | 3* |
| Random isolated noise | 1 | 22 | 22 | 22 | 22 |
| Spatially correlated noise | 1 | 4 | 6 | 6 | 12 |

표는 retrospective candidate 수이며 *는 하나 이상의 ID가 서로 다른 truth와 겹쳤음을 나타낸다. Nearby independent의 직접 cross-truth center edges는 L0 13개, L3 joint 3개, strict mutual 0개였지만 모두 false merge가 남았다. 같은 frame spatial 또는 간접 transitive 경로로 연결할 수 있기 때문이다. Sequential same-PA는 L0 7개에서 joint 3개로 직접 cross-center links가 줄었지만 shared ID가 남았다. Weak/redundant bridge는 L4에서 일부 조각이 분리됐어도 truth 사이 false merge는 해소되지 않았다.

L3 joint는 rapid case의 평균 displacement error를 0.67→0 bin, slow repeated case를 0.57→0 bin으로 줄였다. 이 수치는 truth center에서 평가 가능한 edge만 사용했으므로 실제 데이터의 오차로 외삽할 수 없다. Brightness decay/increase는 L3B와 joint에서 각 1개 ID였다. Angular expansion은 L3A에서 1개, L3B 및 joint에서 2개였다. 동일 PA의 outer/trailing 및 simultaneous independent는 의도적으로 동일 projected observations를 사용하므로 coherence-supported radial identity가 둘 다 결합했다. Isolated noise의 temporal edges는 23→0으로 사라졌지만, core noise voxels 자체가 삭제되지는 않아 22개의 disconnected 후보가 남았다. Correlated noise에서도 L3 joint가 101개 temporal links를 유지했다. Temporary missing 및 long gap은 연결하지 않았으며 wraparound는 1개 ID였다. Weak near strong에서는 D10 support가 약한 성분을 잃어 edge 선택만으로 복원할 수 없었다. [합성 CSV와 실패 그림](experiments/ret_tracking/results/ret_d12_local_motion_coherence/v02/synthetic/)

## 2010-12-12 대표 평가

| 방법 | Temporal edges | Max destinations | Max predecessors | 전체 regions |
|---|---:|---:|---:|---:|
| L0 C2 | 135,519 | 61 | 59 | 6 |
| L1 R1 top-3 | 18,784 | 3 | 7 | 8 |
| L1 q top-3 | 13,950 | 3 | 6 | 42 |
| L1 local top-3 | 21,587 | 3 | 26 | 7 |
| L2 strict mutual | 3,513 | 1 | 1 | 22 |
| L2 mutual top-3 | 13,432 | 3 | 3 | 10 |
| L2 neighborhood | 15,280 | 3 | 9 | 9 |
| L3A 3/5/7 | 21,569 / 21,426 / 21,202 | 3 | 25 / 26 / 19 | 7 / 7 / 9 |
| L3B 5 | 21,587 | 3 | 23 | 8 |
| L3C ≥3 | 5,816 | 3 | 5 | 22 |
| L3 joint | 3,338 | 2 | 4 | 43 |
| L3 + coherent radial identity | 3,338 | 2 | 4 | 34 |
| L4 count / coverage | 3,302 / 2,756 | 2 | 4 / 3 | 64 / 111 |

L0 q-mode agreement는 10,474/124,679(8.4%), L1 local top-3은 4,145/19,966(20.8%), L3 joint는 1,103/3,111(35.5%)였다. 적용된 edge 집단이 달라지는 조건부 진단이며 물리적 정확도는 아니다. q-only top-1에서는 4,739/5,202가 반-bin 이내였지만 archive 부재 및 source/target 불일치 때문에 region 43개로 나뉘었다.

- **Pair 15, 32–33.** Pair 15 core가 비었고, Pair 32→33 gap을 가로지른 temporal edge는 없다. L0의 warm-up separation이 유지됐다.
- **Pair 36.** L3 joint는 outer 5, trailing 6, T10 7이었다. Coherence-supported radial links를 추가하면 outer/trailing 모두 4, T10은 5였다. Outer와 trailing에 동일 속도를 요구하지 않았다. Pair 38–39의 edge 위치와 5×5 overlap, cosine, 제안 Δr은 별도 그림과 NPZ에 저장했다.
- **Pairs 39–40.** L3 coherent identity에서 outer dominant 5는 T10과 동일했다. L4 coverage에서는 outer 16과 T10 14가 달랐다. 이는 같은 frame에서 reference overlap이 다른 graph ID에 위치한 결과다. L4에서 outer dominant ID가 12→16으로 달라졌고, trailing은 Pair 36–44의 관측 중 여러 ID로 분절됐다. L4를 대표 사건의 전체 continuity 개선으로 해석할 수 없다.
- **Pair 42–44.** Reference patch가 없는 PA에 core가 남을 수 있다. PA 110°의 late support와 뒤쪽 구조는 넓은 evidence extent와 별도로 보존됐다. Trailing의 일부 frame에서는 reference와의 교차가 사라졌으며 hybrid는 Pair 43의 일부 trailing reference를 T10의 ID와 겹치게 했다.
- **Pair 49.** PA 46°, bin 32↔82의 D11 link는 coherence rule을 통과하지 못했다. Joint에 original radial edges를 더하면 총 1,207개가 유지되며 coherence variant는 685개다. Pair 49 link의 배제는 해당 projected 구조가 확정적으로 독립 CME라는 판단과 구분된다.

Causal L0에서는 Pair 36의 outer/trailing이 다른 ID로 출현해 Pair 37에 처음 동일 dominant ID로 나타났다. L3 coherent identity는 Pair 38에서 처음 두 reference가 같은 published ID 348을 공유했다. 2010 대표 사례에서 추가 시간은 약 30분이며, 최초 motion confirmation 약 60분과 별개다. L4 coverage는 Early Pair 36–38에 outer/trailing을 하나로 묶지 못했다. ID history는 각 관측에 공개된 상태로 저장했다.

Pair 38→39에서 L0 / local top-3 / mutual top-3 / L3 joint / L4 coverage의 edge는 10,803 / 1,660 / 1,155 / 223 / 97개였다. 이 transition의 median Jaccard는 각각 0.500 / 0.737 / 0.783 / 0.818 / 0.867이었다. L0에서 median Δbin은 11, L3 joint에서는 7이었다. PA 118°, radius 53.2 px의 최대 fan-out source는 R1에서 약 22-bin 이동을 보였고, 다수의 후보가 높은 cosine을 가졌지만 L3 joint 후보는 없었다. Source 하나의 전면 거절도 한계로 기록했다. 전체 2010 candidate 135,519개의 5×5 Jaccard P10/median/P90은 0.217/0.500/0.765, cosine은 0.974/0.996/0.999였다. Consensus count median은 0, P90은 2였다. 특히 높은 cosine만으로 강한 판별을 기대하기 어렵다. [Local motion 그림](experiments/ret_tracking/results/ret_d12_local_motion_coherence/v02/20101212/local_motion_neighborhoods.png)

필터가 redundancy를 제거하면 graph-theoretic bridge가 오히려 늘 수 있다. 2010년 L0에 bridge 1개가 있었고, L3 coherent identity에는 216개가 있었으며 이 중 208개가 기존 same-frame spatial edge였다. L4 coverage의 345개도 모두 spatial이다. 이 count는 연결의 구조적 취약성을 나타낸다. Physical false merge 건수 또는 weak intensity의 판정과는 별개다.

| Pairs 34–44 reference | Core mass / patch | L3 coherent identity hybrid mass / patch |
|---|---:|---:|
| Outer | 24.2% / 128 of 405 | 95.7% / 322 of 405 |
| Trailing | 18.0% / 34 of 256 | 83.5% / 150 of 256 |
| T10 | 27.3% / 154 of 417 | 86.3% / 332 of 417 |

분모는 reference의 original positive RET mass와 valid polar sample이 있는 original 4×4 patch의 frame별 고유 수다. L3 coherent identity hybrid는 26개의 basin-run conflicts에서 960 extra voxels를 보류했고 L4 hybrid는 269개 conflict에서 10,480개를 보류했다. Total footprint mass와 individual ID의 membership을 분리해 집계했다. [Reference comparison](experiments/ret_tracking/results/ret_d12_local_motion_coherence/v02/20101212/reference_identity_comparison.png)

## 연구 질문에 대한 답

1. **Preferred matching은 temporal fan-out을 줄였다.** 2010 source의 최대 61 destinations가 local top-3에서 3으로 감소했다. 감소한 모든 edge를 물리적 오탐으로 볼 수는 없다.
2. **Strict mutual은 분절을 늘렸다.** Outer/trailing 합성은 11개 후보로 쪼개졌고 실제 2010에서는 top-3보다 regions가 12개 많았다.
3. **Overlap은 isolated hopping을 줄였다.** Isolated-noise temporal edge 23개는 사라졌다. Spatially correlated noise에는 잘못된 edge가 남았다.
4. **Cosine은 brightness 변화에 견고한 사례가 있었다.** Decay/increase 합성은 1개 ID였으나 실제 데이터의 candidate cosine이 대체로 매우 높아, cosine 단독으로는 ambiguous match를 거르기 어려웠다.
5. **Collective displacement는 참조 가능한 edge의 움직임을 더 정확히 골랐다.** 일부 합성에서 displacement error를 줄였으나 동일 CME의 outer/trailing과 angular expansion도 분절했다.
6. **Normalized region coverage는 일부 narrow connection을 제거했다.** 2010 Pairs 39–40의 outer/T10 ID가 달랐지만 single 및 redundant bridge 합성의 false merge는 남았다.
7. **Fast outer와 slow trailing은 coherence-supported radial link로 한 ID에 묶일 수 있다.** Pair 36과 합성에서 확인했고 국소 속도를 별도로 유지했다.
8. **Nearby independent 분리는 불완전했다.** Direct cross-truth center edges가 줄어도 우회하는 same-frame 및 temporal edges가 남았다.
9. **Pair 49의 radial bridge는 coherence rule로 제외됐다.** 원래 D11 radial identity links를 그대로 넣은 sensitivity에서는 남았다.
10. **2010년 Pairs 34–44 전반의 association 개선은 입증되지 않았다.** Pair 36의 그룹은 유지됐으나 후기 outer의 dominant ID 전환이 남았으며, 더 엄격한 L4는 trailing continuity를 악화시켰다.
11. **느린 CME를 보존하는 설정이 있었다.** 합성 repeated-bin은 잘 유지됐다. Slow NE control의 PA별 확인은 아래 표에 정리했다.
12. **대표 2010 outer와 trailing의 causal co-ID는 약 30분 더 늦었다.** D10 motion confirmation과 별개의 association delay이며 operational latency로 일반화할 수 없다.
13. **Same-PA identity, 오래 남는 누적 tails, 순차 사건 경계, 우회 bridge가 미해결이다.** 같은 projected observation의 두 물리 해석은 local motion만으로 구별할 수 없다.

## 2024 benchmark controls

| Date | L0 C2 edge / region | L1 local top-3 | L2 mutual top-3 | L3 coherent identity | L4 coverage |
|---|---:|---:|---:|---:|---:|
| 20240503 | 25,055 / 12 | 7,892 / 13 | 6,227 / 13 | 1,877 / 26 | 1,769 / 57 |
| 20240510 | 252,946 / 13 | 33,426 / 14 | 20,107 / 17 | 5,335 / 51 | 4,494 / 107 |

Retrospective 결과다. Causal L0 / L3 coherent identity / L4 coverage의 prior component merge conflicts는 20240503에서 12 / 9 / 1, 20240510에서 22 / 32 / 6이었다. 적은 merge conflict는 과도한 분할과 함께 나타날 수 있다. 20240503 PA 110°의 Pair 100/121/124에는 D10 core가 없었다. 해당 streamer 및 weak-signal 사례는 D12 classification 결과에 포함할 수 없다. 20240510 PA 24°는 gap 직후 Pair 120에 core가 없었고, Pair 132/134/137은 retrospective L3 coherent identity에서 모두 ID 42, L4 coverage에서 모두 ID 93이었다. Causal L3에서 Pair 132/137은 ID 6566, Pair 134는 D10 causal mask가 비어 있었다. Region count 증가가 NE core의 세 표본에서 ID switch를 일으키지는 않았다. [20240510 3D](experiments/ret_tracking/results/ret_d12_local_motion_coherence/v02/20240510/comparison_3d.png)

## 재현과 검증

D12 전 regression 19개, D12 후 **22개** 통과. Final run v02의 실행 단계 합산 **99.46초**, peak RSS **979.02 MiB**였다. Synthetic 12.91초와 날짜별 32.58 / 19.00 / 34.97초이며, 병렬 실행한 두 stage의 합산 시간은 경과 시간과 다르다. 별도 v01 개발 run은 최종 source checkpoint 이전의 smoke-test다. D8–D11 산출물은 보존했다. Protected main HEAD는 시작과 검증 모두 91dc8df였고 clean 상태였다. 원격 push는 수행하지 않았다.

공통 entry point에서 비어 있는 run 이름으로 재현한다. Baseline equivalence는 synthetic stage에서 먼저 실행된다. Causal label, local edge statistics, distinct boundary-support fractions, bounds, conflict diagnostics, original and hybrid masks는 아래 run에서 읽을 수 있다.

    cd /home/aababc/stereo_cor2_ret
    export PYTHONPATH="$PWD:/home/aababc/stereo_cor2_clean"
    export MPLBACKEND=Agg MPLCONFIGDIR=/tmp/ret-d12-mpl
    RET_PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
    "$RET_PY" -m pytest -q tests/test_ret_local_motion.py tests/test_ret_region_connectivity.py tests/test_d{10_motion_masks,9_outward_ridges,8_evidence_volume,7_sequential_gaussian,6h_height_gaussian,6_angular_tracker,5_angular_profile_fitting}.py
    for STAGE in synthetic 20101212 20240503 20240510 assemble; do
      "$RET_PY" -m experiments.ret_tracking.ret_experiment regions --policy coherence --run-id repro01 --stage "$STAGE" || break
    done

WSL에서 주요 그림과 원본 PNG archive를 연다. 3D overview color는 D11과의 voxel overlap에 의한 표시용 대응이다. 여러 local fragments가 같은 D11 parent color를 공유할 수 있으므로 정확한 ID는 CSV/NPZ 또는 causal panel에서 확인한다.

    OUT=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d12_local_motion_coherence/v02
    for DAY in 20101212 20240503 20240510; do
      for FIG in comparison_3d.png local_motion_neighborhoods.png causal_comparison.png representative.gif representative_contact_01.png representative.zip; do
        explorer.exe "$(wslpath -w "$OUT/$DAY/$FIG")"
      done
    done
    for PAIR in 036 038 039 040; do
      explorer.exe "$(wslpath -w "$OUT/20101212/Pair${PAIR}_review.png")"
    done
    for FILE in "$OUT/20101212/Pair049_identity_bridge.png" "$OUT/20101212/reference_identity_comparison.png" "$OUT"/synthetic/*.png "$OUT/diagnostic_pngs.zip"; do
      explorer.exe "$(wslpath -w "$FILE")"
    done
    (cd "$OUT" && sha256sum -c --quiet artifacts.sha256)

[전체 결과](experiments/ret_tracking/results/ret_d12_local_motion_coherence/v02/) · [설정과 source/input hashes](experiments/ret_tracking/results/ret_d12_local_motion_coherence/v02/configuration.json) · [Regression](experiments/ret_tracking/results/ret_d12_local_motion_coherence/v02/regression.log) · [아티팩트 manifest](experiments/ret_tracking/results/ret_d12_local_motion_coherence/v02/artifacts.sha256)

최종 manifest의 **136개 파일**, configuration의 source/input hashes, temporal candidate의 same-segment 및 outward-displacement 조건, hybrid의 core ID 보존을 확인했다. 날짜별 GIF는 14/3/4 frames이며 해당 PNG ZIP의 frame 수와 일치했다. 전체 diagnostic ZIP에는 PNG 44개가 들어 있고 CRC 검사에 통과했다.
