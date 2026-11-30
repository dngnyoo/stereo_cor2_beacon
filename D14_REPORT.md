# RET-D14 | Direct Fuzzy Evidence Tracking

## 보존 및 범위

RET branch experiment/ret에서 D13 source 8365d3d150eeb62d309600855f9e7587252c575e를 확인했다. D13 v02의 SHA-256 138개 및 선택 회귀 24개를 검증한 뒤 보고서, configuration, manifest를 **8d77fa13abb9a0ae631f151ca971d4da19dae238**에 보존했다. Annotated tag는 **ret-d13-verified**다. D14의 실행 source는 **f16db4e0427bd1430634741b1a31fddb3a99efdc**다. Protected main 91dc8df242f4e88c6c114acc287bc9d399324477의 renderer 및 tracking comparison hashes는 D13 checkpoint와 일치했다. [D13 checkpoint](experiments/ret_tracking/docs/RET_D13_CHECKPOINT.md)

D8 v02 절대 RET와 validity, D9 R1, D10 v04 M1/M2 masks, D11–D13 graph 기록, ST0/RD/P04, 원본 q archive를 재사용했다. D8의 Angular Sum, D9 qualified ridge center와 D10 M1, D10 M2A1과 D13 core coordinates의 일치를 확인했다. D13 baseline-equivalence 기록도 확인했다. QC-excluded frame은 분석 graph에서 제외하지만 원래 배열과 상태는 보존했다. Time interpolation 및 추가 normalization·smoothing을 하지 않았다.

## 구현

**E0**의 기준은 archive accepted segment 안의 valid positive RET다. 원래 valid zero와 QC/invalid는 별도 집계한다. Patch overlap은 원본 P04 footprint, 물리 reference 비교는 archived B2 T7/T8/T9/T10에 한정했다. Reference는 graph 입력에서 제외했다.

**E1/E2**는 원래 x를 유지하고 common λ 0.5/1/2/5 각각에 linear min(1,x/2λ), rational x/(x+λ), exponential 1−exp(−ln(2)x/λ)를 계산했다. 모두 x=λ일 때 0.5이며 true zero는 0, invalid는 NA다. Linear saturation은 높은 값에서 동률을 만든다. 단조 map의 독립 cut은 원본 threshold에 대응하며 새 물리 정보를 제공하지 않는다. 세 날짜에 같은 설정을 사용했다. Positive 전체, M2B, M2A1에 같은 변환을 적용했다.

**E3**는 rational λ=1을 고정해 같은 segment의 앞 관측에서 즉시 이웃 PA ±1°, D9의 2000 km/s와 실제 UTC가 허용하는 0 이상 radial displacement를 모두 순회한다. 5×5의 mutually valid cells에서 두 membership 값의 min 합을 max 합으로 나눈다. 양쪽이 positive인 voxel pair가 적어도 두 개 있어야 비교한다. Constant PAs나 signal tails는 이 조건을 통과할 수 있다. 최강 incoming overlap을 각 current voxel에 저장하며 source별 최고 edge와 displacement는 따로 저장한다. Tie는 동일 PA, 작은 radial step 우선의 순회에서 먼저 만나는 값으로 해결한다. Collective 표에서는 인접 source 중 동일 preferred translation의 독립 위치를 센다. 분모는 preference가 정의된 5×5 source이며 unweighted와 source evidence membership으로 가중한 비율을 따로 남긴다. 어떤 target도 정의된 incoming이 없으면 NA로 보존하며 evidence-only baseline을 사용할 수 있다. min/product는 motion available에서만 계산했다. ST0, P04는 독립적인 current comparison에만 사용했다.

**E4**는 D13의 strictly positive affinity threshold connected components와 같은 연결 연산을 implicit lattice에서 수행했다. E4A는 8-neighbor spatial 및 UTC bound 안의 local outward 0/1-bin temporal adjacency에서 endpoint min을 쓴다. E4B는 spatial absolute strength ratio와 temporal fuzzy Jaccard 또는 collective fraction을 사용한다. E4C는 그 관계에 endpoint evidence를 min으로 결합한다. Explicit long radial identity edges는 사용하지 않았다. Full E4 motion graph는 source당 top-1 edge로 제한하며, 전체 positive voxel과 spatial edges는 유지한다. M2B/M2A1 감도 비교는 full-domain E3 top-1 graph를 해당 유도 subgraph에 제한한 것으로, 각 mask 내부에서 best motion을 다시 고르지 않았다. 0/0.2/0.5/0.8 levels는 진단 sweep이다. Continuous motion은 past→current이고 retrospective graph labels는 전체 temporal interval을 사용한다. 별도 causal identity 발행이나 seed propagation은 시험하지 않았다.

### 계산량과 bounded control

| date | Valid positive vertices | D13 M2A1 vertices | Temporal pair 상한 | Edge당 16 B로 단순 저장 시 spatial 포함 상한 |
|---|---:|---:|---:|---:|
| 20101212 | 1,577,777 | 7,886 | 182,859,435 | 2.82 GiB |
| 20240503 | 3,379,752 | 3,260 | 449,950,815 | 6.91 GiB |
| 20240510 | 3,308,898 | 12,373 | 436,835,835 | 6.71 GiB |

Pooled distribution과 후보 상한을 preflight에 기록했다. 자료를 22-frame phase로 나누어 계산하며 각 chunk의 첫 target은 원 archive의 직전 관측을 읽는다. Motion 후보 전체를 점수화하되 graph storage에서는 top-1을 남겼다. 수치 pruning은 temporal edge에만 적용됐다. 양수 voxel이나 observed evidence mass를 제거하지 않았다. Pair 32–49의 full-PA bounded 진단 및 Pair 38→39의 50,593-vertex unpruned 대조를 먼저 실행했다. Level 0.5에서 E4B component 수는 top-1 3,518 대 unpruned 3,088이었고, E4C는 양쪽 41,296이었다. 낮은 level 0의 E4B는 59 대 13이어서 top-1이 정확한 전체 hierarchy를 보존한다고 볼 수 없다. [Bounded 대조](experiments/ret_tracking/results/ret_d14_direct_fuzzy_evidence/v02/bounded/unpruned_comparison.csv)

## 합성 결과

D12/D13의 pre-mask 28개 사례를 shared synthetic path에서 재생성했다. 추가 5개는 weak coherent CME, strong isolated peak, diffuse positive bridge, threshold 아래로 감쇠하는 신호, 동일 projected data를 공유하는 독립 구조다. Truth는 평가에만 사용했다. Truth mass 범위는 각 frame/PA의 지정 중심에서 ±2 radial bins이며 fragmentation과 false merge는 truth centerline ID 교차로 평가했다.

| Level 0.5 direct positive domain | E4A truth fragmentation / false merges | E4B overlap | E4C joint |
|---|---:|---:|---:|
| Weak coherent CME | 29 / 0 | 0 / 0 | 29 / 0 |
| Below ridge threshold | 3 / 0 | 0 / 0 | 3 / 0 |
| Rapid outward | 9 / 0 | 0 / 0 | 0 / 0 |
| Slow repeated bins | 0 / 0 | 0 / 0 | 0 / 0 |
| One CME with outer/trailing | 1 / 0 | 1 / 0 | 1 / 0 |
| Nearby independent | 0 / 1 | 0 / 1 | 0 / 1 |

Weak coherent CME는 M2A1에서 truth mass 0%, all-positive에서 100%였다. E4B에서는 truth가 한 region이었으나 전체 후보는 31개였다. Threshold 아래로 감쇠하는 case에서 M2A1은 truth mass 79.5%를 유지했고 다시 all-positive에서 100%였다. Joint threshold는 약한 true voxel을 삭제하지 않아도 link를 차단해 singleton으로 남긴다. Strong isolated noise는 temporal match를 얻지 못했지만 high evidence singleton으로 남았다. Diffuse bridge control은 level 0.5에서 true-events를 합치지 않았고, 같은 조건의 nearby independent case는 여전히 합쳐졌다. 다른 사건으로 정의한 identical projected evidence와 한 CME의 outer/trailing은 같은 graph 출력이었다. 이 해석 차이는 자료에서 식별되지 않는다. [합성 전체 CSV와 그림](experiments/ret_tracking/results/ret_d14_direct_fuzzy_evidence/v02/synthetic/)

## 2010-12-12 evidence loss 및 association

| Mask | 양수 voxels | Absolute RET mass | 원본 대비 mass |
|---|---:|---:|---:|
| 원본 | 1,577,777 | 295,262.51 | 100% |
| D9 qualified R1 = M1 | 2,813 | 10,983.65 | 3.7% |
| M2A1 | 7,886 | 30,130.98 | 10.2% |
| M2A2 | 11,579 | 43,888.19 | 14.9% |
| M2A4 | 18,275 | 66,418.96 | 22.5% |
| M2B | 49,822 | 114,343.86 | 38.7% |

Pooled positive voxels 8,266,427개의 median은 0.01827, P90 0.2761, P95 0.5714, P99 1.9021이었다. 모든 λ를 pooled data와 별개인 동일 diagnostic scale로 유지했다.

Outer reference 안의 원본 mass는 Pair 34/36/37에 3068.19/5590.65/3203.32였다. M2A1은 각각 862.26/1159.13/919.80을 유지했다. Pair 38–40의 원본은 139.01/258.71/237.13, M2A1은 48.80/79.08/86.95, M2B는 139.01/238.78/219.69였다. 즉 Pair 38 이후에는 원본 reference support 자체가 먼저 크게 줄었다. 잔여량 중 일부는 narrow mask에서 빠졌고 basin에서는 남았다. Pair 41–43의 원본 outer reference는 0.23/0.02/6.26으로 감소했고 M2A1과 M2B 교차는 0이었다. 해당 reference 안의 retained bins는 FOV 최외곽 bin과 교차하지 않았다. 이는 해당 patch reference로 실제 leading front의 FOV exit을 증명할 수 없음을 뜻한다. D8의 흔적은 reference 외부에도 존재할 수 있다. [Outer disappearance audit](experiments/ret_tracking/results/ret_d14_direct_fuzzy_evidence/v02/20101212/outer_signal_disappearance.png)

Pairs 34–44 outer reference mass 중 dimensionless cut 0.5 이상 비율은 evidence-only 95.8%, motion-only 82.6%, min 80.0%, product 78.0%였다. Trailing은 85.7%/99.0%/85.7%/82.8%였고 T10은 94.2%/98.4%/93.1%/89.8%였다. Product가 낮은 genuine evidence도 줄이는 결과다. 이 계산은 reference에 속한 원본 mass 합을 분모로 하며 fuzzy membership sum을 mass로 바꾸지 않았다.

Raw E3 motion은 전체 1,577,777개 중 1,457,104개 voxel에 정의됐다. Pair 38→39에서 양수 endpoints 후보 2,010,807개, preferred sources 25,092개였다. Median preferred displacement는 8 bins, 두 양수 endpoint가 유효한 5×5 pairs의 중앙 수는 22, 같은 translation의 독립표는 6이었다. Collective unweighted/weighted median은 0.273/0.261이었다. Pair 39의 current P04 위 overlap 중앙값은 0.923, 외부는 0.744였다. P04 밖에서도 높은 overlap이 흔했고, 누적 tail·background와 현재의 genuine support가 섞일 수 있다. Gap 직후 Pair 33에서 incoming은 unavailable이다. Pair 34는 raw evidence가 즉시 존재했지만 Pair 33과의 median overlap이 거의 0이었다. 즉시 evidence 표시와 motion 확인의 차이를 보여준다.

Full positive graph의 level 0.5에서는 E4B overlap과 E4C joint가 Pair 36에서 outer/trailing/T10을 각각 하나의 dominant component에 포함했고 Pair 38–40에도 합쳐져 있었다. Pair 39–40 D13 reference overlap 사례와 달리 D14에서는 세 reference가 실제로 같은 graph component에 놓였다. E4B level 0.5 최대 component의 mass 187,285.95는 원본 295,262.51의 63.4%였다. E4C는 largest component mass를 124,996.84로 줄였으나 같은 대표 reference merger는 남았다. 반대로 singleton이 많아 전체 component 수는 E4B 약 13.5만에서 E4C 약 151.9만으로 늘었다. D14에서는 explicit Pair 49 장거리 radial identity edge를 만들지 않았지만, 배경을 지나는 다른 경로로 region이 연결될 수 있다. 이 결과로 seed/competitive membership 단계는 진행하지 않았다.

## 추가 관측 및 archived velocity evidence

| Date | D9/M1 mass | M2A1 | M2A2 | M2A4 | M2B | E3 available / all positive |
|---|---:|---:|---:|---:|---:|---:|
| 20101212 | 3.7% | 10.2% | 14.9% | 22.5% | 38.7% | 92.35% |
| 20240503 | 1.4% | 4.0% | 6.4% | 10.5% | 18.9% | 98.83% |
| 20240510 | 3.0% | 8.0% | 11.1% | 16.0% | 29.4% | 98.21% |

원본과 masks는 같은 절대 RET mass units다. Availability는 비교 가능성을 뜻하며 outward classification의 비율과 다르다.

- **20240503 PA 110°** Pair 100/121/124에서 M2A1 support는 비었지만 원본 양수 bins가 55/59/94개였다. 최대 evidence membership은 0.447/0.062/0.109, 최대 motion은 0.874/0.125/0.908이었다. 높은 motion similarity가 있어도 낮은 절대 증거 및 streamer 방향 구조가 남는다. E4B overlap level 0.5의 최대 component는 전체 evidence mass의 86.2%를 포함했다.
- **20240510 PA 24°** Pair 120 gap 직후에는 양수 원본이 있어도 motion comparison이 unavailable이었다. Pair 132/134/137의 maximum evidence membership은 0.864/0.871/0.862, maximum motion은 0.994/0.996/0.996이었다. 세 시각의 evidence membership ≥0.5 voxel은 같은 E4B component로 이어졌다. 다만 E4B 최대 component가 전체 mass의 58.9%였으므로 NE identity가 정밀하게 분리됐다는 근거로 보기는 어렵다.
- **Warm-up** 2010 Pair 15 PA 110°는 D13 core가 비었지만 direct domain에는 양수 92 bins가 있었다. 최대 evidence membership 0.421에 비해 motion 최대는 0.94였다. Motion map에는 약한 배경의 유사성도 포함된다. Pair 32→33에 연결하거나 과거 ID를 이어 붙이지 않았다.

q archive는 2010/20240503/20240510에 각각 **31/3/4** 관측이 있었다. 저장된 양수 outward hypotheses는 20–2000 km/s의 100개 채널이다. 원래 differential score의 음수는 LOCALIZATION 단계의 max(0,diff)에서 이미 clip됐으므로 signed negative range는 이 archive로 복원할 수 없다. 저장 validity/radius는 D8과 같았고 valid에서 velocity max가 D8 projection과 정확히 같았다. PA 100° Pair 36, r≈65.2 px에는 dominant 580 km/s와 secondary 1420 km/s peak, half-max 이상 6 channels가 있었다. 같은 Pair의 PA 110°, r≈43.1 px에는 200/500 km/s 모드, half-max 이상 7 channels가 있었다. PA 110° Pair 42에는 280/60 km/s 모드가 보였다. 해당 위치에서 전체 profile을 비교하면 maximum projection에서 사라지는 다중 모드와 폭을 읽을 수 있다. Secondary peak의 물리적 kinematic interpretation과 시간 연속성은 전체 q가 없으므로 검증하지 못했다. [속도 profile](experiments/ret_tracking/results/ret_d14_direct_fuzzy_evidence/v02/20101212/velocity_profiles.png)

## 연구 질문에 대한 답

1. D9/M1은 날짜별 원본 mass의 **96.3–98.6%**, M2A1은 **89.8–96.0%**를 제외했다. M2B에서도 61.3–81.1%가 제외됐다.
2. Pair 38–40 outer reference에는 원본 RET가 남았고 좁은 mask가 추가로 일부를 줄였다. Pair 41–43에는 reference 안의 원본부터 거의 사라졌다. FOV exit과 reference mismatch를 이 자료로 단정할 수 없다.
3. Direct map은 fixed mask에서 없었던 synthetic weak coherent signal을 보존했다. 실관측에서 복원된 낮은 신호의 physical class는 별도 확인이 필요하다.
4. Monotonic mapping의 개별 cut은 원본 RET cut과 같은 evidence ordering을 유지한다. 개선 가능성은 mapping 이후 neighborhood 비교에 있다.
5. Fuzzy overlap은 빠른 propagation 및 약한 coherent signal을 연결할 수 있었다. 배경 및 streamer 방향에서도 높은 값이 나왔다.
6. Continuous motion은 binary ridge의 대체 측정량으로 사용할 수 있지만 이 실험의 graph는 independent event의 false merge와 background chaining이 많았다. 현재 결과로 완전 대체를 승인할 수 없다.
7. Min과 product는 불충분한 motion을 반영하지만 약한 genuine support도 억제했다. Outer reference의 0.5-cut에서 evidence-only 95.8%, product 78.0%였다.
8. 낮은 positive background를 포함하면 큰 component가 형성됐다. 20240503 E4B 0.5의 최대 component는 mass 86.2%였고 graph에 많은 isolated vertex도 남았다.
9. Mandatory narrow core 없이 같은 candidate에 outer/trailing을 둘 수 있었다. 대표 Pair 36에서는 T10까지 동시에 합쳐져 별도 membership 증거가 필요하다.
10. Separated synthetic은 분리됐지만 nearby independent는 계속 합쳐졌다. 동일 projected evidence의 물리 해석을 graph로 판별할 수 없다.
11. q profile에는 dominant velocity 외에 secondary peaks, support breadth 및 모드별 진폭이 있다. Signed 음수 및 없는 timestamp는 복원할 수 없다.
12. Streamed scoring 및 source top-1 graph는 세 날짜에서 실행 가능했다. 완전한 무가지치기 sequence graph는 이 run에서 검증하지 않았다.
13. D9/D10 없이 evidence representation을 구성할 수 있음은 확인했다. Production association에서 해당 단계를 안전하게 제거할 근거는 얻지 못했다.
14. 원본 evidence의 약화, projection의 velocity-mode 손실, D10 narrow mask에 의한 누락은 representation의 한계다. Positive-background chaining과 T10 합병은 expanded graph association의 한계다.

## 재현과 검증

최종 run은 v02다. 선택 regression **27개 통과**. Synthetic·bounded·각 날짜 full phase와 17개 motion chunks의 runtime 합은 **220.73초**, 개별 process 최대 RSS는 **1097.28 MiB**였다. 병렬 chunk가 있어 sum은 실제 elapsed time과 다르다. Shared runner에서 다음 순서로 비어 있는 run ID를 사용한다.

    cd /home/aababc/stereo_cor2_ret
    export PYTHONPATH="$PWD:/home/aababc/stereo_cor2_clean"
    export MPLBACKEND=Agg MPLCONFIGDIR=/tmp/ret-d14-mpl NUMBA_CACHE_DIR=/tmp/ret-d14-numba OPENBLAS_NUM_THREADS=1
    RET_PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
    "$RET_PY" -m pytest -q tests/test_ret_{direct_fuzzy,fuzzy_connectivity,local_motion,region_connectivity}.py tests/test_d{10_motion_masks,9_outward_ridges,8_evidence_volume,7_sequential_gaussian,6h_height_gaussian,6_angular_tracker,5_angular_profile_fitting}.py
    run() { "$RET_PY" -m experiments.ret_tracking.ret_experiment regions --policy direct_fuzzy --run-id repro01 "$@"; }
    run --stage synthetic
    run --stage bounded
    for DAY in 20101212 20240503 20240510; do
      N=7
      if [ "$DAY" = 20101212 ]; then N=3; fi
      for ((K=0; K<N; K++)); do
        run --stage motion --date "$DAY" --chunk "$K" || break
      done
      run --stage "$DAY" || break
    done
    run --stage assemble

다음 WSL 명령으로 주요 figure, 대표 animation 및 export archive를 연다. 3D plot은 표시용 subsampling이다.

    OUT=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d14_direct_fuzzy_evidence/v02
    for DAY in 20101212 20240503 20240510; do
      for FIG in absolute_evidence_loss_3d.png fuzzy_mapping_comparison.png continuous_motion_maps.png orthogonal_views.png velocity_profiles.png representative.gif representative_contact_01.png representative.zip; do
        explorer.exe "$(wslpath -w "$OUT/$DAY/$FIG")"
      done
    done
    for PAIR in 034 036 038 039 040 042 044 049; do
      explorer.exe "$(wslpath -w "$OUT/20101212/Pair${PAIR}_review.png")"
    done
    for FILE in "$OUT/20101212/outer_signal_disappearance.png" "$OUT"/bounded/*.png "$OUT"/synthetic/*.png "$OUT/diagnostic_pngs.zip"; do
      explorer.exe "$(wslpath -w "$FILE")"
    done
    (cd "$OUT" && sha256sum -c --quiet artifacts.sha256)

[정량 결과·motion arrays·GIF](experiments/ret_tracking/results/ret_d14_direct_fuzzy_evidence/v02/) · [설정 및 source/input hashes](experiments/ret_tracking/results/ret_d14_direct_fuzzy_evidence/v02/configuration.json) · [회귀 로그](experiments/ret_tracking/results/ret_d14_direct_fuzzy_evidence/v02/regression.log) · [PNG ZIP](experiments/ret_tracking/results/ret_d14_direct_fuzzy_evidence/v02/diagnostic_pngs.zip)

최종 검증에서 **144개 SHA-256**, configuration source/input hashes, positive membership, gap/QC frame의 motion 부재, D9 bound 이내 radial displacement, min/product의 NA mask와 수치 재현을 확인했다. 날짜별 GIF 11/3/4 frames와 PNG ZIP을 대조했고 전체 43 PNG archive의 CRC를 검증했다. v02 총 저장량은 305 MiB다. Protected main은 같은 HEAD에서 clean 상태였다. 이전 run과 production 코드를 보존했고 원격 push는 수행하지 않았다.
