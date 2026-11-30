# RET-D11 | Direct Motion-aware 3D CME Tracking

## 입력과 재현 상태

D8–D10 source, tests, reports와 artifact manifest를 RET branch experiment/ret의 로컬 commit **6ddd8907f64c51a4e64cdfeb73460ec813f12718**에 보존했다. Annotated tag **ret-d10-verified**는 이 commit을 가리킨다. 최종 D8/D9/D10 run의 artifact 248개에 대해 SHA-256을 확인했다. D11은 해당 checkpoint 위의 direct 3D source revision **baf7d51dc47af1dd5aaadac94ba5c1434ca52c5f**에서 실행했다. Protected main의 HEAD는 **a56e40cf1257cc1b9405b6afaa928c0196bd449f**다. [보존 기록](experiments/ret_tracking/docs/RET_D8_D10_CHECKPOINT.md)

관측 입력은 D8 v02의 (time, PA, radius) absolute RET volume, D9 v01의 자격을 갖춘 R1 archive, D10 v04 height 2의 M2A1/M2B masks, archived ST0와 원본 P04/RD이다. UTC, PA grid, radius, validity, QC, gap, availability를 유지했다. 별도 RET 재계산, 보간, 시간 smoothing, frame-max normalization, Gaussian fitting은 수행하지 않았다. Unmasked D8의 raw positive mass, voxel 수와 이전 관측의 exact-cell overlap은 unmasked_d8_control.csv에 보존했다. Reference patch IDs는 사후 비교에서 처음 사용했다.

## Direct voxel graph

한 graph vertex는 하나의 관측 support voxel이다. Sparse indexed array로 두 voxel과 edge 종류를 보존하고 SciPy의 sparse connected components를 사용했다. PA 359°와 0°는 직접 이웃이다. D8/D10 segment를 넘는 temporal edges는 금지했다. 각 후보 ID의 관측 support는 input mask와 연결된 voxel의 집합이다. Graph edge가 radial gap의 빈 voxel을 만들지 않는다.

| 설정 | Edge / extent |
|---|---|
| C0_6 / C0_26 | Standard 6/26 neighbors. Same-frame 4/8 spatial neighbors와 다음 관측의 동일 voxel 또는 PA·radius 각각 ±1 bin |
| C1_samePA / C1_neighborPA | Same-frame 8 neighbors. Consecutive observations에서 동일 PA 또는 즉시 인접 ±1° 선택. 0 ≤ Δbin ≤ floor(vmax × Δt / Δr + 0.5). D9의 2000 km/s upper bound, actual UTC와 날짜별 Rsun/px 변환 |
| C2_core | C1_neighborPA + explicit radial identity links. 같은 PA에서 두 archived qualifying R1 centers가 같은 segment의 두 연속 관측에 공존하고 현재 bin 사이에 support 공백이 있으면 두 번째 관측에서 연결 |
| C3_ratio10 / ratio25 | C2에 min(V₁,V₂)/max(V₁,V₂) ≥ 0.10 또는 0.25. 별도 가중 score 없음 |
| C1_basin / C2_basin | 동일 connectivity를 M2B 위에서 비교하는 broad diagnostic |
| C2_hybrid | C2_core ID 고정. 동일 frame/PA의 contiguous basin run이 한 core ID와 겹치면 basin의 관측 evidence를 추가. 두 ID 이상이면 core는 보존하고 나머지 voxel은 withheld로 기록 |

C1의 허용 속도 범위는 넓다. 많은 admissible connection 각각이 관측된 물리적 continuation을 보증하지 않는다. Source q archive가 존재하는 temporal edge에는 source voxel의 dominant outward q velocity로 기대 Δbin을 계산했다. 허용성과 별개로 반 bin 이내 agreement를 기록했다. q가 없는 곳은 미평가 상태다. C2의 same-PA edge도 물리적 membership을 증명하지 않는다. Weak bridge는 ratio <0.25인 graph-theoretic bridge로 진단했다. 여러 경로로 중복된 좁은 연결은 graph bridge count에 잡히지 않을 수 있다.

### Causal replay

Archived causal M2A1과 해당 timestamp까지 confirmed된 R1 centers를 사용했다. Sparse edge를 target timestamp에서 공개하고 union을 적용한 뒤 그 frame의 ID를 저장했다. 같은 frame의 새 voxel은 연결 후 최초로 공개하며 이미 출현한 ID끼리 연결되면 오래된 ID가 남고 기존 frame의 ID는 유지된다. 따라서 retrospective components 수와 causal published ID 수는 다른 측정이다. ID의 최초 출현은 regional detection threshold를 승인한 시점이 아니며, D9 prefix의 첫 관측·확인 시점은 causal_motion_confirmations.csv에 별도 기록했다.

## 합성 검증

D9/D10의 합성 evidence와 R1/M2 support를 재사용하고, 각도 확장, 서로 다른 PA별 속도, 여러 angular maxima, brightness variation, 독립 사건 및 약한 bridge를 추가했다. 20개 case의 truth는 evaluation에서만 사용했다. 각 truth event의 centerline voxels가 여러 ID와 겹치면 fragmentation을, 두 truth event가 하나의 ID와 겹치면 false merge를 기록했다.

| Case | C0_26 후보 수 | C1_neighborPA 후보 수 | C2_core 후보 수 | C3_ratio25 후보 수 | 주요 결과 |
|---|---:|---:|---:|---:|---|
| Rapid outward | 10 | 1 | 1 | 1 | C0의 truth fragmentation 9개 감소 |
| Fast outer + slow trailing 한 사건 | 11 | 1 | 1 | 1 | C1만으로도 양쪽을 한 후보에 연결 |
| Same-PA simultaneous independent | 11 | 1 | 1 | 1 | C1–C3 모두 false merge |
| Same-PA sequential independent | 2 | 1 | 1 | 1 | 빠른 temporal edge가 event 경계를 넘음 |
| Nearby independent | 1 | 1 | 1 | 1 | 일반 공간 연결에도 false merge 존재 |
| Independent + weak bridge | 1 | 1 | 1 | 1 | Ratio 0.25까지도 연결이 남음 |
| Separated independent | 2 | 2 | 2 | 2 | Truth 양쪽을 별도로 보존 |
| Brightness variation | 1 | 1 | 1 | 1 | 이 밝기 범위에서는 ratio에 의한 추가 fragmentation 0 |
| Slow repeated bins | 1 | 1 | 1 | 1 | 0-bin step 허용으로 유지 |
| Isolated noise | 19 | 1 | 1 | 1 | C1–C3가 허위 신호를 한 후보로 연결 |
| Temporary missing / long gap | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 결측 양쪽은 의도적으로 다른 ID |

Multiple peaks, angular expansion, 서로 다른 PA 속도, wraparound는 각각 C1–C3에서 한 후보였다. Stationary/inward case는 D10의 motion support 단계에서 0 후보였다. 이는 C1/C2 자체가 stationary/inward 신호를 모두 분류한다는 뜻과 구별된다. Same-PA independent와 outer/trailing case는 의도적으로 같은 projected observation을 공유한다. 그 차이를 evidence graph 하나로 판별할 수 없다. [합성 전체 CSV](experiments/ret_tracking/results/ret_d11_spatiotemporal_region_tracking/v02/synthetic/synthetic_validation.csv) · [False merge 그림](experiments/ret_tracking/results/ret_d11_spatiotemporal_region_tracking/v02/synthetic/same_PA_independent.png) · [Weak bridge 그림](experiments/ret_tracking/results/ret_d11_spatiotemporal_region_tracking/v02/synthetic/weak_bridge.png)

## 2010-12-12

- Retrospective C2 core region 3은 Pair 34–45, 12개 관측, 75° angular extent, 3,764 voxels였다. Pair 36에서 outer T7/T8와 trailing T9 모두 region 3이 dominant였고 PA 40° 쪽 T10은 region 4였다. Region 3이 관측된 같은 시각에 PA 87°와 120° 일대가 연결되어 있었다. Region 4는 Pair 36–52, 43° angular extent, 3,360 voxels였다.
- Outer reference dominant ID는 Pair 34–38에서 3, Pair 39–40에서 4였다. Pair 41–43에는 outer reference와 core 교차가 없었다. Trailing reference는 Pair 36–41과 44에 dominant 3, Pair 42–43은 core 교차가 없었다. Hybrid는 Pair 43의 T9 reference 일부를 region 4와 겹치게 했다. T10은 Pair 36–44의 관측된 core overlap에서 계속 4였다. 따라서 후보 region 3과 4가 연결되지 않아도 개별 physical structure의 footprint가 완전히 분리되지는 않았다.
- Causal core에서 Pairs 34–35는 비었다. Pair 36에서 outer의 dominant ID 453과 trailing 435가 따로 공개됐고, Pair 37의 temporal edges를 통해 둘 다 348에 합쳐졌다. 이전 ID는 그대로 기록됐다. 2010년 전체 C2 causal은 최종 graph components 8개, 공개 ID 15개, 이전 공개 ID 충돌 7건이었다. C2와 C1의 대표 reference ID 패턴은 같았다.
- Warm-up Pair 15에서 C2 support는 0이었다. Pair 24–32의 warm-up region 2는 PA 약 280°에 별도로 남았다. Pair 32→33의 4.5시간 공백을 가로지른 edge는 없었고 대표 region은 retrospective Pair 34에서 시작했다. D7의 warm-up identity 계승은 재현되지 않았다. 이미 motion qualification을 통과한 별도 warm-up signal은 남았다.

| Pairs 34–44 reference | M2A1 core evidence | M2A1 교차 patch | Hybrid evidence | Hybrid 교차 patch |
|---|---:|---:|---:|---:|
| Outer T7/T8 | 24.2% | 128/405 | 95.7% | 322/405 |
| Trailing T9 | 18.0% | 34/256 | 84.6% | 150/256 |
| Nearby T10 | 27.3% | 154/417 | 90.3% | 334/417 |

Percent는 reference 안의 원본 positive RET mass 대비 보존량이다. Patch는 같은 frame의 4×4 원본 patch ID를 한 번만 세었으며 sampled positive support가 있는 reference만 분모에 포함했다. Retained mask 전체 합은 core의 모든 graph variant에서 동일하므로 identity 성능을 보여주지 않는다. Dominant region과 continuity는 별도로 확인했다.

C1_neighborPA는 156,636개 edge, C2는 157,843개 edge였다. C2가 추가한 1,207개 identity links로 전체 후보 수는 7→6, 대표 ID pattern은 유지됐다. Core graph의 유일한 graph bridge는 Pair 49, PA 46°, radial bin 32↔82의 C2 edge이며 strength ratio는 0.939였다. 즉 두 endpoint가 모두 밝아도 radially distant bridge가 후보를 결합할 수 있다. C3 0.25는 1,020개 edge를 제거했으나 core component 수는 같았다. Basin graph는 3,703,209개 C2 edge를 생성했다. Hybrid는 core의 연결을 그대로 사용하면서 이 날짜의 retrospective basin은 모두 coverage에 포함됐다.

Pair 38→39에서 ±1° 내 naïve voxel pair 14,076개 중 C2 temporal edge는 10,803개였고 하나의 source에 가능한 maximum destinations는 61개였다. 이 날짜의 q 평가 대상 124,679개 가운데 source dominant velocity로 계산한 반-bin 일치 수는 10,474개(8.4%)였다. q mode는 velocity distribution 전체를 대표하지 않으므로 이 비율은 물리적 정오분류 수가 아니다. 폭넓은 outward feasibility에 비해 연결의 물리적 제약이 약하다는 진단이다.

## 전체 3개 benchmark 비교

| 날짜 | Core voxels | C0 6 / 26 | C1 same / neighbor PA | C2 core | C3 ratio 0.25 | C2 basin / hybrid |
|---|---:|---:|---:|---:|---:|---:|
| 20101212 | 7,886 | 117 / 63 | 7 / 7 | 6 | 6 | 6 / 6 |
| 20240503 | 3,260 | 128 / 107 | 12 / 12 | 12 | 12 | 12 / 12 |
| 20240510 | 12,373 | 171 / 112 | 14 / 13 | 13 | 17 | 13 / 13 |

표의 설정 열은 retrospective 후보 수다. C2 core의 날짜별 edge 수는 157,843 / 33,334 / 288,890개이며 C2 basin은 3,703,209 / 1,807,914 / 6,567,243개였다. M2B는 49,822 / 30,972 / 89,198 voxels를 보존했다. Hybrid는 이 retrospective run에서 같은 수의 관측 voxel을 유지하면서 graph는 core 크기로 유지했다. ID 또는 edge가 달라질 수 있는 causal에서는 2010년 5개 basin-run conflict가 발생했고 총 166개 additional voxel을 보류했다. 전체 graph component 수만으로 과잉 결합 여부를 결정할 수 없다.

- **20240503.** Candidate-heavy 관측 Pair 100/121/124의 전체 motion core가 비었고, PA 110° streamer 방향에도 연결된 support가 없었다. D8의 원본 evidence는 남아 있지만 D10 motion qualification을 거치며 제외됐다. 따라서 이 결과는 D11이 streamer와 약한 genuine CME를 직접 분류했다는 근거가 아니다. Q 진단에서는 4,690개 중 559개가 반 bin 이내였다.
- **20240510.** 3시간 gap 직후 Pair 120의 motion core는 비었다. PA 24°에서 Pair 132/134/137 모두 retrospective region 8이 나타났다. Causal에서는 132와 137에 6566이 있었고 134에는 해당 PA가 비었다. 느린 NE 구조를 retrospective에서 보존했지만 causal mask에 국소 누락이 남았다. C3 0.25에서 후보 수가 13→17로 증가했으나 이 변화의 physical correctness는 확인되지 않았다. Q가 있는 3,624개 core edge 중 반-bin 일치는 671개였다.
- 날짜별 C2 causal 확정 graph는 8/12/18 components, 이전 공개 ID끼리의 merge conflict는 7/12/22건이었다. D9/D10 motion 확인 중앙값은 세 날짜에서 약 60분, 최대는 90/60/120분이었다. 실제 candidate confirmation에 필요한 최소 patch support나 수명 기준은 이 실험에서 추가하지 않았다.

## 연구 질문에 대한 답

1. **Gaussian 없이 coherent region을 구성할 수 있었다.** C1 temporal edges는 C0에서 끊겼던 큰 radial displacement를 이어 주었다.
2. **여러 angular peak가 한 provisional ID에 남을 수 있다.** Pair 36의 87°와 120°가 region 3에 속했다. 이후 reference outer 일부는 T10의 dominant region과 겹쳤다.
3. **Fast outer와 slow trailing을 함께 보존할 수 있다.** Pair 36 및 합성에서 확인했다. C1이 이미 대표 두 구조를 연결해 C2의 추가 이점은 제한적이었다.
4. **Outward feasibility는 fragmentation을 크게 줄이는 동시에 false merge를 늘릴 수 있다.** 실제 시각과 속도 상한은 있으나 최대 61 destinations 사례와 낮은 q-mode agreement가 남았다.
5. **강도 비율만으로 오류 연결을 차단할 근거는 부족하다.** Ratio 0.25는 weak-bridge 합성을 분리하지 못했고 20240510 core에 후보 4개를 더 만들었다. 대표적인 real graph bridge도 ratio 0.939였다.
6. **PA가 충분히 벌어진 독립 구조는 분리됐다.** Nearby와 same-PA 독립 합성에서는 잘못 연결됐다. 2010년 T10은 초반 다른 후보였지만 후기 reference overlap이 있었다.
7. **Weak bridge와 transitive chain은 실제 실패 모드다.** Graph bridge가 없어도 여러 약한 연결이 중복되면 false merge가 유지될 수 있다.
8. **2010년 D7 warm-up identity persistence는 재현되지 않았다.** Pair 15는 비었고 Pair 32→33은 분리됐다.
9. **느린 NE CME는 retrospective에서 유지됐다.** Causal 누락과 20240503의 낮은 support는 현재 height 및 duration 조건의 제약을 보여준다.
10. **Confirmed physical CME ID를 위해서는 추가 관측 근거가 필요하다.** 같은 PA에서 동시에 나타나는 독립 구조와 한 CME 내부의 두 성분은 동일한 projected observation을 만들 수 있다. Current RD/P04 support와 저장 q velocity의 제한적인 가용성도 남는다. 지금 결과로는 C1 또는 C2를 operational tracker로 선택할 근거가 부족하다.

## 실행·검증 및 Windows에서 열기

Regression **19개 통과**. Synthetic 13.97초, 날짜별 25.11 / 18.85 / 24.89초로 stage wall time 합산 82.81초, 날짜별 peak RSS 최댓값 1185.85 MiB였다. 2024 두 stage는 병행할 수 있으므로 합산 시간과 실제 경과 시간은 다르다. Run artifact **105개** SHA-256, source/input hashes, core edges의 gap 및 displacement, hybrid의 core ID 보존, GIF와 PNG ZIP CRC를 다시 확인했다. GIF는 날짜별 14/3/4 frame, 전체 ZIP은 41 PNG다.

Protected main은 작업 시작 때 a56e40c였고 최종 검증에서는 91dc8df242f4e88c6c114acc287bc9d399324477였다. Reflog에 별도 fast-forward pull이 기록되어 있다. 이 작업의 Git 쓰기는 experiment/ret 로컬 checkpoint와 D11 source commit에 한정했다. 비교한 main diff는 production recovery integration이며 여기서 사용한 canonical renderer 파일과 보존 artifact checksum은 유지됐다. 최종 main worktree는 clean이다. 원격 push는 수행하지 않았다.

    cd /home/aababc/stereo_cor2_ret
    export PYTHONPATH="$PWD:/home/aababc/stereo_cor2_clean"
    export MPLBACKEND=Agg MPLCONFIGDIR=/tmp/ret-d11-mpl
    RET_PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
    for STAGE in synthetic 20101212 20240503 20240510 assemble; do
      "$RET_PY" -m experiments.ret_tracking.ret_experiment regions --run-id repro01 --stage "$STAGE" || break
    done
    "$RET_PY" -m pytest -q tests/test_ret_region_connectivity.py tests/test_d{10_motion_masks,9_outward_ridges,8_evidence_volume,7_sequential_gaussian,6h_height_gaussian,6_angular_tracker,5_angular_profile_fitting}.py

예시의 repro01은 비어 있는 새 run 이름이다. 최종 결과는 v02다. PA–Time ID panel은 한 PA/time의 대표 색을 최대 evidence voxel에서 골라 표시한다. 동시 radial IDs의 원래 support는 PA–Radius overlay, 3D figure 및 NPZ에서 확인할 수 있다.

    OUT=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d11_spatiotemporal_region_tracking/v02
    explorer.exe "$(wslpath -w "$OUT/20101212/Pair036_review.png")"
    explorer.exe "$(wslpath -w "$OUT/20101212/Pair039_review.png")"
    explorer.exe "$(wslpath -w "$OUT/synthetic/weak_bridge.png")"
    explorer.exe "$(wslpath -w "$OUT/synthetic/same_PA_independent.png")"
    for DAY in 20101212 20240503 20240510; do
      for FILE in PA_time_regions.png region_volume_3d.png connection_comparison.png temporal_edge_detail.png representative.gif representative_contact_01.png representative.zip; do
        test ! -f "$OUT/$DAY/$FILE" || explorer.exe "$(wslpath -w "$OUT/$DAY/$FILE")"
      done
    done
    explorer.exe "$(wslpath -w "$OUT/diagnostic_pngs.zip")"
    (cd "$OUT" && sha256sum -c --quiet artifacts.sha256)

[정량 결과와 masks](experiments/ret_tracking/results/ret_d11_spatiotemporal_region_tracking/v02/) · [Pair 36](experiments/ret_tracking/results/ret_d11_spatiotemporal_region_tracking/v02/20101212/Pair036_review.png) · [Diagnostic PNG ZIP](experiments/ret_tracking/results/ret_d11_spatiotemporal_region_tracking/v02/diagnostic_pngs.zip)
