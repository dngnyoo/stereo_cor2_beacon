# RET-D2-I · H2 기반 CME patch ownership

D2-I는 339개 관측 전체에서 원본 4×4 detected patch를 기존 D2 track ID에 할당했다. **I3는 세 날짜 모두 공간적으로 더 집중된 mask를 만들었지만, 시간 연속성은 일관되게 좋아지지 않았다.** 2024-05-10 Pair 134의 T18 폭은 I0 **270.3°**, I3 **49.3°**였고, 관측된 140–160 km/s NE track의 Pair 132–138 소유권은 유지됐다. 2010-12-12 T7/T8의 분리는 그대로였고, T9는 Pair 36–44의 각 observed frame에서 patch를 유지했다. 결과는 residual-aware ownership을 다음 temporal 실험의 입력으로 시험할 근거를 제공하지만, recall과 연속성 검증이 우선이다.

## 환경과 입력

/home/aababc/stereo_cor2_ret의 experiment/ret, 시작 HEAD f81a051af7630beba2805f3da72127411fc932b7에서 실행했다. Python은 /home/aababc/stereo_cor2_clean/.venv/bin/python 3.12.3이다. 보호된 main과 기존 D2-H 코드·보고서·결과를 보존했다. 실험 코드와 산출물은 검토용 worktree에 있다.

D2-H 보고서의 Pair 36 joint-fit 비교와 Pair 134 단일 후보 responsibility 결과를 출발점으로 삼았다. 날짜별 63/138/138 observations의 기존 ST0, 북쪽 위·동쪽 왼쪽 RD, patch_state_p04.npy, patch_component_labels.npy, manifest, valid mask를 기존 loader로 읽었다. Pair ID와 ST0/RD timestamp를 프레임마다 확인했다. Warm-up도 6h history와 tracker의 causal replay에 포함했고, target-day 통계는 manifest의 EVALUATION 행을 사용한다. UNAVAILABLE 같은 observation status도 별도로 저장했다.

## 구현

기존 D1-F1 $\tau=3$ h, 6h trailing window와 D1-E2 matched-support best-static 경쟁을 그대로 사용한다. 기존 D2 localization이 반환한 $P_t=\max_{v>0}\max(D_t,0)$와 valid mask를 공유한다. D2가 기존 peak detection/suppression, velocity estimation, Hungarian association, lifecycle을 한 번 수행한다. Match 및 birth 때 tracker가 저장한 candidate PA 배열의 객체 identity로 해당 observed track ID를 복원한다. Predicted-only track은 table에 남으며 patch owner가 될 수 없다.

D2 후보 피크마다 D2-H H2 성분을 하나 초기화한다. 각 ROI는 seed PA ±25°, 반경 ±16 px의 valid rectangle이다. 겹치는 valid ROI의 connected set은 ROI 합집합에서 joint additive least squares로 적합한다. D2-H의 seed 중심 이동 범위 ±8°/±4 px, $\sigma_{\rm PA}$ 1.5–120°, $\sigma_r$ 1–60 px, $|b|\leq2$, $|c|\leq0.04$, amplitude 상한 $2\max P$, 초기 폭 22°/14 px, 초기 $b=c=0$, analytic Jacobian과 최대 250 evaluations 기준을 사용했다. 각 피크당 seed 하나로 시작한다. 모든 fit은 **전체 valid PA/r domain**에서 평가한다. ROI control에서만 같은 fit의 ROI 밖 설명량을 residual로 보내고, patch의 valid support는 그대로 유지한다.

| 방법 | Geometry | Allocation | Assignment |
|---|---|---|---|
| I0 | 기존 D2 fixed 22°/14 px Gaussian | 기존 normalized responsibility로 얻은 candidate evidence | Candidate-only |
| I1 | Fitted H2 | Normalized, 기존 $10^{-12}$ denominator floor | Candidate-only |
| I2 | 같은 H2 | Absolute | Candidate-only |
| I3 | 같은 H2 | Absolute | Residual-aware |

절대 할당은 $E_k=G_k\min(1,P/\sum_jG_j)$와 $E_{\mathrm{residual}}=P-\min(P,\sum_jG_j)$를 사용한다. $\sum G_j=0$이면 성분 설명량은 0이다. Invalid polar cell에는 할당이 없다. 실데이터에서는 성분별 상한과 evidence conservation을 매 프레임 검증했다. I0는 D2 float32 candidate evidence를 같은 patch sampler에 넣은 patch-level baseline이다. D2 연속 angular width와 patch width는 정의가 다르다.

Patch의 원본 식별자는 (row,col)이며 평탄화 키는 64×row+col이다. Detector component label은 별도 열이다. 기존 ST0의 canonical north-up transform을 역으로 적용해 각 patch의 16개 RD 픽셀 중심을 PA/r에 대응시킨다. Circular bilinear interpolation을 사용하며 RD valid, radial FOV, 보간 가중치가 양수인 모든 polar corner의 validity를 요구한다. 이 보수적 support는 모든 성분과 residual에 동일하다. Cartesian 픽셀당 동일 가중치로 유효한 픽셀의 평균만 계산하므로 polar grid의 반경별 면적 차이에서 오는 별도 가중이 생기지 않는다.

Candidate-only는 고유한 양의 최고 candidate score에 소유권을 준다. I3는 residual도 경쟁에 포함하며, 고유하게 이긴 candidate만 소유한다. 양의 exact tie는 모두 unassigned로 기록한다. Ownership margin은 경쟁 1위와 2위의 score 차이다. 소유한 valid RD 픽셀에 대해 circular mean CPA, 최소 enclosing PA arc와 폭, 최대 leading radius를 계산한다. 그림의 흰색 front 점은 각 integer PA에서 가장 바깥쪽 **실제 소유 픽셀**이고, velocity는 기존 D2 추정값이다.

## 실데이터 결과

### 전 관측 및 target-day 집계

| Legacy dataset ID | 전체 | Warm-up | Target-day | Detected patches | Eligible patches |
|---|---:|---:|---:|---:|---:|
| 20101212 | 63 | 30 | 33 | 4,697 | 4,553 |
| 20240503 | 138 | 95 | 43 | 10,209 | 10,195 |
| 20240510 | 138 | 95 | 43 | 7,960 | 7,942 |

아래 표는 target-day 관측만 집계한다. 2024-05-10의 43개 중 31개가 detector VALID이고 12개는 GLOBAL_ACTIVATION/SPATIAL_QC다. Fit과 patch 스코어링은 원래 detection availability를 따른다. Predicted-only owner와 비검출 patch owner는 총 0개였다. 양의 exact tie는 실데이터에서 0개였다.

| 날짜 | 방법 | Assigned | Unassigned | Polar explained / observed | 폭 중앙값 [°] | Leading r 중앙값 [px] | 최대 연결 patch 비율 평균 | Adjacent frame IoU 중앙값 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 20101212 | I0 | 3,410 | 1,287 | 92.2% | 49.9 | 89.8 | 0.809 | 0.158 |
| 20101212 | I1 | 2,773 | 1,924 | 79.0% | 38.8 | 78.0 | 0.821 | 0.174 |
| 20101212 | I2 | 3,257 | 1,440 | 62.5% | 53.6 | 80.8 | 0.796 | 0.174 |
| 20101212 | I3 | 1,814 | 2,883 | 62.5% | 28.4 | 74.0 | 0.899 | 0.205 |
| 20240503 | I0 | 3,649 | 6,560 | 66.3% | 221.1 | 110.0 | 0.802 | 0.314 |
| 20240503 | I1 | 2,363 | 7,846 | 57.0% | 84.9 | 98.1 | 0.967 | 0.428 |
| 20240503 | I2 | 3,330 | 6,879 | 37.7% | 200.5 | 110.0 | 0.855 | 0.363 |
| 20240503 | I3 | 1,257 | 8,952 | 37.7% | 61.7 | 66.9 | 0.962 | 0.416 |
| 20240510 | I0 | 6,954 | 1,006 | 89.7% | 108.0 | 86.2 | 0.805 | 0.235 |
| 20240510 | I1 | 6,058 | 1,902 | 73.8% | 66.3 | 83.8 | 0.846 | 0.167 |
| 20240510 | I2 | 6,743 | 1,217 | 53.3% | 86.6 | 92.7 | 0.797 | 0.173 |
| 20240510 | I3 | 3,960 | 4,000 | 53.3% | 48.2 | 72.8 | 0.893 | 0.117 |

[20101212 집계](experiments/ret_tracking/results/ret_d2i_patch_ownership/tables/20101212_summary.csv) · [20240503 집계](experiments/ret_tracking/results/ret_d2i_patch_ownership/tables/20240503_summary.csv) · [20240510 집계](experiments/ret_tracking/results/ret_d2i_patch_ownership/tables/20240510_summary.csv)

### Geometry, absolute allocation, residual의 효과

- **I0→I1, geometry만 변경.** 세 날짜의 owned-track 폭 중앙값은 49.9→38.8°, 221.1→84.9°, 108.0→66.3°로 감소했다. 기존 owner가 다른 track으로 바뀐 patch는 695/68/1,269개였다. H2는 mask 형태를 바꾸고 Pair 134 먼 patch 흡수를 대부분 줄였다. 단일 track의 정확한 물리 경계는 별도 검증이 필요하다.
- **I1→I2, absolute allocation.** 총 polar 설명률은 79.0→62.5%, 57.0→37.7%, 73.8→53.3%로 줄었다. 그러나 candidate-only patch 수는 오히려 484/967/685개 늘었다. I1의 기존 normalization denominator floor보다 작은 양의 H2 tail도 I2에서 고유한 최고 candidate score이면 승리할 수 있다. Absolute allocation은 distant evidence의 **양**을 줄였지만, assignment의 존재 자체는 I3에서 제어된다.
- **I2→I3, residual 경쟁.** 삭제한 할당은 1,443/2,073/2,783개였고 retained owner의 track ID는 전부 동일했다. 할당 유지율은 각각 **55.7%/37.7%/58.7%**다. 유효한 detection patch 중 일부까지 제거하므로 recall 비용이 크다. 후보가 하나 이상 있는 프레임에서만 I3는 detected patch 3,556/3,755/7,009개 중 1,814/1,257/3,960개를 소유했다. 복수 후보의 합계 설명량이 residual보다 클 때에도 개별 점수가 모두 낮으면 Rule B는 abstain한다.
- **공간 coherence와 시간 continuity.** 최대 8-neighbor 연결 성분 비율 평균은 I2→I3에서 0.796→0.899, 0.855→0.962, 0.797→0.893으로 증가했다. I0/I3에 모두 patch가 있는 track-frame으로 한정한 signed median width 변화는 −22.8°/−173.1°/−44.3°, leading radius 변화는 0.0/−41.2/−2.2 px였다. I0 vs I3 per-track mask IoU 중앙값은 0.344/0.321/0.408이다. 같은 baseline과의 일치율은 accuracy로 해석하지 않았다. I3는 2024-05-10의 adjacent-frame IoU를 I0 0.235에서 0.117로 낮췄고, IoU 0인 비교는 24/81에서 31/82로 늘었다. Spatial connectivity 향상이 시간 안정성을 보장하지 않는다.

[Ownership agreement 2010](experiments/ret_tracking/results/ret_d2i_patch_ownership/tables/20101212_variant_summary.csv) · [20240503](experiments/ret_tracking/results/ret_d2i_patch_ownership/tables/20240503_variant_summary.csv) · [20240510](experiments/ret_tracking/results/ret_d2i_patch_ownership/tables/20240510_variant_summary.csv)

### 2010-12-12 · T7/T8 분리와 T9 보존

| Pair | Track | D2 velocity [km/s] | I0 patch | I3 patch | I0→I3 폭 [°] |
|---|---|---:|---:|---:|---:|
| 34 | T7 | 380 | 42 | 32 | 62.4 → 50.2 |
| 34 | T8 | 380 | 50 | 32 | 106.2 → 44.0 |
| 36 | T7 | 500 | 54 | 53 | 118.5 → 57.1 |
| 36 | T8 | 520 | 34 | 45 | 39.6 → 42.6 |
| 36 | T9 | 240 | 46 | 28 | 87.1 → 38.8 |

Pair 36의 I3 T9 leading radius는 51.91 px로, T7/T8의 74.04/71.55 px보다 안쪽이다. T9는 Pair 36–44의 아홉 observed frame에서 매번 5–41개 patch를 유지했다. Pair 45–46에 predicted-only로 전환됐고 Pair 47에서 종료됐다. T7/T8은 아홉 shared observation 내내 별도 track이었다. 두 track의 합산 I3 patch 수가 Pair 37의 66개에서 Pair 38의 3개로 떨어졌고, I0도 49개에서 3개로 떨어졌다. Pair 42 I3에서 T8이 가진 단 한 patch는 PA 49.6°, leading 29.9 px로, 알려진 외곽 ridge의 FOV-edge 위치와 크게 다르다. 후반의 upstream detection footprint와 association 품질이 소유권의 한계로 남았다. T8은 Pair 43에서 predicted-only, Pair 44에서 종료했고 T7은 한 pair 뒤에 같은 상태를 거쳤다.

![Pair 36 patch-level 비교](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20101212_pair36_A_cartesian_comparison.png)

### 2024-05-03 dataset · streamer와 broad CME

기존 D2-H가 PA 110° streamer 및 broad CME에 사용한 **Pair 17은 이 dataset의 2024-05-01 warm-up**이었다. ST0/RD evidence와 후보 T1–T4는 존재했지만 upstream warm-up detection patch는 0개였다. 따라서 원래 broad CME 케이스는 evidence 그림에서 검토할 수 있고, patch recall 검증에는 사용할 수 없다. 5월 3일 target-day의 PA 105–115° detection patch 320개 중 I0는 98개, I3는 32개를 track에 배정했다. 이 sector는 streamer 주변 공간의 대리 지표이며 320개를 모두 stationary streamer로 간주하지 않았다.

Target-day Pair 103에는 T11이 I0/I3에서 176/83개를 소유했고, 폭은 197.6°→68.4°, leading radius는 110.0→64.4 px였다. Pair 137의 복수 후보 T13/T14는 I3에서 각각 60/53개를 유지했다. T14 폭은 157.0°→51.4°였지만 leading radius도 114.2→62.7 px로 줄었다. 소수의 먼 patch 제거로 설명되는 경우와 실제 front를 누락한 경우를 구분할 독립 ground truth는 없다.

![Legacy warm-up broad CME/streamer evidence](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240503_pair17_B_evidence_diagnostics.png)

![5월 3일 target-day 복수 구조](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240503_pair137_C_final_tracking.png)

### 2024-05-10 · slow NE CME와 distant absorption

| Pair · T18 | I0 patches / 폭 | I1 patches / 폭 | I2 patches / 폭 | I3 patches / 폭 |
|---|---:|---:|---:|---:|
| 132 | 102 / 178.1° | 78 / 60.5° | 100 / 92.9° | 51 / 55.6° |
| 134 | 152 / 270.3° | 87 / 67.0° | 106 / 82.3° | 61 / 49.3° |

Pair 134에서 T18만 observed였고 T19는 predicted-only여서 소유 patch가 없다. NE 진단 구간 [350°,360°)∪[0°,70°]의 바깥에서 T18이 소유한 patch 수는 I0/I1/I2/I3 각각 **54/1/8/0**이다. 구간 안의 검출 patch 98개 중 I3는 61개를 유지하고 37개를 residual로 남겼다. I3 leading radius 81.46 px는 I0 83.82 px와 가깝다. Pair 132에서는 I0 121.77→I3 76.28 px로 변화가 컸다. Pair 134의 continuous D2 width 214.44°와 위의 patch 폭 270.27°는 각기 다른 측정이다.

ROI-only에서 Pair 134의 I0/I1/I2/I3 할당은 **61/61/61/46**개였다. Full-domain I3의 61개 중 15개가 고정 ROI를 부과하면 사라졌다. I3의 개선은 fit ROI 제한 없이 발생했고, 관측과 잘 맞는 ROI 밖 evidence도 일부 유지했다. Pair 137의 네 observed tracks는 I3에서 모두 patch를 받았다. T18은 Pair 125–138의 14개 observed frame 모두 소유 patch를 유지했으며, Pair 135→136 IoU는 I0 0.380, I3 0.648이었다. Pair 126→127은 반대로 0.564→0.397로 낮아졌다.

![Pair 134 Cartesian 비교](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240510_pair134_A_cartesian_comparison.png)

![Pair 134 evidence 진단](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240510_pair134_B_evidence_diagnostics.png)

[20101212 time series](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20101212_timeseries.png) · [20240503 time series](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240503_timeseries.png) · [20240510 time series](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240510_timeseries.png)

### 실행 자원

| 날짜 | 분석 wall [s] | 분석 peak RSS [MiB] | 렌더링 wall [s] | 렌더링 peak RSS [MiB] |
|---|---:|---:|---:|---:|
| 20101212 | 100.24 | 522.3 | 10.26 | 412.6 |
| 20240503 | 319.81 | 725.1 | 18.39 | 682.4 |
| 20240510 | 319.62 | 718.2 | 18.19 | 680.9 |

날짜별 분석 프로세스는 서로 겹쳐 실행했고 OpenBLAS는 1 thread로 제한했다. 자원 수치는 프로세스별이다. 가장 큰 비용은 upstream D1-F1/D2 replay였다. Target-day H2 fit 합계는 날짜별 약 1.80/0.27/1.36 s였다. H2 fit 로그는 모든 성분에서 선택된 optimization이 수렴했지만 bound에 닿은 경우가 20101212, 20240503, 20240510 모두에 있었다.

## 검증과 한계

구현 전 **65 passed / 1 failed**, 구현 후 **78 passed / 1 failed**였다. D2-I synthetic 테스트 13개가 통과했다. 기존 downstream adapter test는 양쪽 모두 RET의 runs symlink를 통해 보호된 main의 runs/test_adapter_contracts/pipeline.log를 쓰려다 read-only filesystem 오류가 발생했다. 기존 테스트는 output 위치를 자체 설정하고 해당 symlink를 따라가므로, 확인된 외부 output override는 없다. [구현 전 회귀](experiments/ret_tracking/results/ret_d2i_patch_ownership/logs/regression_before.log) · [구현 후 회귀](experiments/ret_tracking/results/ret_d2i_patch_ownership/logs/regression_after.log) · [Synthetic](experiments/ret_tracking/results/ret_d2i_patch_ownership/synthetic/test_cases.log)

Synthetic은 원본과 같은 4×4 patch의 지원·미지원, overlap, weak component, residual 승리, candidate/residual tie, zero evidence, zero prediction, 후보 없음, invalid support와 PA wraparound 및 동일 보간에서의 evidence conservation을 검사했다. Export 검증은 모든 배열의 detected patch 제약, patch audit consistency, observed owner 여부, I3가 I2의 owner 유지 또는 abstain에 한정되는 성질과 D2 archive의 ID·state·velocity 일치를 확인한다. [전체 export 검증](experiments/ret_tracking/results/ret_d2i_patch_ownership/logs/validation.log)

- **Ownership.** I3는 unassigned residual을 보존하면서 sparse coherent masks를 얻는다. Near-front 영역의 유효한 detected patch도 제거하며, leading radius와 frame IoU가 크게 떨어지는 사례가 있다. Ground-truth patch labels 없이 과도한 CME 누락의 비율을 결정할 수 없다.
- **Geometry.** H2의 단일 quadratic ridge와 고정 radial thickness는 복잡한 front와 여러 angular peaks를 모두 표현하기 어렵다. Anchor에 닿은 경우와 작은 tail이 먼 patch를 이기는 경우가 남는다.
- **Candidate extraction과 detector.** 한 D2 candidate당 한 성분이므로 약한 실제 구조는 독립 peak가 검출되고 일부 patch support가 있을 때만 보존된다. T9와 NE는 그 조건을 충족했고, 후보가 누락되거나 upstream detection이 없는 관측은 이 실험에서 되살릴 수 없다.
- **Temporal association.** 모든 변형의 D2 track IDs, states, velocity가 저장된 baseline과 일치했다. T7/T8 fragmentation과 late mask discontinuity는 남았다. 다음 temporal 연구에서 I3 mask를 보조 입력으로 시험할 근거는 충분하나, 기존 association을 교체하기 전에 front recall과 시간 안정성을 독립적으로 측정해야 한다.

## 저장 형식과 재현

- arrays/{date}_{I0,I1,I2,I3}_track_ownership_masks.npy는 downstream에서 사용하는 (frame,64,64) int32 track-ID grid 형식이다. Track ID가 양수면 해당 프레임의 observed owner다. 0은 owner가 없음을 뜻하며, 원래 detection grid와 결합하면 detected/unassigned와 non-detected를 구분할 수 있다.
- tables의 frames, tracks, patches 압축 CSV에는 프레임·track·patch 원자료가 있다. patches의 candidate ID, track ID, score 목록은 순서가 대응하는 JSON 배열이다. Polar allocated mass는 최종 patch 승패 전의 할당량이다. owned_patch_pixel_mass는 최종 소유 patch에서 해당 candidate가 설명한 Cartesian 픽셀 score의 합이다. 분배 후에도 전체 polar residual을 진단 배열에 보존했다.
- agreement, track_iou, track_geometry_changes, roi 테이블에는 owner 변경, variant 쌍의 per-track IoU·geometry 차이, adjacent-frame IoU, ROI 진단이 있다. IoU는 두 mask가 모두 비어 있으면 NaN이다. 시간 IoU는 radial 이동 보정 없이 같은 grid 위치에서 비교한다. Spatial coherence는 8-neighbor connected component 중 가장 큰 성분의 patch 비율로 측정했다.
- events, d2_track_summary, fits 테이블에는 lifecycle, 기존 D2 kinematics, H2 파라미터·수렴 상태가 있다. arrays의 diagnostic_evidence.npz는 P, H2 sum, explained, residual과 설명량 최대 track의 evidence를 담는다.
- animations에는 날짜마다 A 2×3 RD/patch 비교, B 2×3 evidence 비교, C 최종 RD tracking overlay가 있다. B는 날짜별 같은 color scale을 쓰고 focus track ID를 프레임마다 표시한다. diagnostics에는 사례별 PNG와 날짜별 time-series 및 주요 track curve가 있다.

### 실행 명령

~~~bash
cd /home/aababc/stereo_cor2_ret
export PYTHONPATH=. MPLCONFIGDIR=/tmp/d2i-mpl OPENBLAS_NUM_THREADS=1
PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
"$PY" -m experiments.ret_tracking.run_d2i_patch_ownership 20101212 20240503 20240510
"$PY" -m experiments.ret_tracking.summarize_d2i_patch_ownership
"$PY" -m experiments.ret_tracking.render_d2i_patch_ownership 20101212 20240503 20240510
"$PY" -m pytest -v tests/{test_d2i_patch_ownership,test_d2h_curved_gaussian,test_d2g_gaussian_fitting,test_d1f_and_d2,test_d1e_best_static,test_d1d_differential,test_d1_score_volume,test_st3_multi_surface_family,test_st2_cross_pa_association,test_st1_velocity_aligned,test_ret_v2_time,test_ret_patch_association}.py
~~~

### WSL에서 그림과 애니메이션 열기

~~~bash
OUT=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership
explorer.exe "$(wslpath -w "$OUT")"
# 각 날짜의 A/B/C GIF 아홉 개
for DAY in 20101212 20240503 20240510; do
  for KIND in A_cartesian_comparison B_evidence_diagnostics C_final_tracking; do
    explorer.exe "$(wslpath -w "$OUT/animations/$DAY"_"$KIND.gif")"
  done
done
# 진단 사례, 주요 track, 날짜별 time-series PNG 일괄 열기
for FILE in "$OUT"/diagnostics/*.png; do
  explorer.exe "$(wslpath -w "$FILE")"
done
~~~

## 생성 파일 전체 경로

### Tracking animations (GIF)

- [20101212_A_cartesian_comparison.gif](experiments/ret_tracking/results/ret_d2i_patch_ownership/animations/20101212_A_cartesian_comparison.gif) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/animations/20101212_A_cartesian_comparison.gif
- [20101212_B_evidence_diagnostics.gif](experiments/ret_tracking/results/ret_d2i_patch_ownership/animations/20101212_B_evidence_diagnostics.gif) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/animations/20101212_B_evidence_diagnostics.gif
- [20101212_C_final_tracking.gif](experiments/ret_tracking/results/ret_d2i_patch_ownership/animations/20101212_C_final_tracking.gif) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/animations/20101212_C_final_tracking.gif
- [20240503_A_cartesian_comparison.gif](experiments/ret_tracking/results/ret_d2i_patch_ownership/animations/20240503_A_cartesian_comparison.gif) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/animations/20240503_A_cartesian_comparison.gif
- [20240503_B_evidence_diagnostics.gif](experiments/ret_tracking/results/ret_d2i_patch_ownership/animations/20240503_B_evidence_diagnostics.gif) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/animations/20240503_B_evidence_diagnostics.gif
- [20240503_C_final_tracking.gif](experiments/ret_tracking/results/ret_d2i_patch_ownership/animations/20240503_C_final_tracking.gif) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/animations/20240503_C_final_tracking.gif
- [20240510_A_cartesian_comparison.gif](experiments/ret_tracking/results/ret_d2i_patch_ownership/animations/20240510_A_cartesian_comparison.gif) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/animations/20240510_A_cartesian_comparison.gif
- [20240510_B_evidence_diagnostics.gif](experiments/ret_tracking/results/ret_d2i_patch_ownership/animations/20240510_B_evidence_diagnostics.gif) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/animations/20240510_B_evidence_diagnostics.gif
- [20240510_C_final_tracking.gif](experiments/ret_tracking/results/ret_d2i_patch_ownership/animations/20240510_C_final_tracking.gif) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/animations/20240510_C_final_tracking.gif

### 진단 그림 (PNG)

- [20101212_focus_tracks.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20101212_focus_tracks.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20101212_focus_tracks.png
- [20101212_pair34_A_cartesian_comparison.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20101212_pair34_A_cartesian_comparison.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20101212_pair34_A_cartesian_comparison.png
- [20101212_pair34_B_evidence_diagnostics.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20101212_pair34_B_evidence_diagnostics.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20101212_pair34_B_evidence_diagnostics.png
- [20101212_pair34_C_final_tracking.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20101212_pair34_C_final_tracking.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20101212_pair34_C_final_tracking.png
- [20101212_pair36_A_cartesian_comparison.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20101212_pair36_A_cartesian_comparison.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20101212_pair36_A_cartesian_comparison.png
- [20101212_pair36_B_evidence_diagnostics.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20101212_pair36_B_evidence_diagnostics.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20101212_pair36_B_evidence_diagnostics.png
- [20101212_pair36_C_final_tracking.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20101212_pair36_C_final_tracking.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20101212_pair36_C_final_tracking.png
- [20101212_pair42_A_cartesian_comparison.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20101212_pair42_A_cartesian_comparison.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20101212_pair42_A_cartesian_comparison.png
- [20101212_pair42_B_evidence_diagnostics.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20101212_pair42_B_evidence_diagnostics.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20101212_pair42_B_evidence_diagnostics.png
- [20101212_pair42_C_final_tracking.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20101212_pair42_C_final_tracking.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20101212_pair42_C_final_tracking.png
- [20101212_pair44_A_cartesian_comparison.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20101212_pair44_A_cartesian_comparison.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20101212_pair44_A_cartesian_comparison.png
- [20101212_pair44_B_evidence_diagnostics.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20101212_pair44_B_evidence_diagnostics.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20101212_pair44_B_evidence_diagnostics.png
- [20101212_pair44_C_final_tracking.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20101212_pair44_C_final_tracking.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20101212_pair44_C_final_tracking.png
- [20101212_pair48_A_cartesian_comparison.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20101212_pair48_A_cartesian_comparison.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20101212_pair48_A_cartesian_comparison.png
- [20101212_pair48_B_evidence_diagnostics.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20101212_pair48_B_evidence_diagnostics.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20101212_pair48_B_evidence_diagnostics.png
- [20101212_pair48_C_final_tracking.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20101212_pair48_C_final_tracking.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20101212_pair48_C_final_tracking.png
- [20101212_timeseries.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20101212_timeseries.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20101212_timeseries.png
- [20240503_focus_tracks.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240503_focus_tracks.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240503_focus_tracks.png
- [20240503_pair103_A_cartesian_comparison.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240503_pair103_A_cartesian_comparison.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240503_pair103_A_cartesian_comparison.png
- [20240503_pair103_B_evidence_diagnostics.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240503_pair103_B_evidence_diagnostics.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240503_pair103_B_evidence_diagnostics.png
- [20240503_pair103_C_final_tracking.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240503_pair103_C_final_tracking.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240503_pair103_C_final_tracking.png
- [20240503_pair137_A_cartesian_comparison.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240503_pair137_A_cartesian_comparison.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240503_pair137_A_cartesian_comparison.png
- [20240503_pair137_B_evidence_diagnostics.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240503_pair137_B_evidence_diagnostics.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240503_pair137_B_evidence_diagnostics.png
- [20240503_pair137_C_final_tracking.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240503_pair137_C_final_tracking.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240503_pair137_C_final_tracking.png
- [20240503_pair17_A_cartesian_comparison.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240503_pair17_A_cartesian_comparison.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240503_pair17_A_cartesian_comparison.png
- [20240503_pair17_B_evidence_diagnostics.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240503_pair17_B_evidence_diagnostics.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240503_pair17_B_evidence_diagnostics.png
- [20240503_pair17_C_final_tracking.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240503_pair17_C_final_tracking.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240503_pair17_C_final_tracking.png
- [20240503_pair34_A_cartesian_comparison.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240503_pair34_A_cartesian_comparison.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240503_pair34_A_cartesian_comparison.png
- [20240503_pair34_B_evidence_diagnostics.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240503_pair34_B_evidence_diagnostics.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240503_pair34_B_evidence_diagnostics.png
- [20240503_pair34_C_final_tracking.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240503_pair34_C_final_tracking.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240503_pair34_C_final_tracking.png
- [20240503_pair90_A_cartesian_comparison.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240503_pair90_A_cartesian_comparison.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240503_pair90_A_cartesian_comparison.png
- [20240503_pair90_B_evidence_diagnostics.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240503_pair90_B_evidence_diagnostics.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240503_pair90_B_evidence_diagnostics.png
- [20240503_pair90_C_final_tracking.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240503_pair90_C_final_tracking.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240503_pair90_C_final_tracking.png
- [20240503_timeseries.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240503_timeseries.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240503_timeseries.png
- [20240510_focus_tracks.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240510_focus_tracks.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240510_focus_tracks.png
- [20240510_pair125_A_cartesian_comparison.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240510_pair125_A_cartesian_comparison.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240510_pair125_A_cartesian_comparison.png
- [20240510_pair125_B_evidence_diagnostics.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240510_pair125_B_evidence_diagnostics.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240510_pair125_B_evidence_diagnostics.png
- [20240510_pair125_C_final_tracking.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240510_pair125_C_final_tracking.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240510_pair125_C_final_tracking.png
- [20240510_pair132_A_cartesian_comparison.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240510_pair132_A_cartesian_comparison.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240510_pair132_A_cartesian_comparison.png
- [20240510_pair132_B_evidence_diagnostics.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240510_pair132_B_evidence_diagnostics.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240510_pair132_B_evidence_diagnostics.png
- [20240510_pair132_C_final_tracking.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240510_pair132_C_final_tracking.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240510_pair132_C_final_tracking.png
- [20240510_pair134_A_cartesian_comparison.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240510_pair134_A_cartesian_comparison.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240510_pair134_A_cartesian_comparison.png
- [20240510_pair134_B_evidence_diagnostics.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240510_pair134_B_evidence_diagnostics.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240510_pair134_B_evidence_diagnostics.png
- [20240510_pair134_C_final_tracking.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240510_pair134_C_final_tracking.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240510_pair134_C_final_tracking.png
- [20240510_pair137_A_cartesian_comparison.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240510_pair137_A_cartesian_comparison.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240510_pair137_A_cartesian_comparison.png
- [20240510_pair137_B_evidence_diagnostics.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240510_pair137_B_evidence_diagnostics.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240510_pair137_B_evidence_diagnostics.png
- [20240510_pair137_C_final_tracking.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240510_pair137_C_final_tracking.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240510_pair137_C_final_tracking.png
- [20240510_timeseries.png](experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240510_timeseries.png) — /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2i_patch_ownership/diagnostics/20240510_timeseries.png
