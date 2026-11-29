# RET-D2-J · 단일 H2를 사용한 whole-CME tracking과 patch ownership

## 결론

**단일 H2는 수동으로 그룹화한 2010-12-12 CME에 persistent track ID를 유지하고, normalized ownership에서 기존 외곽·후행 patch 대부분을 보존했다.** 그러나 residual-aware ownership에서는 후행 구조를 놓쳤고, 외곽 patch가 사라지는 후반부에는 신뢰할 만한 leading-front speed를 유지하지 못했다. 이 사례에서 full-footprint ownership을 단일 H2로만 운영하기에는 근거가 부족하다. 두 성분을 한 identity로 유지하는 J1은 후행 coverage에 유리했지만 기존 경쟁자 소유 patch를 더 많이 가져왔다.

T7/T8을 외곽, T9를 같은 CME의 내부·후행 구조로 보는 해석은 이 실험의 **수동 reference hypothesis**다. 두 속도 모드의 존재로 물리적 CME 수를 결정하지 않았다. 마찬가지로 기존 D2-I mask와의 overlap은 diagnostic agreement로 해석한다.

## 1. 환경 및 방법

- RET worktree는 /home/aababc/stereo_cor2_ret의 experiment/ret, HEAD f81a051af7630beba2805f3da72127411fc932b7이다. 보호된 main은 /home/aababc/stereo_cor2_clean의 c3de6e322c551d5162e26dce44b0ea0c432f48a2다. 기존 Python /home/aababc/stereo_cor2_clean/.venv/bin/python을 사용했다. 기존 D2-H/I 구현, 결과와 main-compatible visualization_v2를 보존했다.
- 기존 D1-E2 best-static 경쟁, D1-F1 6h trailing window 및 τ=3 h, D2 positive outward evidence \(Q_t=\max(D_t,0)\), \(P_t=\max_{v>0}Q_t\), valid mask와 peak extraction을 그대로 사용했다. D2-I에 저장된 각 observation의 candidate ID와 peak PA/r를 causal replay의 추출 결과와 대조했다. Reference 선택에는 **같은 프레임의 observed ID**만 사용했다. 미래 seed, predicted seed 및 임의 birth는 사용하지 않았다.
- J0 ownership은 저장된 I1 normalized / I3 residual-aware mask를 그대로 비교한다. Reconstruction에는 같은 domain에서 별도로 재적합한 seed별 H2 (J0)와 저장된 원래 D2-I 적합 (J0_saved)을 둘 다 포함했다. J1은 관측된 T7/T8 seed의 외곽 H2와 관측된 T9의 후행 H2를 joint additive fit한다. 두 성분의 모델을 합해 한 CME 후보로 사용한다. J2는 관측된 reference seed 전부를 한 H2의 seed 목록으로 사용한다. 후행이 아직 없거나 외곽이 관측되지 않은 프레임은 있는 seed만 사용한다.
- H2는 \(G=A\exp[-x^2/(2\sigma_\theta^2)-(r-r_0-bx-cx^2)^2/(2\sigma_r^2)]\), \(x\)는 circular PA 차이다. 기존 D2-H solver, 7개 파라미터, \(\sigma_r\in[1,60]\) px, \(\sigma_\theta\in[1.5,120]^\circ\), \(|b|\le2\), \(|c|\le0.04\), center anchor padding ±8°/±4 px를 그대로 사용했다. 여러 seed 그룹의 중심은 그 그룹의 combined seed bounds를 사용한다. Peak, 그룹 중심의 기존 multistart, analytic Jacobian, 최대 250 evaluations/start를 유지했다.
- 공통 domain은 reference seed를 감싸는 rectangle에 D2-H의 10°/8 px, 25°/16 px, 45°/28 px margin을 적용한다. 기본은 25°/16 px다. 가장 넓은 reference ROI와 겹치는 경쟁 seed의 기존 25°/16 px ROI를 합집합에 넣고, 해당 competing component를 J0–J2에서 별도 슬롯으로 joint fit했다. 나머지 경쟁자의 원래 저장 H2는 유지했다. Variants 간 fitting/evaluation mask와 경쟁 seed는 동일하다. 유효한 zero-evidence cell과 seed 사이의 영역도 포함한다. 각 margin의 refit과 기본 fit 고정 후 evaluation-only sensitivity를 저장했다.
- Ownership은 전체 valid PA/r에서 D2-I를 재사용했다. J1에서 component별 설명량을 합하는 것은 선형 allocation 때문에 Gaussian 합을 하나의 경쟁자로 먼저 넣는 것과 같다. Absolute allocation은 \(E_k=G_k\min(1,P/\sum_jG_j)\), \(E_{\rm residual}=P-\sum_kE_k\)다. Normalized control은 기존 I1 denominator floor와 candidate-only rule, residual-aware는 기존 I3 rule을 사용한다. 4×4 원본 Cartesian patch의 공통 valid 픽셀에 보간한 평균으로 경쟁한다. 모든 patch는 owner가 최대 하나다. ROI-only 진단은 기본 fit을 유지하며 하드 ROI 밖 설명량을 residual로 보낸다.
- J1/J2 temporal association에는 absolute explained evidence로 다시 계산한 representative radius, PA distribution/CPA, normalized angular quantile, 기존 대표 velocity 방식인 spectral mode를 사용했다. \(Q\)에 \(E_{\rm event}/P\)를 곱해 velocity spectrum을 얻는다. 경쟁 후보의 association 입력은 기존 D2 그대로다. 기존 D2 cost와 lifecycle을 변경하지 않았다. Outer/trailing spectra는 해당 ownership 방식의 기존 T7/T8 또는 T9 patch footprint 안에 있는 polar bin만 합한 진단이다.
- 명목상 reference track의 leading radius는 최종 assigned patch 안 valid RD 픽셀의 최대 반경이며, Gaussian centerline과 별도로 산출한다. 기존 unweighted front-fit 방식으로 speed를 계산한다. 시각화는 main-compatible renderer의 patch-center front arc와 star를 사용하고, C의 speed 라벨은 patch 픽셀로 계산한 인접 관측의 step speed다. Motion-compensated IoU는 이전 mask를 이전 outer spectral mode (미존재 시 whole mode) 및 실제 elapsed time으로 일정 PA에서 radially advect하고 RD pixel grid에서 계산한다. 고정 grid의 unshifted patch IoU도 보존했다. Motion IoU는 tracker 입력으로 쓰지 않았다.

## 2. 2010-12-12 결과

### Reference track과 candidate extraction

63개 관측 전체를 replay했다. Pair 33에서는 실제 detected patch가 45개 있었지만 기존 extractor의 후보는 **0개**, 전체 positive RET mass는 **0.000138**이었다. 이 프레임은 reference birth를 만들지 못했다. Pair 34–35는 외곽 T7/T8, Pair 36–42는 세 seed, Pair 43은 T7/T9, Pair 44는 T9만 관측됐다. 부재한 component는 채우지 않았다.

두 grouped variant 모두 기존 tracker가 **T7 하나를 Pair 34–44의 11개 observed frame에 연결**했다. Pair 45–46은 predicted-only, Pair 47에서 종료됐다. 이 구간에서 reference ID switch, observed reference의 fragmentation, reference ID의 다른 후보로의 전환은 0회였다. 같은 ID가 계속 표시돼도 늦은 frame에서는 외곽 footprint가 사라졌다. [Lifecycle 및 competitor association](experiments/ret_tracking/results/ret_d2j_whole_cme_h2/20101212/reference_lifecycle.csv)

### 외곽 및 후행 patch coverage

횟수는 frame별 patch-instance 합이다. 기준은 같은 rule에서의 **J0 archived outer/trailing masks**이므로 normalized와 residual-aware의 분모는 각각 다르다. 기존 unrelated owner를 가진 patch가 merged reference에 넘어간 경우와 원래 unassigned였던 patch를 별도로 기록했다.

| Pair 34–44 | 방법 | 전체 CME patch | 외곽 유지 | 후행 유지 | 기존 경쟁자에서 이동 | 기존 unassigned에서 추가 |
|---|---|---:|---:|---:|---:|---:|
| J0 | Normalized | 662 | 406/406 | 256/256 | 0 | 0 |
| J1 | Normalized | 805 | 406/406 | 255/256 | 133 | 11 |
| J2 | Normalized | 696 | 393/406 | 253/256 | 39 | 11 |
| J0 | Residual-aware | 532 | 341/341 | 191/191 | 0 | 0 |
| J1 | Residual-aware | 654 | 326/341 | 176/191 | 65 | 87 |
| J2 | Residual-aware | 552 | 319/341 | 159/191 | 13 | 61 |

J2는 J1 대비 normalized에서 **외곽 13, 후행 2**를 덜 유지했고, residual-aware에서 **외곽 7, 후행 17**을 덜 유지했다. 두 구조가 함께 관측된 Pair 36–42에 한정하면 J1→J2의 normalized 차이는 외곽 196→183, 후행 197→197이다. Residual-aware는 외곽 166→159, 후행 161→137로 **외곽 7, 후행 24**를 잃었다. 전체 구간의 residual 순손실이 더 작았던 이유는 일부 늦은 프레임에서 J2가 J1보다 더 많은 기존 T9 patch를 유지했기 때문이다.

| Pair | 방식 | J1 외곽/후행 유지 | J2 외곽/후행 유지 | J1/J2 footprint IoU |
|---|---|---:|---:|---:|
| 36 | Normalized | 102/34 | 102/34 | 0.979 |
| 36 | Residual-aware | 92/28 | 98/16 | 0.841 |
| 37 | Normalized | 69/42 | 57/42 | 0.846 |
| 37 | Residual-aware | 66/35 | 54/27 | 0.684 |
| 42 | Residual-aware | 1/3 | 0/5 | 0.100 |
| 43 | Residual-aware | 0/3 | 0/10 | 0.051 |

T10은 계속 별도 competing component였다. 그럼에도 Pair 36에서 기존 T10의 normalized patch 35개 중 **J1 6개, J2 9개**가 reference에 배정됐고, residual-aware의 25개 중 각 3개가 넘어갔다. Pair 43의 J1은 경쟁자 patch를 normalized에서 46개, residual-aware에서 21개 흡수했다. 이들은 기존 ownership 기반 cross-assignment 경고이며 독립 판정된 physical membership과는 별개다. 단일 H2에서 더 큰 \(\sigma_r\)가 자동으로 전체 구간의 더 큰 흡수로 이어지지는 않았다. J2의 normalized angular width 중앙값은 122.6°로 J1의 114.9°보다 넓었다. Residual-aware는 J2 94.0°, J1 98.9°였다.

ROI 진단에서 Pair 36 J2 normalized는 145→138개, residual-aware는 125→112개로 줄었다. Pair 42 residual-aware는 full-domain 12개, ROI-only 0개였다. 이 사례는 full-domain tail에 의해 선택된 patch를 포함하며, fit ROI를 hard ownership gate로 사용하지 않았다. Pair 34–44의 median connected components는 J1/J2 normalized 3/3, residual-aware 4/3이었다. [전체 patch audit](experiments/ret_tracking/results/ret_d2j_whole_cme_h2/20101212/patches.csv.gz) · [Frame table](experiments/ret_tracking/results/ret_d2j_whole_cme_h2/20101212/frames.csv.gz) · [IoU table](experiments/ret_tracking/results/ret_d2j_whole_cme_h2/20101212/mask_comparison.csv.gz)

### Reconstruction, bounds 및 residual

Pair 36의 기본 공통 fitting domain에는 5,311 valid cells가 있다. Reconstruction metric은 competing components를 포함한 scene additive model에 대해 산출했다. Peak-balanced 값은 reference peak patches의 normalized SSE 평균이다.

| 모형 | SSE | Under SSE | Over SSE | Normalized SSE | Peak-balanced |
|---|---:|---:|---:|---:|---:|
| J0_saved | 657.21 | 344.39 | 312.83 | .0193 | .0038 |
| J0 공통 fit | 641.91 | 353.35 | 288.56 | .0189 | .0038 |
| J1 | 2,526.75 | 1,334.06 | 1,192.69 | .0743 | .0423 |
| J2 | 4,825.96 | 2,960.36 | 1,865.60 | .1419 | .2063 |

| PA/r margin · refit | J0 norm | J1 norm | J2 norm |
|---|---:|---:|---:|
| 10°/8 px | .0067 | .0298 | .1179 |
| 25°/16 px | .0189 | .0743 | .1419 |
| 45°/28 px | .0252 | .0860 | .1552 |

J2 기본 fit을 고정한 evaluation-only norm은 .1423/.1419/.1600이었다. Pair 36에서 J1 \(\sigma_r\)는 외곽 **7.05 px**, 후행 **5.95 px**, J2는 **10.15 px**였다. J2는 Pair 40에서 **59.56 px**까지 증가해 허용 상한 60 px에 근접했다. 2010 run의 세 margin 전체에서 radial width 자체가 1/60 px bound에 닿은 행은 0개였다. Reference J2의 33개 fit 중 24개는 적어도 하나의 파라미터 bound에 닿았고, curvature bound는 10개였다. J0/J1에서는 각 5개 component row에 수렴 flag가 false인 joint fit 결과가 있어 CSV에 보존했다. J2는 모든 2010 fit에서 수렴으로 표시됐다.

Pair 36 전체 valid domain의 관측 mass는 9,697.99다. Residual-aware에서 J1/J2의 총 설명량은 **7,859.43/7,535.05**, 남은 residual은 **1,838.56/2,162.94**, reference에 배정된 polar 설명량은 **7,430.11/7,112.72**였다. Normalized의 reference 설명량은 **8,814.20/8,819.91**로 거의 같았지만, J2의 peak-balanced residual이 훨씬 크다. [전 프레임 reconstruction 및 margin 결과](experiments/ret_tracking/results/ret_d2j_whole_cme_h2/20101212/reconstruction.csv.gz) · [H2 파라미터·variation·bounds](experiments/ret_tracking/results/ret_d2j_whole_cme_h2/20101212/h2_temporal_diagnostics.csv.gz)

### 속도와 시간 연속성

Pair 36의 residual-aware whole/outer/trailing spectral mode는 J1 **500/500/180 km/s**, J2 **480/500/260 km/s**였다. 이는 T9의 독립 CME 여부를 판정하는 값이 아니다. J2의 whole mode가 모든 프레임에서 느린 성분 쪽으로 편향되지는 않았다. Pair 36–42의 J2 residual-aware mode 중앙값은 520 km/s다. 외곽이 거의 사라진 Pair 43–44에는 whole mode가 320/300 km/s로 내려갔으며, 원래 외곽 patch 지지량도 0에 가까워졌다. 그 후반의 velocities는 CME leading-front speed로 사용할 수 없다. 양쪽 spectrum은 Q 원본과 함께 보존했다.

Pair 36 assigned leading radius는 J1/J2 residual-aware **73.26/74.04 px**, Pair 37은 모두 **84.06 px**였다. Pair 34–37에 대해 계산한 exploratory residual-aware front-fit speed는 J0/J1/J2 **531.6/530.6/534.3 km/s**였다. 이후 외곽 patch가 급감해 이 짧은 구간을 별도 진단으로 표시했다. 전체 11관측의 residual-aware speed는 J1 **106.1±44.4**, J2 **36.3±52.5 km/s**였고, tracking 기간 전체에 대한 물리적 leading-front speed로 해석하기 어렵다. Normalized는 Pair 35에 J1/J2의 가장 먼 patch가 99.29 px에 이르렀다가 Pair 36의 74.04 px로 내려가, Pair 34–37에 fitting한 speed 오차가 **465 km/s**였다. 감쇠 없는 tail 할당을 사용할 때 footprint 보존과 front 측정이 서로 다른 문제임을 보여준다.

Pair 35–44의 median adjacent-frame unshifted→motion IoU는 J1 normalized **.322→.377**, J2 normalized **.264→.262**, J1 residual-aware **.291→.291**, J2 residual-aware **.209→.254**였다. Radial motion으로 일부 overlap 감소는 설명되지만 J2의 patch 불연속이 남았다. 예를 들어 Pair 37→38 J2 residual-aware에서 owned patch는 **85→42**, 기존 외곽으로 분류된 patch는 **54→3**으로 줄었다. 같은 기간 J0도 외곽 66→3으로 줄어, 현상 전체를 J2 fitting에 귀속시킬 수 없다. [Time series](experiments/ret_tracking/results/ret_d2j_whole_cme_h2/20101212/reference_timeline.png) · [Spectra 그림](experiments/ret_tracking/results/ret_d2j_whole_cme_h2/20101212/velocity_spectra.png) · [Kinematic fits](experiments/ret_tracking/results/ret_d2j_whole_cme_h2/20101212/kinematics.csv.gz) · [Frame-to-frame 변화](experiments/ret_tracking/results/ret_d2j_whole_cme_h2/20101212/changes.csv.gz)

## 3. Synthetic 및 추가 실데이터 제어

| Controlled geometry | Reference patch 수 | J1 normalized / residual 유지 | J2 normalized / residual 유지 |
|---|---:|---:|---:|
| Curved outer only | 29 | 29 / 29 | 29 / 29 |
| Outer + trailing | 43 | 43 / 43 | 43 / 29 |
| Multi-peak same CME | 26 | 26 / 26 | 26 / 26 |
| Internal 240/520 km/s | 43 | 43 / 43 | 43 / 29 |
| Independent neighboring | 29 | 29 / 29 | 29 / 29 |
| Weak independent neighbor | 29 | 29 / 29 | 29 / 29 |
| Independent, overlapping PA | 29 | 29 / 29 | 29 / 29 |

Outer + trailing과 internal velocity 케이스에서 J2 residual-aware가 놓친 14개는 모두 trailing truth였다. Internal velocity case에서 residual-aware의 240/520 모드 설명량은 J1 **960.85/3,177.22**, J2 **69.36/3,180.54**였다. J2 normalized는 두 모드를 대체로 유지했지만, 가느다란 tail을 포함한 모든 양의 score를 경쟁에 쓴다는 조건이 있다. Independent controls에서는 알려진 다른 seed를 경쟁자로 명시했을 때 그쪽 truth patch 흡수는 0개였다. 동일한 overlapping-PA 구조를 group할 때와 독립으로 제시할 때가 달라지는 것은 grouping의 정답이 모양만으로 결정되지 않음을 보여준다. Synthetic patch는 D2-H truth의 1σ lobe를 교차하는 원래 4×4 grid로 구성했다. [전체 synthetic CSV](experiments/ret_tracking/results/ret_d2j_whole_cme_h2/synthetic/controlled_cases.csv)

- **20240503 dataset.** 기존 broad CME/PA 110° streamer의 Pair 17은 2024-05-01 WARMUP이고 검출 patch가 0개다. Broad 영역의 T2/T3만 임시 reference로 선택했고, T1/T4는 경쟁자로 남겼다. 물리적 T2/T3 연관성은 불확실하다. PA 110°에서 positive projection 최대는 **0.0209**였고 해당 위치의 reference candidate는 없었다. Broad-control J2의 \(\sigma_r\)는 10.63 px, dominant mode는 580 km/s였지만 patch 결과를 평가할 수 없다. Target-day Pair 103의 singleton T11은 normalized/residual **157/83개**였다. Pair 137의 T13은 **75/60개**, 별도 T14 competitor는 그대로 남겼다.
- **20240510 dataset.** NE T18 한 개만 reference로 선택했다. Pair 125/132/134/137의 J2 normalized/residual counts는 **134/52, 78/51, 87/61, 62/39**이며 singleton J0와 동일했다. Pair 134의 폭은 normalized 66.98°, residual-aware 49.32°, leading radius는 83.82/81.46 px다. ROI-only는 61/46개로 감소했다. 원래 D2-I I0 fixed-normalized는 Pair 134에서 152 patch 및 270.27°였다는 점에서, 이 제어의 개선은 D2-I H2와 ownership에서 이미 발생했다. Pair 132 및 137에서는 다른 observed 구조들을 별개 competitor로 유지했다. 제어 프레임은 각각 독립적으로 처리해 full-day automatic grouping이나 control-event continuity로 해석하지 않는다. [May 3 table](experiments/ret_tracking/results/ret_d2j_whole_cme_h2/20240503/frames.csv.gz) · [May 10 table](experiments/ret_tracking/results/ret_d2j_whole_cme_h2/20240510/frames.csv.gz)

## 4. 실패의 원인과 다음 판단

| 원인 | 관측된 한계 |
|---|---|
| Candidate extraction / detector | Pair 33에는 detected patch가 있어도 RET candidate가 없었다. 이후에는 outer seed가 사라지거나, 검출 patch 중 기존 외곽 소유로 분류된 footprint가 급감하는 구간이 있다. |
| Spatial model | H2 하나가 radial separation을 폭으로 완화하면 같은 위치에 두 evidence peak를 각각 맞출 수 없다. 폭과 curvature가 커져도 일부 내부·후행 patch는 여전히 설명되지 않았다. |
| Ownership | Normalized는 넓은 footprint를 보존하지만 작은 tail로도 멀리 있는 patch를 가져온다. Residual-aware는 이러한 흡수를 줄이고 초기 leading radius를 안정시켰으나, 특히 단일 H2에서 실질적인 trailing loss가 발생했다. J1도 확장된 ROI나 복수 성분의 합 때문에 다른 owner로부터 patch를 가져올 수 있다. |
| Temporal association | 수동 그룹을 공급한 2010 reference에서는 양쪽 모두 한 ID를 유지했다. Observed track이 유지된다는 사실이 늦은 외곽 측정을 보증하지 않는다. Candidate가 사라지면 grouping 기반 association도 predicted-only와 termination으로 전환됐다. |

단일 H2 + normalized는 이 사례에서 전체 footprint의 실용적인 근사로 쓸 수 있었지만, trailing과 leading-front를 함께 안정적으로 측정하는 기준을 충족하지 못했다. Residual-aware coverage가 중요한 경우에는 두 H2를 한 ID 아래 두는 J1이 더 강한 reference다. 가장 단순한 다음 단계는 소수의 독립적으로 검토한 수동 그룹과 patch labels에서 같은 비교를 반복해 **trailing 보존, 이웃 오할당, front 속도**를 함께 측정하는 것이다. 이 비교 전에는 자동 grouping 규칙이나 velocity gate를 추가할 근거가 부족하다.

## 5. 재현, 검증 및 export

| 분석 | Observation 수 | Wall [s] | Peak RSS [MiB] |
|---|---:|---:|---:|
| 20101212 | 63 | 141.21 | 685.7 |
| 20240503 | 3 | 11.43 | 677.6 |
| 20240510 | 4 | 10.71 | 710.5 |

기존 회귀 suite는 구현 전 **78 passed / 1 failed**, 구현 후 **81 passed / 1 failed**였다. D2-J 테스트 3개는 group conservation, 4×4 exclusive ownership 및 owned leading extent, 내부 velocity modes와 representative mode를 검증했다. 양쪽의 기존 실패는 runs symlink를 통해 보호된 main의 pipeline.log에 쓰려다 발생한 read-only filesystem 오류다. [구현 전](experiments/ret_tracking/results/ret_d2j_whole_cme_h2/logs/regression_before.log) · [구현 후](experiments/ret_tracking/results/ret_d2j_whole_cme_h2/logs/regression_after.log) · [마스크와 observed-only ownership 검증](experiments/ret_tracking/results/ret_d2j_whole_cme_h2/logs/validation.log)

각 날짜의 결과 폴더에 저장된 J0/J1/J2 normalized 및 residual-aware track-ID 배열, reference boolean arrays, frame/track/patch tables, H2 및 spectra tables가 있다. 20101212 Pair 33–63 및 2024 control의 q/에는 양의 outward velocity bins의 원래 3D Q와 validity가 보존됐다. 제공하는 A/B/C 그림은 기존 main-compatible ±600 DN/s coolwarm RD background, black invalid, 같은 color scale의 ownership panel, canonical P04 contours를 사용한다. B에서 J0/J1/J2 fit은 reference 모형과 그 합만 표시하고, P와 residual은 전체 scene이다. A의 J0 및 J1은 residual-aware이며 두 방식 모두 배열과 표에는 존재한다.

~~~bash
cd /home/aababc/stereo_cor2_ret
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/d2j-mpl
PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
"$PY" -m experiments.ret_tracking.run_d2j_whole_cme_h2 20101212
"$PY" -m experiments.ret_tracking.run_d2j_whole_cme_h2 20240503 20240510
"$PY" -m experiments.ret_tracking.run_d2j_synthetic
"$PY" -m experiments.ret_tracking.summarize_d2j_whole_cme_h2 20101212 20240503 20240510
"$PY" -m experiments.ret_tracking.render_d2j_whole_cme_h2 20101212 20240503 20240510
~~~

실데이터 runner와 renderer는 이미 존재하는 날짜 output folder를 덮어쓰지 않는다.

### 그림과 프레임 아카이브

- 20101212 Pair 36 정적 진단은 [ownership](experiments/ret_tracking/results/ret_d2j_whole_cme_h2/20101212/visualization/frames/A_ownership/pair_036_20101212T065424Z.png), [evidence](experiments/ret_tracking/results/ret_d2j_whole_cme_h2/20101212/visualization/frames/B_evidence/pair_036_20101212T065424Z.png), [tracking](experiments/ret_tracking/results/ret_d2j_whole_cme_h2/20101212/visualization/frames/C_tracking/pair_036_20101212T065424Z.png)에 있다.
- [20240503 Pair 17 evidence](experiments/ret_tracking/results/ret_d2j_whole_cme_h2/20240503/visualization/frames/B_evidence/pair_017_20240501T085354Z.png) 및 [20240510 Pair 134 ownership](experiments/ret_tracking/results/ret_d2j_whole_cme_h2/20240510/visualization/frames/A_ownership/pair_134_20240510T215354Z.png)에 추가 제어를 표시했다.
- 각 ZIP은 세 A/B/C view의 시간순 PNG 및 QC/UTC manifest를 포함한다. 20101212의 A/B/C는 각각 63프레임이며, 2024 제어의 세 view는 각각 3개 또는 4개의 선택 프레임을 담는다. [20101212 ZIP](experiments/ret_tracking/results/ret_d2j_whole_cme_h2/20101212/visualization/PNG_frames.zip) · [20240503 ZIP](experiments/ret_tracking/results/ret_d2j_whole_cme_h2/20240503/visualization/PNG_frames.zip) · [20240510 ZIP](experiments/ret_tracking/results/ret_d2j_whole_cme_h2/20240510/visualization/PNG_frames.zip) · [Export 검증](experiments/ret_tracking/results/ret_d2j_whole_cme_h2/logs/export_validation.log)



~~~bash
OUT=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2j_whole_cme_h2
for DAY in 20101212 20240503 20240510; do
  for VIEW in A_ownership B_evidence C_tracking; do
    explorer.exe "$(wslpath -w "$OUT/$DAY/visualization/$VIEW.gif")"
  done
  explorer.exe "$(wslpath -w "$OUT/$DAY/visualization/PNG_frames.zip")"
  explorer.exe "$(wslpath -w "$OUT/$DAY/visualization")"
done
explorer.exe "$(wslpath -w "$OUT/20101212/reference_timeline.png")"
explorer.exe "$(wslpath -w "$OUT/20101212/velocity_spectra.png")"
~~~
