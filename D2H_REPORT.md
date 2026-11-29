# RET D2-H Curved Gaussian Fitting

## 결론

2010-12-12 Pair 34–42의 아홉 관측에서 H2는 하나의 곡선 외곽 ridge를 포함하는 모형의 normalized SSE를 H0와 H1보다 낮췄다. Pair 36에서 외곽 T7/T8과 후행 T9를 분리한 Partition B는 서로 다른 반경과 velocity mode를 유지했다. 같은 픽셀에서 성분을 동시에 최적화하면, 두 성분 중 전체 SSE가 가장 낮은 해는 C/D였고 T9 피크의 근방 evidence는 B에서 더 많이 회수됐다. 2024-05-10 Pair 134의 큰 angular width는 geometry와 별도로 evidence allocation 방식에 크게 의존했다.

## 1. 환경과 재현 범위

- RET worktree는 `/home/aababc/stereo_cor2_ret`의 `experiment/ret`, HEAD `f81a051af7630beba2805f3da72127411fc932b7`였다. `github` remote는 `dngnyoo/stereo_cor2_beacon`이다. 시작 시 기존 tracked 변경은 없었고, Git 기준 local-only 파일 620개가 있었다.
- 보호된 `/home/aababc/stereo_cor2_clean`은 `main`의 `c3de6e322c551d5162e26dce44b0ea0c432f48a2`이며 종료 시에도 clean이었다. 이 worktree의 Python 3.12.3과 NumPy 2.4.4, SciPy 1.17.1, pandas 3.0.2, Matplotlib 3.10.8, Pillow 13.0.0, Astropy 7.2.0, pytest 9.2.0을 사용했다.
- 세 detection 디렉터리와 각 metadata가 가리키는 RD 배열, valid mask, manifest, WCS를 기존 loader로 확인했다. ST0 `volume_ev`/valid 배열 shape은 각각 `(63,101,360)`, `(138,101,360)`, `(138,101,360)`이고, valid 샘플은 2,288,538 / 4,989,022 / 4,989,595개였다. 실데이터 runner는 비교한 프레임의 pair ID와 timestamp를 RD와 ST0 간 확인한다. [입력 목록](experiments/ret_tracking/results/ret_d2h_curved_gaussian/real/verified_inputs.csv)
- Handover, Experiment Index, Reproducibility Guide, Next Experiment Plan, Artifact Manifest와 D1-E2, D1-F, D2, fragmentation, D2-G 코드 및 저장 결과를 사용했다. D1-E2는 matched-support best-static score를 빼고, 실데이터 입력은 동일 6h trailing window의 D1-F1 `d_neff` (`tau=3h`)를 사용한다. $P(\theta,r)=\max_{v>0}\max(D_{\rm F1},0)$는 smoothing 전의 positive score projection이다. Current ST0 valid이면서 적어도 하나의 outward velocity score가 유한한 픽셀을 사용한다. 유효한 zero evidence도 loss에 들어간다.

## 2. 수식과 비교 방법

$$
x=((\theta-\mu_\theta+180^\circ)\bmod 360^\circ)-180^\circ,
\quad r_{\rm ridge}=r_0+b x+c x^2,
\quad G=A\exp\left[-\frac12\left(\frac{x^2}{\sigma_\theta^2}+\frac{(r-r_{\rm ridge})^2}{\sigma_r^2}\right)\right].
$$

| 모델 | 조절하는 파라미터 | 성분당 자유도 |
|---|---|---:|
| H0 | $A,\mu_\theta,r_0,\sigma_\theta,\sigma_r$ | 5 |
| H1 | H0 및 $b$ [px/deg] | 6 |
| H2 | H1 및 $c$ [px/deg²] | 7 |

D2-G full covariance의 Cholesky 좌표는 $u_1=x/L_{11}$, $u_2=(r-r_0-L_{21}u_1)/L_{22}$이다. 따라서 $L_{11}=\sigma_\theta$, $L_{21}=b\sigma_\theta$, $L_{22}=\sigma_r$로 두면 H1과 pointwise 동일하다. 기존 evaluator에 대해 wraparound를 포함한 H0 배열 exact equality와 H1 floating-point equality를 테스트했다. 이는 함수의 동등성이다. D2-G의 $L_{21}$ 고정 범위와 D2-H의 $b$ 고정 범위가 만드는 feasible region은 다르다.

모든 H variant는 동일한 valid mask와 center domain, $A\in[0,2\max_\Omega P]$, $\sigma_\theta\in[1.5,120]^\circ$, $\sigma_r\in[1,60]$ px를 공유한다. 추가 geometry bounds는 $|b|\le2$, $|c|\le0.04$이다. 각 그룹의 seed와 seed 중심의 조합으로 시작하고, H1/H2에는 하위 모델 최적해에 0을 추가한 시작점도 준다. Analytic Jacobian, SciPy trust-region reflective least squares, `x_scale="jac"`, 최대 250 evaluations/start, `ftol=xtol=gtol=1e-8`를 공통 적용한다. Max-envelope Jacobian은 각 픽셀 winner를 사용하며 tie에서는 첫 성분을 선택한다. CSV에 선택된 해의 convergence, bound 여부, 전체 start/evaluation 수를 남겼다.

`add`는 $\widehat P=\sum G_i$, `max`는 $\widehat P=\max_i G_i$를 동일 픽셀에서 각 목적함수별로 최적화한다. Pair 36의 그룹 정의를 유지하는 분석에는 공통 규칙으로 seed rectangle에 ±8°/±4 px를 더해 center bounds를 적용했다. Multi-seed 그룹은 그 그룹의 seed 범위를 따라 center를 이동할 수 있다. Free-center control에서는 같은 starts로 center bounds를 공통 domain 전체로 풀었다. Seed와 anchor는 비교 가설을 정의하는 실험 설계 선택이다.

기본 `25°/16 px` domain은 모든 비교 seed를 포함하는 circular PA/반경 구간에 여유를 더한다. `10°/8 px`와 `45°/28 px`에서는 기본 fit을 고정한 **evaluation-only** 비교와 margin별 **refit**을 모두 실시했다. Synthetic holdout은 circular seed 평균 PA 기준 `[+12°, +22°)`를 한 블록으로 제외하고 같은 valid 픽셀에서 평가한다. 초기화 seed는 사전에 고정한 조건부 검증 입력이다.

$$
e=P-\widehat P,
\quad L_{\rm under}=\sum_\Omega \max(e,0)^2,
\quad L_{\rm over}=\sum_\Omega \min(e,0)^2,
\quad L_{\rm norm}=(L_{\rm under}+L_{\rm over})/\sum_\Omega P^2.
$$

Peak-balanced loss는 seed 주변 10° × 5 px 반축의 타원 내에서 가장 가까운 seed의 patch에 각 픽셀을 한 번만 배정하고, patch별 normalized SSE를 산술 평균한다. Patch별 normalized under/over와 $\sum \min(P,\widehat P)/\sum P$도 기록했다. Synthetic truth $P_i$가 있으면 $\widehat P P_i/P$로 총 reconstruction을 truth별로 분해해 회수율을 측정했다. 이는 성분의 residual을 재는 oracle 진단이다. 실제 fitted 성분과 synthetic centerline은 true angular 1σ 이내의 valid/FOV 행에서 ridge RMSE를 최소화하도록 일대일 매칭했다. Signal power가 0이면 normalized loss는 NaN이다.

## 3. Synthetic validation

동일한 D2-G 15개 맵을 가져오고, 9개 controlled case와 5-frame outer/trailing propagation 검사도 실행했다. 전체 값과 파라미터는 [losses](experiments/ret_tracking/results/ret_d2h_curved_gaussian/synthetic/losses.csv), [peak metrics](experiments/ret_tracking/results/ret_d2h_curved_gaussian/synthetic/peak_metrics.csv), [truth/parameter recovery](experiments/ret_tracking/results/ret_d2h_curved_gaussian/synthetic/truth_metrics.csv), [propagation](experiments/ret_tracking/results/ret_d2h_curved_gaussian/synthetic/propagation.csv)에 있다.

| 사례 / 그룹 | Train H0 | H1 | H2 | Held-out H0 | H1 | H2 |
|---|---:|---:|---:|---:|---:|---:|
| H-straight / single | 0 | 0 | 0 | 0 | 0 | 0 |
| H-tilted / single | .3491 | 0 | 0 | .8062 | 0 | 0 |
| H-arc / single | .1014 | .0828 | ≈0 | .0917 | .4862 | ≈0 |
| H-multi_peak / single | .1991 | .1757 | .0920 | .1094 | .3606 | .0779 |
| H-multi_peak / separate | .0674 | .0303 | .0250 | .1059 | .1102 | .1600 |
| H-neighbors / separate | .0676 | .0322 | ≈0 | .0750 | .0847 | ≈0 |
| H-outer_trailing / separate | .0984 | .0790 | ≈0 | .1059 | .4909 | ≈0 |
| H-weak / single | .1241 | .1080 | .0190 | .9242 | .9727 | .9838 |
| H-gap / single | .1321 | .0930 | ≈0 | .0696 | .3928 | ≈0 |
| H-wrap / single | .1728 | .0699 | ≈0 | .8250 | .3941 | ≈0 |
| G-S09 / single | .1135 | .1135 | .0235 | .1040 | .2401 | .0268 |

- 정확히 지정된 geometry에서 적절한 성분 수의 H2 ridge RMSE는 약 $5\times10^{-15}$ px 이하였고, angular modulation을 추가한 single H2는 약 0.0093 px와 evidence 회수율 85.9%였다. 5-frame 검사에서는 각 프레임을 독립 fit하고 고정 true PA의 fitted ridge radius로 외곽/후행 속도 12/6 px/h를 회수했다.
- G-S14의 single H2는 global $L_{\rm norm}=0.06112$, peak-balanced loss 0.50으로, 약한 피크의 normalized underestimation은 1.00이고 회수율은 사실상 0이었다. H-weak에서도 single H2는 약한 성분 evidence를 2.63%만 회수했다. H-outer_trailing의 single H2는 trailing evidence를 3.35%만 회수했다.
- 기존 G-S06 D2-G의 independent-loss delta는 10°/8 px에서 **+334.82**, 25°/16 px에서 **−451.32**, 45°/28 px에서 **−654.69**다. 기존 보고서의 전 margin 일관성 서술을 CSV로 교정한다. D2-H의 별도 joint additive 검사에서 두 성분은 세 margin 모두 해당 synthetic map을 수치 오차 범위에서 복원했다. 단일 H2의 refit loss는 0.4521 → 0.5000 → 0.5000이었다. 기본 fit을 고정하면 세 값은 모두 약 0.5000으로, 좁은 domain의 차이는 이 실험에서는 refit에서 발생했다.

![G-S09 evidence와 H0/H1/H2](experiments/ret_tracking/results/ret_d2h_curved_gaussian/synthetic/G-S09_curved_arc_front.png)

![평가 domain과 refit의 효과](experiments/ret_tracking/results/ret_d2h_curved_gaussian/synthetic/domain_sensitivity.png)

## 4. 2010-12-12 실데이터

T7/T8의 아홉 shared 관측, 그리고 Pair 36–42의 T9에 대해 저장된 D2-F1 track record와 원래 suppression을 통과한 peak를 PA/반경 거리로 일대일 대응했다. Pair 34 (05:54 UTC)의 외곽 seed는 117°와 97°, 둘 다 39.08 px였다. Pair 36 (06:54 UTC)은 T7 ($121°,59.19\,px$), T8 ($89°,58.18\,px$), T9 ($108°,43.10\,px$)였다. [저장된 D2 관측](experiments/ret_tracking/results/ret_d2h_curved_gaussian/real/saved_d2_track_records.csv)

| Pair | H0 | H1 | H2 |
|---|---:|---:|---:|
| 34 | .11607 | .11470 | .06452 |
| 35 | .18057 | .18022 | .10069 |
| 36 | .16260 | .14046 | .07048 |
| 37 | .16872 | .13408 | .05207 |
| 38 | .15467 | .13768 | .05366 |
| 39 | .14201 | .13318 | .05479 |
| 40 | .13988 | .12793 | .05788 |
| 41 | .15478 | .14524 | .06782 |
| 42 | .16340 | .14059 | .08022 |

표는 Pair 34–35는 외곽 성분 하나, Pair 36–42는 외곽+후행 두 성분의 joint additive fit을 비교한다. H1→H2의 상대적 loss 감소는 Pair 34에서 43.8%, Pair 36에서 49.8%였다. Pair 34의 H2 외곽 ridge는 $c=-0.00790$ px/deg²이며 SSE 829.63은 under 409.91과 over 419.72로 분해된다. Pair 36의 B에서 외곽 curvature는 $c=-0.01592$ px/deg²였다. H1→H2의 T7/T8 patch 회수율은 각각 94.4%→82.9%, 46.9%→82.5%로, H2는 한쪽 피크의 국소 fit 일부를 잃는 대신 두 외곽 피크를 더 균형 있게 설명했다. Pair 42의 외곽 peak는 ST0 최대 반경인 122.5 px에 도달해 외곽 ridge를 FOV 경계가 절단한다.

### Pair 36 joint partitions

| Partition | H2 additive | H2 max-envelope | T9 patch 회수율 additive / max |
|---|---:|---:|---:|
| A · T7 &#124; T8 &#124; T9 | .01732 | .01941 | 98.2% / 97.2% |
| B · T7+T8 &#124; T9 | .07048 | .07978 | 86.8% / 96.2% |
| C · T7+T9 &#124; T8 | .05669 | .06096 | 66.4% / 65.2% |
| D · T7 &#124; T8+T9 | .05669 | .06096 | 66.4% / 65.2% |
| E · T7+T8+T9 | .14140 | .14140 | 35.3% / 35.3% |

기존 D2-G에서는 group별 fit을 이후 합성한 두 성분 비교에서 additive는 B, max-envelope는 D가 최소였다. D2-H에서는 두 성분 C/D가 두 목적함수에서 거의 같은 낮은 해에 도달했다. 두 결과는 각각 anchor 안에서 비슷한 모형을 형성했고, 그룹 내 모든 피크를 설명할 의무가 없는 center bounds 때문에 이름만으로 성분의 물리적 의미를 판단하기 어렵다. 세 성분 A의 더 낮은 loss에는 모델 용량 증가가 포함된다. Free-center H2에서는 B/C/D가 모두 additive 0.05669, max-envelope 0.06096의 같은 두 성분 해로 수렴했다. Center 제약을 풀면 이 초기화들만으로는 partition의 identity가 유지되지 않는다. [Free-center 결과](experiments/ret_tracking/results/ret_d2h_curved_gaussian/real/pair36_free_centers.csv)

Partition B H2 additive에서 T9 patch의 normalized underestimation은 0.02535였고 C/D는 약 0.14342, E는 0.46682였다. Peak-balanced H2 loss도 B의 0.04048/0.03711이 C/D의 0.05536/0.06031보다 낮았다. 기본 B fit을 고정하고 평가 margin만 바꾸면 additive loss는 0.05694 / 0.07048 / 0.10435였다. 각 margin에서 refit하면 0.02157 / 0.07048 / 0.09424였다.

Velocity는 fitting 목적함수에 들어가지 않았다. 관측 patch에서는 $Q(\theta,r,v)$를 patch 내 합산했다. Fitted 성분에서는 관측 (P)를 넘지 않도록 $\min(P,\sum G_i)$를 회수한 뒤 $G_i/\sum G_i$로 분배하고, 그 위치의 회수 비율을 (Q)에 적용해 velocity spectrum을 계산했다. Pair 36 H2 additive의 outer/T9 모드는 **500/220 km/s**, assigned mean radius는 **56.49/45.11 px**였다. 관측 T7/T8/T9 patch 모드는 480/480/200 km/s다. Pair 36–42에서 H2 outer/T9 모드는 각각 460–520 / 220–280 km/s로, 한 프레임에 여러 velocity mode가 남는다는 관측을 뒷받침한다.

![Pair 36 evidence, fits 및 residual](experiments/ret_tracking/results/ret_d2h_curved_gaussian/real/20101212_pair36_outer_trailing_maps.png)

![Joint partition과 margin sensitivity](experiments/ret_tracking/results/ret_d2h_curved_gaussian/real/pair36_partitions_and_sensitivity.png)

![Pair 36과 시계열 velocity](experiments/ret_tracking/results/ret_d2h_curved_gaussian/real/primary_velocity.png)

![Pair 36 Cartesian RD overlay](experiments/ret_tracking/results/ret_d2h_curved_gaussian/real/20101212_pair36_outer_trailing_rd.png)

## 5. 2024 controls

| 제어 관측 | H0 | H1 | H2 |
|---|---:|---:|---:|
| 2024-05-03 Pair 17, PA 110° streamer | .60579 | .58546 | .54606 |
| 2024-05-03 Pair 17, broad CME | .17549 | .16870 | .16849 |
| 2024-05-10 Pair 132, NE CME | .16363 | .09240 | .06799 |
| 2024-05-10 Pair 134, NE width | .13669 | .07872 | .06312 |

PA 110°의 outward positive projection 최대는 F0에서 0.0430, F1에서 **0.0209**였다. F1 fitting domain의 observed squared power도 약 0.162에 불과해 상대 loss의 감소가 streamer detection이나 motion을 의미하지 않는다. Broad CME의 H2는 H1 대비 변화가 거의 없고 center가 domain의 PA 상한 276°에 닿았다. 단일 Gaussian의 center와 width를 물리적 경계로 해석하기 어려운 사례다.

Pair 134에서는 NE의 단일 seed (26°, 67.22 px)로 기존 normalized responsibility의 single-candidate 특성을 재현했다. Gaussian numerator가 유효한 경우 책임량이 1이 되어, all-valid projection의 91.7%를 할당했고 할당량의 60.1%는 fitting domain 밖이었다. 그 결과 8–92% angular width가 **214.44°**로, 저장된 D2-F1 track의 폭을 수치 정밀도 안에서 재현했다. 같은 domain으로 D2 할당을 제한하면 폭은 **25.25°**였다. Local fit을 전 valid domain으로 평가하고 `min(P,G)`를 사용하면 H0/H1/H2 폭은 **20.25°/21.09°/22.39°**였다. H2는 domain 안에서 evidence mass의 **81.9%**를 회수했으며 전체 valid projection에서는 **31.1%**였다. 이 차이는 단일 후보의 angular width 진단에 ROI와 absolute explained evidence를 함께 확인해야 함을 보여준다.

![Pair 134 evidence allocation](experiments/ret_tracking/results/ret_d2h_curved_gaussian/real/pair134_allocation.png)

## 6. 실행, 자원, 제한

| 실행 | Wall time [s] | Peak RSS [MiB] | 기본 margin median fit time H0 / H1 / H2 [s] |
|---|---:|---:|---:|
| Synthetic | 64.08 | 211.59 | .0172 / .0220 / .0236 |
| Real data | 104.07 | 621.98 | .0671 / .1205 / .1076 |

Wall time은 runner 내 로딩·연산·그림 저장 시간을 포함한다. Peak RSS는 Linux 프로세스 단위이며 per-model 메모리 측정값은 아니다. 실데이터 median은 기본 margin의 anchored 비교와 2024 controls를 포함한다. Real loss table의 selected fit은 모두 수렴으로 표시됐다. Synthetic의 18개 평가 행은 G-S01 단일 truth에 두 성분을 과지정한 12개 fit에서 최선 SSE 해가 evaluation cap에 닿은 경우다. 전형적인 parameter identifiability 실패다. [Synthetic runtime](experiments/ret_tracking/results/ret_d2h_curved_gaussian/synthetic/runtime.json) · [Real runtime](experiments/ret_tracking/results/ret_d2h_curved_gaussian/real/runtime.json)

회귀 테스트는 구현 전 **59 passed / 1 failed**, 구현 후 **65 passed / 1 failed**다. 새 테스트 6개는 모두 통과했다. 기존 `TestRETPatchAssociation::test_downstream_adapter_and_gate_contracts`는 양쪽 모두 `OSError: [Errno 30] Read-only file system`으로 실패했다. RET의 `runs` symlink가 보호된 main의 `runs`를 가리켜 해당 테스트의 logger가 그곳의 `test_adapter_contracts/pipeline.log`에 쓰려고 한다. [구현 전 로그](experiments/ret_tracking/results/ret_d2h_curved_gaussian/regression_before.log) · [구현 후 로그](experiments/ret_tracking/results/ret_d2h_curved_gaussian/regression_after.log)

- 최적화는 local multistart이며 global optimum을 보장하지 않는다. 특히 Pair 36–42의 B additive H2 해는 anchor 또는 다른 parameter bound에 닿았다. 보고한 likelihood-free SSE는 component 수에 대한 보정을 포함하지 않는다.
- 검증은 사전 선택한 세 날짜와 한 synthetic holdout block에 조건부다. Per-PA observed argmax는 noise나 다른 radial 성분으로 이동할 수 있다. 그림의 관측 ridge는 solid cyan, fitted geometry는 dashed line, synthetic truth는 dotted green이다. RD overlay의 dashed line은 fitted geometry와 원시 RD의 좌표 대응을 나타낸다. Fitted ridge의 낮은 amplitude tail까지 선이 그려진다. Pair 36에서 관측 근거가 약한 우측 flank로 연장한 외곽과 T9의 centerline이 교차한다.
- D1-F의 weight 변화는 temporal emphasis와 score amplitude를 함께 바꾼다. D2 front extraction의 `current_ev` gating과 `v_fit`의 unweighted `polyfit`은 별도 문제로 남는다. Pair 134의 clipped evidence 방식은 diagnostic으로만 사용했다. CME event 수와 tracking 성능은 별도의 물리 검증이 필요하다.
- [전체 실데이터 loss](experiments/ret_tracking/results/ret_d2h_curved_gaussian/real/losses.csv), [peak별 loss](experiments/ret_tracking/results/ret_d2h_curved_gaussian/real/peak_metrics.csv), [velocity spectra](experiments/ret_tracking/results/ret_d2h_curved_gaussian/real/velocity_spectra.csv), [Pair 134 allocation](experiments/ret_tracking/results/ret_d2h_curved_gaussian/real/pair134_allocation.csv)에 전체 수치를 저장했다. Pair 34–42 각각의 maps, radial profiles, RD overlays와 polar/RD GIF를 `real/`에 저장했다.

### 재실행

```bash
cd /home/aababc/stereo_cor2_ret
export PYTHONPATH=. MPLCONFIGDIR=/tmp/d2h-mpl OPENBLAS_NUM_THREADS=1
PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
"$PY" -m experiments.ret_tracking.run_d2h_synthetic_validation
"$PY" -m experiments.ret_tracking.run_d2h_real_data_diagnostic
"$PY" -m pytest -v tests/test_d2h_curved_gaussian.py \
  tests/test_d2g_gaussian_fitting.py tests/test_d1f_and_d2.py \
  tests/test_d1e_best_static.py tests/test_d1d_differential.py \
  tests/test_d1_score_volume.py tests/test_st3_multi_surface_family.py \
  tests/test_st2_cross_pa_association.py tests/test_st1_velocity_aligned.py \
  tests/test_ret_v2_time.py tests/test_ret_patch_association.py
```

### WSL에서 그림과 애니메이션 열기

```bash
OUT=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2h_curved_gaussian
explorer.exe "$(wslpath -w "$OUT")"
explorer.exe "$(wslpath -w "$OUT/synthetic/domain_sensitivity.png")"
explorer.exe "$(wslpath -w "$OUT/real/20101212_pair34_outer_maps.png")"
explorer.exe "$(wslpath -w "$OUT/real/20101212_pair36_outer_trailing_rd.png")"
explorer.exe "$(wslpath -w "$OUT/real/pair36_partitions_and_sensitivity.png")"
explorer.exe "$(wslpath -w "$OUT/real/pair134_allocation.png")"
explorer.exe "$(wslpath -w "$OUT/real/20101212_pairs34_42.gif")"
explorer.exe "$(wslpath -w "$OUT/real/20101212_pairs34_42_rd.gif")"
```
