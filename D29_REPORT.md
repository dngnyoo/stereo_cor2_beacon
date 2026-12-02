# RET-D29 | Absolute Evidence-Constrained Gaussian Fitting with Joint Background Estimation

## 결론

**Absolute owned mass와 constant PA background만으로는 약한 잡음성 구조와 실제 broad CME evidence를 일관되게 구분할 수 없었다.** 2024-05-03 08:23:54 UTC에는 좁은 후보 두 개의 mass가 86.85와 112.99였지만, 같은 관측의 넓은 후보는 829.61이었다. F1은 cutoff 100에서 작은 후보 하나를 제거했다. F3는 cutoff 200에서 관측 전체를 K0로 처리했으며, 인접 관측 여러 개에서도 patch 배정이 사라졌다. 2024-05-10의 강한 국소 구조는 F3에 남았지만 같은 프레임에서 702개였던 배정 patch가 370개로 줄었다.

Precision-oriented 비교를 더 진행한다면 **F1 cutoff 100을 가장 단순한 provisional comparator**로 둔다. 3일 모두 birth가 줄고 전체 배정 수 변화가 F3보다 작았다. 가장 문제가 된 넓은 구조는 그대로 남고 약한 실제 전파를 잃을 수 있으므로 운영 cutoff 선정은 보류한다. F0를 비교 기준으로 유지한다.

## 보존 및 평가 범위

- RET worktree는 `/home/aababc/stereo_cor2_ret`, 브랜치는 `experiment/ret`. 시작 HEAD는 `bad141f7ad44054eac52f73a5d9042680c1e949c`. 시작 시 별도의 D29 구현과 완료된 결과를 발견하지 못했다.
- D28 artifact SHA-256 628개와 regression 106개를 확인했다. D28 source, configuration, report, manifest를 로컬 커밋 `a8f1b6300aeb3c02244795f01dcd5fdfda370cb5`과 annotated tag `ret-d28-verified`로 보존했다. D29 변경은 커밋하지 않았다. 원격 push는 수행하지 않았다.
- Protected main `/home/aababc/stereo_cor2_clean`의 HEAD는 `91dc8df242f4e88c6c114acc287bc9d399324477`이며 canonical RD 및 detection renderer의 hash를 검증했다.
- 20101212, 20240503, 20240510의 전체 archive 339 관측을 처리했다. 대상일은 각각 33, 43, 43개로 20240510의 QC 제외 12개를 포함한다. 이전 날짜 warm-up은 각각 30, 95, 95개로 상태 초기화에만 포함했다. 통계의 관측 분모는 유효 대상일 33, 43, 31개다.
- 실제 관측은 D24 F0 / D23 S0-P의 고정 positive RET 및 일치하는 velocity archive를 사용했다. Positive-only Z-score, polar interpolation, 6시간 causal window, τ=3 h, effective support normalization, matched maximum-static subtraction, validity/QC는 원본과 같다. D4 P04, D2-I patch sampler와 D28 V0 motion-aligned association도 재사용했다. 비교용 synthetic RET control 네 건만 기존 RET 경로로 계산했다.

## 모델, feasibility, allocation

유효 PA bin에서 positive RET PA–radius evidence를 반경으로 합산해 $Y(\theta)$를 얻었다. $g_i=A_i\exp[-d_{\mathrm{circ}}(\theta,\mu_i)^2/(2\sigma_i^2)]$로 두었다. 원래 PA energy를 분모로 $R=\sum (Y-B-\sum g_i)^2/\sum Y^2$, $J=R+0.01K$를 계산했다. 빈 evidence는 구현의 zero-energy 분기를 사용한다. Width는 1–180°, amplitude는 nonnegative, center는 최적화 후 PA wrap을 적용한다. 기존 22° positive residual peak start와 직전 해에 zero-amplitude Gaussian을 붙인 embedding을 시도했다.

| 방법 | 모델 선택 및 배정 |
|---|---|
| F0 | 보존된 D28 E1-V0, 일반 A2 fit 이후 mass ≥0.1인 객체 사용 |
| F1 | 동일 fit을 유지하고 absolute mass cutoff로 객체만 사후 제거 |
| F2 | 모든 requested Gaussian이 활성이고 각각 cutoff를 넘는 해만 A2에서 선택. $B=0$ |
| F3 | F2에 frame별 nonnegative constant PA background를 추가하고 background-aware O2 적용 |

F1–F3는 모두 cutoff `0.1, 1, 10, 50, 100, 200, 500`을 같은 입력에 적용했다. Mass는 RET evidence 셀 값의 합이다. 이 실험의 그리드 및 증거 정의에 종속된다. F2/F3는 파라미터 탐색에 penalty를 추가하는 대신 완성된 K별 후보의 feasibility를 판단한다. K0는 항상 선택 가능하다. A2는 $J$가 $10^{-12}$ 이상 개선된 feasible 해를 채택하며 두 번 연속 개선이 없으면 종료한다. 상한은 K8이다. 공통 후보 경로를 한 번 계산한 뒤 cutoff별 A2 결정과 추적을 재현했다. Feasible Gaussian의 전역 탐색까지 수행한 것은 아니다.

F3는 Gaussian 파라미터를 움직일 때마다 $B^*=\max(0,\operatorname{mean}_{valid}(Y-\sum g_i))$를 다시 계산했다. K0에서 $B^*=\operatorname{mean}_{valid}Y$이다. 분석적 gradient를 사용했고 B는 별도 Gaussian의 개수로 세지 않았다. 양의 현재 profile 최댓값으로 수치 conditioning을 하고 원래 단위로 복원했다. `scipy 1.17.1` L-BFGS-B 설정은 maxiter 110, ftol 2e−8, gtol 1e−6과 기존 default maxfun 15000, maxls 20, maxcor 10이다.

O2에서 $D=\max(Y,B+\sum g_i)$, $w_i=g_i/D$, $w_B=B/D$, $w_U=1-\sum w_i-w_B$이다. 양의 유효 evidence에서 각 가중치를 동일 PA의 실제 radial RET evidence에 곱해 $Q_i,Q_B,Q_U$로 분할한다. $m_i=\sum_{\theta,r}Q_i$가 cutoff의 기준이다. Invalid 및 zero-evidence 위치는 mass를 만들지 않는다. Background, 미설명 evidence, 제거되거나 temporal conflict로 배정되지 않은 객체량은 effective residual에 남긴다. Background에는 track ID를 부여하지 않는다. 기존 Cartesian P04 footprint를 같은 support에서 샘플링해 residual 및 후보 점수를 비교하고 하나의 track에만 배정한다. V0의 motion overlap 0.25, causal reset, split/merge ambiguity 처리와 관측 ID 부여 규칙을 유지했다. 이전 순차 상태에서 birth와 continuation을 결정하며, 마지막 실제 관측으로 지속 기간을 집계했다.

## 초점 관측

### 2024-05-03 Pair 112, 08:23:54.007 UTC

가장 가까운 관측의 390개 P04에서 총 PA mass는 1283.86이었다. PA mean 3.566, median 2.849, max 13.279, variance 7.464로, 일정한 양의 floor와 함께 구조가 있었다.

| 방법 | Gaussian 중심 PA° / σ° / owned mass | B | 배정 P04 |
|---|---|---:|---:|
| F0 | 119.99 / 103.22 / 829.61, 111.53 / 3.76 / 86.85, 355.38 / 18.97 / 112.99 | 0 | 358 |
| F1-100 | 829.61 및 112.99의 기존 Gaussian 유지 | 0 | 338 |
| F2-100 | 101.2 / 106.4 / 963.86 | 0 | 353 |
| F3-100 | 105.65 / 30.47 / 291.63, 3.47 / 20.15 / 117.69 | 2.150 | 128 |
| F3-200 | K0 | 3.566 | 0 |

F0 track IDs는 각 성분 순서로 126, 127, 119였다. F1-200은 좁은 두 후보를 제거했지만 큰 후보는 500까지 남았다. F2는 cutoff 100에서 σ106.4°의 넓은 한 성분에 mass를 집중했고 500에서도 유지했다. F3-100은 관측 mass의 44.15%를 background에 배분했다. F3-200은 background-only 모형이며 실제 partition mass 중 69.36%가 background, 약 30.64%가 미설명이다. 결정적인 차이는 작은 성분 하나의 제거와 전체 patch 배정 억제를 구분할 때 보인다. 식별한 잡음성 구간에는 독립 PA ground-truth mask가 없다.

| Pair | 106 | 107 | 108 | 109 | 110 | 111 | 112 | 113 | 114 | 115 | 116 | 117 | 118 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| F0 K | 2 | 2 | 2 | 4 | 4 | 2 | 3 | 5 | 4 | 5 | 2 | 2 | 1 |
| F1-100 K | 2 | 2 | 2 | 3 | 2 | 2 | 2 | 3 | 4 | 3 | 2 | 2 | 1 |
| F2-100 K | 2 | 2 | 2 | 3 | 1 | 2 | 1 | 2 | 4 | 3 | 2 | 2 | 1 |
| F3-100 K | 2 | 2 | 1 | 2 | 0 | 1 | 2 | 1 | 3 | 2 | 1 | 1 | 1 |
| F3-200 K | 2 | 2 | 1 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 1 |

### 2024-05-10 Pair 113, 08:53:54.006 UTC

총 mass 17,454, P04 707개. F0 성분 `PA° / σ° / mass`는 `262.04 / 29.28 / 12625.10`, `175.84 / 12.59 / 1332.80`, `77.68 / 43.79 / 2140.90`이다. F1/F2는 전 cutoff에서 K3, 배정 702개, R=0.0217을 유지했다. F3는 전 grid에서 K1, PA261.93°, σ26.73°, owned mass 10,576.24, B=17.10, background fraction 27.71%, 배정 370개, R=0.0380이었다. 강한 국소 성분은 남았고 다른 PA sector의 공간 지원은 크게 줄었다. Radial 구조가 있는 broad/halo-like 관측도 상수 PA background에 포함될 수 있다. 이 실험에서 독립 halo 라벨이나 fragmentation 개선을 확인하지는 않았다.

### 2010-12-12 주요 관측

| Pair | F0 K / 배정 | F3-100 K / 배정 | 관측 |
|---|---|---|---|
| 033 | 0 / 0 | 0 / 0 | B=3.82e−7인 미약한 profile도 새 track을 만들지 않음 |
| 034 | 1 / 74 | 1 / 74 | 주 성분의 outer 74개 유지 |
| 035 | 1 / 124 | 1 / 123 | 주 outer 122 → 121 |
| 036 | 2 / 145 | 1 / 139 | 주 outer 102 → 101, trailing 34 → 34, lower-PA 9 → 4 |
| 038 | 3 / 97 | 2 / 99 | 주 ID는 F0 50, F3 30 |
| 040 | 2 / 103 | 3 / 103 | 주 ID는 F0 49, F3 32 |
| 042 | 2 / 121 | 2 / 121 | F3의 주 ID 32 유지, 주 outer는 1개 |
| 044 | 2 / 194 | 2 / 194 | 지정 주 영역 집계는 양쪽 모두 0 |
| 049 | 4 / 165 | 3 / 81 | 약한 PA213° 부근 성분 mass 692.53 → 682.21 |

Pair 036의 mass는 9697.99. F0/F1/F2는 전 cutoff에서 2개와 145/175 배정을 유지했다. F3는 Gaussian 하나(PA110.71°, σ22.40°)로 7703.32를 배분했고 background는 6.20%였다. R은 0.0240 → 0.0587이다. F3 ID 30이 Pair 034–036 및 038에 남았지만 이후 표본에서는 ID 32로 바뀌었다. ID 번호는 각 실행 내부에서만 비교한다. Pair 049에서 한 약한 독립 후보는 살아남았고 같은 프레임의 전체 배정은 거의 절반으로 줄었다. 주 영역은 retrospective diagnostic이며 정확도 평가를 위한 라벨이 아니다.

## Synthetic 및 optimizer 검증

25개 ideal profile, 5개 chronological synthetic track sequence, 4개 RET control을 실행했다. Flat 입력 $10^{-8}$–$10^4$의 검증된 스케일에서 F3는 K0를 선택했다. 단위 스케일과 cutoff 100에서 flat의 F2는 K1, owned mass 334.91, F3는 K0와 B=1이었다. Narrow-on-background에서는 F2 K2, F3 K1 및 B≈0.5로 국소 성분 mass 240.64를 복구했다. Weak-on-background에서는 F2 K1과 mass 339.32, F3 K0였다. 같은 PA aggregate를 갖는 diffuse background와 실제 radial annulus는 F3가 모두 K0로 판정했다. Partial annulus는 F3 K1, Gaussian mass 648.05 및 B≈0.60이었다. Equal-mass narrow/broad는 cutoff 100에서 둘 다 남았다. 따라서 mass는 넓이에 대해 간접적으로 편향될 수 있으며 특정 폭을 차단하는 규칙은 아니다.

기존 RET를 통과시킨 weak outward control은 cutoff 100에서 모두 K0였으나 accidental structure는 모든 방법에서 약 116.54 mass로 살아남았다. 강한 mass는 outward event 판별의 충분조건이 아니다. `synthetic/controls.csv`와 `synthetic/synthetic_tracks.csv`에 스케일별 K, mass, track birth/continuation, wrong continuation과 ID change를 저장했다.

명시적 B 최적화와 profile 방식의 normalized residual은 각각 positive B에서 1.11e−9 / 5.96e−13, B=0에서 2.95e−10 / 4.23e−10, 경계 근처에서 3.97e−35 / 3.01e−33, missing PA에서 4.00e−9 / 6.29e−11이었다. Scalar 최소화와 차이는 수치 정밀도 이내였고 gradient 검산 최대 절대 차이는 1.34e−8이었다. Nonconvex Gaussian parameter의 동일성은 가정하지 않았다. 같은 초기화 경로를 K8까지 평가한 초점 비교 532건에서 A2 선택보다 나은 feasible 모형을 찾지 못했다. 다른 초기화 경로까지 보장하는 실험은 아니다. Cap 도달은 F2 14.0–23.8%, F3 7.8–14.4%로 일부 fit은 계속 제한을 받았다.

## 전체 mass grid

각 셀은 K0 관측 수 / 배정 patch-frame / 대상일 birth 수다. 유효 관측은 33/43/31개다.

| 날짜 / 방법 | .1 | 1 | 10 | 50 | 100 | 200 | 500 |
|---|---|---|---|---|---|---|---|
| 20101212 / F1 | 2 / 3,827 / 30 | 2 / 3,827 / 30 | 2 / 3,827 / 30 | 2 / 3,827 / 30 | 2 / 3,822 / 29 | 2 / 3,686 / 19 | 2 / 3,548 / 16 |
| 20101212 / F2 | 2 / 3,827 / 30 | 2 / 3,827 / 30 | 2 / 3,827 / 30 | 2 / 3,827 / 30 | 2 / 3,822 / 29 | 2 / 3,748 / 20 | 2 / 3,674 / 15 |
| 20101212 / F3 | 2 / 2,495 / 27 | 2 / 2,495 / 27 | 2 / 2,495 / 27 | 2 / 2,495 / 27 | 2 / 2,483 / 25 | 3 / 2,269 / 20 | 7 / 2,194 / 13 |
| 20240503 / F1 | 1 / 7,811 / 64 | 1 / 7,811 / 64 | 1 / 7,811 / 64 | 1 / 7,551 / 54 | 1 / 7,138 / 43 | 2 / 6,115 / 26 | 22 / 3,115 / 12 |
| 20240503 / F2 | 1 / 7,779 / 64 | 1 / 7,779 / 64 | 1 / 7,771 / 61 | 1 / 7,677 / 47 | 2 / 7,272 / 29 | 4 / 6,927 / 20 | 15 / 4,794 / 14 |
| 20240503 / F3 | 1 / 4,159 / 59 | 1 / 4,159 / 59 | 1 / 4,159 / 59 | 4 / 3,741 / 42 | 13 / 3,185 / 21 | 20 / 2,705 / 13 | 27 / 2,171 / 7 |
| 20240510 / F1 | 1 / 7,065 / 39 | 1 / 7,065 / 39 | 1 / 7,065 / 39 | 1 / 7,042 / 34 | 1 / 7,030 / 29 | 1 / 6,946 / 25 | 4 / 6,418 / 20 |
| 20240510 / F2 | 1 / 6,990 / 44 | 1 / 6,990 / 44 | 1 / 6,990 / 44 | 1 / 6,980 / 38 | 1 / 6,968 / 33 | 1 / 6,920 / 28 | 4 / 6,625 / 15 |
| 20240510 / F3 | 1 / 4,498 / 28 | 1 / 4,498 / 28 | 1 / 4,498 / 28 | 3 / 4,473 / 22 | 4 / 4,452 / 19 | 5 / 4,431 / 18 | 10 / 3,615 / 12 |

## 표시 기준 cutoff 100의 상세 비교

| 날짜 / 방법 | Requested / active / accepted 합 | K0 | R / J 평균 | Infeasible 합 | σ median° | Gaussian / background / effective residual mass | Single-frame tracks / median duration h |
|---|---|---:|---|---:|---:|---|---|
| 20101212 / F0 | 95 / 95 / 91 | 2 | 0.059 / 0.088 | 0 | 11.2 | 190,142 / 0 / 45,062 | 16 / 0.00 |
| 20101212 / F1-100 | 95 / 95 / 88 | 2 | 0.059 / 0.088 | 0 | 11.3 | 189,917 / 0 / 45,288 | 17 / 0.00 |
| 20101212 / F2-100 | 87 / 87 / 87 | 2 | 0.115 / 0.141 | 55 | 11.3 | 189,998 / 0 / 45,207 | 17 / 0.00 |
| 20101212 / F3-100 | 69 / 69 / 69 | 2 | 0.093 / 0.114 | 53 | 11.2 | 152,924 / 41,206 / 75,553 | 15 / 0.00 |
| 20240503 / F0 | 128 / 128 / 124 | 1 | 0.104 / 0.135 | 0 | 12.3 | 57,198 / 0 / 13,917 | 39 / 0.00 |
| 20240503 / F1-100 | 128 / 128 / 84 | 1 | 0.104 / 0.135 | 0 | 15.2 | 54,867 / 0 / 16,026 | 25 / 0.00 |
| 20240503 / F2-100 | 74 / 74 / 74 | 2 | 0.223 / 0.240 | 79 | 15.1 | 55,326 / 0 / 15,612 | 13 / 0.50 |
| 20240503 / F3-100 | 49 / 49 / 49 | 13 | 0.218 / 0.229 | 80 | 11.5 | 41,672 / 17,300 / 29,322 | 10 / 0.50 |
| 20240510 / F0 | 119 / 119 / 115 | 1 | 0.073 / 0.112 | 0 | 11.7 | 183,317 / 0 / 30,302 | 22 / 0.00 |
| 20240510 / F1-100 | 119 / 119 / 99 | 1 | 0.073 / 0.112 | 0 | 12.6 | 182,549 / 0 / 31,071 | 13 / 0.50 |
| 20240510 / F2-100 | 97 / 97 / 97 | 1 | 0.136 / 0.167 | 49 | 12.7 | 181,822 / 0 / 34,363 | 15 / 0.50 |
| 20240510 / F3-100 | 73 / 73 / 73 | 4 | 0.111 / 0.135 | 53 | 9.7 | 129,509 / 53,302 / 81,213 | 9 / 0.50 |

F1의 R/J는 rejection 전 model의 값이다. Effective residual에는 background, rejection과 미해결 temporal 객체가 포함된다. Duration은 해당 날짜에 관측된 ID의 전체 첫–마지막 UTC 간격이다.

## D28에서 사라진 patch assignment의 재검사

| 날짜 | 손실 patch-frame | local-only qualification으로 재현 | downstream 차이 | 원 total patch strength median / max | 원 winner score median / max |
|---|---:|---:|---:|---|---|
| 20101212 | 194 | 194 | 0 | 8.34e-09 / 3.37e-07 | 5.95e-09 / 3.33e-07 |
| 20240503 | 250 | 250 | 0 | 3.54e-10 / 1.82e-07 | 3.09e-10 / 1.52e-07 |
| 20240510 | 326 | 326 | 0 | 1.15e-08 / 1.06e-07 | 5.94e-09 / 5.05e-08 |

원 E0 ID를 고정한 채 제거된 slot의 Q만 residual에 더했다. D28에서는 background 항이 없어서 이 손실은 background competition에서 생긴 것이 아니다. 새 accepted competitor들의 patch scores와 원 winner/residual은 상세 CSV에 있다.

## Optimizer와 runtime

| 날짜 / family | Calls | Iter median / max | 110-iter cap | Success | nfev / njev median | Init / opt / B / analytic reduction / mass s | Focus full K0–K8에서 개선 |
|---|---:|---|---:|---:|---|---|---:|
| 20101212 / F2 | 1008 | 14 / 110 | 14.5% | 85.5% | 18 / 18 | 0.116 / 5.016 / 0.008 / 0.682 / 0.164 | 0 / 119 |
| 20101212 / F3 | 1008 | 8 / 110 | 7.8% | 92.2% | 10 / 10 | 0.126 / 3.579 / 0.250 / 0.451 / 0.120 | 0 / 119 |
| 20240503 / F2 | 2208 | 13 / 110 | 14.0% | 86.0% | 18 / 18 | 0.262 / 10.883 / 0.017 / 1.499 / 0.266 | 0 / 91 |
| 20240503 / F3 | 2208 | 10 / 110 | 10.9% | 89.1% | 13 / 13 | 0.280 / 9.243 / 0.642 / 1.160 / 0.266 | 0 / 91 |
| 20240510 / F2 | 2016 | 22 / 110 | 23.8% | 76.2% | 30 / 30 | 0.245 / 13.033 / 0.026 / 1.771 / 0.244 | 0 / 56 |
| 20240510 / F3 | 2016 | 10 / 110 | 14.4% | 85.6% | 13 / 13 | 0.252 / 9.288 / 0.652 / 1.153 / 0.246 | 0 / 56 |

B 및 analytic reduction 시간은 optimizer 내부로 opt 시간에도 포함된다. Gaussian angular basis evaluation은 reduction timing 밖이다. Focus 비교는 동일 residual/embedding path를 끝까지 평가했다.

| 날짜 | median / max update s | PA projection / fit+selection / association / O2+P04 합계 s | Checkpoint s | run + replay s / RSS MiB | render s |
|---|---|---|---:|---|---:|
| 20101212 | 0.353 / 0.835 | 0.013 / 9.547 / 12.948 / 1.251 | 0.377 | 49.3 / 388 | 60.2 |
| 20240503 | 0.456 / 0.947 | 0.023 / 22.161 / 37.615 / 3.497 | 0.253 | 122.7 / 466 | 76.4 |
| 20240510 | 0.505 / 0.973 | 0.024 / 24.182 / 36.832 / 3.127 | 0.458 | 123.4 / 462 | 77.0 |

Per-frame은 전체 22개 방법, K0–K8 후보 저장, feasibility replay, 공유 V0 association과 압축 로그 쓰기를 포함한다. 단일 F3 tracker의 latency로 해석하지 않는다.


## 해석과 한계

- Cutoff 100에서 F1의 대상일 birth는 각각 30 → 29, 64 → 43, 39 → 29였다. 배정 patch-frame은 원래의 99.9%, 91.4%, 99.5%가 남았다. F2는 20240503에서 birth를 29로 줄이면서 F1보다 134개 더 배정했지만 Pair 112의 부자연스러운 broad fit을 유지했다. 낮은 cutoff의 20240510 F2는 F0의 39보다 많은 44개 birth를 만들었다. Birth 감소를 검증된 false track 감소로 해석할 수 없다.
- F3-100의 birth는 25, 21, 19였고 배정은 F0의 약 65%, 41%, 63%로 감소했다. O2 background를 residual competitor로 유지하면 배정 근거가 약한 patch를 억제하지만 광범위한 실제 구조도 잃을 수 있다. F3는 fit, feasibility, residual competition이 함께 달라져 전체 소실 중 O2 단독 기여를 이 결과로 분리할 수 없다. D28 patch audit의 direct qualification 결과는 이 변경과 구별된다.
- F2는 Pair 112에서 넓은 Gaussian 하나로 합쳤다. F3에서 같은 프레임의 넓은 성분은 축소됐고 cutoff 100의 전일 σ median도 F2보다 커지지 않았다. 반면 PA 평균 아래의 broad evidence를 background에 흡수하는 bias가 확인됐다. Profile이 같으면 radial annulus와 diffuse background를 이 모델로 구별할 수 없다.
- Strong localized 구조는 20240510 Pair 113과 synthetic narrow-on-background에서 남았다. 약한 전파는 Pair 049에서 남은 사례와 weak-outward synthetic에서 제거된 사례가 모두 있다. Physical CME당 track ID 하나, broad/halo morphology 보존, catalog precision/recall은 이번 자료에서 검증되지 않았다.
- 기존 budget에서 F3는 F2보다 평균적인 탐색 부담이 늘지 않았고 세 날짜 모두 실행 가능했다. Focus K8 audit는 기존 종료 규칙을 유지할 근거를 제공한다. Cap에 도달한 fit과 제한된 initialization을 감안하면 최적화 전역 성능과 실시간 운영 지연은 별도 문제다.

## 검증 및 산출물

Regression은 구현 전 106개, 구현 후 **118개 통과**했다. 구현 후 로그는 `regression_after.log`에 있다. 각 날짜 F0 및 F1-0.1의 실제 P04 owner와 track-ID 배열이 D28 E1-V0와 일치했다. 날짜별로 Pair 16까지 독립 causal refit, 미래 evidence와 시간 변조 후 prefix refit, 저장한 상태와 고정 current-frame 후보로 suffix replay를 실행했다. 9개 검증에서 결과가 정확히 일치했다. Suffix replay는 저장 후보를 사용해 재연결과 소유권을 재계산하는 검증이다. 별도 prefix 실험에서 fit 단계의 causality를 검사했다. F2/F3 feasibility, K0 무배정, evidence conservation, 관측 patch footprint, PNG ZIP 일치도 확인했다.

Immutable result root는 `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d29_mass_constrained_gaussian/v01/`이다. 총 519개 artifact의 SHA-256 목록을 저장했다.

| 파일 | 내용 |
|---|---|
| `config.json`, `source_revision.txt`, `source.sha256`, `canonical_renderer.sha256`, 날짜별 `inputs.json` | 설정, 소스, 보호 main renderer 및 고정 입력 provenance |
| `candidates.jsonl.gz`, `decisions.jsonl.gz`, `full_count.csv`, `focus_models.csv` | K별 후보, cutoff별 feasibility 및 중단 이유, focal full count 결과 |
| `models.jsonl.gz`, `model_summary.csv`, `components.csv`, `profile_audit.csv` | Gaussian 파라미터, B, 실제 mass, 정규화 오차 및 PA 진단 |
| `online.npz`, `checkpoint.npz` | ownership과 causal 상태, observed profile 및 재현 가능한 model/background/residual factorization |
| `patches.jsonl.gz`, `tracks.csv`, `D28_lost_patch_audit.csv`, `causality.csv` | 기존 P04 점수·소유권, identity 이력, D28 patch 손실 원인, causal 검증 |
| `optimizer.csv`, `fit_phases.csv`, `runtime_frames.csv`, `runtime.json`, `visualization_runtime.json` | Optimizer 진단, 단계별 runtime, RSS 및 rendering |
| `synthetic/` | 이상화 대조군, 명시적 B 검산, radial ambiguity 및 chronologic tracking |
| `verified_exports.csv`, `artifacts.sha256` | GIF/ZIP 검증 및 파일 무결성 |

### 재실행

기존 `v01`은 그대로 보존하고 새 run ID를 사용한다. D28 checkpoint/reference archive와 이 보고서가 가리키는 hash의 D29 소스를 같은 경로에 둔다.

```bash
cd /home/aababc/stereo_cor2_ret
PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
export PYTHONPATH="$PWD:/home/aababc/stereo_cor2_clean"
export MPLBACKEND=Agg MPLCONFIGDIR=/tmp/ret-d29-mpl OPENBLAS_NUM_THREADS=1 NUMBA_CACHE_DIR=/tmp/ret-d29-numba
RUN=repro01
ROOT="$PWD/experiments/ret_tracking/results/ret_d29_mass_constrained_gaussian"
OUT="$ROOT/$RUN"
sha256sum -c --quiet "$ROOT/v01/source.sha256"
sha256sum -c --quiet "$ROOT/v01/canonical_renderer.sha256"
"$PY" -m experiments.ret_tracking.d29_review synthetic --run-id "$RUN"
for day in 20101212 20240503 20240510; do
  "$PY" -m experiments.ret_tracking.run_d29_gaussian --date "$day" --run-id "$RUN"
  "$PY" -m experiments.ret_tracking.d29_review review --date "$day" --run-id "$RUN"
done
"$PY" -m experiments.ret_tracking.d29_patch_audit --run-id "$RUN"
"$PY" -m pytest -q tests/test_d{22_online_evidence,23_static_ablation,24_polarity_fusion,25_causal_gaussian,26_angular,27_volume,28_velocity,29_gaussian}.py tests/test_ret_{pa_time_count,pa_time_overlap,pa_time_loss,pa_time_model,minimal_fuzzy,track_output,region_relationships,velocity_affinity,direct_fuzzy,fuzzy_connectivity,local_motion,region_connectivity}.py tests/test_d{10_motion_masks,9_outward_ridges,8_evidence_volume,7_sequential_gaussian,6h_height_gaussian,6_angular_tracker,5_angular_profile_fitting}.py | tee "$OUT/regression_after.log"
"$PY" -m experiments.ret_tracking.d29_review verify --run-id "$RUN"
(cd "$OUT" && sha256sum -c --quiet artifacts.sha256)
```

### WSL에서 그림 및 애니메이션 열기

`profiles`는 raw PA와 Gaussian/B, `spatial`은 fitted·explained·background·residual evidence, `ownership`은 canonical RD 및 P04 track overlay를 보여준다. GIF 및 PNG ZIP이 날짜별로 세 가지씩 있고 PNG 원본은 각 topic의 `frames/`에 있다. Warm-up은 대상일 GIF에서 제외했다. 대상일 QC 제외 프레임에는 해당 상태를 표시했다. 비교 GIF는 공통 일별 scale을 사용했다. `_local` 및 `_log`는 약한 구조를 확인하기 위한 별도 contrast 진단이다. 비교 영상의 cutoff 100은 표시용이다.

```bash
P=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d29_mass_constrained_gaussian/v01
open_wsl() { explorer.exe "$(wslpath -w "$1")"; }

# 9개 GIF와 대응 PNG ZIP
for day in 20101212 20240503 20240510; do
  for topic in profiles spatial ownership; do
    open_wsl "$P/$day/animations/$topic/tracking.gif"
    open_wsl "$P/$day/animations/$topic/tracking.zip"
  done
done

# 3개 관측일의 PA–time, cutoff sensitivity, mass, optimizer 비교
for day in 20101212 20240503 20240510; do
  for figure in pa_time cutoff_grid component_mass optimization; do
    open_wsl "$P/$day/figures/$figure.png"
  done
done

# 08:23 UTC 초점 구간과 주요 관측, 합성 검증
for figure in Pair112_local Pair112_log focus_window_profiles focus_window_spatial focus_window_ownership; do
  open_wsl "$P/20240503/figures/$figure.png"
done
for figure in Pair113_local Pair113_log Pair113_components; do
  open_wsl "$P/20240510/figures/$figure.png"
done
for pair in 033 036 049; do
  open_wsl "$P/20101212/figures/Pair${pair}_local.png"
  open_wsl "$P/20101212/figures/Pair${pair}_log.png"
done
open_wsl "$P/synthetic/flat_optimizer.png"
open_wsl "$P/synthetic/background_controls.png"
```
