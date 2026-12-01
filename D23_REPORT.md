# RET-D23 | Static reference ablation과 motion evidence 검증

세 benchmark에서 S0는 D22 finite baseline을 재현했다. Outward-only S1은 약한 moving evidence와 함께 stationary·inward·transient leakage도 늘렸다. Maximum-static S0는 강한 stationary 구조와 radial search가 겹칠 때 실제 합성 front를 억제했다. 실자료 Pair 036에서는 S0-P가 outer와 trailing의 주 ID를 가장 잘 보존했다. 이번 결과에서 기본 설정 변경은 채택하지 않았다.

## 실험 계약과 보존

작업 브랜치는 `experiment/ret`이다. D22의 SHA-256 1,164개와 회귀 테스트 70개를 다시 검증하고 commit `b1e22029066aad6d7208171020128de7d3c4ebbb`와 annotated tag `ret-d22-verified`에 보존했다. Protected main HEAD는 `91dc8df242f4e88c6c114acc287bc9d399324477`이고 두 canonical renderer의 working tree SHA-256은 해당 commit의 파일과 일치했다.

D22의 저장된 signed Z-score에서 clipping한 세 polar 입력을 그대로 사용했다. $P=\max(Z,0)$, $N=\max(-Z,0)$, $A=|Z|$는 모두 Cartesian에서 적용한 뒤 동일한 mask-normalized spreading과 polar linear sampling을 거쳤다. 입력은 `experiments/ret_tracking/results/ret_d22_signed_online_evidence/v01/<date>/inputs.npz`이며 해시는 각 날짜의 `P_runtime.json`, `N_runtime.json`, `A_runtime.json`에 있다. D1-F1의 6 h trailing window, τ=3 h, 75 min 초과 cadence gap에서 segment reset, 원래 velocity grid 20–2,000 km/s (20 km/s 간격), PA 및 radius grid를 공통으로 고정했다. 2024-05-10 Pairs 099–110의 QC-excluded 입력은 기존 finite scoring history에 남는다. 당시 frame 자체는 publish하지 않으며 이후 111–119의 일부 history에는 관여한다. 이 정책을 S0–S3와 세 polarity에 동일하게 적용했다.

## D1-F1 outward와 static 계산 감사

현재 위치 $r$, 속도 가설 $v>0$에서 과거 관측 $i$의 trajectory radius는 $r_i=r+v(t_i-t)$다. 실제 UTC 차이를 썼다. Radius grid 양 끝을 포함하며 밖에 있는 위치는 제외한다. Linear interpolation한 validity가 0.5 이상이면 해당 관측을 outward support $I_v$에 포함한다. $w_i=\exp((t_i-t)/\tau)$, $N_{\rm eff}=(\sum_{I_v}w_i)^2/\sum_{I_v}w_i^2$로 계산하고, $O_v=\sum_{I_v}w_i I_i(r_i)/\sqrt{N_{\rm eff}}$가 outward score다.

최대 static은 속도별 $I_v$를 해당 속도의 모든 static 후보에 쓴다. 실제 valid trajectory samples에서 $r_{\min},r_{\max}$를 얻는다. 두 끝점을 포함하는 구간의 grid knots와 두 continuous endpoints를 평가한다. Grid knot에서 모든 support 관측의 validity가 0.5 이상이어야 한다. Endpoint에서는 각 관측의 interpolated validity를 검사한다. Grid knot부터 평가하고 endpoint가 더 큰 값일 때만 교체한다. Outward support가 없거나 유효 static 후보가 없으면 S0/S3 채널의 signed score는 NaN이다. Candidate count는 중복되는 knot/endpoint를 한 번만 센다. 원 all-valid near-zero PA fast path의 score와 미기록 maximizing radius도 유지했다.

| 구성 | Velocity별 signed score | Support |
|---|---|---|
| S0 | $O_v-B_{\max,v}$ | 기존 outward support와 exact matched static |
| S1 | $O_v$ | 기존 outward support. Standalone path는 static search를 실행하지 않는다. |
| S2 | $O_{v,\mathrm{common}}-B_{\mathrm{local},v,\mathrm{common}}$ | Outward가 유효하고 현재 고정 radius에서도 유효한 관측의 교집합 |
| S3 | $O_v-0.5B_{\max,v}$ | S0와 동일. 계수 0.5는 탐색 대조다. |

S2는 교집합에서 weight sum, $N_{\rm eff}$, outward numerator, local numerator를 새로 계산한다. 빠진 관측은 측정된 zero로 사용하지 않는다. `timing_*.csv`에 동일 support인 PA–radius–velocity 셀 수와 감축된 셀 수를 저장했다. `velocity_*.csv`에는 선택 위치의 정확한 채널별 overlap과 곡선이 있다. Winner 지도에는 해당 velocity에서 trajectory와 local 양쪽의 support count가 있다. Signed score를 먼저 계산한 뒤 유효 채널의 argmax를 고르고 마지막으로 양수 부분을 취한다. 동점은 기존 channel 순서 첫 값을 고른다. Evidence가 0이면 그 위치의 argmax 속도를 물리적 속도로 사용하지 않았다. S0 선택 채널의 outward map, 각 대안이 선택한 채널의 outward map, S1의 maximum outward map을 구분했다.

### Polarity 분해

동일 위치·채널·mask에서는 $O_A\simeq O_P+O_N$이다. 동일 후보 집합에서 비음수 polarity를 비교하면 $\max(B_P,B_N)\le B_A\le B_P+B_N$이다. P와 N의 maximizing radius가 다를 수 있으므로 $B_A=B_P+B_N$을 전제하지 않았다. 고정 velocity에서 static gain $B_A-B_P$가 outward gain $O_A-O_P$를 초과하면 discrimination이 감소한다. P winner에서 고정 채널의 signed 변화와 A가 다른 velocity를 선택해 회복한 양을 각각 `polarity_at_positive_winner.csv`에 기록했다. 재선택 효과는 최대 연산으로 인해 음수가 될 수 없다. 범용 실수 식에는 float32 rounding과 기존 near-zero fast path의 영향이 있다.

## 구현 및 수치 산출물

- `d1f_temporal_decay_engine.py`의 기존 sampler와 exact static solver를 공유한다. S0/S3는 동일 static 계산을 재사용하며 S2도 같은 trajectory samples에서 계산한다.
- `run_d23_static_ablation.py`가 날짜와 polarity별로 full-resolution projected evidence 네 가지를 쓴다. 저장된 축은 time×PA×radius이며 선택된 채널의 outward, maximum/local static, signed score, nonnegative evidence, support, radial interval, maximizing radius, candidate count를 포함한다. `velocity_*.csv`에 지정 PA/radius의 모든 100개 채널을 저장한다.
- `d23_static_synthetic.py`의 45개 시나리오는 moving bright/negative/signed RD, 폭과 속도, stationary frozen/active, mixed amplitude ratios 0–4, inward/noise, 결측과 불규칙 cadence, FOV exit를 포함한다. Stationary frozen brightness의 이상적인 RD는 정확히 0이다. 비교는 moving, stationary 및 외부 footprint 질량에 기반한다.
- D21 통합은 PA–Time Sum, symmetric M1, normalized SSE, overlap penalty 0, α=.01, A2, K budget 8, cold residual 시작점, 기존 retrospective segmentation, 기존 O2/P04 sampler를 사용했다. `selected.csv`에 requested/active K, stop reason, reconstruction/complexity objective를, `history.jsonl`에 후보들과 parameter를 저장했다. 각 segment의 `ownership.npz`와 `patches.csv.gz`에는 실 patch owner와 residual/runner-up을 저장했다. Reference ID와 P04는 비교용이며 물리적 ground truth가 아니다.

## 합성 검증과 velocity bias

아래 값은 positive 입력이고 모든 열에서 원 점수 단위를 유지했다. Moving mass는 최종 front 중심 ±2σ, stationary mass는 known stationary footprint, inward leakage는 전체 출력이다.

| Control | 지표 | S0 | S1 | S2 | S3 |
|---|---|---:|---:|---:|---:|
| Bright front, 500 km/s | Moving mass | 12.73 | 14.76 | 13.21 | 13.75 |
| Same PA, stationary 2× | Moving mass | 0.004 | 17.51 | 14.70 | 3.17 |
| Same PA, stationary 2× | Stationary mass | 0.00 | 27.39 | 4.48 | 9.63 |
| Same PA, stationary 4× | Moving mass | 0.004 | 29.72 | 25.24 | 2.31 |
| Same PA, stationary 4× | Outside mass | 0.01 | 86.70 | 77.32 | 3.02 |
| Crossing, stationary 4× | Moving mass | 0.005 | 25.20 | 21.97 | 0.75 |
| Constant brightness RD | Total | 0.00 | 0.00 | 0.00 | 0.00 |
| Stationary positive | Stationary mass | 0.00 | 7.94 | 1.58 | 1.67 |
| Broad stationary streamer | Stationary mass | 0.00 | 61.85 | 3.77 | 27.79 |
| Inward front | Outward leakage | ≈0 | 5.95 | 1.14 | 2.39 |
| Isolated transient | Total | 0.00 | 11.84 | 11.69 | 5.11 |
| Outward FOV exit | Boundary mass | 2.20 | 4.12 | 3.89 | 3.16 |

S0는 500 km/s 단일 front의 moving mass를 S1 대비 약 86% 보존했지만 강한 stationary 구조의 radial interval이 겹치면 사실상 지웠다. S2는 2× stationary 혼합에서 moving-region peak의 500 km/s를 보존했다. Stationary를 4×로 높이면 peak가 40 km/s로 바뀌었다. Footprint 안의 mass만으로 올바른 front 회복을 판단할 수 없다. S1은 ideal fixed brightness RD가 정확히 상쇄되는 경우에는 0이었다. Brightness 변동이 있거나 stationary 구조가 활성화되면 outward hypotheses에 leakage가 생겼다.

Clean outward front의 100/300/500/1,000/1,500 km/s는 fixed cadence와 visibility-controlled 조건 둘 다 네 모드가 정확히 회복했다. 고정 cadence에서 true channel의 valid count는 13/12/7/4/3이었다. Visibility control에서는 13개 관측을 모두 보이게 했고 300–1,500 km/s의 true traversed range를 55 px, eligible unique 후보 수를 56개로 맞췄다. 이 조건에서도 maximum static 값은 0.309→0.289로 변했다. 실제 관측 시간 범위가 달라지면서 temporal weight distribution이 달라졌다. 후보가 넓어지면 더 강한 background에 닿을 수 있지만, support나 brightness 조건이 고정되지 않으면 penalty는 속도의 단조함수가 아니다. 합성 혼합 사례와 실자료에서 velocity 선택 변화는 확인했으며 일반적인 slow-velocity bias는 입증되지 않았다.

같은 13개 관측을 모두 사용하는 채널만 따로 보면 구간 확장의 효과가 드러난다. Mixing ratio 2의 crossing control에서는 PA의 고정 radius에서 20→100 km/s로 바뀔 때 후보 수 7→29개, maximum static 0.324→3.817로 증가했다. 260 km/s의 74개 후보에서는 이미 같은 구조가 포함되어 3.817로 유지됐다. 이 모든 채널에서 N_eff=9.555이고 local static은 0.324였다. Stationary 0× 대조에서는 동일한 후보 수 증가에도 maximum static이 0.324로 일정했다. 따라서 강한 구조가 새로 search 범위에 들어오는 구간에서 velocity별 penalty가 증가하며, 후보 수 자체만으로 증가를 예측할 수 없다.

## 2010-12-12 대표 사례

Pair 033 positive input은 S0/S2에서 evidence가 수치상 0에 가까웠고 S1/S3에서는 10,258/5,129였다. Pair 036 outer band는 S0/S1/S2/S3에서 3,313/14,242/13,059/8,331이었다. 같은 frame에서 감지 P04 바깥 Cartesian mass는 2,652/54,157/48,907/19,002였다. Radial-static ablation이 moving region과 주변을 동시에 키웠다.

Pair 036 PA 110°, 7.99 R☉의 P winner는 580 km/s였다. 동일 채널에서 A의 outward gain은 +0.0053, maximum static gain은 +4.6204, signed change는 −4.6151이었다. A의 winner는 1,340 km/s로 바뀌며 +0.2450를 회복했으나 fixed-channel 손실이 훨씬 컸다. 2010 focus의 96개 P winners에서 평균 outward gain +0.775, static gain +1.634, net −0.860, reselection +0.356이었다. 비교 위치에서 maximum-static 차감이 상당한 absolute-input 감소를 설명하고 velocity reselection은 감소 일부를 상쇄했다. 배경과 물리 이벤트 신호를 별도로 분리하는 ground truth는 없다.

Pair 049 PA 200–220° weak-region mass는 positive S0/S1/S2/S3에서 776/2,388/1,566/1,563이었다. 원 baseline에도 weak evidence가 있으므로 downstream 미설명을 evidence가 전혀 생성되지 않은 사례와 구분했다. Gaussian fit이 이 band에 남긴 mass는 아래 표에서 별도로 비교했다.

## Pair 036 P04 ownership 및 Pair 049 weak PA

| 모드 | K / active | 주 ID | outer / trailing / lower | outer 소유 ID 수 | 전체 배정 / 175 | 고립 배정 / 3 | Pair036 residual | Pair049 weak observed / fit |
|---|---|---:|---|---:|---:|---:|---:|---:|
| S0-P | 2 / 2 | 41 | 101 / 34 / 0 | 2 | 169 | 0 | 1,897.5 | 775.9 / 0.0 |
| S1-P | 8 / 7 | 43 | 81 / 34 / 0 | 3 | 173 | 3 | 5,449.8 | 2,387.7 / 1,479.3 |
| S2-P | 8 / 7 | 42 | 53 / 2 / 0 | 3 | 169 | 0 | 4,618.3 | 1,565.9 / 560.7 |
| S3-P | 4 / 4 | 41 | 98 / 34 / 0 | 2 | 172 | 0 | 5,824.3 | 1,563.1 / 0.0 |
| S0-N | 6 / 4 | 42 | 66 / 29 / 35 | 1 | 131 | 0 | 1,083.1 | 174.9 / 56.6 |
| S1-N | 6 / 6 | 46 | 88 / 34 / 0 | 3 | 154 | 0 | 8,685.2 | 1,749.0 / 783.6 |
| S2-N | 5 / 5 | 43 | 56 / 32 / 0 | 3 | 128 | 0 | 6,483.3 | 1,017.7 / 270.6 |
| S3-N | 4 / 4 | 44 | 43 / 31 / 0 | 3 | 141 | 2 | 3,020.3 | 818.4 / 411.9 |
| S0-A | 4 / 4 | 43 | 97 / 34 / 0 | 2 | 170 | 0 | 1,191.6 | 300.8 / 5.6 |
| S1-A | 4 / 4 | 43 | 96 / 34 / 0 | 3 | 175 | 3 | 12,284.2 | 3,121.9 / 1,747.2 |
| S2-A | 7 / 7 | 45 | 68 / 33 / 0 | 3 | 169 | 3 | 4,944.3 | 1,433.0 / 613.6 |
| S3-A | 3 / 3 | 43 | 81 / 34 / 0 | 3 | 175 | 3 | 3,990.3 | 1,591.7 / 431.0 |

Outer/trailing/lower reference 수는 각각 102/34/35다. 주 ID는 outer에 가장 많은 패치를 배정한 ID다. 표의 lower는 그 주 ID에 흡수된 패치 수다. 서로 다른 구성의 숫자 ID는 독립적이다. Weak fit mass는 PA–Time model의 해당 band 합계이며 실제 patch coverage를 뜻하지 않는다.

## 대상일 전체 비교

### 20101212

| 모드 | polar mass | P04 내부 / 외부 질량 비율 | PA cosine | radial width (R☉) | median velocity 평균 (km/s) | K / active (segment 순) | patch-frame 배정 / 검출 |
|---|---:|---|---:|---:|---:|---|---:|
| S0-P | 222,333 | 28.5% / 71.5% | 0.950 | 2.83 | 309 | 4/2/4/2/4/2/3 / 4/2/4/2/4/2/3 | 3,730 / 4,697 |
| S1-P | 1,456,882 | 15.1% / 84.9% | 0.982 | 3.35 | 536 | 4/2/3/3/3/8/5 / 4/2/3/3/3/7/5 | 4,419 / 4,697 |
| S2-P | 908,405 | 11.9% / 88.1% | 0.960 | 3.11 | 623 | 3/3/2/3/8/8/5 / 3/3/2/3/7/7/5 | 4,294 / 4,697 |
| S3-P | 728,191 | 19.2% / 80.8% | 0.971 | 3.29 | 356 | 4/2/4/4/3/4/5 / 4/2/4/4/3/4/5 | 3,943 / 4,697 |
| S0-N | 137,626 | 31.3% / 68.7% | 0.926 | 2.99 | 308 | 3/1/3/6/3/6/3 / 3/1/3/5/3/4/3 | 3,918 / 4,697 |
| S1-N | 1,335,440 | 15.1% / 84.9% | 0.978 | 3.44 | 505 | 2/3/5/3/8/6/5 / 2/3/5/3/8/6/4 | 4,333 / 4,697 |
| S2-N | 803,986 | 14.3% / 85.7% | 0.944 | 3.16 | 645 | 2/3/5/2/2/5/4 / 2/3/5/2/2/5/4 | 4,152 / 4,697 |
| S3-N | 616,864 | 18.7% / 81.3% | 0.970 | 3.36 | 334 | 2/3/3/2/8/4/5 / 2/3/3/2/6/4/4 | 4,305 / 4,697 |
| S0-A | 117,567 | 43.5% / 56.5% | 0.936 | 2.86 | 247 | 2/4/7/4/5/4/2 / 2/4/6/3/5/4/2 | 3,845 / 4,697 |
| S1-A | 2,157,972 | 15.4% / 84.6% | 0.989 | 3.46 | 504 | 4/4/5/3/3/4/5 / 4/4/5/3/3/4/5 | 4,451 / 4,697 |
| S2-A | 1,080,500 | 12.8% / 87.2% | 0.970 | 3.16 | 656 | 2/4/4/4/7/7/6 / 2/4/4/4/6/7/6 | 4,353 / 4,697 |
| S3-A | 901,817 | 20.8% / 79.2% | 0.986 | 3.38 | 250 | 4/4/3/3/2/3/4 / 4/4/3/3/2/3/4 | 4,184 / 4,697 |

### 20240503

| 모드 | polar mass | P04 내부 / 외부 질량 비율 | PA cosine | radial width (R☉) | median velocity 평균 (km/s) | K / active (segment 순) | patch-frame 배정 / 검출 |
|---|---:|---|---:|---:|---:|---|---:|
| S0-P | 70,053 | 46.4% / 53.6% | 0.834 | 2.78 | 406 | 6/2 / 6/2 | 3,791 / 10,209 |
| S1-P | 1,328,844 | 20.0% / 80.0% | 0.983 | 3.30 | 651 | 5/4 / 5/4 | 7,093 / 10,209 |
| S2-P | 939,664 | 14.2% / 85.8% | 0.974 | 3.00 | 735 | 6/3 / 6/3 | 7,023 / 10,209 |
| S3-P | 482,923 | 29.0% / 71.0% | 0.951 | 3.19 | 469 | 2/4 / 2/4 | 7,688 / 10,209 |
| S0-N | 41,105 | 24.7% / 75.3% | 0.807 | 3.11 | 433 | 3/7 / 3/5 | 5,408 / 10,209 |
| S1-N | 1,054,457 | 16.8% / 83.2% | 0.985 | 3.31 | 677 | 2/3 / 2/3 | 7,768 / 10,209 |
| S2-N | 707,556 | 12.4% / 87.6% | 0.978 | 3.01 | 744 | 4/6 / 4/6 | 6,662 / 10,209 |
| S3-N | 364,389 | 22.7% / 77.3% | 0.946 | 3.29 | 497 | 6/3 / 6/3 | 8,077 / 10,209 |
| S0-A | 27,805 | 55.1% / 44.9% | 0.797 | 2.74 | 378 | 3/1 / 3/1 | 3,183 / 10,209 |
| S1-A | 1,903,562 | 19.2% / 80.8% | 0.989 | 3.33 | 661 | 2/5 / 2/5 | 7,212 / 10,209 |
| S2-A | 1,192,724 | 12.8% / 87.2% | 0.984 | 3.00 | 811 | 6/7 / 6/5 | 6,228 / 10,209 |
| S3-A | 542,779 | 30.5% / 69.5% | 0.969 | 3.20 | 299 | 4/2 / 4/2 | 8,325 / 10,209 |

### 20240510

| 모드 | polar mass | P04 내부 / 외부 질량 비율 | PA cosine | radial width (R☉) | median velocity 평균 (km/s) | K / active (segment 순) | patch-frame 배정 / 검출 |
|---|---:|---|---:|---:|---:|---|---:|
| S0-P | 210,723 | 39.6% / 60.4% | 0.952 | 2.68 | 265 | 7/3/5 / 7/3/4 | 7,114 / 7,960 |
| S1-P | 1,528,918 | 22.3% / 77.7% | 0.987 | 3.23 | 468 | 6/4/5 / 6/4/4 | 7,440 / 7,960 |
| S2-P | 945,736 | 17.1% / 82.9% | 0.975 | 2.91 | 572 | 7/5/5 / 6/5/5 | 7,650 / 7,960 |
| S3-P | 720,064 | 29.6% / 70.4% | 0.980 | 3.13 | 319 | 6/4/3 / 6/4/3 | 7,562 / 7,960 |
| S0-N | 125,995 | 33.1% / 66.9% | 0.954 | 2.73 | 246 | 6/2/2 / 6/2/2 | 6,796 / 7,960 |
| S1-N | 1,375,490 | 22.6% / 77.4% | 0.987 | 3.25 | 422 | 3/3/6 / 3/3/5 | 7,846 / 7,960 |
| S2-N | 805,586 | 19.7% / 80.3% | 0.968 | 2.89 | 546 | 4/6/5 / 4/6/5 | 7,503 / 7,960 |
| S3-N | 586,400 | 26.7% / 73.3% | 0.982 | 3.12 | 268 | 4/2/6 / 4/2/6 | 7,837 / 7,960 |
| S0-A | 103,814 | 54.3% / 45.7% | 0.932 | 2.52 | 243 | 8/3/3 / 8/3/3 | 5,761 / 7,960 |
| S1-A | 2,297,257 | 23.4% / 76.6% | 0.993 | 3.27 | 445 | 4/2/1 / 4/2/1 | 7,008 / 7,960 |
| S2-A | 1,160,074 | 18.1% / 81.9% | 0.983 | 2.91 | 595 | 4/5/6 / 4/5/5 | 7,730 / 7,960 |
| S3-A | 931,077 | 31.4% / 68.6% | 0.990 | 3.11 | 231 | 5/3/1 / 5/3/1 | 7,261 / 7,960 |

Cartesian 비율은 P04 footprint에 대한 raster overlap이다. PA cosine은 같은 segment의 연속 valid frame에 따른 각도 profile cosine이다. Velocity는 양의 질량이 있는 frame의 pixel-wise median을 평균했다. 전체 frame별 분위수와 실제 질량은 `evidence_diagnostics.csv`에 있다.

## Archived diagnostic intervals

| 날짜 및 구간 | 모드 | mass | P04 외부 비율 | PA 105–115° 질량 | Mean centroid / width (R☉) |
|---|---|---:|---:|---:|---|
| 20240503 100–124 | S0-P | 39,042 | 57.4% | 1,523 | 7.98 / 2.75 |
| 20240503 100–124 | S1-P | 648,209 | 78.3% | 19,177 | 7.99 / 3.28 |
| 20240503 100–124 | S2-P | 447,359 | 84.0% | 13,214 | 8.88 / 2.97 |
| 20240503 100–124 | S3-P | 242,504 | 69.9% | 7,289 | 7.37 / 3.19 |
| 20240503 100–124 | S0-N | 24,504 | 68.4% | 490 | 8.34 / 3.02 |
| 20240503 100–124 | S1-N | 569,150 | 81.3% | 13,078 | 8.01 / 3.29 |
| 20240503 100–124 | S2-N | 383,285 | 85.7% | 8,011 | 8.86 / 3.00 |
| 20240503 100–124 | S3-N | 198,274 | 73.8% | 4,640 | 7.38 / 3.28 |
| 20240503 100–124 | S0-A | 13,041 | 49.6% | 758 | 7.02 / 2.73 |
| 20240503 100–124 | S1-A | 955,587 | 79.2% | 25,356 | 7.84 / 3.31 |
| 20240503 100–124 | S2-A | 582,315 | 85.8% | 14,557 | 8.85 / 2.98 |
| 20240503 100–124 | S3-A | 275,630 | 67.7% | 9,058 | 6.91 / 3.22 |
| 20240510 120–137 | S0-P | 71,576 | 75.9% | 895 | 8.25 / 2.67 |
| 20240510 120–137 | S1-P | 759,105 | 86.6% | 20,242 | 8.22 / 3.18 |
| 20240510 120–137 | S2-P | 430,199 | 92.2% | 11,068 | 9.25 / 2.88 |
| 20240510 120–137 | S3-P | 339,361 | 82.8% | 8,750 | 7.92 / 3.09 |
| 20240510 120–137 | S0-N | 67,814 | 69.9% | 882 | 7.58 / 2.82 |
| 20240510 120–137 | S1-N | 847,428 | 81.7% | 12,497 | 7.85 / 3.23 |
| 20240510 120–137 | S2-N | 497,827 | 85.6% | 6,279 | 8.94 / 2.85 |
| 20240510 120–137 | S3-N | 349,318 | 76.7% | 6,112 | 7.27 / 3.09 |
| 20240510 120–137 | S0-A | 48,305 | 55.2% | 534 | 7.02 / 2.48 |
| 20240510 120–137 | S1-A | 1,277,585 | 83.0% | 26,654 | 7.83 / 3.25 |
| 20240510 120–137 | S2-A | 606,566 | 89.1% | 11,746 | 9.13 / 2.87 |
| 20240510 120–137 | S3-A | 509,210 | 76.6% | 10,248 | 7.21 / 3.07 |

PA band에는 streamer 및 같은 PA를 가로지르는 구조가 함께 들어올 수 있다.

## 동일 채널 polarity 분해 및 S2 support

| 날짜 | P winner 위치 수 | Outward gain | Static gain | Signed net | Reselection | S2 support 감소 위치×채널×frame 비율 |
|---|---:|---:|---:|---:|---:|---:|
| 20101212 | 96 | +0.775 | +1.634 | -0.860 | +0.356 | 0.00% |
| 20240503 | 36 | +0.125 | +0.214 | -0.089 | +0.072 | 0.00% |
| 20240510 | 36 | +0.915 | +1.729 | -0.814 | +0.836 | 0.00% |

Gain은 지정한 위치의 평균이며 PA–radius grid 전체 평균과는 구분된다. S2 support 비율의 분모는 publish 여부를 적용하기 전 current-valid channel이다. 동일 polar validity이므로 polarity 전반에 동일하다.

## 계산 비용

| 날짜 / polarity | 전체 evidence wall s | outward loop s | local loop s | maximum loop s | peak RSS MiB |
|---|---:|---:|---:|---:|---:|
| 20101212 / P | 158.4 | 38.5 | 31.2 | 59.5 | 1074 |
| 20101212 / N | 160.9 | 38.9 | 31.6 | 61.0 | 1082 |
| 20101212 / A | 153.0 | 38.4 | 31.4 | 59.4 | 1074 |
| 20240503 / P | 540.2 | 127.1 | 91.9 | 248.9 | 2121 |
| 20240503 / N | 556.6 | 133.4 | 95.2 | 263.6 | 2148 |
| 20240503 / A | 554.1 | 132.6 | 94.9 | 262.2 | 2141 |
| 20240510 / P | 543.0 | 127.6 | 92.9 | 251.7 | 2170 |
| 20240510 / N | 548.6 | 131.7 | 94.7 | 258.8 | 2168 |
| 20240510 / A | 560.7 | 134.2 | 95.9 | 266.1 | 2169 |

Loop 시간은 진단 candidate count를 포함하는 ablation path 측정이며 load contention과 배열 저장 비용을 포함하는 전체 wall과 구분된다.

| 날짜 | Gaussian s / peak MiB | 정적 plot s | GIF·PNG·ZIP s / peak MiB |
|---|---|---:|---|
| 20101212 | 53.9 / 381 | 61.5 | 19.4 / 457 |
| 20240503 | 73.4 / 601 | 28.0 | 20.1 / 605 |
| 20240510 | 87.0 / 602 | 29.9 | 19.6 / 607 |

## 보조 관측 대조

| 날짜/Pair | 독립 선정 기준 | Positive S0 / S1 / S2 / S3 |
|---|---|---|
| 20240503/123 | 구간 내 최소 detected P04 (94개), 전체 mass | 764.7 / 17,799.5 / 11,435.0 / 6,419.8 |
| 20240503/103 | PA 105–115° mass | 23.6 / 784.5 / 584.6 / 295.3 |
| 20240510/123 | 구간 내 최소 detected P04 (32개), 전체 mass | 2,602.0 / 37,213.9 / 22,624.1 / 16,984.6 |
| 20240510/134 | P04 바깥 Cartesian mass | 4,747.4 / 48,821.7 / 32,281.5 / 19,246.0 |


## 연구 질문에 대한 판단

1. **Static reference의 역할.** 원 outward accumulation에는 선택한 trajectory와 stationary rival을 구분하는 항이 없다. S1은 clean front 속도를 회복했지만 active stationary, inward, isolated transient를 함께 키웠다. 이 benchmark에서는 motion specificity를 위해 static reference가 필요했다.
2. **Maximum-static의 moving suppression.** 강한 stationary 구조가 같은 PA의 radial interval에 있을 때 S0는 실제 합성 moving front를 지웠다. 실자료 Pair 036에서도 S0의 outer evidence가 대안보다 작았지만, 이 감소량 전체를 genuine CME 손실로 해석할 기준은 없다.
3. **No-static leakage.** S1은 positive 대상일 총 evidence를 세 날짜에서 약 6.6×, 19.0×, 7.3×로 키웠다. Cartesian P04 외부 비율은 84.9%, 80.0%, 77.7%로 늘었다. 이 비교에서는 원 motion evidence 대체로 보기 어렵다. 높은 PA continuity는 지속적인 배경에도 나타났다.
4. **Local-static의 절충.** S2는 stationary 2× 혼합에서 moving footprint와 실제 속도를 함께 보존했다. 강한 stationary 4×, transient, FOV exit에서는 leakage와 속도 왜곡이 남았다. 세 날짜에서 real current-valid location×velocity의 local common support 감소는 0이었다. 실자료 차이는 support 감축 없이도 발생했다. Synthetic mask holes에서는 감축 경로를 확인했다.
5. **Velocity bias.** 동일 13-frame support에서 search가 stationary peak에 닿으면서 penalty가 점프했다. Clean front는 시험 속도를 모두 회복했다. 2010 Pair 036 positive의 nonnegative evidence 중 양수 셀 median은 S0/S1/S2/S3 280/1,100/1,140/580 km/s였다. 선택 채널 분포의 변화는 분명하지만 실제 CME 속도 편향의 방향이나 크기를 결정할 ground truth는 없다.
6. **D22 absolute 감소.** S1-A는 공통 support에서 S1-P보다 작아지지 않았다. S0-A가 낮아진 경우에는 추가 outward score보다 static 상승이 큰 채널이 있었다. 2010 focus에서는 reselection이 평균 감소 일부를 상쇄했다. 2024-05-10의 36개 지정 위치에서는 평균 reselection +0.836이 fixed-channel −0.814를 상쇄했다. 해당 위치 결과와 대상일 전체 mass는 서로 다른 집계다.
7. **Gaussian/O2 downstream.** Pair 036 S0-P는 K2로 직관적인 outer+trailing 연결을 유지했다. S3-P도 같은 주 ID에 outer 98/102와 trailing 34/34를 배정하고 고립 패치를 배제했으나, K4였고 residual evidence와 P04 외부 mass가 더 컸다. S1-P와 S2-P는 K8을 선택했고 outer가 더 분산됐다. S1-A는 검출 175개 전부를 배정하면서 고립 3개도 배정했다. 2024년에는 S3-P가 특히 05-03에서 더 많은 P04를 배정했으나 물리적 정확도 개선을 뜻하지 않는다. 대표 사건의 identity, leakage, 약신호 보존에서 서로 다른 tradeoff가 있어 새 기본값을 채택하지 않았다.
8. **Static search의 비용.** Maximum-static loop은 instrumented outward/local/maximum loop 합계의 약 46–54%를 차지했다. 별도 standalone S0→S1 benchmark에서 Pair 036은 1.68→0.80 s, 20240503 Pair 121은 1.43→1.68 s, 20240510 Pair 134는 2.70→1.76 s였다. 병렬 시스템 부하에서 얻은 1회 측정이므로 특히 짧은 window의 차이는 불확실하다. Standalone S1은 static grouping/search를 건너뛴다.

### 한계

합성 control은 알려진 morphology와 speed에서 bias 기전을 보여 준다. 실자료의 P04 overlap과 reference ID는 독립 truth가 없고, phase별 Gaussian 수와 ownership은 window 내 PA–Time의 retrospective 최적화 결과다. Synthetic footprint mass, 선택 속도, 실자료 pixel-wise score는 서로 다른 양이다. 각 위치의 velocity response는 지정 PA/radius에서 모두 저장했고 4D 전체 채널 cube는 저장하지 않았다. 인접 PA cosine은 이동 연속성 검사와 지속적 background 구분을 함께 제공하지 않는다.

## 최종 검증

- D22 기준 회귀 70개를 통과했다. D23 구현 후 회귀는 **75 passed in 4.27 s**였다. 실행 로그는 `regression_before.log`와 `regression_after_final.log`에 있다.
- S0-P/N/A를 D22 E0/E1/E2와 비교해 339개 원 관측, 총 1,017개 frame–polarity에 대해 evidence, signed score, 선택 속도, outward/static, effective/count support 및 validity의 배열 일치를 확인했다. S0 세 polarity의 O2 patch owner 역시 D22의 해당 36개 segment에서 일치했다.
- GIF와 PNG ZIP은 각각 12개다. 날짜별 각 영상에서 33/43/43개 frame, UTC 및 pair 순서, ZIP PNG 파일명 순서·CRC·원 PNG bytes를 검증했다. 날짜 밖 관측은 30/95/95개를 export에서 제외하고 2024-05-10 target-day QC 제외 12개는 표시해 남겼다.
- `artifacts.sha256`의 **1,132개** 결과 파일 검증을 통과했다. Source와 canonical renderer의 checksum도 별도로 확인했다. Protected main의 HEAD와 clean 상태는 유지됐다. D23은 로컬 작업 상태이며 GitHub push는 없었다.

## 재현 명령과 WSL 열기

`v01`에는 완료한 결과와 checksum이 있다. 아래 재현 명령은 새 폴더 `repro01`을 사용한다. Python은 보호 worktree의 기존 환경을 읽는다. 새 run의 검증에는 D22 `v01` 원 archived payload, D18/D21 segmentation 및 RD/P04 입력이 필요하다.

```bash
cd /home/aababc/stereo_cor2_ret
export PYTHONPATH="$PWD:/home/aababc/stereo_cor2_clean"
export MPLBACKEND=Agg MPLCONFIGDIR=/tmp/ret-d23-mpl OPENBLAS_NUM_THREADS=1
export NUMBA_CACHE_DIR=/tmp/ret-d17-numba
PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
RUN=repro01
OUT="experiments/ret_tracking/results/ret_d23_static_ablation/$RUN"
mkdir "$OUT"
for DAY in 20101212 20240503 20240510; do
  for POL in P N A; do
    "$PY" -m experiments.ret_tracking.run_d23_static_ablation \
      --run-id "$RUN" --date "$DAY" --polarity "$POL"
  done
  "$PY" -m experiments.ret_tracking.d23_static_review review --run-id "$RUN" --date "$DAY"
done
"$PY" -m experiments.ret_tracking.d23_static_review synthetic --run-id "$RUN"
for MODE in S0 S1; do
  "$PY" -m experiments.ret_tracking.d23_static_benchmark --run-id "$RUN" --mode "$MODE"
done
"$PY" -m pytest -q tests/test_d{22_online_evidence,23_static_ablation}.py \
  tests/test_ret_{pa_time_count,pa_time_overlap,pa_time_loss,pa_time_model,minimal_fuzzy,track_output,region_relationships,velocity_affinity,direct_fuzzy,fuzzy_connectivity,local_motion,region_connectivity}.py \
  tests/test_d{10_motion_masks,9_outward_ridges,8_evidence_volume,7_sequential_gaussian,6h_height_gaussian,6_angular_tracker,5_angular_profile_fitting}.py \
  > "$OUT/regression.log"
"$PY" -m experiments.ret_tracking.d23_static_review verify --run-id "$RUN"
(cd "$OUT" && sha256sum -c --quiet artifacts.sha256)
```

```bash
OUT=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d23_static_ablation/v01
open_wsl() { explorer.exe "$(wslpath -w "$1")"; }
open_wsl "$OUT/synthetic/tradeoffs.png"
for DAY in 20101212 20240503 20240510; do
  for TOPIC in P_evidence A_evidence P_ownership A_ownership; do
    open_wsl "$OUT/$DAY/animations/$TOPIC/tracking.gif"
    # PNG ZIP은 GIF와 동일한 target-day pair 순서를 사용한다.
    open_wsl "$OUT/$DAY/animations/$TOPIC/tracking.zip"
  done
  open_wsl "$OUT/$DAY/figures"
done
open_wsl "$OUT/20101212/figures/Pair036_decomposition.png"
open_wsl "$OUT/20101212/animations/P_ownership/frames/Pair036.png"
```

각 날짜의 `figures/`에는 `ablation_{P,N,A}_{linear,log}.png`, `pa_time_{sum,max}.png`, `velocity_response.png`, `gaussian_comparison.png`, 해당 날짜 focus pairs의 `PairNNN_decomposition.png`가 있다.
