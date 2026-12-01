# RET-D24 | 독립 positive/negative RET evidence fusion

## 보존과 고정 설정

D23 결과 1,132개의 SHA-256과 기존 회귀 75개를 다시 검증했다. D23 source, config, 보고서, manifest는 로컬 commit `3b4967be15efe477ac03188f454d423ea46096d8` 및 annotated tag `ret-d23-verified`에 보존했다. Protected main은 `91dc8df242f4e88c6c114acc287bc9d399324477`이며 canonical RD 및 detection renderer의 working tree 해시를 확인했다.

D22의 polarity별 polar 입력을 그대로 읽었다. Signed global Z-score를 Cartesian에서 positive/negative/absolute로 바꾼 후 기존 spreading과 PA–radius interpolation을 적용한 archive다. D23과 같은 6 h, τ=3 h, 75 min cadence reset, 20–2,000 km/s의 100개 velocity, 유효 support 및 effective-support normalization, exact matched-support maximum static, original D4/P04를 유지했다. 2024-05-10 QC-excluded Pairs 099–110은 원 finite history에 포함되고 해당 시각 publication에서는 제외된다. 이 정책은 전 설정에 공통이다.

## 방법

각 velocity의 원 signed discrimination은 `D_P(v)=O_P(v)−B_max,P(v)`, `D_N(v)=O_N(v)−B_max,N(v)`다. 기존 채널 validity가 있는 경우에만 `p_v=max(D_P(v),0)`, `n_v=max(D_N(v),0)`를 사용한다. P/N은 각자의 static maximizing radius를 갖는다. 두 입력의 모든 temporal weight, radial trajectory, observation validity 및 static 후보의 구간·knot/end-point 좌표는 동일하다. Static solver 내부의 validity 검사와 polarity별 최대 탐색은 각각 수행했다. All-valid near-zero PA fast path는 원 score와 support를 유지하고 maximizing radius를 비워 둔다.

| 모드 | Evidence | Velocity 기록 |
|---|---|---|
| F0 | D23 S0-P, positive projection V_P | 기존 P winner |
| F1 | D23 S0-N, negative projection V_N | 기존 N winner |
| F2 | D23 S0-A, absolute Z를 RET 입력으로 사용 | 기존 A winner |
| F3 | V_P + V_N | P/N winner를 각각 저장 |
| F4 | max(V_P,V_N) | 이긴 polarity와 winner velocity |
| F5 | max_v(p_v+n_v), 두 polarity 모두 유효한 v만 사용 | 공통 fused winner 및 독립 P/N winner |

F3/F4는 저장된 D23 projection에서 생성했다. F5는 원 polar P/N만 재계산한다. 기존 공유 D1-F1 engine에서 같은 trajectory geometry와 matched support group을 재사용하고 두 polarity의 static maximum은 독립 계산한다. 매 frame의 PA×radius×velocity를 만든 후 velocity로 줄이고 다음 frame으로 넘어갔다. 모든 관측의 4D velocity-channel cube는 저장하지 않았다. 선택 PA/radius에서 100개 채널의 signed P/N discrimination, common sum, 두 static score와 maximizing radius를 저장했다. F5는 한 polarity의 clipped score가 0이어도 유효 채널이면 허용한다. F4의 양수 동점은 별도 코드로 기록하고 contribution 표에는 절반씩 표시했다. 동점의 두 속도가 다르면 F4 scalar velocity는 기록하지 않는다. F3에는 scalar velocity 필드가 없다.

동일 valid-channel 집합에서 각 채널의 P/N은 비음수다. 따라서 `F0≤F4`, `F1≤F4`, `F4≤F5≤F3`가 성립한다. F4는 두 polarity 중 큰 값을 channel마다 취한 뒤 최대화해도 같다. F3는 두 독립 winner가 서로 다른 velocity에 있어도 합한다. F5는 어떤 하나의 channel이 두 최대를 동시에 설명할 수 없으면 F3보다 작다. Joint domain이 다르면 exclusive valid channel에 있던 winner 때문에 F4≤F5가 깨질 수 있다. 그런 상황을 unit test에서 분리했고 실제 관측에서는 domain을 직접 비교했다. F2는 static을 빼기 전에 입력을 합하고 그 후에도 별도 maximum을 찾으므로 F3–F5와 일반적으로 다르다.

## D21 Gaussian 및 O2 비교

모든 모드에서 PA–Time Sum, symmetric M1, normalized SSE, overlap penalty 0, α=.01, A2, K budget 8, 동일 cold residual 시작 및 기존 retrospective segments를 사용했다. 기존 O2의 D2-I P04 scoring과 residual을 유지했다. F0–F2는 D23 설정, raw input identity, cadence segment/UTC, projected observation과 fitted reconstruction+residual의 일치, α×K 및 K를 확인한 뒤 archive를 그대로 참조한다. `gaussian/reused_artifacts.csv`에 해당 원 파일 절대 경로와 SHA-256을 기록했다. F3–F5는 같은 D21 함수로 fit과 ownership을 생성했다. ID 숫자는 모드·segment마다 독립적이다. Prior P04 reference와 overlap은 진단용이다.

## 합성 실험과 precision–recall

D23에서 재사용한 clean outward/negative/signed RD, broad, stationary/variable, crossing, inward, signed/alternating noise, transient, irregular/missing/exit에 더해 weak opposite-polarity trailing, broad internal structure, adjacent independent events, 같은 PA의 서로 다른 velocity 사건을 평가했다. Known moving footprint는 최종 중심 ±2σ이며 moving signed RD는 이전/현재 lobe band의 합집합을 사용했다. 실제 두 속도 footprint가 겹치는 픽셀은 두 속도 중 하나를 정답으로 강제하지 않고 velocity error에서 제외했다. Synthetic PR은 유효 cell만 pooling하고 동점 점수는 함께 포함했다. Precision ≥.90에서의 최대 recall은 곡선 비교 지표다. Production score threshold로 사용하지 않았다. Radial error는 각 score를 전체 PA에서 합친 후 알려진 radial footprint까지 거리의 evidence-weighted 평균으로 계산했다.

합성 테스트의 stationary streamer, stationary negative 및 inward control에서 독립 fusion의 추가 mass는 0에 가까웠다. 그러나 signed random noise의 외부 질량은 F0 1.72에서 F3 4.49, F4/F5 4.47로 늘었다. Alternating signed noise에서는 F0 2.82에 대해 F3 5.28, F4/F5 5.25였고 F2는 0이었다. Strong same-PA stationary 2×에서 moving mass는 F0와 fusion 모두 약 0.004였다. 독립 fusion은 maximum-static suppression 자체를 해결하지 않는다.

반대로 clean negative front의 moving mass는 F0 0에서 F3/F4/F5 7.25였다. Weak negative trailing 사례에서는 F0 13.75에 대해 F3 14.63, F4 13.86, F5 14.18이었다. 독립 인접 사건은 세 fusion 모두 두 polarity의 움직임을 보존했다. 서로 다른 속도가 겹치는 사례에서 F3 moving mass는 22.33이었고 F4/F5는 모두 13.65였다. F3에서 합쳐진 진폭에는 두 속도가 섞여 있었다.

| 설정 | Pooled synthetic AP | 최대 recall at precision ≥ .90 |
|---|---:|---:|
| F0 | .656 | .493 |
| F1 | .371 | .223 |
| F2 | .812 | .628 |
| F3 | .825 | .637 |
| F4 | .814 | .679 |
| F5 | .818 | .679 |

설계한 synthetic pool에서는 F3의 전체 AP가 가장 높았고 high-precision recall은 F4/F5가 더 높았다. Pool은 opposite-polarity positive 사례를 명시적으로 포함한다. 실제 benchmark의 precision이나 event prevalence를 추정하지 않는다.

## 2010-12-12 대표 증거와 ownership

Outer ROI는 PA 87–135°, 7–12 R☉이고 trailing ROI는 같은 PA의 4–7 R☉다. Lower-PA control은 PA 25–55°, weak control은 200–220°다. 고정 범위에 들어온 evidence를 합산한 값이다.

| Pair | F0 outer | F1 outer | F2 outer | F3 outer | F4 outer | F5 outer |
|---|---:|---:|---:|---:|---:|---:|
| 033 | ≈0 | ≈0 | ≈0 | ≈0 | ≈0 | ≈0 |
| 034 | 13.45 | 50.24 | 22.78 | 63.69 | 61.36 | 61.38 |
| 036 | 3,313.32 | 52.22 | 1,221.54 | 3,365.53 | 3,354.39 | 3,354.39 |
| 038 | 5,499.29 | 415.38 | 1,446.26 | 5,914.67 | 5,531.91 | 5,531.91 |
| 040 | 3,680.49 | 533.27 | 673.13 | 4,213.76 | 3,744.79 | 3,744.79 |
| 042 | 2,498.98 | 770.05 | 673.59 | 3,269.03 | 2,724.61 | 2,724.66 |
| 044 | 1,565.47 | 1,130.86 | 835.30 | 2,696.33 | 2,157.86 | 2,157.86 |

Pairs 038–044 전체에서 F3는 F0 대비 outer +4,866, trailing +5,573, lower-PA +11,642를 더했다. 같은 구간의 Cartesian P04 안쪽 +14,335, 바깥쪽 +27,090도 함께 나타났다. F4/F5는 outer를 약 +1,446씩 보강했고 P04 바깥 질량은 약 +12,850/+12,894 증가했다. Pair 044에서 당시 기대하는 outer band에는 negative 보완 신호가 있었다. Reference가 없는 추가 evidence 전부를 outer CME로 해석할 근거는 없다. 2010년 해당 구간 F5 total은 F4보다 +86.8만 컸다.

| Pair 036 모드 | 주 ID outer / trailing / lower | Outer 배정 ID 수 | 고립 배정 | 전체 배정 / 미배정 | K / active | Residual mass | Pair 049 weak observed / fit |
|---|---|---:|---:|---|---|---:|---:|
| F0 | 101 / 34 / 0 | 2 | 0 | 169 / 6 | 2 / 2 | 1,897.5 | 775.94 / ≈0 |
| F1 | 66 / 29 / 35 | 1 | 0 | 131 / 44 | 6 / 4 | 1,083.1 | 174.89 / 56.57 |
| F2 | 97 / 34 / 0 | 2 | 0 | 170 / 5 | 4 / 4 | 1,191.6 | 300.78 / 5.60 |
| F3 | 101 / 34 / 0 | 2 | 0 | 164 / 11 | 2 / 2 | 3,229.1 | 950.84 / 0.05 |
| F4 | 101 / 34 / 0 | 2 | 0 | 172 / 3 | 3 / 3 | 2,659.7 | 848.32 / 0.01 |
| F5 | 101 / 34 / 0 | 2 | 0 | 166 / 9 | 5 / 4 | 2,686.1 | 848.40 / 11.17 |

Reference는 outer 102, trailing 34, lower 35, isolated 3이며 P04 175개 중 해당 그룹을 진단했다. 주 ID는 outer 배정 수가 가장 큰 ID다. Pair 036의 여섯 fit에서 A2 stop은 모두 `two_non_improvements`였다. F3–F5는 이미 F0가 확보한 주 ID의 outer/trailing 배정을 유지했다. F4/F5는 K를 늘렸지만 여기서 outer가 추가로 쪼개졌다는 증거는 없다. Lower-PA footprint는 F4/F5에서 둘 이상의 별도 ID로 나뉘었다. Gaussian의 추가 수만으로 하나의 physical CME가 중복됐는지는 결정할 수 없다. Pair 049에서는 fusion으로 weak evidence가 커졌으나 fitted mass는 그 증가를 거의 설명하지 못했다.

## 대상일 정량 비교

### 20101212

| 모드 | polar mass | negative 비율 | P04 안쪽 / 바깥쪽 Cartesian mass | 인접 PA cosine | centroid / width (R☉) | 속도 p10 / p50 / p90 (km/s) | patch-frame 배정 / 검출 |
|---|---:|---:|---|---:|---|---|---|
| F0 | 222,333 | -- | 83,690 / 209,947 | 0.950 | 9.18 / 2.83 | 40 / 280 / 1380 | 3,730 / 4,697 |
| F1 | 137,626 | -- | 52,599 / 115,201 | 0.926 | 8.50 / 2.99 | 40 / 300 / 1420 | 3,918 / 4,697 |
| F2 | 117,567 | -- | 61,525 / 79,940 | 0.936 | 8.44 / 2.86 | 20 / 240 / 1380 | 3,845 / 4,697 |
| F3 | 359,959 | 38.2% | 136,289 / 325,148 | 0.972 | 8.85 / 2.99 | -- | 3,748 / 4,697 |
| F4 | 316,378 | 37.7% | 117,173 / 288,705 | 0.971 | 8.84 / 3.01 | 40 / 300 / 1360 | 3,801 / 4,697 |
| F5 | 316,913 | 37.5% | 117,419 / 289,065 | 0.972 | 8.85 / 3.01 | 40 / 300 / 1360 | 4,119 / 4,697 |

| 모드 | K (segment 순) | Active (segment 순) | 예산 상한 stop 수 | 대상일 O2 residual mass |
|---|---|---|---:|---:|
| F0 | 4/2/4/2/4/2/3 | 4/2/4/2/4/2/3 | 0 | 57,858 |
| F1 | 3/1/3/6/3/6/3 | 3/1/3/5/3/4/3 | 0 | 30,269 |
| F2 | 2/4/7/4/5/4/2 | 2/4/6/3/5/4/2 | 1 | 33,604 |
| F3 | 5/2/4/3/3/2/3 | 4/2/4/3/3/2/3 | 0 | 101,862 |
| F4 | 2/2/4/3/3/3/2 | 2/2/4/3/3/3/2 | 0 | 82,337 |
| F5 | 5/2/4/3/3/5/2 | 4/2/4/3/3/4/2 | 0 | 62,489 |

### 20240503

| 모드 | polar mass | negative 비율 | P04 안쪽 / 바깥쪽 Cartesian mass | 인접 PA cosine | centroid / width (R☉) | 속도 p10 / p50 / p90 (km/s) | patch-frame 배정 / 검출 |
|---|---:|---:|---|---:|---|---|---|
| F0 | 70,053 | -- | 35,543 / 41,109 | 0.834 | 7.63 / 2.78 | 40 / 380 / 1620 | 3,791 / 10,209 |
| F1 | 41,105 | -- | 12,658 / 38,506 | 0.807 | 8.31 / 3.11 | 40 / 420 / 1640 | 5,408 / 10,209 |
| F2 | 27,805 | -- | 14,741 / 12,007 | 0.797 | 6.94 / 2.74 | 20 / 360 / 1600 | 3,183 / 10,209 |
| F3 | 111,158 | 37.0% | 48,201 / 79,614 | 0.910 | 7.87 / 3.00 | -- | 7,841 / 10,209 |
| F4 | 104,647 | 36.4% | 46,225 / 73,255 | 0.909 | 7.81 / 2.99 | 40 / 420 / 1640 | 7,106 / 10,209 |
| F5 | 104,737 | 36.4% | 46,248 / 73,329 | 0.909 | 7.81 / 2.99 | 40 / 420 / 1640 | 6,157 / 10,209 |

| 모드 | K (segment 순) | Active (segment 순) | 예산 상한 stop 수 | 대상일 O2 residual mass |
|---|---|---|---:|---:|
| F0 | 6/2 | 6/2 | 0 | 30,134 |
| F1 | 3/7 | 3/5 | 1 | 22,153 |
| F2 | 3/1 | 3/1 | 0 | 17,930 |
| F3 | 7/5 | 6/5 | 1 | 29,162 |
| F4 | 6/5 | 6/5 | 0 | 33,907 |
| F5 | 5/5 | 5/4 | 0 | 42,660 |

### 20240510

| 모드 | polar mass | negative 비율 | P04 안쪽 / 바깥쪽 Cartesian mass | 인접 PA cosine | centroid / width (R☉) | 속도 p10 / p50 / p90 (km/s) | patch-frame 배정 / 검출 |
|---|---:|---:|---|---:|---|---|---|
| F0 | 210,723 | -- | 107,622 / 164,202 | 0.952 | 8.32 / 2.68 | 40 / 260 / 1240 | 7,114 / 7,960 |
| F1 | 125,995 | -- | 48,754 / 98,721 | 0.954 | 7.98 / 2.73 | 40 / 240 / 1240 | 6,796 / 7,960 |
| F2 | 103,814 | -- | 59,950 / 50,435 | 0.932 | 7.18 / 2.52 | 20 / 220 / 1400 | 5,761 / 7,960 |
| F3 | 336,717 | 37.4% | 156,376 / 262,923 | 0.973 | 8.22 / 2.82 | -- | 7,318 / 7,960 |
| F4 | 307,329 | 37.3% | 141,168 / 241,784 | 0.974 | 8.20 / 2.83 | 40 / 260 / 1100 | 7,237 / 7,960 |
| F5 | 307,663 | 37.1% | 141,316 / 241,937 | 0.974 | 8.20 / 2.83 | 40 / 260 / 1100 | 7,270 / 7,960 |

| 모드 | K (segment 순) | Active (segment 순) | 예산 상한 stop 수 | 대상일 O2 residual mass |
|---|---|---|---:|---:|
| F0 | 7/3/5 | 7/3/4 | 1 | 36,632 |
| F1 | 6/2/2 | 6/2/2 | 0 | 28,354 |
| F2 | 8/3/3 | 8/3/3 | 1 | 28,171 |
| F3 | 7/4/3 | 7/4/3 | 1 | 51,004 |
| F4 | 8/3/3 | 8/3/3 | 1 | 47,009 |
| F5 | 8/3/3 | 8/3/3 | 1 | 46,791 |

안쪽·바깥쪽은 같은 Cartesian raster에서 얻은 별도 질량이며 polar mass와 grid 개수가 다르다. 속도 분위수는 유효하면서 evidence가 양수인 대상일 cell을 pooling했다. F4의 unresolved tie 및 F3는 단일 속도 집계에서 제외했다. Radial width는 각 frame radial profile의 표준편차를 날짜 평균했다.

## Velocity consistency와 F5 추가 비용

| 날짜 | 두 polarity 양수 위치 | winner 속도 불일치 | 절대 차이 p50/p90 (km/s) | F3−F5 질량 (% of F3) | F5−F4 질량 | F5 전체 s / RSS MiB | Gaussian s | 그림 / 영상 s |
|---|---:|---:|---|---|---:|---|---:|---|
| 20101212 | 568,350 | 94.5% | 360 / 1340 | 43,045.9 (12.0%) | 534.7 | 170.7 / 933 | 9.7 | 12.7 / 12.5 |
| 20240503 | 645,396 | 94.4% | 460 / 1500 | 6,420.8 (5.8%) | 90.1 | 603.6 / 1524 | 28.1 | 10.1 / 16.8 |
| 20240510 | 533,589 | 95.0% | 340 / 1260 | 29,054.4 (8.6%) | 333.6 | 606.8 / 1508 | 25.6 | 10.0 / 17.3 |

Velocity gap histogram에는 두 양수 점수가 모두 있는 모든 위치가 포함되고 새 score cutoff는 없다. 매우 작은 floating-point residual도 집계에 들어갈 수 있다. 전체 F5 시간에는 P/N의 독립 static solve, parity와 출력이 포함된다. F3/F4는 원 projection의 배열 연산으로 생성했다. CPU로 계산했고 날짜별 작업은 병렬로 실행했다.

## 2024 archived interval과 저활동 비교

| 날짜 및 Pair 구간 | 모드 | 질량 | P04 외부 비율 | PA 105–115° 질량 |
|---|---|---:|---:|---:|
| 20240503 100–124 | F0 | 39,042 | 57.4% | 1,523 |
| 20240503 100–124 | F1 | 24,504 | 68.4% | 490 |
| 20240503 100–124 | F2 | 13,041 | 49.6% | 758 |
| 20240503 100–124 | F3 | 63,546 | 61.8% | 2,013 |
| 20240503 100–124 | F4 | 59,373 | 61.2% | 1,940 |
| 20240503 100–124 | F5 | 59,437 | 61.2% | 1,941 |
| 20240510 120–137 | F0 | 71,576 | 75.9% | 895 |
| 20240510 120–137 | F1 | 67,814 | 69.9% | 882 |
| 20240510 120–137 | F2 | 48,305 | 55.2% | 534 |
| 20240510 120–137 | F3 | 139,390 | 73.2% | 1,776 |
| 20240510 120–137 | F4 | 128,518 | 72.9% | 1,616 |
| 20240510 120–137 | F5 | 128,549 | 72.9% | 1,618 |

- 20240503 Pair 123는 해당 구간의 최소 P04 frame (94개)이다. F0–F5 mass는 764.7 / 666.3 / 381.2 / 1,431.0 / 1,282.0 / 1,282.9였다.
- 20240510 Pair 123는 해당 구간의 최소 P04 frame (32개)이다. F0–F5 mass는 2,602.0 / 2,661.1 / 2,383.9 / 5,263.2 / 4,539.9 / 4,540.9였다.

2024-05-10 archived interval에서 fusion은 P04 밖 절대 질량을 늘렸으나 외부 **비율**은 F0보다 낮았다. 절대 질량과 footprint 집중도는 별개다.

## 판단과 한계

**F0를 유지한다.** F4/F5는 합성 high-precision 영역에서 보완 가능성을 보여 줬고, 2010-12-12 Pairs 038–044의 쇠약한 outer evidence 일부를 채웠다. 그러나 세 날짜 모두 F3–F5가 추가한 질량은 P04 안보다 바깥에서 더 컸다. 예를 들어 2024-05-03 F4의 증가분은 안 +10,682, 바깥 +32,147이었다. P04 외부를 모두 오류로 해석할 수는 없지만, 실제 CME만 보강됐다고 볼 독립 label도 없다. Random/alternating noise 합성에서도 fusion에 의한 leakage 상승이 확인됐다.

F5는 두 winner가 서로 다른 velocity일 때 F3보다 보수적이었다. 세 날짜에서 F3의 양의 질량 중 약 6–12%가 common-channel 제약에서 줄었다. F5 총질량은 F4보다 약 0.09–0.17%만 컸다. 같은 channel을 공유하는 두 신호 역시 동일한 physical CME에서 왔다는 뜻은 아니다. F5는 이 비교에서 추가 static 계산을 감수할 만한 뚜렷한 실자료 ownership 개선을 보이지 않았다.

Pair 036에서 fusion은 F0가 이미 확보한 outer/trailing 주 ID를 유지했다. F4/F5의 추가 Gaussian이 main CME를 더 분할하지는 않았지만 lower-PA 구조가 더 나뉘었다. Pair 049의 약한 신호는 raw 단계에서 보강됐으나 대부분 fitted Gaussian mass로 이어지지 않았다. D21의 fit은 retrospective이고, 이 결과는 online identity 성능을 측정하지 않는다. Synthetic PR은 알려진 footprint에서의 score ranking이며 real-data probability 또는 catalog accuracy로 보정되지 않았다.

## 검증과 제출물

- 세 날짜의 원 339개 관측에서 P/N projection을 각각 재계산했다. D23과 evidence, signed projection, velocity, count와 effective support, validity가 배열 수준에서 일치했다. Original과 joint published validity 차이 및 수학 부등식 위반은 0이었다. 원 near-zero fast path는 실자료에서 발생하지 않았고 synthetic/regression에서 동작을 확인했다.
- 재사용한 F0–F2 Gaussian의 원 파일 해시, 관측 grid 및 fitting configuration을 확인했다. F3–F5 ownership generation에서 기존 O2 evidence conservation을 검사했다.
- D23 회귀 75개, D24 통합 회귀 **81개**를 통과했다. GIF·PNG ZIP은 각각 12개이며 날짜별 영상 frame은 33/43/43이다. 날짜 밖 history는 영상당 30/95/95개를 제외했고 2024-05-10 대상일 QC 제외 12개는 유지했다. Pair/UTC 순서, GIF frame 수, ZIP의 파일 순서·CRC·원 PNG bytes를 확인했다.
- `artifacts.sha256`의 **737개** 파일과 source 및 canonical renderer 해시를 검증했다. Protected main의 HEAD와 clean status를 재확인했다. D24는 로컬 작업 상태이며 GitHub push는 없었다.

## 재현 명령

D23 `v01`의 S0 evidence 및 Gaussian 결과, D22 `v01`의 저장 polar 입력, D18 retrospective segmentation, 원 RD/P04 입력을 읽는다. 새 결과는 `repro01`에 저장한다.

```bash
cd /home/aababc/stereo_cor2_ret
export PYTHONPATH="$PWD:/home/aababc/stereo_cor2_clean"
export MPLBACKEND=Agg MPLCONFIGDIR=/tmp/ret-d24-mpl OPENBLAS_NUM_THREADS=1
export NUMBA_CACHE_DIR=/tmp/ret-d24-numba
PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
RUN=repro01
OUT="experiments/ret_tracking/results/ret_d24_polarity_fusion/$RUN"
mkdir "$OUT"
for DAY in 20101212 20240503 20240510; do
  "$PY" -m experiments.ret_tracking.run_d24_polarity_fusion --run-id "$RUN" --date "$DAY"
  "$PY" -m experiments.ret_tracking.d24_fusion_review review --run-id "$RUN" --date "$DAY"
done
"$PY" -m experiments.ret_tracking.d24_fusion_review synthetic --run-id "$RUN"
"$PY" -m pytest -q tests/test_d{22_online_evidence,23_static_ablation,24_polarity_fusion}.py \
  tests/test_ret_{pa_time_count,pa_time_overlap,pa_time_loss,pa_time_model,minimal_fuzzy,track_output,region_relationships,velocity_affinity,direct_fuzzy,fuzzy_connectivity,local_motion,region_connectivity}.py \
  tests/test_d{10_motion_masks,9_outward_ridges,8_evidence_volume,7_sequential_gaussian,6h_height_gaussian,6_angular_tracker,5_angular_profile_fitting}.py \
  > "$OUT/regression.log"
"$PY" -m experiments.ret_tracking.d24_fusion_review verify --run-id "$RUN"
(cd "$OUT" && sha256sum -c --quiet artifacts.sha256)
```

## WSL에서 결과 열기

```bash
OUT=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d24_polarity_fusion/v01
open_wsl() { explorer.exe "$(wslpath -w "$1")"; }
open_wsl "$OUT/synthetic/precision_recall.png"
open_wsl "$OUT/20101212/animations/main_ownership/frames/Pair036.png"
for DAY in 20101212 20240503 20240510; do
  for SET in main_evidence main_ownership controls_evidence controls_ownership; do
    open_wsl "$OUT/$DAY/animations/$SET/tracking.gif"
    open_wsl "$OUT/$DAY/animations/$SET/tracking.zip"
  done
  for FIG in evidence_linear evidence_log pa_time_sum pa_time_max pa_time_gaussian \
             velocity_difference velocity_gap velocity_response; do
    open_wsl "$OUT/$DAY/figures/$FIG.png"
  done
done
```
