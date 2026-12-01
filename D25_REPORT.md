# RET-D25 | Causal warm-start Gaussian tracking

## 보존 및 입력

D24 결과 737개 SHA-256과 회귀 81개를 다시 검증했다. D24 source, config, 보고서와 manifest를 로컬 commit `2c69e4fc35451c62dcf0207ef415bba48a4efb69`, annotated tag `ret-d24-verified`에 보존했다. Protected main HEAD는 `91dc8df242f4e88c6c114acc287bc9d399324477`이다. Canonical RD·detection renderer와 두 worktree 상태를 확인했다.

입력은 D24 F0가 참조한 D23 S0-P archive다. Positive-only Z-score, 6 h trailing history, τ=3 h, exact matched maximum-static subtraction, effective support, 원 100 velocity channels, 75-minute RET cadence reset 및 publication mask를 그대로 사용했다. PA–Time Sum projection을 radial evidence에서 다시 산출해 archive와 배열 일치를 확인했다. RET scoring은 재계산하지 않았다. 2024-05-10 QC-excluded Pairs 099–110은 D23/D24의 기존 finite RET history에는 포함될 수 있으나, D25 Gaussian loss와 current-frame O2에는 관측으로 들어가지 않는다.

## Causal prefix와 model selection

M1은 circular PA Gaussian과 symmetric temporal Gaussian의 곱이다. 한 모드의 같은 시점에서 모든 K는 같은 valid prefix에서 original-domain normalized SSE `R=Σ(Y−ΣG)²/ΣY²`와 `J=R+.01 K`를 비교한다. K는 requested slot 수이고 active amplitude>0 수를 별도로 기록한다. Angular bounds 1–180°와 비음수 amplitude, D21 L-BFGS-B와 analytic gradients를 유지했다.

- **G0**는 D24 F0 retrospective parameter와 ownership archive다. 비교용 archive는 causal run이 끝난 뒤 읽고, UTC와 completed-segment input을 검증한다.
- **G1**은 각 유효 시점에서 K0부터 D21 residual-peak starts와 A2를 실행한다. 모델 번호와 영상 색상은 해당 snapshot에만 유효하다.
- **G2**는 이전 accepted slot 순서를 보존한다. H0에서 feasible 이전 parameter 및 동일 시작점의 joint optimizer 결과를 비교하고 더 작은 SSE를 유지한다. 새 prefix에서 temporal bound가 바뀌어 이전 parameter가 infeasible한 경우 해당 bound로 clip한 시작점을 사용하며 raw 이전 SSE도 따로 보존한다. H1부터는 H0/이전 trial의 parameter와 새 residual-based seed를 공동 최적화한다. Exact-zero embedding은 feasible fallback이다. 같은 `J`에서 A2는 2회 연속 non-improvement로 멈추고 차이가 `1e-12`보다 큰 최적값을 유지한다. 1-slot 증가에서는 `ΔR>.01+1e-12`가 필요하다. K+2 lookahead가 최종 선택될 수도 있다.

Gaussian segmentation은 D18의 연속 available frames 및 1.5× cadence gap 분리를 causal하게 적용한다. Gap 비교에는 현재 timestamp보다 앞서 알려진 관측 간격들의 median을 사용한다. 이전 간격이 없을 때 초기 cadence는 0.5 h로 두었다. QC-excluded 또는 valid PA가 없는 행은 loss에서 빠지고 다음 valid 관측에서 새 segment를 시작한다. 이 Gaussian 분리는 F0의 75-minute RET reset과는 별개다. 각 segment 첫 accepted UTC를 시간 원점으로 고정하고 이후 실제 UTC 차이를 시간 단위로 저장했다.

Temporal center bounds는 current prefix의 `[0, 마지막 h]`다. Temporal width bounds는 `[max(median(Δh)/4,.025), max(2*max(prefix duration,.5),1)]` h다. 한 관측일 때는 cadence=.5 h, center=0, width=.125–1 h다. 한 관측에서 시간 폭은 식별할 수 없으므로 width를 미래 예측이나 event duration으로 해석하지 않는다. Bound에 닿은 횟수를 별도로 저장했다. Current-prefix 최대 증거를 optimizer conditioning에만 쓰고, 원 단위의 amplitude·SSE로 비교한다.

최종 accepted positive-amplitude 새 slot에만 단조 증가 ID를 붙인다. 기존 slot amplitude가 0이 되어도 lineage를 유지하며 ownership에서 제외한다. 처음 0인 slot이 이후 양수가 되면 그 시점에 첫 ID를 받는다. 이미 ID가 있던 slot의 reactivation은 별도로 기록한다. Causal reset 뒤에는 ID를 재사용하지 않는다.

## Ownership, causality 및 실행 비용

기존 D2-I P04 footprint sampling과 D21 O2 residual-aware fractions를 사용했다. 각 accepted 시점의 현재 frame을 즉시 계산하여 `online.npz`에 보존한다. `final_revised.npz`는 마지막 segment parameter로 과거 accepted frames를 재구성한 파일이다. 과거 온라인 결과와 파일·표·영상에서 분리했다. P04 ownership은 원 detection footprint에 한정했다.

재실행 비교는 출력 frame, prefix 시각, bounds, Gaussian parameter와 optimizer 후보, K/active, ID 상태, patch mask와 점수, 직렬화 checkpoint를 포함한 scientific digest로 비교한다. 벽시계 timing만 제외한다. 실제 관측은 날짜당 G1/G2에 독립 truncation 세 번, cutoff 이후 evidence·UTC·QC 변경, checkpoint resume을 실행한다. 실제 future-mutation replay에서 변형한 미래 행은 QC unavailable 처리도 했다. Accepted future measurement만 바꾸는 별도 회귀 테스트도 사용했다. RET archive 자체의 causality는 이미 검증된 D24 finite scoring 계약을 전제로 한다. 비교는 causal Gaussian+ownership 단계에 대한 것이다.

`frames.csv`에는 prefix, H0, addition, count selection, O2 및 state serialization 시간을 분리했다. G2 O2 timing에는 직전 frame의 revised diagnostic도 포함된다. Per-observation update는 해당 시점의 진단과 checkpoint size 계산까지 포함하고, retrospective G0와 전체 재검증 시간은 제외한다. History와 checkpoint는 prefix를 보유하므로 retained state 및 optimization cost가 prefix 길이와 함께 달라진다. K8 결과는 보존하고 K12를 별도 재실행했다.

## 2010-12-12에서 드러난 identity 실패

Pair 033의 prefix energy는 약 **2.06×10⁻¹⁰**이었다. 측정 0과 작은 양수는 구분했고, normalized SSE만 적용한 G2는 이 시점에 ID 25·26을 생성했다. 따라서 Pair 033을 빈 상태로 유지하지 못했다. Pair 034에서 새 ID는 없었다. 기존 ID 25가 PA 107.2°, angular σ 17.6°, amplitude 72.82, temporal center 0.50 h, temporal σ 약 .13 h에 맞춰졌고 G2는 P04 87개를 배정했다. G1 74개, G0 90개였다. Raw ID birth와 물리적으로 유의미한 첫 appearance는 구분해야 한다.

Pair 036에서 G2는 ID 27을 추가했다. 이 ID에 outer 101/102, trailing 34/34, unrelated lower-PA 4/35 패치가 배정됐다. G0 주 ID는 101/34/0, G1 snapshot 주 component는 99/34/7이었다. Outer는 G2에서 두 ID에 배정됐고 세 모드 모두 isolated 3개를 배정하지 않았다. G2에서 165/175개가 배정됐으며 G0는 169개, G1은 146개였다.

Pairs 034–035에서 outer를 주로 소유한 ID 25와 Pair 036의 ID 27은 PA가 약 108–110°로 가깝다. 이후 둘은 같은 PA에서 시간 envelope를 달리하며 유지됐다. 최종 revised 모델은 Pair 036의 main outer/trailing을 다시 ID 25에 배정했다. 온라인 ID 27의 의미가 revised 모델에서도 그대로 보존됐다는 해석은 성립하지 않는다. Pairs 038–044에서는 새 ID가 없었으나, ID 27의 trailing ownership과 lower-PA ID 26의 일부 outer-reference 흡수가 함께 나타났다. 후기 outer reference 자체가 줄어드는 구간의 ID 개수만으로 event fragmentation을 평가할 수 없다.

Pair 049의 PA 200–220° 관측 mass는 **775.94**였고 G2 fitted mass는 수치상 0에 가까웠다. H0 K3의 R/J는 .094189/.124189였고 H1 K4의 R/J는 .093997/.133997이었다. Prefix SSE 감소 비율 .000192는 α=.01보다 훨씬 작았다. H1의 current 및 recent-three SSE는 오히려 약 126 및 488 증가했다. 따라서 이 실자료에서는 penalty만의 효과로 분리할 수 없다. 새 trial이 해당 프레임을 더 잘 설명하지 못했고 residual initialization과 prefix tradeoff가 함께 작용했다. 합성 weak-event에서는 current SSE 개선이 있어도 전체 prefix 이득이 α 미만이라 추가 ID가 나오지 않는 예가 있었다.

Rejected K4의 최종 새 slot은 PA 52.1°에 있었으며 weak reference PA에 있지 않았다. K5의 새 slot도 weak band 밖이었다. Candidate-energy 표는 새 모델의 energy와, H0 positive residual을 새 모델 값으로 cap한 공통 evidence energy를 구분한다.

## 합성 검증

16개 stream에는 exact M1, amplitude/width/drift/internal-peak 변화, 시간·각도에 따른 독립 사건 배치, 동 PA의 연속 사건, weak overlap, empty/noise, missing 및 cadence reset을 포함했다. Synthetic ownership은 PA bin당 하나의 관측 patch proxy로 같은 O2 scoring을 사용했다. 알려진 event footprint는 latency와 ID 역할 평가에만 썼다. Footprint 밖 배정에는 Gaussian 꼬리도 포함된다.

- **Exact M1 단일 사건**에서도 G2는 frame 2에서 두 번째 ID를 만들었다. K1 H0 대비 K2의 R 이득 .0119가 α=.01을 넘었고 이후 두 slot을 보존했다. 초기에는 causal time bounds가 좁고 이전 slot에서 시작한 최적화가 충분한 해를 찾지 못할 수 있다.
- **각도가 가까운 독립 사건**에서는 첫 사건의 주 ID가 1→2로 바뀌고, 나중 사건을 기존 ID 1이 지배했다. 부분 중첩에서도 같은 패턴이었다. Slot lineage는 유지됐지만 물리 event의 역할은 바뀌었다.
- **시간적으로 분리된 독립 사건**의 두 번째 사건은 reference onset 0.5 h 뒤 처음 배정됐다. **같은 PA 연속 두 사건**의 두 번째 사건에는 1 h 뒤 ID 2가 배정됐다. 약한 두 사례에서는 두 번째 사건에 끝까지 ID가 배정되지 않았다.
- **Prefix dilution**은 weak_during_strong의 frame 9에서 H1이 current SSE를 약 0.610 줄였으나 prefix improvement가 .0030으로 α보다 작은 경우에 분리해 관찰했다. Strong_then_weak의 frame 12도 current SSE 약 1.508 개선과 prefix gain .0007로 같은 현상을 보였다.
- **측정 0**인 초기 empty_then_event에서는 K0가 유지되고 첫 signal frame 5에서 최초 Gaussian이 선택됐다. 반면 사건이 없는 background/isolated-transient control에서는 G2가 네 ID를 생성했다.
- **Missing과 cadence reset**은 새 segment와 ID를 만들었다. Gap을 건너는 event 재식별 성능은 이 실험에서 평가하지 않았다. `identity_failures.png`에 성공·누락·ID 역할 전환·noise 및 revised 차이를 표시했다.

## 세 날짜의 causal benchmark

| 날짜 / 모드 | 대상일 valid | Requested max K | Active max | K가 바뀐 연속 pair | 새 ID 수 | Budget stop | 배정 / detected patch-frame | O2 residual mass |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| 20101212 / G0 | 33 | 4 | 4 | — | — | — | 3,730 / 4,697 | 57,857.7 |
| 20101212 / G1 | 33 | 6 | 5 | 14 | — | 0 | 3,550 / 4,697 | 58,774.7 |
| 20101212 / G2 | 33 | 8 | 7 | 4 | 8 | 2 | 3,666 / 4,697 | 56,766.7 |
| 20240503 / G0 | 43 | 6 | 6 | — | — | — | 3,791 / 10,209 | 30,134.2 |
| 20240503 / G1 | 43 | 7 | 6 | 25 | — | 3 | 5,543 / 10,209 | 28,892.9 |
| 20240503 / G2 | 43 | 8 | 7 | 3 | 8 | 38 | 7,100 / 10,209 | 32,684.0 |
| 20240510 / G0 | 31 | 7 | 7 | — | — | — | 7,114 / 7,960 | 36,632.2 |
| 20240510 / G1 | 31 | 8 | 8 | 12 | — | 10 | 7,113 / 7,960 | 34,742.3 |
| 20240510 / G2 | 31 | 8 | 8 | 5 | 13 | 17 | 6,883 / 7,960 | 42,266.4 |

전체 observed segment와 prefix objective 값은 domain이 다르므로 objective는 같은 prefix의 G1/G2만 비교했다. K 변화는 같은 segment 내 대상일 관측 간 변화다.

| 날짜 | G2 J 낮음 / 같음 / 높음 대비 G1 | G2–G0 / G1–G2 / G2–revised mean binary IoU | G2 revised에서 양쪽 배정 patch의 ID 변경 | Causal / retrospective segment 수 |
|---|---|---|---:|---|
| 20101212 | 5 / 2 / 26 | 0.931 / 0.933 / 0.940 | 651/3,630 (17.9%) | 6 / 7 |
| 20240503 | 0 / 1 / 42 | 0.334 / 0.451 / 0.803 | 879/6,423 (13.7%) | 2 / 2 |
| 20240510 | 1 / 2 / 28 | 0.860 / 0.874 / 0.916 | 1,797/6,818 (26.4%) | 3 / 3 |

| 날짜 | G2 대상일 최대 절대 PA 변화 | Shape IoU median / min | 자기 slot 대신 다른 이전 lineage와 더 비슷한 비교 수 | Reciprocal exchange 진단 수 | 기존 ID reactivation |
|---|---:|---|---:|---:|---:|
| 20101212 | 92.1° | 0.892 / 0.000 | 4 | 0 | 0 |
| 20240503 | 16.4° | 0.921 / 0.000 | 20 | 1 | 6 |
| 20240510 | 20.2° | 0.851 / 0.000 | 3 | 0 | 1 |

Shape IoU는 shared observed prefix에서 이전·갱신 Gaussian의 min/max 질량 비율이다. Reciprocal count는 이전 두 slot이 각각 상대방의 새 shape를 가장 닮은 경우의 평가 지표다. 물리적 ID exchange 판정이나 할당에는 사용하지 않았다.

## K12 sensitivity

| 날짜 | K8 → K12 대상일 최대 K | Budget stop K8 → K12 | K12 최종 선택 K가 K8보다 큰 관측 | K8 / K12 배정 patch-frame |
|---|---|---|---:|---|
| 20101212 | 8 → 11 | 2 → 2 | 2 | 3,666 / 3,666 |
| 20240503 | 8 → 12 | 38 → 32 | 38 | 7,100 / 6,041 |
| 20240510 | 8 → 12 | 17 → 14 | 16 | 6,883 / 6,924 |

K12 경로는 처음부터 cap을 12로 재실행하므로 각 시점의 이전 model state도 달라질 수 있다.

## Runtime 및 상태 크기

| 날짜 / 모드 | valid 전체 update median / max (s) | 누적 prefix / H0 / add / count s | 누적 O2 / state s | Solver calls | Checkpoint max KiB | Temporal center / width / PA width bound hit |
|---|---|---|---|---:|---:|---|
| 20101212 / G1 | 0.297 / 0.957 | 0.01 / 0.00 / 24.03 / 0.00 | 0.06 / 0.10 | 642 | 140.8 | 55 / 30 / 28 |
| 20101212 / G2 | 0.191 / 0.635 | 0.01 / 3.13 / 10.74 / 0.00 | 0.10 / 0.11 | 319 | 141.1 | 54 / 33 / 13 |
| 20240503 / G1 | 1.760 / 7.790 | 0.02 / 0.00 / 287.47 / 0.02 | 0.14 / 1.25 | 1,728 | 803.1 | 45 / 13 / 16 |
| 20240503 / G2 | 0.123 / 0.740 | 0.03 / 16.12 / 2.52 / 0.01 | 0.47 / 2.29 | 192 | 803.8 | 58 / 17 / 16 |
| 20240510 / G1 | 2.315 / 6.250 | 0.02 / 0.00 / 307.31 / 0.02 | 0.13 / 0.85 | 1,774 | 656.7 | 58 / 11 / 6 |
| 20240510 / G2 | 0.267 / 0.716 | 0.03 / 27.61 / 6.44 / 0.01 | 0.43 / 1.60 | 233 | 657.4 | 65 / 19 / 0 |

Bound hit는 각 valid update의 active component 수를 합산한 것으로 한 관측에서 center가 고정되는 경우를 포함한다. 벽시계 값은 날짜별 run과 replay가 병렬인 환경의 측정이다.

- 20101212 155.8 s, peak RSS 280 MiB, 그림·영상 33.6 s (runtime scope entire run including replay checks).
- 20240503 416.7 s, peak RSS 397 MiB, 그림·영상 88.4 s (runtime scope G1 update sum plus standalone G2 wall incl G2 verification; RSS is G2).
- 20240510 501.6 s, peak RSS 393 MiB, 그림·영상 72.9 s (runtime scope G1 update sum plus standalone G2 wall incl G2 verification; RSS is G2).

## 연구 질문에 대한 판단

1. **Causal M1 구현.** 실제 UTC prefix, current-prefix parameter bounds, D21 A2 및 O2로 매 관측을 처리할 수 있었다. 나중에 바뀐 parameter는 revised ownership으로만 공개했다.
2. **물리 ID 보존.** G2는 한 slot의 ID를 계속 유지했다. Pair 034–036과 adjacent synthetic에서 같은 사건의 주 ID가 바뀌거나 원 ID가 새 사건에 쓰였다. Slot 유지와 event 유지 사이에 차이가 있다.
3. **H0/H1 birth.** Fit improvement로 독립 사건을 만들 수 있었다. Pair 033 background, exact M1의 초기 중복 slot, noise의 네 ID도 같은 규칙을 통과했다. H0/H1의 fitness criterion은 신호의 물리적 타당성을 구분하지 않는다.
4. **G1 비교.** G2는 대상일 동일 segment 내 K 변경을 2010 14→4, 2024-05-03 25→3, 2024-05-10 12→5회로 줄였다. 삭제 제약과 budget saturation이 이 수치에 영향을 준다. 같은 prefix의 J는 G2가 대부분 더 높았다.
5. **Latency.** 2010 Pair 034에서 주 구조에 G2 assignment가 나타났으나 ID 25의 최초 생성은 저에너지 Pair 033이었다. Synthetic 두 번째 사건은 각 조건에서 0–1 h 늦거나 끝까지 미배정됐다. 하나의 대표 물리 감지 지연을 추정하기 어렵다.
6. **Prefix dilution.** 약한 independent synthetic에서 current SSE 개선이 α를 넘기는 prefix SSE 개선으로 이어지지 않았다. Pair 049는 총 prefix energy 19.76M에 current 0.377M였고 시도한 추가 slot은 weak PA 밖을 설명했다. Prefix dilution과 부적절한 residual seed가 섞인 실자료 실패다.
7. **Shape/role exchange.** 2024-05-03 Pair 131에서 ID 13과 15의 old/new shape overlap에 reciprocal displacement가 있었다. 2010에서는 Pair 054의 ID 28이 약 92° 이동하며 shape IoU가 약 .00023으로 떨어졌다. 이런 지표와 reference-role 이동으로 ID drift를 확인했으나 모든 실자료 ID를 독립 물리 label로 확인할 수는 없다.
8. **Slot 누적.** K12까지 늘렸을 때 2024 두 날짜에서 실제 K12 선정 후 budget stop이 남았다. 2024-05-03에서는 cap 확대에도 배정 patch-frame이 7,100→6,041로 줄었다. 높은 K 또는 낮은 SSE는 이 문제의 물리적 정확도를 대체하지 못한다. Exact M1 synthetic의 경우 early K2를 G1도 선택했지만 마지막 G1은 K1, G2는 K2였다.
9. **Online versus revised/G0.** Online과 segment-final revised의 binary IoU는 날짜별 약 .80–.94였지만 둘 다 배정된 patch-frame의 13.7–26.4%에서 ID가 달라졌다. 2010 G0만 Pair 003에서 추가 boundary를 갖는다. G0는 전체 날짜의 cadence median을 알고 있었고 G1/G2는 당시까지 관측한 간격만 사용했다. G0 및 revised는 후행 정보를 사용할 수 있어 causal accuracy로 해석하지 않는다.
10. **계산 가능성.** 관측된 G2 업데이트 최대치는 세 날짜 모두 0.75 s 이하였다. G1은 최대 7.79 s였다. 이 비교의 속도 차이에는 실제 warm-start뿐 아니라 K0부터의 탐색을 건너뛴 효과와 일부 구간의 budget ceiling이 함께 들어 있다. Prefix와 retained slots에 따라 비용이 변한다.

D25는 causal tracker의 작동을 검증했지만 물리 ID 신뢰성은 확보하지 못했다. 초기 약신호의 relative normalization, full-prefix dilution, 이전 슬롯에서 시작하는 joint optimizer의 역할 전환은 서로 다른 실패 양상이므로 이번 실험에서는 원인을 구분해 보존했다.

## 최종 검증

- 세 날짜의 원래 **339개 관측**을 순서대로 처리했다. G1/G2 각각에서 날짜별 3회 independent truncation, future mutation 1회, checkpoint replay 1회로 총 **30개 causality check**의 scientific digest가 일치했다. 2024 G1 mutation은 future available row의 값과 UTC를 바꾸고 마지막 미래 행만 unavailable 처리했으며, 다른 실행은 변형된 미래 행을 unavailable로 처리했다.
- 사전 D24 회귀 81개와 D25 통합 회귀 **89개**를 통과했다. D25의 archive pointers와 F0 input, source 및 canonical renderer hashes를 보존했다.
- GIF·PNG ZIP 각 9개를 검증했다. 세 날짜의 영상별 frame 수는 **33/43/43**이었다. 날짜 밖 warm-up은 각각 30/95/95개를 export에서 제외했고 2024-05-10의 대상일 QC-excluded 12개는 남겼다. Pair/UTC 순서, GIF frames, ZIP 파일 순서와 CRC, PNG bytes가 일치했다.
- 결과 파일 **644개의 SHA-256**을 검증했다. Protected main은 동일 HEAD와 clean 상태다. D25 변경은 로컬에 있으며 GitHub push는 없었다.

## 재현 및 WSL 열기

검증된 로컬 D24/D23 결과, RD/P04 및 D22 metadata를 사용한다. 아래 명령은 새 결과 `repro01`에 직렬 실행한다. `v01`의 두 2024 날짜는 G1 primary 출력에 독립 병렬 replay를 적용하고 G2를 따로 실행한 뒤 검증 행을 조립했다. 분리 실행에는 `--only G2`, `python -m experiments.ret_tracking.d25_causal_replay --mode G1 --date <date> --run-id <id>`, 그리고 같은 module의 `--assemble`을 사용한다.

```bash
cd /home/aababc/stereo_cor2_ret
export PYTHONPATH="$PWD:/home/aababc/stereo_cor2_clean"
export MPLBACKEND=Agg MPLCONFIGDIR=/tmp/ret-d25-mpl OPENBLAS_NUM_THREADS=1
export NUMBA_CACHE_DIR=/tmp/ret-d25-numba
PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
RUN=repro01
OUT="experiments/ret_tracking/results/ret_d25_causal_gaussian_tracking/$RUN"
mkdir "$OUT"
for DAY in 20101212 20240503 20240510; do
  "$PY" -m experiments.ret_tracking.run_d25_causal_gaussian --run-id "$RUN" --date "$DAY"
  "$PY" -m experiments.ret_tracking.run_d25_causal_gaussian --run-id "$RUN" --date "$DAY" --budget 12
  "$PY" -m experiments.ret_tracking.d25_causal_review review --run-id "$RUN" --date "$DAY"
done
"$PY" -m experiments.ret_tracking.d25_causal_review synthetic --run-id "$RUN"
"$PY" -m pytest -q tests/test_d{22_online_evidence,23_static_ablation,24_polarity_fusion,25_causal_gaussian}.py \
  tests/test_ret_{pa_time_count,pa_time_overlap,pa_time_loss,pa_time_model,minimal_fuzzy,track_output,region_relationships,velocity_affinity,direct_fuzzy,fuzzy_connectivity,local_motion,region_connectivity}.py \
  tests/test_d{10_motion_masks,9_outward_ridges,8_evidence_volume,7_sequential_gaussian,6h_height_gaussian,6_angular_tracker,5_angular_profile_fitting}.py \
  > "$OUT/regression.log"
"$PY" -m experiments.ret_tracking.d25_causal_review verify --run-id "$RUN"
(cd "$OUT" && sha256sum -c --quiet artifacts.sha256)
```

```bash
OUT=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d25_causal_gaussian_tracking/v01
open_wsl() { explorer.exe "$(wslpath -w "$1")"; }
open_wsl "$OUT/synthetic/identity_failures.png"
open_wsl "$OUT/20101212/figures/Pair036_hypotheses.png"
open_wsl "$OUT/20101212/figures/Pair049_hypotheses.png"
for DAY in 20101212 20240503 20240510; do
  for TOPIC in tracking revision causal_prefix; do
    open_wsl "$OUT/$DAY/animations/$TOPIC/tracking.gif"
    open_wsl "$OUT/$DAY/animations/$TOPIC/tracking.zip"
  done
  for FIG in count_and_runtime parameters latency_scaling birth_objectives; do
    open_wsl "$OUT/$DAY/figures/$FIG.png"
  done
done
```
