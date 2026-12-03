# RET-D35 | Overlap-Regularized Gaussian Fitting and End-to-End Missed-CME Diagnostics

## 결론

**Overlap penalty는 2010-12-12 Pair 037의 nested 분해를 줄였지만, 같은 설정에서 상좌측 Gaussian도 함께 사라질 수 있었다.** O1 λ=.01은 그 성분을 보존했고, 고정 C2는 Pair 042에서 상좌측 과학용 P04 109개를 배정했다. Pair 043에는 이어지지 않았고, 2010-12-12 하루 전체의 과학용 P04는 O0의 1,400개에서 1,033개로 감소했다. **기존 F3/O0를 기준으로 유지한다.** O1 λ=.01은 어떤 Gaussian 분해가 independent witness를 남기는지 조사할 때의 비교점이다.

상좌측 미검출의 최초 장애는 관측마다 달랐다. Pair 036은 RET 신호가 남았지만 별도 Gaussian의 SSE 이득이 count penalty에 못 미쳤다. Pair 037은 target Gaussian이 생겼지만 독립 증인 수가 부족했다. Pairs 042–043에는 강한 Q가 있었고, **frozen S2 eligibility와 historical reservation**이 동시에 작용했다. 두 frame에서는 ownership 식을 그대로 둔 진단에서도 Gaussian에 ID가 주어지면 각각 109개와 124개의 상좌측 patch가 이긴다. 따라서 이 두 frame의 0개 publication은 residual 경쟁보다 앞 단계에서 발생했다.

## 보존, 범위와 선행 연구

작업 경로는 /home/aababc/stereo_cor2_ret, branch experiment/ret이다. 시작 HEAD와 ret-d33-verified는 64593b870f32bc34c3302b336a6a4537929b528c였다. D34 v01의 artifact 1,895개, source hash, recorded causal 45건, 기존 regression 151개를 검증했다. D34 code/config/report/manifests를 로컬 commit **07def48c9564289d902b8950f7b0151d401c8cb6**에 보존하고 annotated tag ret-d34-verified를 생성했다. Protected main은 91dc8df242f4e88c6c114acc287bc9d399324477이며 canonical renderer hash를 확인했다. 이전 결과를 덮어쓰지 않았다. D35 변경은 비커밋 상태이고 원격 push는 수행하지 않았다.

D18의 M1–M3는 PA–time reconstruction과 overlap 진단을 비교했다. D19의 L0/L1/L2/L3 loss 및 count-grid는 fitting 성능과 물리 event 수가 다름을 보였다. D20은 유효 PA–time 전체에서 minimum intersection/observed mass와 cosine을 실제 optimizer에 넣고 λ 0–1을 스윕했다. D20의 cosine은 active set의 shape-only derivative였다. 최소값의 tie에서는 half subgradient를 적용했다. 약하거나 가까운 두 독립 사건이 합쳐지고, 강한 penalty에서 active slot의 소멸과 폭 변화가 관찰돼 운영값을 고르지 않았다. D21은 이 retrospective pipeline에서 A1/A2를 비교해 A2가 더 낮은 objective를 찾는 경우를 확인했다. D35 O1의 수식은 D20과 같은 형태이고 normalization domain이 전체 PA–time에서 **현재 frame의 valid PA**로 바뀐다. D35는 D26의 독립 current-frame fit과 D29 F3의 background/owned-mass feasibility 위에서 O1/O2를 재검증하고 containment O3를 추가했다.

D22–D24의 original positive preprocessing, D23 S0-P Maximum Static, D24 F0 positive comparison, D32 B2 first-segment splice를 유지했다. 입력 RET/P04, 시간, radius/velocity grid와 실제 RD 선택이 고정돼 있다. D30–D34의 Q 정의, global native discovery, persistent P4-1σ 및 D34 C2를 downstream에 그대로 사용했다. H1/H2나 target sector는 출판과 fitting에 쓰지 않았다.

## F3와 overlap 목적식

각 frame에서 native circular PA Gaussian을 사용한다. Valid PA에서 잔차 평균을 양의 영역에 투영한 constant B를 기존처럼 profile한다. 기존 normalized SSE R, α=.01과 K8을 적용하며 J=R+αK+λP다. P는 전체 i<j pair의 합이고 B와의 overlap은 포함하지 않는다.

| 방법 | Pair 항 |
|---|---|
| O0 | 기존 F3, λ=0 |
| O1 | sum(min(Gi,Gj)) / sum(observed PA Sum) |
| O2 | dot(Gi,Gj) / (L2 norm Gi × L2 norm Gj). 이 라벨은 spatial allocation O2와 별개 |
| O3 | sum(min(Gi,Gj)) / min(sum(Gi),sum(Gj)) |

O1은 pointwise equal tie에 반씩 나눈다. O3는 그 tie 규칙에 더해 동일 component mass의 minimum denominator도 양쪽에 반씩 할당한 quotient derivative를 사용한다. Zero-mass pair는 0이고 epsilon penalty를 넣지 않았다. O2는 양의 amplitude 내부에서 shape-only이며 amplitude의 penalty gradient는 0이다. Zero embedding은 별도 active-set 후보로 처리했다. L-BFGS-B, width 1–180°, zero embedding와 22° residual seed, maxiter 110, ftol 2e−8, gtol 1e−6, cutoff owned mass 100, 기존 A2(TOL 1e−12)를 유지했다. 각 단계에서 전체 component를 jointly optimize한다. K0/K1과 λ=0은 직접 기존 R/gradient 경로를 사용한다. Empty profile에서는 solver를 호출하지 않는다. Exact min/cos/containment를 smooth surrogate로 바꾸지 않았다.

각 339 frame에 O0 및 O1/O2/O3 × λ=.003/.01/.03/.1을 계산했다. QC 미발표 frame은 archived empty fit을 유지했다. Focus 29 관측 × 13 mode의 full K0–8 audit 377건 중, 20240503 Pair 120의 4설정에서 A2 K2 이후 full-search K5가 더 나았다. J 차는 .000414–.005429였다. 2010년 핵심 Pair 036/037/042/043에서는 조사한 각 objective의 A2와 full K 선택이 같았다. 이 검사는 실행한 시작점 내에 한정된다.

Deterministic refit 15건, λ=0 parity, K0/K1 direct objective equality와 finite-difference gradient를 확인했다. Equal profiles/masses, narrow and wrap, 작은 양의 amplitude, zero component도 검사했다. Regularized solver의 unsuccessful exit는 날짜순 376/7,636, 482/10,688, 864/11,814였고 대부분 iteration cap이었다. 각 seed/exit/목적식 후보를 보존했다. 유한한 초기 후보와 수렴 결과 중 최저 J를 취하므로 global optimum 보장은 없다.

## Pair 036–037 분해와 sensitivity

O0 Pair 037의 K1은 R=.044394, K2는 .024018, K3는 .013513이다. K1→K2의 normalized SSE 이득 .020376이 추가 α=.01을 넘어서 PA 약 118°와 106°로 나뉘었다. K2→K3 이득 .010505도 .01을 근소하게 넘어 PA35.70°의 G2가 추가됐다. K3의 G0/G1 center는 118.465°/108.207°, 폭은 6.028°/24.851°, Q mass는 1,134/8,489였다. G0/G1의 fitted profile minimum=.098773, cosine=.624574, containment=**1.000**, ±1σ angular containment=**1.000**, Q-contained fraction=**1.000**, Q IoU=.13356였다. 동일한 좌표의 좁은 Q가 넓은 Q보다 작아 containment가 높고, 넓은 모델 전체를 분모로 하면 IoU가 작아지는 사례다. 이 수치만으로 G0와 G1의 물리적 동일성을 증명할 수 없다.

| 설정 | Pair 037 K | normalized SSE | PA20–80°에서 center가 있는 Gaussian | 이 sector 안 전체 Q mass |
|---|---:|---:|---:|---:|
| O0 | 3 | .013513 | 1 | 1,693.15 |
| O1 .003 | 1 | .044394 | 0 | 765.09 |
| O1 .01 | 2 | .029091 | 1 | 1,549.20 |
| O1 .03 | 2 | .029996 | 1 | 1,550.77 |
| O1 .1 | 1 | .044394 | 0 | 765.09 |
| O2 .003/.01/.03/.1 | 1 | .044394 | 0 | 765.09 |
| O3 .003 | 2 | .028461 | 0 | 1,468.09 |
| O3 .01/.03/.1 | 1 | .044394 | 0 | 765.09 |

O3는 강한 containment를 쉽게 억제했으나 Pair 037의 독립 상좌측 후보까지 사라져 O1보다 우수하다고 볼 수 없다. O1의 .003→.01 비단조 K는 여러 local basins와 active starting path에 의존한 결과다. 대표 downstream 설정은 Pair 037 tracking을 보기 전에 정한 synthetic count 기준으로 O1 .003, O2 .01, O3 .01이다. 20개 profile 중 exact truth count는 O0 16개, 각 대표 17개였다. O2 .03도 17개여서 대표는 낮은 강도를 선택했다. 동일 방향 중앙 peak는 O0 K2에서 대표 모두 K1로 줄었으나 인접 독립 두 구조와 좁은 genuine nested control은 일부 설정에서 합쳐졌다. O1 .01은 이웃 민감도 비교에 추가했다.

세 날짜 target valid frame의 전체 K 합은 O0 201, O1 .003 196, O2 .01 194, O3 .01 197이다. λ=.1에서는 173/182/169로 더 줄면서 total Gaussian-owned mass도 O0 333,850에서 약 317,771/318,148/312,070으로 감소했다. Background 평균도 대체로 증가했다. 각 PA의 fit profile/폭과 signed residual을 저장했다. 이 실험에서는 일관된 폭 축소나 중심 separation을 물리적 분리 개선으로 판정할 근거가 없었다.

## Fixed C2 tracking

표는 날짜별 target **Gaussian 수 / confirmed birth / scientific P04 patch-frame**이다.

| 방법 | 20101212 | 20240503 | 20240510 |
|---|---|---|---|
| O0 | 72/8/1,400 | 53/9/1,164 | 76/11/2,219 |
| O1-0.003 | 70/8/1,357 | 52/8/1,266 | 74/11/2,090 |
| O1-0.01 | 71/10/1,033 | 52/9/1,169 | 73/11/2,164 |
| O2-0.01 | 70/8/1,392 | 50/9/1,309 | 74/11/2,282 |
| O3-0.01 | 74/8/1,502 | 51/8/1,236 | 72/11/2,144 |

O0에서 Pair 037 scientific 113, Pair 038 39였다. 대표 O1/O2/O3에서는 037에 109, 038에 0이었다. O1 .01은 037에 87, 038에 39였으나 038의 원래 주 ID가 회복된 사례는 없었다. O1 .01의 Pair 042 target ID 7은 Pairs 040/041/042의 세 증인, PA59°/460 km/s로 새로 확인됐다. Pair 043에서는 0이었다. Patch 증가·감소를 실측 물리 ID 정확도나 merge 감소와 동일시하지 않았다. 이상화 Q 12종에서 각 대표 및 O1 .01의 truth 16/16, wrong 1, merge 1, fragment 2가 동일했다. 생성 RD 6종은 unchanged D1-F1 및 동일 F3 qualification 경로에서 각 방법 truth 6/6, wrong/merge/fragment 0이었다. 이 합성들은 동일 PA Sum에 포함된 radial identity의 일반적인 식별을 보장하지 않는다.

## 상좌측 단계별 audit

Diagnostic wedge는 canonical north-up PA20°–80°, native radius 22.0–122.5 px이고 주 CME 대조 wedge는 PA90°–150°다. 좌표는 P04 science를 만들 때 쓰지 않았다. Canonical sheet를 보면 030–032에는 이후와 같은 분명한 moving lobe를 식별하기 어렵고 033–034에 약한 상좌측 signal, 035에 분명한 compact lobe가 보인다. 별도 구조의 최초 물리 시각으로 확정할 수 없으며 035는 수동 시각 진단이다. 원래 preprocessing Z-score를 archive와 맞췄다. PA20–80°의 positive ST0 mass는 Pair 033/034/035/036에서 1,797/2,117/4,327/4,693이었다. Raw RD와 Z-score의 수치 단위는 다르다. Signal은 이 영역에서 smoothing/clipping/interpolation 뒤에도 남았다. Pair 033의 초기 PA39.30° Gaussian은 B2 start appearance로 이미 존재했으므로 Pair 037 G2를 최초로 이 영역에서 생긴 Gaussian이라 부를 수 없다. 037은 034–036의 공백 뒤 처음 확인된 **별도 적격 angular component**였다.

| Pair | matched outward | matched Maximum Static | final RET | target PA peak | O0 target-stage diagnosis |
|---|---:|---:|---:|---:|---|
| 036 | 7,386.82 | 6,076.08 | 1,326.87 | 94.45 | 별도 허용 Gaussian 양은 충분했으나 count objective 탈락 |
| 037 | 10,512.98 | 8,441.39 | 2,095.63 | 100.09 | G2 적격, 독립 temporal witness가 두 개뿐 |
| 042 | 19,033.39 | 11,648.64 | 7,417.88 | 231.53 | C2 frozen S2 fail, 대표 birth 증인 reserved |
| 043 | 19,399.81 | 11,439.09 | 7,978.37 | 280.47 | C0/C2 모두 미연결, 2 UTC 독립 ridge만 확보 |

Pair 036 winner map에서 positive retention은 17.96%, Pair 037 19.93%, 042 38.97%, 043 41.13%다. Separate S1/S2/S3 archive의 target positive mass는 Pair 036에서 17,864/12,082/5,844, Pair 037에서 23,187/16,091/8,205였다. S2는 current-radius common-support reference이고 S3는 half maximum static이다. 각 counterfactual은 velocity를 독립 선택하므로 서로 다른 winner의 outward/static map을 빼서 만든 값이 아니다. Matched winner max effective support는 3.87/4.74/8.21/8.71이었다. 이는 지역 내 최대치이며 모든 voxel 또는 독립 ridge의 distinct UTC 수가 아니다. Static 감쇠는 강했지만 별도 Gaussian의 실측 실패를 단독으로 설명할 수 없다.

**Pair 036 fit**에서는 K2가 CPA34.40°/owned mass 약 886.9의 적격 성분을 평가했다. K1 .058715에서 K2 .054852로 개선된 R=.003863이 α=.01보다 작았다. 따라서 K1이 선택됐다. Cutoff 탈락이나 A2 미평가가 아니며 full K0–8도 K1이다. 남은 상좌측 RET mass 1,326.87 중 약 657.91은 main Gaussian tail에 포함됐다. 이 wedge에서 scientific 22개는 전체 main ownership의 일부로, 독립 상좌측 확인이 아니다.

**Pair 037 G2**의 Q mass는 681.93, 이 중 665.73이 wedge 안이었다. 같은 영역에 broad G1 Q도 1,027.42가 있어 PA∈20–80°라는 이유로 모든 Q/patch를 G2에 돌릴 수 없다. 대표 ridge PA58°/200 km/s는 033/0·034/0·035/0·036/0의 이미 확인된 T5와 현재 037/2를 사용했다. H1/H2에서 남은 2-UTC 대안은 033/1과 037/2, PA66°/200 km/s다. 즉 H0의 5개는 당시 독립적으로 사용할 수 있는 수가 아니다.

**Pair 038**에 H0/C2는 reserved 최고 경로를 제외한 뒤 별도 T6을 033/1·037/2·038/1로 실제 확인했다. Current Gaussian CPA33.36°는 wedge 안인데 선택 ridge PA13°는 밖이다. H1/H2 wedge 안 최고 독립 대안은 037/2·038/1의 2개였다. 039–041에 T6가 이어졌다. 이 identity가 사용자가 본 단일 물리 CME와 동일한지는 독립 라벨이 없어 확정할 수 없다.

**Pairs 042–043**에서 높은 Q는 각각 CPA43.78°/mass 6,293, CPA45.28°/mass 6,703이었다. Pair 042의 C2 prior T6는 angular fraction .313과 raw corridor 233.76으로 angular gate를 통과했지만 S2=.023736에서 실패했다. C0는 새 PA33°/160 km/s를 허용해 기존 T6를 **연결**했다. 이는 새 birth가 아니다. Pair 043의 C2는 raw 153.45, angular .279, S2 .016410으로 실패했다. C0도 미연결이었다. H0 대표 ridge의 9개 증인에는 T5/T6의 소유 객체가 포함돼 다른 birth에 사용할 수 없었다. H1/H2는 042에서 wedge 안 적격 대안을 찾지 못했고, 043에는 042/0·043/0의 PA61°/340 km/s line만 남았다. 044에 042–044 세 증인으로 O0의 독립 ID 7이 실제 확인됐다.

**Pending 라벨**은 D34가 current 객체의 first ranked 설명에서 가져온 diagnostic lineage다. 숫자는 그 설명의 distinct supporting UTC 수이며 예약·경쟁 조건을 통과한 독립 후보 수가 아니다. Pair 037의 slot 0과 2 모두 P38, 043의 slot 0과 1 모두 P38이 실제 배열에 있었다. Renderer의 색/라벨은 실제 중복 diagnostic group을 표시했다. 여러 공간적으로 분리된 Q가 이 group으로 묶일 수 있고 이를 물리적 track ID로 볼 수 없다. C2의 042/043 science 0개와 pending 109/124개는 정확히 구분했다.

## 검증, 제한과 다음 연구

Native target score slice와 matched outward/stationary/inward diagnostics, H0/H1/H2 witnesses, posterior target patch decomposition 및 고정 allocator 진단을 저장했다. H1은 이미 소유된 객체를 생성 단계에서 제거한다. H2는 추가로 target-center 객체만 사용하고, 두 대조에서 PA20–80° search output을 점검했다. H1/H2는 authoritative tracking에 반영하지 않았다. 제거 후 다른 대표가 남는 결과는 reservation과 실제 support 부족을 구분하는 단서이나, 이 좁은 diagnostics가 모든 독립 membership 조합을 열거했다는 뜻은 아니다.

다음 연구의 우선순위는 **reserved witness를 빼고 birth 후보를 다시 생성하는 실험**과 **frozen eligibility/S2의 별도 비교**다. Pair 042처럼 raw evidence가 있는데 기존 line의 S2가 탈락하는 경우는 adaptive comparison의 대상으로 둔다. Static 완화, residual 할당 및 raw-evidence tracker 변경을 결합하면 원인을 분리하기 어렵다. 이번에는 어느 것도 primary로 수정하지 않았다.

- 고정 O0 fit 및 D34 C2 decisions/online/pending/delayed를 세 날짜 전부 재현했다. 선택 5개 mode × 3일 × prefix/future timestamp·evidence mutation/resume의 **45건**이 정확히 일치했다. Gaussian fit은 current observation만 받고 selected deterministic refit 15건에서 자료·파라미터·J를 확인했다. Fit 전용 all-row mutated future replay와 full factorial C2 tracking은 수행하지 않았다.
- 회귀 **157개 통과**. 기존 Numba Python reference 경고 1개가 남았다. Independent prefix에서 science를 다시 비교했고 replay의 delayed mapping도 맞았다. Diagnostics와 renderer는 저장된 scientific arrays를 읽고 별도 출력을 생성한다.
- 전체 fitting(13 mode + focus full-K)은 날짜별 67.5/90.8/114.9초 및 peak RSS 490/779/775 MiB였다. 선택 C2 비교와 causal replay는 47.9/105.6/176.9초, peak 741/1,085/1,459 MiB다. 대표 λ=.01 solver 포함 update median은 O1 약 90/52/56 ms, O2 66/47/68 ms, O3 124/54/60 ms다. O0의 일반 frame은 archive lookup이므로 그 latency와 optimizer benchmark를 직접 비교하지 않았다. 렌더는 137/76/78초였다. Annual pipeline throughput은 검증하지 않았다.
- 날짜별 5개와 20101212 추가 3개를 합쳐 GIF 18개와 대응 PNG ZIP을 생성했다. 각 sequence는 33/43/43개 target-day frame만 포함하고 20240510의 QC-excluded 12개를 유지했다. UTC/Pair 순서, GIF frame count, ZIP CRC 및 PNG 원본 bytes를 확인했다. Visualization은 signed north-up RD, 실제 Q/CPA/σ 및 common evidence scale을 사용했다. 상세 H1/H2/patch/optimizer 비교는 CSV/NPZ가 기준이며 Animations의 일부 panel은 대표 후보만 표시한다.

## 재현 및 WSL 검토

결과 root는 /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d35_overlap_regularized_gaussian/v01 이다. 날짜별 fitting/search.jsonl.gz에 실제 K history, fit_summary.csv 및 overlap.csv에 분해, tracking에 mode별 online/pending/delayed ownership이 있다. 20101212/missed_cme_audit/의 stage audit는 Pair 030–050의 분기와 artefact 근거를 담는다. H0 후보/증인과 H1/H2 counterfactual, model-mass 탈락표, native target score volume, original patch score 분해가 분리되어 있다. 모든 경로에서 새 실행 ID를 사용한다.

```bash
cd /home/aababc/stereo_cor2_ret
PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
export PYTHONPATH="$PWD:/home/aababc/stereo_cor2_clean"
export OPENBLAS_NUM_THREADS=1 NUMBA_CACHE_DIR=/tmp/ret-d31-numba MPLCONFIGDIR=/tmp/ret-d29-mpl MPLBACKEND=Agg
RUN=repro01
P="$PWD/experiments/ret_tracking/results/ret_d35_overlap_regularized_gaussian/$RUN"
D34="$PWD/experiments/ret_tracking/results/ret_d34_ridge_competition/v01"
(cd "$D34" && sha256sum -c --quiet artifacts.sha256)
"$PY" -m experiments.ret_tracking.d35_audit --run-id "$RUN"
"$PY" -m experiments.ret_tracking.d35_synthetic --run-id "$RUN"
for day in 20101212 20240503 20240510; do
  "$PY" -m experiments.ret_tracking.run_d35 fit --run-id "$RUN" --date "$day"
  "$PY" -m experiments.ret_tracking.run_d35 track --run-id "$RUN" --date "$day"
  "$PY" -m experiments.ret_tracking.d35_review --run-id "$RUN" --date "$day"
done
"$PY" -m experiments.ret_tracking.d35_summary summary --run-id "$RUN"
"$PY" -m experiments.ret_tracking.d35_summary extras --run-id "$RUN"
"$PY" -m pytest -q tests/test_d{22_online_evidence,23_static_ablation,24_polarity_fusion,25_causal_gaussian,26_angular,27_volume,28_velocity,29_gaussian,30_ridge,31_global,32_initial,33_model,34_competition,35_overlap}.py tests/test_ret_{pa_time_count,pa_time_overlap,pa_time_loss,pa_time_model,minimal_fuzzy,track_output,region_relationships,velocity_affinity,direct_fuzzy,fuzzy_connectivity,local_motion,region_connectivity}.py tests/test_d{10_motion_masks,9_outward_ridges,8_evidence_volume,7_sequential_gaussian,6h_height_gaussian,6_angular_tracker,5_angular_profile_fitting}.py | tee "$P/regression_after.log"
"$PY" -m experiments.ret_tracking.d35_summary seal --run-id "$RUN"
(cd "$P" && sha256sum -c --quiet artifacts.sha256)
```

```bash
P=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d35_overlap_regularized_gaussian/v01
open_wsl() { explorer.exe "$(wslpath -w "$1")"; }
for day in 20101212 20240503 20240510; do
  for topic in gaussian_fitting gaussian_spatial gaussian_rd overlap ownership; do
    open_wsl "$P/$day/animations/$topic/tracking.gif"
    open_wsl "$P/$day/animations/$topic/tracking.zip"
  done
  open_wsl "$P/$day/figures/penalty_sensitivity.png"
done
for topic in missed_cme_audit independent_ridge_audit upper_left_comparison; do
  open_wsl "$P/20101212/animations/$topic/tracking.gif"
  open_wsl "$P/20101212/animations/$topic/tracking.zip"
done
for pair in 036 037 042 043; do
  open_wsl "$P/20101212/figures/Pair${pair}_dashboard.png"
  open_wsl "$P/20101212/figures/Pair${pair}_local.png"
done
open_wsl "$P/20101212/figures/Pair037_gaussians.png"
open_wsl "$P/20101212/figures/target_timeline.png"
open_wsl "$P/20101212/missed_cme_audit/target_native_search.png"
open_wsl "$P/20101212/missed_cme_audit/onset_contact_sheet.png"
open_wsl "$P/20101212/missed_cme_audit/upper_left_stage_audit.csv"
```
