# RET-D31 | Global 3D Motion Ridge Discovery

## 연구 결론

**Global ridge-first discovery는 일부 실제 Gaussian의 연결을 복구했지만, 더 많은 patch와 ID를 유지한다고 해서 물리 CME 추적이 개선되지는 않았다.** 2024-05-10의 강한 성분은 M4에서 Pair 113에 확인되고 114까지 이어졌다. Group-first M2도 같은 결과를 냈으므로 이 복구를 global 탐색만의 효과로 볼 수 없다. 2010-12-12에서 M4는 Pair 36의 ID를 37–38에도 유지했지만, 그 두 프레임의 reference outer/trailing patch는 같은 ID에 유지되지 않았다. 2024-05-03에서는 G0/M4가 잡음처럼 보인 broad Gaussian까지 확인된 ID에 연결했다.

후속 precision 연구에는 **G1/M3, 3 UTC**를 보수적인 ridge-first 비교점으로 남긴다. M4는 radial support 완화에 따른 회복과 과연결을 점검하는 ablation이다. M0와 M2도 함께 비교할 가치가 있다. M3 자체가 주요 실제 사례를 놓치고 ideal synthetic에서 false confirmation을 추가했으므로 운영 설정 선정은 보류한다.

## 보존과 데이터

- 시작 HEAD 및 `ret-d29-verified`는 `4d5824b90cc11b0d38de37090371f3005c9bb189`. D29·D30 보고서를 확인했다. Completed D30 **v02** manifest 393개, source hash, 기존 causality 27건, regression 125개를 검증했다. D31 시작 시 기존 D31 소스 및 결과는 없었다.
- D30 소스, config, report, manifest를 `bdbcd43109c2c39178d03c98387444e74fc8c386`에 보존했고 annotated tag `ret-d30-verified`를 생성했다. Protected main HEAD는 `91dc8df242f4e88c6c114acc287bc9d399324477`. 기존 canonical renderer hash를 검증했다. D31 변경은 커밋하지 않았고 원격 push는 수행하지 않았다.
- D24 F0/D23 S0-P positive RET, 원래 Z-score 및 polar interpolation, 6시간 RET window, τ=3 h, matched maximum-static, velocity/QC/P04와 D29 O2를 그대로 사용했다. G0는 F1-100, G1은 F3-100, G2는 F3-200이다. 63/138/138개 관측 전체를 처리했다. 유효 목표일 집계 분모는 33/43/31개이며, 시각화는 20240510 QC 제외 12개까지 포함한다.
- 실제 Gaussian은 refit 없이 D29의 저장 파라미터와 keep mask로 복원했다. Q는 관측 RET 필드와 원래 PA weight의 곱이다. Track이 확인된 경우 Gaussian 하나의 전체 Q를 P04 경쟁에 사용한다. 대표 line의 corridor는 시간 연결을 평가한다.

## 알고리즘과 계산

| 방법 | 후보 discovery | local support |
|---|---|---|
| M0 | 보존된 D30 T4 group-first | 현재/이전 CPA, 현재 Gaussian σ, S0, ±1 bin |
| M1 | 기존 group 후보 내의 full PA | 현재 Gaussian σ, S0, ±1 bin |
| M2 | M1과 같은 group 후보 | S2, ±2 bin |
| M3 | Native global ridge-first | 고정 원형 angular kernel σ18°, S0, ±1 bin |
| M4 | M3와 동일한 native grid 및 identity 규칙 | 고정 σ18°, S2, ±2 bin |

M1/M2는 D30 shape overlap .25, pending/confirmed group, exclusive claims, continuation witness count, 75분 정책을 유지한다. M1은 D30의 각도 후보만 확대하는 목적의 구현이다. 공유 native kernel을 사용하면서 stationary/inward 비교를 anchor별로 수행하고 angular gate 미달 witness를 먼저 제외하는 차이가 있다. 따라서 M0→M1 차이를 각도 변화만의 엄밀한 인과 효과로 해석할 수 없다.

Global 선은 $\theta_t=\theta_0$, $r_t=r_{ref}+v(t-t_{ref})$다. Native 360 PA × 101 radial × 100 outward velocity(20–2000 km/s, 20 km/s 간격)에 대해 모든 current-supported anchor를 Numba에서 평가한다. 실제 elapsed UTC와 solar calibration을 사용한다. 0 및 음의 속도도 같은 anchor에서 계산한다. 각 Gaussian의 native PA 증거에 원형 angular kernel을 적용하므로 angular axis가 최종 score에 남는다. 현재 UTC의 적격 object 지원이 전혀 없는 anchor는 현재 객체를 발표할 수 없으므로 생략한다. Velocity/PA coarse grid나 top-N search cap은 쓰지 않았다.

- S0는 angular-weighted corridor evidence의 nominal-bin 평균을 전체 object mass로 나눈 무차원 값이다. S1은 같은 corridor의 합을 전체 mass로 나눈다. 고정 폭에서 score 순서는 같고 .025 하한을 합에 적용하면 넓은 corridor가 유리해진다.
- S2는 동일한 corridor 평균을 angular-conditioned radial profile 총 mass로 나눈다. 해당 angular region이 원래 object mass의 10% 이상이고 S2가 .025 이상이어야 한다. 별도 absolute full-object fraction을 저장한다. S3은 S2와 같은 적격성을 쓰고, 지지 관측별 score 중 최솟값을 tie ranking에 사용했다. S1/S3은 ideal sensitivity에서만 비교했다.
- 늦은 관측에서 계산한 하나의 align line에 각 증인의 evidence를 샘플링한다. Valid interpolation을 요구하고 invalid/out-of-FOV 지점은 nominal 분모에서 빼지 않는다. 일부 PA에서 지지가 있는 경우 angular kernel로 합산한 radial support가 유효하다. Native radial bin은 기존 geometry의 1.005 px 단위 (22.0–122.5 px)이며 날짜별 R☉ calibration을 사용한다. Corridor 폭 비교는 0·1·2·4·8 bin이다.
- 모든 적격 Gaussian을 trajectory에서 검사하고, 각 시점의 최고 적격 점수를 갖는 객체 하나를 witness로 사용한다. 하나의 텐서 좌표에서 차점 객체가 만드는 모든 조합을 열거하지는 않는다. 각 PA/radius의 outward line은 가장 강한 stationary/inward 대안보다 지지 UTC 수 또는 동률 score가 높아야 하며 한 bin 이상 이동해야 한다. 같은 객체 집합의 hypotheses를 deduplicate해 대표 점수와 중복 수를 남긴다. 대표 line에 대해 per-object evidence mass, fraction, valid 및 FOV 외 샘플 수를 저장한다.
- Grouping은 지지 UTC 수, score, deterministic tie order로 greedy 선택한다. 객체 및 기존 confirmed ID의 재사용을 제한하며 여러 기존 ID를 공유하거나 ended ID를 포함한 후보는 abstain한다. Exhaustive 최적 grouping은 검증하지 않았다. 구현은 causal window당 Gaussian 128개까지 지원하며 초과 시 명시적으로 중단한다. 탐색 및 선택은 one-Gaussian-one-ID를 보장하지만 여러 Gaussian이 동일 물리 event인지 확인하는 독립 정보는 없다.
- Birth는 3개 서로 다른 UTC, sensitivity는 2·4개다. 이미 확인된 ID의 continuation은 2회 지지와 기존 ID에 속한 증인으로 가능하다. 6시간 causal association history와 75분 confirmed expiry, QC/unavailable reset을 적용한다. 6시간 RET window와 서로 독립인 관측으로 해석할 수 없다. Global pending 표시는 현재 객체와 미확정 hypothesis의 lineage이며, 이전 pending 증거는 6시간 history까지 rediscovery에 쓰인다. Pending ID의 75분 별도 만료와 모든 temporary state를 별도 scientific state table로 완전 구현하지는 않았다.
- Online ownership은 현재 확인부터 기록한다. Delayed history는 그 확인에 쓰인 과거 지지 객체를 복원한다. Pending P04는 원래 sampler를 쓰며 pending에 속하지 않는 성분, confirmed Q, B, unexplained 및 mass-rejected evidence를 residual competitor로 둔다. 과학 격자에서 이미 confirmed인 patch에는 진단 patch를 기록하지 않는다. Pending에 원래 Q 이상의 증거를 재할당하지 않는다.

## 결과

표의 방법 셀은 대상일 **confirmed birth / online confirmed P04 patch-frame**이다. Pending patch는 포함하지 않았다.

| 날짜 | 입력 | 후보 | M0 | M1 | M2 | M3 | M4 |
|---|---|---:|---|---|---|---|---|
| 20101212 | G0 | 88 | 3 / 606 | 4 / 655 | 4 / 1,399 | 5 / 770 | 7 / 2,121 |
| 20101212 | G1 | 69 | 4 / 710 | 4 / 729 | 5 / 1,551 | 6 / 770 | 5 / 1,819 |
| 20101212 | G2 | 60 | 4 / 647 | 4 / 666 | 5 / 1,476 | 6 / 703 | 5 / 1,659 |
| 20240503 | G0 | 84 | 4 / 401 | 4 / 401 | 8 / 1,952 | 7 / 1,180 | 5 / 4,466 |
| 20240503 | G1 | 49 | 5 / 460 | 5 / 460 | 6 / 1,428 | 6 / 858 | 6 / 1,966 |
| 20240503 | G2 | 35 | 4 / 423 | 4 / 423 | 6 / 1,372 | 5 / 770 | 5 / 1,757 |
| 20240510 | G0 | 99 | 3 / 819 | 3 / 819 | 10 / 3,015 | 5 / 1,264 | 7 / 3,831 |
| 20240510 | G1 | 73 | 5 / 878 | 5 / 878 | 9 / 2,202 | 6 / 1,378 | 8 / 2,577 |
| 20240510 | G2 | 71 | 4 / 878 | 4 / 878 | 9 / 2,366 | 6 / 1,322 | 8 / 2,560 |

D30 archived G1 T0/T1/T2-3의 birth / online P04는 날짜순으로 각각 25/2483·23/2483·6/1508, 21/3185·20/3281·6/1275, 19/4452·19/4452·9/2898이었다. 비교에 confirm 조건 없는 즉시 ID 부여 T0/T1이 포함돼 있다.

G1/M4의 delayed P04는 2,283 / 2,738 / 3,533개이며 pending 진단 P04는 840 / 1,271 / 1,569개다. 중복 객체 집합으로 축약된 적격 native 궤적 수는 879,872 / 680,887 / 1,137,088개다. 이 수치는 물리 event 수와 다르다. G1/M4 track latency는 median 약 60분, 각 날짜의 최대 약 300 / 270 / 300분이다. 오래된 witness를 사용한 reconfirmation 및 넓은 history의 영향을 개별 `track_histories.csv`에서 볼 수 있다. G1의 M4-n2 / M4 / M4-n4 birth는 각각 8/5/4, 6/6/6, 8/8/7이다. False association과 실제 event precision은 독립 identity 라벨의 부재로 실측에서 산출할 수 없다.

### D30이 막힌 지점과 D31 ablation

- **2010-12-12 Pair 37.** D30의 기존 ID 3과 component 0/1의 latest angular overlap은 .26490/.89013으로 통과했다. 허용된 두 CPA 중 현재 object의 최대 S0는 각각 .02273/.01931로 .025에 못 미쳐 current-supported line count가 0이었다. Component 2는 angular overlap .01069에서 먼저 탈락했다. Pair 38의 component 0은 angular overlap .98884를 통과했지만 최대 S0 .01539에 불과했다. Component 1은 .00407에서 angular gate로 탈락했다. 이 경우 75분 expiry, stationary/inward 승리, 기존 conflict에 이르기 전에 걸렸다.
- **2010-12-12 main identity와 patch.** M0/M1/M2/M4는 G1 Pair 36의 한 Gaussian에 outer 101/102, trailing 34/34, lower 4/35, isolated 0/3 patch를 유지했다. M4는 34–36을 500 km/s로 확인하고 ID 4를 37에서 520 km/s(4 UTC), 38에서 100 km/s(5 UTC)로 이어갔다. 그러나 37과 38에 reference outer/trailing 분포를 유지하지 못했고 속도도 크게 이동했다. ID 번호 연속으로 main physical identity를 검증할 수 없다. M2의 37 첫 두 객체는 경쟁으로 ambiguous였고 M1에는 회복이 없었다. M3는 Pair 36 K0 publication, 37에서 별도 line을 확인했지만 reference footprint는 회복하지 못했다. G1 M0 대비 M4가 늘린 patch의 물리 소속은 `reference_regions.csv`의 마스크 비교에서 확인해야 한다.
- **2010-12-12 PA213° weak candidate.** Pair 49에서 M3/M4의 best는 48–49에 걸친 380 km/s의 2회 지지였다. 3 UTC 기준에서 확인되지 않았다. 같은 구간 별도 성분의 확인을 weak candidate에 돌리지 않았다.
- **2024-05-03 Pair 112.** G0 broad PA119.99° 후보는 M0에서 2회 지지, M3에서 적격 확인이 없었다. M4는 20 km/s, 7 UTC로 ID 9를 이어 붙였다. G1/M4의 20 km/s 4회 지지는 conflicting/ended identity에 걸려 ambiguous였다. G2는 K0였다. 사용자 시각 분류는 독립 background 라벨이 아니지만 M4/G0가 느린 우연 연결에 민감할 가능성을 보여준다. F3가 이 프레임에서 위험한 객체를 줄인 효과는 확인되며 전체 날짜의 물리 정확도에 대해 F3 우위를 확정할 수 없다.
- **2024-05-10 Pair 113.** D30 latest overlap .91147을 통과했지만 두 CPA에서 current S0가 최대 .02178 또는 .02137로 .025 미만이었다. 이전 두 증인의 후보별 최대는 약 .074/.032였다. M1과 M3는 실패했고 M2와 M4는 111/112/113의 480 km/s를 확인했다. 두 방법은 Pair 114에서 500 km/s로 각각 동일 ID 21과 17을 유지했고 115–116에는 해당 ID를 발표하지 않았다. 따라서 개선은 주로 S2와 넓은 radial support가 결합된 변화와 맞는다. M2의 폭과 normalization 변경을 서로 분리한 실제 추정은 수행하지 않았다.

D30의 모든 후보 overlap과 첫 분기는 `d30_rejections.csv`, 탈락한 CPA의 current/past corridor fractions와 stationary/inward count는 `d30_score_stages.csv`에 있다. 후자는 기존 알고리즘의 허용 두 CPA를 수치 재생한 진단이다.

### Synthetic과 support sensitivity

28개 ideal 시나리오는 D30의 25개 truth control과 trailing strength/폭의 추가 대조군 3개를 포함한다. 이 표에서 wrong은 non-event truth가 포함된 확인 track 수다. 관측 하나의 pending 객체도 저장하며 confirmed birth에는 들어가지 않았다.

| 방법 | 확인 truth / 24 | Wrong | Incorrect merges | ID fragment 초과 |
|---|---:|---:|---:|---:|
| M0 | 23 | 0 | 0 | 1 |
| M1 | 23 | 1 | 0 | 1 |
| M2 | 20 | 1 | 0 | 1 |
| M3 | 23 | 1 | 0 | 1 |
| M4 | 23 | 2 | 0 | 1 |
| M4-n2 | 24 | 5 | 0 | 1 |
| M4-n4 | 20 | 1 | 0 | 0 |

S0의 0/1/2 bins와 S2의 0/1 bins는 각각 23개 확인, wrong 1개였다. ±8 bins에서는 S0/S2 wrong이 2/3으로 증가했다. 추가 S1/S3 비교는 원래 25개 D30 case만 사용했으며 두 방식 모두 21개 중 20개 확인, wrong 3/1개였다. 확인 횟수를 낮추면 out-of-FOV 등 짧은 경우를 살리지만 false confirmation이 늘었다. Synthetic 중복 suppression은 parallel front/trailing을 가진 한 object를 쪼개지 않았다. 동일 PA 두 event의 외형이 이미 한 Gaussian으로 합쳐지는 경우에는 grouping으로 회복할 수 없다.

RET polar-image 경로는 기존 8개 control과 신규 2개 sequence를 unchanged D1-F1 estimator 및 기존 F3-100 fitting으로 처리했다. 기존 control의 raw source truth 9개 중 6개가 fitting/qualification 후 객체에 반영됐고 M0–M4 각각 5개를 확인했다. New broad trailing case는 모든 M0–M4가 확인하며 latency 60분이었다. New distinct-PA sequence의 truth 2개는 F3-100 Gaussian 후보를 만들지 못해 모두 미확인이었다. 이 synthetic은 preprocessed polar image부터 계산하여 raw FITS, RD 및 Z-score의 종단간 fixture는 아니다.

## 계산, 검증, 화면

| 날짜 | M3 median / p95 / max ms | M4 median / p95 / max ms | G1 실험 총 s / peak MiB | 렌더 s |
|---|---|---|---|---:|
| 20101212 | 23/88/2535 | 44/182/212 | 25.7 / 532 | 78.9 |
| 20240503 | 36/102/3039 | 52/227/302 | 44.2 / 677 | 98.1 |
| 20240510 | 48/134/3019 | 84/336/445 | 63.8 / 716 | 100.3 |

표의 per-observation 수치는 multi-configuration replay 안에서 해당 association만 측정했다. M3 max에는 첫 JIT warm-up이 포함된다. M4 sensitivity는 같은 discovery를 재사용할 수 있다. 실용 단일 구성 전용 end-to-end benchmark나 연간 처리 비용으로 볼 수 없다. `runtime_summary.csv`는 reconstruction, association, scientific allocation, diagnostic allocation 각각 median/p95/max를 기록한다. Global 내부 alignment·dedup·grouping을 독립적으로 time하지 않았다.

- M0은 339개 관측 × 3개 G 입력에서 archived D30 T4 객체 상태, ID, online 및 delayed P04 mask parity를 통과했다. M0/M4 prefix, 미래 evidence·UTC 변조, checkpoint resume **54건**이 exact였다. Delayed state의 suffix 결과도 동일했다.
- Synthetic native compact grid compiled/Python 결과가 일치했다. 실제 세 날짜 focus의 M3/M4 full score volume을 재생해 exact 일치를 확인했다. 각 volume의 25–26개 PA에서 독립 벡터 계산으로 모든 101 radial bin 및 100개 outward velocity의 score를 재확인했다. 최대 절대 차는 1.66e−8 미만이었다. Gaussian membership 경쟁의 모든 조합과 별개인 score-grid 검사다.
- 회귀 **130개**가 통과했다. Numba의 Python reference 경로에서 typed dict integer cast 경고 1건이 있었고 compiled/Python 결과는 동일했다. Science mask와 pending mask의 교집합은 0이다. 기존 residual/weight conservation 및 P04 footprint assertion을 모든 방법에 적용했다. Renderer는 NPZ를 읽고 화면 배열 복사본에 색을 적용한다. Patch display priority와 비변경을 테스트했다.
- Canonical signed north-up RD 위에 4×4 P04와 projected Q contour를 그렸다. Confirmed는 saturated color와 solid line, pending은 lighter color와 dashed line, ambiguous는 warning color로 표시한다. 표시 hue는 현재 ID만 사용했다. Pending→confirmed 시 번호가 달라져 hue가 달라질 수 있다. ±σ ray는 angular support 전용 패널이다. Cartesian Q는 기존 bilinear sampler/valid RD/valid polar mask로 변환했다. Contour는 date-shared positive evidence max의 .08/.22/.50 수준이며 confidence region이 아니다.
- D30 retrofit은 archived D30 decisions/D29 Q로 focus만 렌더링하고 확인 mask parity를 점검했다. D30 artifact는 그대로 유지했다. Gaussian RD 비교로 넓은 PA Gaussian 내 실제 radial evidence와 discrete P04 footprint의 불일치를 확인할 수 있다. Q contour가 있더라도 footprint support와 residual 경쟁에 따라 patch는 배정되지 않을 수 있다.
- 날짜별 5개 GIF/PNG ZIP은 각각 33/43/43개 target-day PNG만 포함한다. 20240510 QC 12개를 화면 header에 표시했다. UTC/Pair order, GIF frame count, ZIP CRC 및 byte equality를 검증했다. Focus static과 full search volume을 보존했고 3D panel에는 표시용으로 실제 Q 일부를 sample했다. Retrospective 템플릿을 사용한 layer는 없으며 online frame은 미래 identity를 사용하지 않는다.

## 재현 및 WSL

`v01`은 보존하고 새 run ID를 사용한다. `G*/ownership.npz`에는 online confirmed, delayed event history 및 pending diagnostic array가 별도 key로 저장된다. `focus_objects.csv`, `method_summary.csv`, `track_histories.csv`, `pending_to_confirmed.csv`, `reference_regions.csv`, `native_real_grid_check.csv`와 template별 manifest가 세부 결과를 담는다.

```bash
cd /home/aababc/stereo_cor2_ret
PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
export PYTHONPATH="$PWD:/home/aababc/stereo_cor2_clean"
export OPENBLAS_NUM_THREADS=1 NUMBA_CACHE_DIR=/tmp/ret-d31-numba MPLCONFIGDIR=/tmp/ret-d29-mpl MPLBACKEND=Agg
RUN=repro01
P="$PWD/experiments/ret_tracking/results/ret_d31_global_3d_ridge_tracking/$RUN"
D30="$PWD/experiments/ret_tracking/results/ret_d30_motion_ridge_tracking/v02"
(cd "$D30" && sha256sum -c --quiet artifacts.sha256)
for day in 20101212 20240503 20240510; do
  for g in G0 G1 G2; do
    "$PY" -m experiments.ret_tracking.run_d31 --run-id "$RUN" --date "$day" --input "$g"
  done
  "$PY" -m experiments.ret_tracking.d31_review --run-id "$RUN" --date "$day"
done
"$PY" -m experiments.ret_tracking.d31_synthetic --run-id "$RUN"
"$PY" -m experiments.ret_tracking.d31_diagnostics --run-id "$RUN"
"$PY" -m experiments.ret_tracking.d31_validate --run-id "$RUN"
"$PY" -m experiments.ret_tracking.d31_summary summary --run-id "$RUN"
"$PY" -m pytest -q tests/test_d{22_online_evidence,23_static_ablation,24_polarity_fusion,25_causal_gaussian,26_angular,27_volume,28_velocity,29_gaussian,30_ridge,31_global}.py tests/test_ret_{pa_time_count,pa_time_overlap,pa_time_loss,pa_time_model,minimal_fuzzy,track_output,region_relationships,velocity_affinity,direct_fuzzy,fuzzy_connectivity,local_motion,region_connectivity}.py tests/test_d{10_motion_masks,9_outward_ridges,8_evidence_volume,7_sequential_gaussian,6h_height_gaussian,6_angular_tracker,5_angular_profile_fitting}.py | tee "$P/regression_after.log"
"$PY" -m experiments.ret_tracking.d31_summary seal --run-id "$RUN"
(cd "$P" && sha256sum -c --quiet artifacts.sha256)
```

```bash
P=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d31_global_3d_ridge_tracking/v01
open_wsl() { explorer.exe "$(wslpath -w "$1")"; }
for day in 20101212 20240503 20240510; do
  for topic in ownership gaussian_rd ridge_tracking global_search causal_3d; do
    open_wsl "$P/$day/animations/$topic/tracking.gif"
    open_wsl "$P/$day/animations/$topic/tracking.zip"
  done
  open_wsl "$P/$day/d30_retrofit"
  open_wsl "$P/$day/figures"
done
for item in 20101212:036 20101212:037 20101212:038 20101212:049 20240503:112 20240510:113; do
  day=${item%:*}
  pair=${item#*:}
  open_wsl "$P/$day/animations/gaussian_rd/frames/Pair$pair.png"
  open_wsl "$P/$day/d30_retrofit/Pair$pair.png"
done
open_wsl "$P/20101212/figures/Pair036_velocity_slices.png"
open_wsl "$P/20240503/figures/Pair112_velocity_slices.png"
open_wsl "$P/20240510/figures/Pair113_velocity_slices.png"
```
