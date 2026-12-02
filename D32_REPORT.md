# RET-D32 | Initial Observation Evidence Preservation After Temporal History Reset

## 결과

**2010-12-12 Pair 033의 초기 RD 신호를 보존하면 기존 M4가 약 30분 일찍 확인할 수 있었다.** B1과 B2에서 Pair 033은 두 개의 Gaussian과 45개 pending diagnostic P04를 만들었고, 최초 online scientific P04는 Pair 035에 배정됐다. B0/M4의 최초 확인은 Pair 036이었다. B1/B2의 Pair 035 확인 궤적은 Pairs 033·034·035를 지지 관측으로 사용했고 격자 속도는 460 km/s였다. Pair 033 단독으로는 속도를 식별할 수 없다.

**B2 + F3-100 + M4**를 초기 신호 보존의 잠정 연구 비교점으로 둔다. 이 사례에서 B1과 같은 latency 및 patch 결과를 얻고 초기 evidence mass는 약 절반이다. 실제 초기 후보 중 어느 것이 물리 CME인지 독립적으로 확인되지 않았고, normalized ridge score는 일정한 scale 변경에 대체로 둔감하다. B2가 일반적으로 false confirmation을 줄인다는 근거는 부족하다. B0를 precision 기준 대조로 유지한다.

## 보존 및 고정 입력

작업 경로는 /home/aababc/stereo_cor2_ret, branch는 experiment/ret이다. 시작 HEAD와 ret-d30-verified는 bdbcd43109c2c39178d03c98387444e74fc8c386였다. D31 v01 artifact 841개와 source hash, 기존 causal check 54건, regression 130개를 검증했다. D31은 로컬 commit 27d2fb7bb14d14880ba0be977ce9802b1279c6cc와 annotated tag ret-d31-verified로 보존했다. Protected main은 91dc8df242f4e88c6c114acc287bc9d399324477이며 canonical renderer hash를 확인했다. D32 변경은 비커밋 상태이며 원격 push는 수행하지 않았다.

D22/D23 positive ST0와 D24 F0의 원본 D7 RD 선택, Science/Beacon 구분, global Z-score, mask-normalized spreading, polar interpolation, 6시간 history와 τ=3 h, original effective support, 20–2000 km/s grid, Maximum Static, QC, P04 footprint를 유지했다. D4는 기존 P04 detection 이름이며 RD 간격을 보완하기 위한 D4 입력은 사용하지 않았다.

## 원인 및 archive 교차검증

RET temporal segment는 D23 runner의 get_trailing_window_indices와 split_contiguous_segments를 재사용해 causal prefix에서 구했다. 연속 RD 시각 간격이 75분을 **초과**하면 reset이다. QC-excluded observation이 finite RET history에 남을 수 있다는 원래 정책을 유지했다. 2024-05-10 Pairs 099–110은 제외 표시되지만 새로운 RET segment가 아니다. Tracker QC reset, RET cutoff, 목표일 경계와 voxel별 낮은 support를 구분했다. 11개 eligible segment start는 모두 history 길이가 1이었다. QC-excluded frame으로 시작하는 segment의 첫 publication이 scoring start와 다르면 현재 archive runner는 명시적으로 중단한다. 세 날짜에는 해당 사례가 없었다.

Frozen manifest 60개와 Dual/RET manifest 63개의 이전 및 현재 FITS UTC를 nanosecond 단위로 교차검증했다. Dual Pair 033은 frozen Pair 030이다. Dual Pair 032의 current UTC에서 033까지 270.000017분이 지났지만, Pair 033의 두 FITS 간격 자체는 30분이었다. Pair 032는 Beacon D7, 033–036은 Science D7였다.

| Dual/Frozen Pair | 이전 FITS UTC | 현재 FITS UTC |
|---|---|---|
| 032/029 | 00:24:24.018 | 00:54:24.005 |
| 033/030 | 04:54:24.006 | 05:24:24.006 |
| 034/031 | 05:24:24.006 | 05:54:24.018 |
| 035/032 | 05:54:24.018 | 06:24:24.004 |
| 036/033 | 06:24:24.004 | 06:54:24.009 |

Pair 033의 archived winner map에서 outward와 Maximum Static은 각각 합 10,258.3125, peak 17.90104였다. Effective와 trajectory support는 1이었다. 두 가설이 한 관측에서 거의 같아 float32 수치 잔차만 남았다.

| D23 | Positive mass | PA Sum peak | Evidence peak |
|---|---:|---:|---:|
| S0-P | 0.00013758996 | 0.00000397209119 | 0.0000011844859 |
| S1-P | 10,258.3125 | 174.59592269 | 17.90104 |
| S2-P | 0.00052659557 | 0.0000104708597 | 0.0000038146973 |
| S3-P | 5,129.1562 | 87.29796159 | 8.95052 |

## 실행 계약

B0는 모든 관측의 D23 S0-P / D24 F0다. B1/B2는 첫 eligible 관측만 각각 S1-P/S3-P archive에서 선택한다. 각 archive는 velocity별로 outward − λ Maximum Static을 계산하고 argmax와 positive clipping까지 수행한 원래 결과다. B0/B1/B2의 첫 관측 λ는 1/0/0.5이고 이후에는 모두 1이다. Epoch validity, UTC, pair, radial calibration 및 channels의 일치를 검사했다. Projection은 원래 유효 mask에서 PA Sum을 다시 계산했다. 초기 winner velocity는 temporally unidentifiable로 기록했다.

미래 D1-F1 계산은 original positive polar history를 읽고 publication evidence를 다시 투입하지 않는다. 20101212 / 20240503 / 20240510에서 **7 / 2 / 2개**, 총 11개 관측만 B1 및 B2에서 바뀌었다. 나머지 328개는 bitwise 동일했다. D29 F3의 nonnegative B, normalized SSE, α=.01, A2, K8, L-BFGS-B와 background-aware O2를 재사용했다. Cutoff 100·200에서 두 policy로 44개의 고유 초기 fit을 수행했고 반복 fit이 정확히 일치했다. 비초기 Gaussian 파라미터와 qualification은 D29 row 그대로다.

Track M3/M4의 native grid, σ18° angular kernel, support, continuation, conflict, expiry 및 confirmation을 유지했다. 초기 Gaussian은 한 timestamp의 appearance evidence로 pending이며 그때 online confirmed assignment가 생기지 않았다. 기존 3개의 서로 다른 관측과 outward line이 확인에 필요하다. Q 전체를 ownership에 사용했다. B0의 D31 scientific/pending/delayed array와 decision/ID가 두 cutoff에서 정확히 일치했다. M0 실측 재생은 수행하지 않았다.

## Pair 033–036 결과

| Policy | Pair 033 CPA / σ / owned mass | Background B | Pending / scientific P04 |
|---|---|---:|---|
| B0 | K0 | 3.82e−7 | 0 / 0 |
| B1 | 108.04° / 18.09° / 7,440.31, 39.30° / 9.02° / 1,012.24 | 4.011 | 45 / 0 |
| B2 | 108.04° / 18.09° / 3,720.12, 39.30° / 9.02° / 506.09 | 2.006 | 45 / 0 |

PA108° 주 후보와 낮은 PA의 별도 후보가 함께 복원됐다. M4 delayed history에서는 Pair 033의 45개 진단 patch 중 35개가 확인 궤적에 연결됐다.

| Dual Pair | D4 P04 | B0/M4 pending / scientific | B1·B2/M4 pending / scientific |
|---|---:|---|---|
| 032 | 0 | 0 / 0 | 0 / 0 |
| 033 | 45 | 0 / 0 | 45 / 0 |
| 034 | 95 | 74 / 0 | 74 / 0 |
| 035 | 147 | 123 / 0 | 0 / 123 |
| 036 | 175 | 0 / 139 | 0 / 139 |

B1/B2의 M4 Pair 034에서 033·034가 공통 궤적을 지지했다. Pair 035에서 ID 3으로 확인했고 Pair 036에도 같은 ID와 reference outer 101/102, trailing 34/34, lower PA 4/35, isolated 0/3을 유지했다. B0/M4는 Pair 036에서 ID 4로 시작했고 reference coverage는 같았다. ID 번호는 각각의 실행 안에서 비교한다.

첫 강한 RD(05:24:24.006)부터 M4 확인까지 B0 90분, B1/B2 60분이었다. 최초 accepted Gaussian부터는 모두 약 60분이었다. 관측 수 조건은 같았다. F3-200에서도 Pair 035 확인은 유지됐다. M3는 B1/B2로 Pair 035를 확인했지만 Pair 036을 online에서 놓쳤고 Pair 038에서 초기 후보를 이용한 별도 궤적을 확인했다. 이를 더 나은 주 CME continuity로 판정하지 않았다.

## 전체 경계와 downstream 영향

아래 셀은 **positive mass / Gaussian 수 / pending P04**이고 cutoff 100, M4 기준이다. 첫 관측의 confirmed P04는 전 행 0이었다. B0 positive mass는 모두 0.0003 이하여서 아래 표에서 ~0으로 표시했다. Gaussian-owned mass와 cutoff 200 결과는 segment_boundary_comparison.csv에 있다.

| 날짜 / Pair | 이전 RD와 간격(분) | B0 | B1 | B2 | 초기 witness를 포함한 후속 M4 확인 Pair |
|---|---:|---|---|---|---|
| 20101212 / 001 | 초기화 | ~0 / 0 / 0 | 4,552.34 / 4 / 0 | 2,276.17 / 2 / 0 | 없음 |
| 20101212 / 002 | 180 | ~0 / 0 / 0 | 11,685.94 / 3 / 0 | 5,842.97 / 3 / 0 | 없음 |
| 20101212 / 003 | 120 | ~0 / 0 / 0 | 9,924.21 / 0 / 0 | 4,962.10 / 0 / 0 | 없음 |
| 20101212 / 013 | 150 | ~0 / 0 / 0 | 13,786.12 / 1 / 0 | 6,893.06 / 1 / 0 | 없음 |
| 20101212 / 018 | 180 | ~0 / 0 / 0 | 11,306.27 / 2 / 0 | 5,653.13 / 2 / 0 | 020 |
| 20101212 / 033 | 270 | ~0 / 0 / 0 | 10,258.31 / 2 / 45 | 5,129.16 / 2 / 45 | 035 |
| 20101212 / 053 | 240 | ~0 / 0 / 0 | 11,579.84 / 1 / 53 | 5,789.92 / 1 / 53 | 055 |
| 20240503 / 001 | 초기화 | ~0 / 0 / 0 | 2,208.60 / 3 / 0 | 1,104.30 / 3 / 0 | 005 |
| 20240503 / 120 | 180 | ~0 / 0 / 0 | 4,079.11 / 4 / 117 | 2,039.56 / 4 / 113 | 없음 |
| 20240510 / 001 | 초기화 | ~0 / 0 / 0 | 3,167.11 / 2 / 0 | 1,583.55 / 2 / 0 | 008 |
| 20240510 / 120 | 180 | ~0 / 0 / 0 | 13,579.35 / 3 / 231 | 6,789.68 / 3 / 232 | 122·123·126 |

2010-12-12 Pair 052→053은 원래 segment 6을 여는 240분의 reset이었다. M4는 cutoff 100에서 053·054·055로 380 km/s의 궤적을 확인했고 cutoff 200에서는 053·055·056으로 하루 내 확인이 한 관측 늦었다. 2024-05-03 Pair 120에서는 pending만 늘었고 확인된 과학 mask는 그대로였다. 2024-05-10 Pair 120은 여러 후속 확인의 witness였지만 물리 CME 수라 볼 수 없다. 동일 정책의 효과가 모든 경계에서 같지는 않았다.

| 날짜 | M4-100 B0 / B1 / B2 birth | B0 / B1 / B2 confirmed P04 | B0 / B1 / B2 delayed P04 |
|---|---|---|---|
| 20101212 | 5 / 5 / 5 | 1,819 / 1,841 / 1,841 | 2,283 / 2,371 / 2,371 |
| 20240503 | 6 / 6 / 6 | 1,966 / 1,966 / 1,966 | 2,738 / 2,738 / 2,738 |
| 20240510 | 8 / 8 / 8 | 2,577 / 2,651 / 2,651 | 3,533 / 3,781 / 3,782 |

B1/B2로 20101212의 scientific patch-frame support는 202개가 추가됐고 180개가 빠졌다. 20240510에서는 197개 추가와 123개 소실이었다. 이는 논리 occupancy 기준이며 mode마다 Track ID 번호가 달라질 수 있다. 당시 pending을 훗날 복구한 delayed mask는 과거 online output을 변경하지 않는다. 별도의 pending expiry table은 만들지 않았다. 새 track 판단에는 기존 D31 expiry 및 conflict만 사용했고 원 로그에 expired ID가 기록된다.

## Synthetic 검증

14개 synthetic RD를 생성해 mask-normalized Gaussian smoothing(σ1 px), global Z-score, 원래 positive-only/spreading/polar sampling 및 unchanged D1-F1 ablation, F3-100, M3/M4를 실행했다. Synthetic의 RD는 생성한 2D 차분 영상부터 시작한다. 원시 FITS 입력 선택이나 RD 생성 자체는 이 synthetic에 포함하지 않았다. Truth footprint는 fitting에 쓰지 않았고 posterior overlap 15%로 평가 라벨을 붙였다. Outward/weak, stationary 및 slow streamer, transient, initial noise, mixed, inward, separated events, partial initial/established validity, background, ongoing gap 및 gain-discontinuity를 포함했다.

| 경로 | 정책 | Truth 확인 / 전체 | Wrong track | Merge | Fragment 초과 |
|---|---|---:|---:|---:|---:|
| 실제 RET 계산, 각 M3/M4 | B0 | 9 / 9 | 0 | 0 | 1 |
| 실제 RET 계산, 각 M3/M4 | B1 | 9 / 9 | 0 | 0 | 1 |
| 실제 RET 계산, 각 M3/M4 | B2 | 9 / 9 | 0 | 0 | 1 |
| Ideal Q, 각 M3/M4 | B0 | 2 / 2 | 1 | 0 | 0 |
| Ideal Q, 각 M3/M4 | B1 | 2 / 2 | 1 | 0 | 0 |
| Ideal Q, 각 M3/M4 | B2 | 2 / 2 | 1 | 0 | 0 |

RET를 거친 8개 moving 시나리오에서 M4의 첫 확정은 B0 frame index 3, B1/B2 index 2였다. 최초 RD 이후 90분에서 60분으로 단축됐다. 해당 fixture의 stationary, slowly varying streamer, transient, noise 및 inward 초기 appearance는 후보를 만들 수 있었지만 이후 confirmed false track 수는 0이었다. B1/B2 간 precision 우위는 관측되지 않았다. Ideal stationary Q가 여러 프레임에서 계속 공급되면 B0/B1/B2와 M3/M4 모두 기존 D31의 느린 20 km/s outward alias를 확인했다. 단일 frame transient는 한 번도 확인되지 않았다. 이 반례와 onset gain/ongoing-gap의 identity 축약 가능성을 실제 운영에 일반화해서는 안 된다.

## Pending 시각화 감사

D31 G1/M4 저장 배열에서 Pairs 034/035는 detected 95/147개, accepted Gaussian 각각 1개, pending 74/123개, confirmed 0/0개, unassigned 21/24개였다. Pair 036은 detected 175개 중 confirmed 139개, pending 0개, unassigned 36개였다. D31 pending count가 D29의 해당 실험에서 관측한 74/123과 같으므로 034–035의 가독성 문제를 누락이나 잘못된 ID 매핑으로 설명할 수 없다. 기존 0.24 opacity, outline 부재 및 signed RD 위 합성 색이 가독성을 제한했다. 미배정 patch에는 residual 경쟁과 유효 footprint가 계속 적용된다.

D32 화면은 동일 signed north-up RD와 projected Q contour를 사용한다. Pending fill은 0.40, confirmed는 0.55이며 pending에 얇은 4×4 outline을 추가했다. Pending contour는 dashed, confirmed는 solid이며 현재 P-ID와 증인 수를 표시한다. 기존 D31 coloring을 적용하므로 confirmation 전후의 hue를 항상 유지하지는 않는다. 현재 상태에서만 색을 계산했다. Pending diagnostic layer는 confirmed science mask와 교집합이 없으며 opacity on/off test에서 source array가 그대로 유지됐다. 동일 날짜 scale로 B0–B2 evidence map을 그리고 별도 log 정적 그림을 제공한다.

## 비용 및 검증

| 날짜 | 전체 비교·재생 s / peak MiB | Boundary scan s | Archive splice와 I/O s | Refit 및 exact 반복 s | B2/M4-100 association median/max ms | Allocation median/max ms | 렌더 s |
|---|---|---:|---:|---:|---|---|---:|
| 20101212 | 59.9 / 807 | .0009 | .51 | 4.60 | 42.8/211.6 | .81/3.94 | 93.4 |
| 20240503 | 128.2 / 1259 | .0121 | 3.09 | 2.43 | 39.6/215.5 | 1.06/4.86 | 97.9 |
| 20240510 | 212.8 / 1283 | .0047 | 3.08 | 1.17 | 68.5/382.5 | .81/4.21 | 97.4 |

Allocation timing에는 scientific 및 pending P04가 같이 포함된다. 전체 실행의 peak는 archive/추적/변조 replay를 포함하며 연간 pipeline 성능을 나타내지 않는다.

- 구현 전 130개, 구현 후 **137개 regression** 통과. Numba typed dictionary의 기존 Python reference 경고가 한 건 남았다. 기존 fixed tracker의 ideal stationary false confirmation도 회귀로 기록했다.
- cutoff 100에서 세 날짜 × 3정책 × 2 tracker × 3검사, **54개** causal check가 exact였다. Prefix truncation, 미래 evidence·timestamp 변조 및 checkpoint suffix replay에서 결정/ID/online ownership을 비교했다. Suffix의 delayed history도 같았다. Repeat independent initial fit과 각 원본 row의 parity를 별도로 검증했다.
- 12개 GIF와 대응 PNG ZIP을 검증했다. 각 주제의 날짜별 target frames는 33/43/43개다. 20240510 QC 제외 12개를 포함했고 off-date warm-up은 영상에서 제외했다. UTC, 파일 순서, Pair 번호, GIF frame count, ZIP CRC 및 원본 PNG byte equality를 확인했다.

## 재현 및 WSL 명령

결과 경로는 /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d32_initial_evidence_preservation/v01/ 이다. method_summary.csv, segment_boundary_comparison.csv, noninitial_parity.csv, gaussian_parameters.csv 및 날짜별 occupancy와 decision log가 위 비교의 근거다. Science/pending/delayed는 ownership.npz의 별도 key다. 새 실행 ID를 사용한다.

```bash
cd /home/aababc/stereo_cor2_ret
PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
export PYTHONPATH="$PWD:/home/aababc/stereo_cor2_clean"
export OPENBLAS_NUM_THREADS=1 NUMBA_CACHE_DIR=/tmp/ret-d31-numba MPLCONFIGDIR=/tmp/ret-d29-mpl MPLBACKEND=Agg
RUN=repro01
P="$PWD/experiments/ret_tracking/results/ret_d32_initial_evidence_preservation/$RUN"
D31="$PWD/experiments/ret_tracking/results/ret_d31_global_3d_ridge_tracking/v01"
(cd "$D31" && sha256sum -c --quiet artifacts.sha256)
for day in 20101212 20240503 20240510; do
  "$PY" -m experiments.ret_tracking.run_d32 --run-id "$RUN" --date "$day"
  "$PY" -m experiments.ret_tracking.d32_review --run-id "$RUN" --date "$day"
done
"$PY" -m experiments.ret_tracking.d32_synthetic --run-id "$RUN"
"$PY" -m experiments.ret_tracking.d32_summary summary --run-id "$RUN"
"$PY" -m pytest -q tests/test_d{22_online_evidence,23_static_ablation,24_polarity_fusion,25_causal_gaussian,26_angular,27_volume,28_velocity,29_gaussian,30_ridge,31_global,32_initial}.py tests/test_ret_{pa_time_count,pa_time_overlap,pa_time_loss,pa_time_model,minimal_fuzzy,track_output,region_relationships,velocity_affinity,direct_fuzzy,fuzzy_connectivity,local_motion,region_connectivity}.py tests/test_d{10_motion_masks,9_outward_ridges,8_evidence_volume,7_sequential_gaussian,6h_height_gaussian,6_angular_tracker,5_angular_profile_fitting}.py | tee "$P/regression_after.log"
"$PY" -m experiments.ret_tracking.d32_summary seal --run-id "$RUN"
(cd "$P" && sha256sum -c --quiet artifacts.sha256)
```

```bash
P=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d32_initial_evidence_preservation/v01
open_wsl() { explorer.exe "$(wslpath -w "$1")"; }
for day in 20101212 20240503 20240510; do
  for topic in initial_evidence gaussian_rd ownership ridge_tracking; do
    open_wsl "$P/$day/animations/$topic/tracking.gif"
    open_wsl "$P/$day/animations/$topic/tracking.zip"
  done
  open_wsl "$P/$day/figures"
done
for pair in 032 033 034 035 036 052 053; do
  open_wsl "$P/20101212/figures/Pair${pair}_audit.png"
  open_wsl "$P/20101212/figures/Pair${pair}_log.png"
done
open_wsl "$P/20240503/figures/Pair120_audit.png"
open_wsl "$P/20240510/figures/Pair120_audit.png"
```
