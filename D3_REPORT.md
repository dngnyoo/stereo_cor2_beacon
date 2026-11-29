# RET-D3 · Radial evidence normalization

**R1/R2는 몇몇 프레임에서 후행 구조를 더 많이 억제해 외곽의 상대 대비를 높였지만, 기존 R0보다 외곽 CME front의 절대 evidence를 더 잘 보존하지 못했다.** Pair 38–42에서 outer-region P95 중앙값은 R0 4.148, R1 3.175, R2 3.311이었다. Pair 33의 사실상 0인 outward-minus-static score도 회복되지 않았다. 이 결과는 ST0에 radial scale 차이가 남아 있음을 확인하지만, 이를 한 번 나누는 방식만으로 outer-front 약화를 설명하거나 해결할 근거는 주지 않는다.

## 1. ST0 입력 audit

보존 기준은 experiment/ret의 d84c846957c53ceb7212e13c60c832f63616b43e다. 기존 /home/aababc/stereo_cor2_clean/.venv/bin/python 3.12.3을 사용했다.

D1-F1의 입력은 ret_st0_spatiotemporal_evidence/evidence_volumes/{date}_polar_evidence_volume.npz의 volume_ev와 volume_val, 순서 (time, radius, PA)다. 101개 radius bin은 22–122.5 px, PA는 0–359°다.

1. North-up No-MSB 입력은 trim, exposure로 나눔, SEBIP, bias 제거 및 WCS 재투영을 거친 두 DN/s 영상의 차다. 공통 valid 영역과 occulter 배제를 적용한다. Exposure normalization은 annulus별 scale 보정과 다르다. [No-MSB/RD 소스](cme_pipeline/north_up_preprocessing.py)
2. Live loader는 valid-mask-normalized Gaussian smoothing (σ=1 px) 후 프레임 전체 유효 픽셀에서 평균과 표준편차를 계산한다. $\mathcal K_\sigma(X,M)=(G_\sigma*(MX))/(G_\sigma*M)$, $Z=(\mathcal K_1(\mathrm{RD},M)-\mu_t)/\sigma_t$다. 밝은 이벤트는 프레임 전체 $\sigma_t$에 영향을 줄 수 있다. [Loader 소스](cme_pipeline/live_tracking_input.py)
3. ST0는 $Z_+=\max(Z,0)$을 만든다. 상한 clipping이나 log compression은 없다. $\mathcal K_2(Z_+,M)$를 bilinear PA/r sampling하고 validity는 nearest-neighbor로 sampling한다. Invalid bin은 파일에서 0이며 별도 mask로 식별한다. 결과는 **dimensionless z-score-derived evidence**다. [ST0 생성 소스](experiments/ret_tracking/run_st0_spatiotemporal_exploration.py) · [Evidence 연산 소스](experiments/ret_tracking/ret_evidence_engine.py)

기존 global z-score와 mask-normalized smoothing은 적용돼 있지만 **ST0 입력에는 반경별 scale이나 r-power 보정이 없다.** 반경 감쇠와 radial background 차이는 기존 상대량에 남을 수 있다. Calibration 프레임과 첫 target-day 프레임에서 RD로 양수 ST0와 mask를 재구성해 저장 배열과 정확히 대조했다.

## 2. 고정 causal radial calibration

- R0는 저장 ST0를 그대로 쓴다. R1은 calibration에서 각 radius의 유효 양수 ST0 값의 pooled P95를 쓴다.
- R2는 양수 ST0 파일에 없는 signed pre-clip $Z$를 원래 RD에서 복원한다. clipping 이전 $Z$를 같은 σ=2 px mask-normalized kernel과 polar geometry에 통과시켜 $X=\mathcal K_2(Z,M)$를 만들고, 각 radius에서 $1.4826\,\mathrm{median}(|X-\mathrm{median}(X)|)$를 추정한다. Signed smoothing에는 부호 상쇄가 생긴다. 이 방법은 양수 ST0의 MAD와 다른 signed variability proxy다.
- 지원 조건은 pooled 샘플 ≥360개와 scale > float32 epsilon이다. 지원된 양수 scale의 중앙값이 $s_{\rm ref}$이며, $E'_t=E_t\,s_{\rm ref}/s(r)$를 적용한다. 미지원/zero scale은 gain 1이다. 모든 실측 bin이 지원됐다. Gain은 날짜별로 한 번 구하고 PA·시간에 대해 고정했다. Zero와 validity를 보존했다.
- 첫 target observation 전에 확보된 pre-target history를 사용했다. 기존 GLOBAL_ACTIVATION과 SPATIAL_QC 행을 제외하는 규칙을 적용했다. 이 prehistory는 transient-free로 선별한 구간이 아니며, 20240503의 과거 활동도 calibration에 포함될 수 있다.
- 전체 63/138/138 observations에서 R0를 계산했다. R1/R2는 첫 target-day observation부터 적용하고 그 이전은 calibration history로 표기했다. Target-day 계산의 6h window 안에 포함되는 앞선 입력에도 같은 고정 프로파일을 적용한다. 이렇게 하면 calibration 중간 프레임을 자기보다 미래의 자료로 재평가하는 누출을 피할 수 있다. Projection 배열의 pre-target R1/R2 슬롯은 R0 복사본이며 통계·영상에서 R1/R2 결과로 취급하지 않았다.
- 기존 6h window, τ=3 h, 실제 UTC 경과, 0–2,000 km/s grid (20 km/s), radial interpolation, valid support를 유지했다. Outward와 matched-support best-static은 같은 scaled cube를 사용한다. Positive projection은 $P_t=\max_{v>0}\max(D_\mathrm{F1},0)$이다. Outward/static 진단은 각 위치에서 같은 optimal velocity index를 사용하며 signed difference를 따로 저장했다.

| Dataset | Calibration UTC | 수 | R1 gain | R2 gain |
|---|---|---:|---:|---:|
| 20101212 | 2010-12-11 00:54–23:54 | 30 | .158–1.132 | .304–1.251 |
| 20240503 | 2024-05-01 00:53–2024-05-02 23:53 | 95 | .132–1.834 | .241–1.490 |
| 20240510 | 2024-05-08 00:53–2024-05-09 23:53 | 95 | .293–2.149 | .372–1.536 |

## 3. Evidence 결과

### 2010-12-12 외곽 CME front

Reference outer는 저장된 T7/T8 seed radius 평균 ±6 px 및 PA 80–125°, trailing은 같은 PA 범위의 T9 seed ±6 px다. 해당 seed가 있는 프레임에만 구간을 설정했다. Region은 R0–R2 모두에 동일하다. 이 seed는 위치 참조로만 읽었다. RD 자체를 본 별도 확인에서는 PA 85–115°의 Pair 37 r=72–84 px와 Pair 41 r=107–122.5 px를 사용했다. Pair 41의 바깥 arc는 희미하며 Pair 42에는 FOV 경계 censoring이 있다.

| Frame 구간 · 고정 region | R0 P95 | R1 P95 | R2 P95 | R0/R1/R2 최대점 velocity 중앙값 [km/s] |
|---|---:|---:|---:|---|
| 34–37 · outer | 7.369 | 5.150 | 5.402 | 490 / 460 / 500 |
| 38–42 · outer | 4.148 | 3.175 | 3.311 | 500 / 480 / 500 |
| 38–42 · trailing | 4.359 | 2.946 | 3.130 | 260 / 240 / 240 |
| 43–44 · trailing | 2.538 | 1.913 | 1.999 | 240 / 240 / 240 |

표는 각 frame의 지역 P95를 계산한 뒤 시간 중앙값을 낸 것이다. Pair 33의 전체 positive peak는 R0/R1/R2 각각 **1.18×10⁻⁶ / 4.79×10⁻⁷ / 5.58×10⁻⁷**이었다. Outward와 static가 수치 정밀도 수준까지 같아 radial gain이 이 시점의 motion signal을 회복시키지 못했다.

- **절대 외곽 증거는 약해졌다.** Pair 38–42의 outer region에서 frame별 평균 outward/static/difference의 중앙값은 R0 **5.047 / 2.501 / 2.546**, R1 **3.579 / 1.719 / 1.859**, R2 **3.731 / 1.753 / 1.978**이다. 각각 같은 velocity index의 score를 사용했으며 세 열의 시간 중앙값은 별도로 계산했다. 두 가설 모두 약해졌고 최종 positive 차도 줄었다.
- **외곽의 상대 대비는 일부 개선됐다.** Pair 40의 outer/trailing P95 비는 **0.95 → 1.08 / 1.06**으로 바뀌었다. Trailing이 더 많이 약해진 결과다. Pair 42 외곽 P95는 **2.838 → 2.115 / 2.253**, trailing P95는 **3.201 → 2.367 / 2.480**이다. 따라서 늦은 frame에서 외곽 우세가 회복됐다고 볼 수 없다.
- **독립 RD band에서도 감소가 확인됐다.** Pair 37의 P95는 **4.802 → 3.376 / 3.613**, Pair 41은 **2.724 → 2.111 / 2.249**였다. Pair 38–42 outer region의 최대점 반경 중앙값은 **100.39 / 100.39 / 102.40 px**다. Pair 42에서는 **120.49 / 121.50 / 121.50 px**로 FOV 경계에 가깝다. 이 값은 제한된 영역에서 가장 강한 evidence 셀이며 leading-front radius의 독립 관측이 아니다.
- **배경은 위치에 따라 다르게 반응했다.** 고정 background sector PA 190–240°의 frame P95 중앙값은 **0.213 → 0.167 / 0.173**이었다. Outer FOV 전체 PA, r≥116 px의 평균 score 중앙값은 **0.124 → 0.124 / 0.141**로 R2가 증가했다. 외곽 FOV에는 실제 구조와 edge fluctuations가 함께 들어갈 수 있다.

[20101212 전체 지표](experiments/ret_tracking/results/ret_d3_radial_normalization/20101212/metrics.csv) · [별도 RD band 검사](experiments/ret_tracking/results/ret_d3_radial_normalization/20101212/rd_front_checks.csv) · [20101212 지역 시계열](experiments/ret_tracking/results/ret_d3_radial_normalization/20101212/regional_evidence.png)

### 2024 제어, 배경 및 고정 수준 교차

표의 각 값은 target-day에서 frame별 metric의 중앙값이며 R0 / R1 / R2 순서다. 고정 background PA는 20101212 190–240°, 20240503 145–185°, 20240510 250–290°이고, outer FOV는 전 PA의 r≥116 px다.

| Dataset | 공통 영역 | Positive score P95 | Positive score 평균 |
|---|---|---:|---:|
| 20101212 | background | 0.213 / 0.167 / 0.173 | 0.053 / 0.034 / 0.038 |
| 20101212 | outer_fov | 0.444 / 0.421 / 0.435 | 0.124 / 0.124 / 0.141 |
| 20240503 | background | 0.073 / 0.043 / 0.046 | 0.017 / 0.010 / 0.011 |
| 20240503 | outer_fov | 0.058 / 0.083 / 0.078 | 0.014 / 0.021 / 0.020 |
| 20240503 | streamer | 0.127 / 0.079 / 0.083 | 0.025 / 0.014 / 0.016 |
| 20240510 | background | 0.329 / 0.268 / 0.269 | 0.062 / 0.056 / 0.059 |
| 20240510 | outer_fov | 0.185 / 0.271 / 0.231 | 0.041 / 0.065 / 0.055 |
| 20240510 | ne | 0.804 / 0.405 / 0.494 | 0.124 / 0.073 / 0.086 |

20240503의 stationary-streamer control은 PA 105–115° 전체 반경이다. Target-day 이 sector에서 최대 positive peak는 **2.523 / 0.915 / 1.099**였다. 이 sector에는 다른 구조나 이동 신호가 포함될 수 있다. 기존 연구가 streamer 사례로 사용한 Pair 17은 5월 1일의 calibration history에 있어 R0만 표시했다. 이 source frame에 미래 calibration을 적용해 R1/R2의 stationary rejection을 평가하지 않았다.

20240510 NE sector (PA 0–65°)의 evidence 위치와 속도는 아래와 같다. 같은 sector 안 다른 신호와의 경쟁으로 최대점 mode가 바뀔 수 있다.

| Pair | P95 R0/R1/R2 | 최대점 radius [px] | 최대점 velocity [km/s] |
|---|---:|---:|---:|
| 132 | 1.638 / 1.082 / 1.217 | 61.195 / 61.195 / 61.195 | 140 / 140 / 140 |
| 134 | 2.045 / 1.266 / 1.450 | 67.225 / 67.225 / 67.225 | 140 / 140 / 140 |

고정 raw score 1.5 이상인 bin을 counting 진단으로만 사용했다. Isolated bin은 8-neighbor 중 그 수준을 넘은 bin이 없는 셀이다 (circular PA). 이 수는 noise label이 아니고, 검출 단계의 smoothing·peak suppression 또는 새 threshold calibration과도 다르다. 동일 QC와 support 하에서 score 분포의 이동을 보여준다.

| Dataset | ≥1.5 전체 (R0/R1/R2) | Isolated (R0/R1/R2) |
|---|---:|---:|
| 20101212 | 36,940 / 22,275 / 24,703 | 5 / 3 / 2 |
| 20240503 | 8,899 / 1,149 / 2,004 | 2 / 1 / 3 |
| 20240510 | 36,903 / 11,370 / 16,728 | 10 / 4 / 3 |

2024 radial gain 최대는 R1에서 **1.83/2.15배**, R2에서 **1.49/1.54배**였으며 모두 r≈121.50 px다. 20240510에서는 outer-FOV P95가 R1에서 약 47%, R2에서 약 25% 증가했다. Scale의 역수는 edge noise 및 실제 moving structures를 함께 키울 수 있다. Outer-FOV 통계와 isolated-bin 지표는 별도로 보고하며 같은 수치 척도의 증감만으로 noise와 실제 신호를 분리할 수 없다. 원래 detector QC/availability는 관측 표와 영상에 유지했다.

### R0 수치 재현 및 자원

보존 D2-I의 P와 validity를 **339개 전체 관측에서 배열 단위 exact equality**로 확인했다. 20101212 Pair 33–63와 2024의 7개 제어 프레임에서는 저장된 D2-J의 outward Q 및 validity도 일치했다. 계산은 날짜별로 병렬 실행했다. 20240503의 첫 연속 실행이 중단되어 history/early/late로 구간을 나눠 재실행했다. 세 구간의 calibration profile과 관측 manifest가 같은 것을 확인한 뒤 결합했다. 표의 시간은 성공한 구간의 wall time 합계, RSS는 그중 최대값이다. 나머지 날짜는 단일 분석 프로세스의 값이다. 처음 중단된 실행과 렌더링 시간은 제외한다.

| Dataset | R0 일치 수 | R1/R2 적용 시작 Pair | 유효 ST0 범위 | P95/MAD reference scale | Wall [s] | Peak RSS [MiB] |
|---|---:|---:|---:|---:|---:|---:|
| 20101212 | 63 | 31 | 0.00–25.72 | 0.6509 / 0.2753 | 179.2 | 531.7 |
| 20240503 | 138 | 96 | 0.00–21.10 | 0.1723 / 0.0668 | 469.4 | 705.6 |
| 20240510 | 138 | 96 | 0.00–24.40 | 0.2484 / 0.0824 | 458.9 | 691.1 |

제한점은 과거 background pool contamination, 모든 PA에 단일 profile을 공유하는 가정, radial FOV censoring, 그리고 기존 z-score와 시간창이 이미 score에 미치는 영향이다. 이 연구는 동일 region의 evidence 비교다. 정규화를 도입하면 절대 score 자체가 변하므로 기존 detector 성능으로 직접 환산할 수 없다. 초기 Pair 33에서 outward/static 차가 거의 없는 현상과 늦은 외곽 감소를 물리적 attenuation 하나로 귀속시킬 근거는 없다.

[20101212 상대 대비 그림](experiments/ret_tracking/results/ret_d3_radial_normalization/20101212/relative_contrast.png) · [20240503 지역 지표](experiments/ret_tracking/results/ret_d3_radial_normalization/20240503/regional_medians.csv) · [20240510 지역 지표](experiments/ret_tracking/results/ret_d3_radial_normalization/20240510/regional_medians.csv)

## 4. 산출물 및 재현

각 날짜의 결과에 scales.csv, calibration/QC manifest, metrics.csv (frame·region·variant), regional_medians.csv, isolated_bins.csv, radial_evidence.csv.gz, run.json, projection 배열을 저장했다. Cartesian 애니메이션은 main-compatible north-up RD ±600 DN/s coolwarm, black invalid 및 canonical PA/r → RD transform을 사용한다. R0–R2 evidence panel은 날짜별 같은 0–최대 범위를 사용한다. PA/r 그림의 원래 ST0는 별도의 colorbar를 사용한다.

GIF 6개와 시간순 PNG 678개를 검증했다. 날짜별 ZIP은 PNG 2개 view와 UTC/QC manifest를 포함하며 CRC 검사를 통과했다. D2-H/I/J manifest에 등록된 1,700개 artifact는 SHA-256이 그대로이고 보호된 main은 clean 상태다. [20101212 PNG ZIP](experiments/ret_tracking/results/ret_d3_radial_normalization/20101212/visualization/PNG_frames.zip) · [20240503 PNG ZIP](experiments/ret_tracking/results/ret_d3_radial_normalization/20240503/visualization/PNG_frames.zip) · [20240510 PNG ZIP](experiments/ret_tracking/results/ret_d3_radial_normalization/20240510/visualization/PNG_frames.zip)

~~~bash
cd /home/aababc/stereo_cor2_ret
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/d3-mpl
PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
for DAY in 20101212 20240503 20240510; do
  "$PY" -m experiments.ret_tracking.run_d3_radial_normalization "$DAY"
  "$PY" -m experiments.ret_tracking.summarize_d3_radial_normalization "$DAY"
  "$PY" -m experiments.ret_tracking.render_d3_radial_normalization "$DAY"
  "$PY" -m experiments.ret_tracking.summarize_d3_radial_normalization --exports "$DAY"
done
~~~

Runner의 연속 프로세스가 중단되면 같은 날짜를 아래 구간으로 나누고 동일한 calibration profile과 원래 6h history로 계산할 수 있다. 기존 날짜 폴더에 완성된 run.json이 있으면 merge는 중단한다.

~~~bash
for PART in history early late; do
  "$PY" -m experiments.ret_tracking.run_d3_radial_normalization 20240503 --part "$PART"
done
"$PY" -m experiments.ret_tracking.merge_d3_radial_normalization 20240503
~~~

WSL에서 열기

~~~bash
OUT=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d3_radial_normalization
for DAY in 20101212 20240503 20240510; do
  for FILE in radial_scales.png regional_evidence.png visualization/cartesian.gif visualization/polar.gif visualization/PNG_frames.zip; do
    explorer.exe "$(wslpath -w "$OUT/$DAY/$FILE")"
  done
done
~~~
