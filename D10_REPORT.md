# RET-D10 | Motion-supported Angular Evidence

## 입력과 실험 범위

RET branch는 experiment/ret, HEAD는 60441c3847c2d63893c1a6c1cbd00eb21448bfee였다. Protected main은 a56e40cf1257cc1b9405b6afaa928c0196bd449f이며 clean 상태에서 읽기 전용으로 사용했다. D7–D9 보고서, RET handover/index, D8 volume과 D9 R1 구현 및 테스트를 검토했다. D8 v02의 339개 관측 전체와 360개 PA를 사용했다. 모든 frame 및 PA에서 M0가 D8 및 D6-B 저장 Angular Sum과 값 및 NaN 위치까지 일치했다. D8 UTC/QC/availability, ST0 timestamps, 원본 RD pair 및 P04 grid를 대조했다. Real data에서 RET 재계산이나 R1 재추출을 수행하지 않았다. 합성 case에만 기존 D9 R1을 실행했다.

## Motion support 구성

Archive의 R1 path ID로 point record를 연결했다. 유효한 관측 ≥3개와 net displacement >1 radial bin을 요구했다. Frame 순서, UTC, pair, segment, valid voxel과 저장 evidence 값을 검증했다. Archived flag가 한 bin 이동을 부동소수점 반올림 때문에 초과로 표시한 경우를 발견했다. D10에서는 integer bin 차이로 확인했고 해당 path 수는 archive_qualification.csv에 남겼다. R1 height 2를 기본 비교에 사용하고 1.5와 5를 sensitivity로 유지했다. 관측 gap이나 QC 경계를 잇는 path는 없었다.

모든 mask는 Boolean union이다. V_motion = V × M, A_motion = valid radius에서의 V_motion 합이다. 한 voxel은 여러 path가 지지해도 한 번 합산된다. Radial envelope는 inner/outer support 사이의 범위를 보여주는 별도 진단이다. Width는 outer−inner, radial gap은 envelope bin 수에서 실제 support bin 수를 뺀 값이다. Gap 길이를 px로 환산하려면 bin 수에 1.005 px를 곱한다. Angular width는 active PA를 포함하는 가장 짧은 circular arc의 bin 수로 정의했고, active PA bin 수와 별도로 저장했다. 인접 PA에서 동일 radial bin을 공유하는 비율은 359°→0°를 포함한다.

| 설정 | Support |
|---|---|
| M0 | D8 valid evidence 전체를 그대로 합산 |
| M1 | 자격을 갖춘 모든 R1 path의 관측 ridge bin |
| M2A1 / M2A2 / M2A4 | Ridge 중심에서 좌우 1/2/4 bin까지 기존 양의 evidence를 유지. 각 방향에서 valid mask 경계 또는 첫 0에 도달하면 중단 |
| M2B | Ridge에서 양쪽으로 non-increasing profile을 따라 이동. 다음 값이 상승할 때 valley bin에 멈추며 동률 plateau는 같은 방향에서 끝까지 포함. 0과 invalid cell은 support 밖. 두 방향 모두 local minimum이나 0 없이 valid/FOV edge까지 닿으면 ambiguous로 표시하여 중심 bin만 유지 |
| M3A1 / M3B | M2A1 / M2B와 current original P04 footprint의 교집합 |

M3는 QC VALID 및 관측 available일 때만 산출한다. Target date 전이라도 QC VALID이고 원래 P04가 제공된 관측은 사용할 수 있다. P04가 제공되지 않는 warm-up 및 QC 제외 관측에서는 mask export가 빈 상태이고 patch_available이 false이며 evidence 비교에서는 NA다. ST0 mass와 RET mass는 독립적으로 집계하며 서로 다른 scale이다. 두 신호 모두 같은 RD에서 유래한다. 누적된 RET ridge가 현재 광학적인 전파를 보증하지 않는다.

Retrospective는 전체 path로 확인한 뒤 첫 관측부터 support를 계산한다. Causal은 관측 prefix가 처음 자격을 충족한 frame부터 support를 계산하고 이전 frame을 채우지 않는다. 이는 archived sequential assignment의 causal prefix 분석이다. Detector latency나 real-time deployment 성능을 측정하지 않았다. Peak count에만 D6-H의 mask-aware circular σ=2° smoothing, 15° separation과 height 10/30을 재사용했다. Quantitative Angular Sum은 raw absolute units다.

## 합성 검증

D9에서 가져온 motion cases와 angular multiple peaks, independent neighboring PA, simultaneous same-PA controls를 포함한 15개 사례를 실행했다. Synthetic truth는 지정 centerline에서 2 px 이내의 valid cells다. False retention은 이 영역 밖에 존재하던 evidence 중 남은 비율이다. Tail이 매우 약할 때도 비율은 클 수 있다.

| Height 2 retrospective | M1 truth | M2A1 truth | M2B truth | M2A1 / M2B false |
|---|---:|---:|---:|---:|
| Constant | 35.6% | 84.3% | 100% | 0% / 100% |
| Accelerating | 36.5% | 87.4% | 100% | 0% / 100% |
| Slow/repeated bins | 36.4% | 87.4% | 100% | 0% / 100% |
| Fast outer, slow trailing | 35.8% | 85.2% | 100% | 0% / 100% |
| Weak near strong | 30.4% | 72.0% | 85.4% | 0% / 85.5% |
| Persistent tails | 30.0% | 92.9% | 100% | 75.1% / 80.6% |

Outer/trailing에서 M2A1은 성분별 84.3% / 86.7%를 유지하고 총 246개 envelope gap-bin을 support에서 제외했다. M2B는 두 독립 basin이 양의 valley에서 만나 gap-bin이 0이었다. M2B의 radial mask IoU는 0.102였고 M2A1은 0.652였다. 실제 양수 evidence를 보존했지만, basin union만으로 물리적으로 관련 없는 tails를 제외할 수는 없다. Weak near strong의 weak component retention은 세 설정에서 모두 0%였다. 동일 PA에서 동시에 outward 이동하는 두 독립 CME를 나타내는 control은 같은 CME의 outer/trailing case와 동일한 angular 결과를 냈다. Angular Sum만으로 그 두 해석을 판별할 수 없다.

Stationary/inward control의 retained mass는 0%였다. Random isolated noise control에서는 세 설정 모두 59.7%가 남았다. Long gap 및 temporary missing을 나누어 계산했고 path가 결측을 건너지 않았다. Duplicate path를 입력해도 모든 mask가 완전히 같았고 invalid voxels에 support가 생기지 않았다. Slow repeated-bin case의 causal 확인 지연은 120분, constant와 outer/trailing은 60분이었다. Synthetic current patches는 알려진 truth footprint에서 세 관측마다 한 관측을 비운 control이며 관측 검출기의 성능을 추정하지 않는다.

## 2010-12-12 대표 sequence

| Pair | M0 | M1 | M2A1 | M2B | M3A1 | Causal M2A1 |
|---:|---:|---:|---:|---:|---:|---:|
| 15 | 3596.35 | 0 | 0 | 0 | NA | 0 |
| 32 | 2922.23 | 28.32 | 78.31 | 231.93 | NA | 78.31 |
| 33 | <0.001 | 0 | 0 | 0 | 0 | 0 |
| 34 | 3352.20 | 291.93 | 862.26 | 2899.14 | 862.26 | 0 |
| 36 | 9697.99 | 502.47 | 1492.39 | 8426.30 | 1487.35 | 956.99 |
| 42 | 13928.64 | 728.50 | 2071.74 | 7455.75 | 1132.92 | 1540.36 |
| 44 | 13066.93 | 650.99 | 1770.39 | 6863.67 | 1384.07 | 1123.07 |

표는 height 2, 모든 PA의 raw evidence 합이다. Pair 32→33 관측 간격은 4.5시간이다. Pair 34–35의 retrospective M2A1 합은 각각 862.26, 1311.84였고 causal은 0이었다. Pair 36에서 causal mask가 처음 강한 결과를 보였지만 같은 시점 retrospective의 64.1%를 유지했다. Warm-up Pair 15의 diffuse mass는 사라졌고 Pair 32에는 작은 motion support가 남았다. 관측 공백의 물리적 연결 여부는 미확정이다.

Pair 36의 PA 100° M2A1은 40.09–66.22 px envelope 안에 2개 radial interval과 6개 support bin을 유지했다. 그 안의 21개 bin은 gap이며 occupancy는 22%다. M2B는 같은 PA에서 31.04–76.27 px인 연속 46개 bin까지 넓어졌다. PA 120°의 M2A1은 59.18–61.20 px의 outer support만 남겼다. PA 40° 근처 구조는 M2A1에도 남았으며 Pair 36의 15°-separated peak는 약 37°였다. 이 결과는 인접 competitor를 제거 대상으로 가정할 필요가 없음을 보인다.

Pair 36의 raw angular peak count는 M0/M1/M2A1/M2B/M3A1에서 **35/6/6/4/6**이었다. 동일 smoothing 및 separation을 적용한 M0 peak는 12개, M2A1과 M2B는 3개다. 그러나 대표 CME 구간에는 M0에서 87°/120°, M2A1에서 88°/114°, M2B에서 86°/120°의 두 봉우리가 남았다. Height 30에서는 M2A1이 114°만 넘고 M2B는 둘 다 넘었다. Masking으로 낮아진 절대 크기가 고정 기준 count 감소에도 기여했다.

| Pairs 34–44 reference RET mass 보존률 | Outer T7/T8 | Trailing T9 | Nearby T10 |
|---|---:|---:|---:|
| M1 | 8.2% | 6.6% | 9.8% |
| M2A1 | 24.2% | 18.0% | 27.3% |
| M2A2 | 38.9% | 27.2% | 41.5% |
| M2A4 | 63.2% | 44.1% | 63.2% |
| M2B | 95.7% | 84.6% | 90.3% |
| Causal M2A1 | 10.2% | 11.1% | 16.5% |
| Causal M2B | 41.1% | 58.0% | 61.2% |

T7/T8/T9/T10 reference는 retrospective B2 patch에 기반한다. 같은 PA의 여러 반경이 한 profile에 기여하지만 component membership은 reference를 통해서만 검토했다. Reference mass retention은 detection accuracy나 patch ownership 평가가 아니다. T10이 높은 비율로 남는 사실은 motion mask의 전체 PA 사용과 일치한다.

Height 2에서 2010년 전체의 edge 표본은 outer-adjacent 13개, 처음 또는 비연속 outer-bin 42개, repeated outer-bin 8개였다. Pair 41–42에도 outer-valid-bin 및 인접 사례가 있었다. 관측 가능한 다음 frame에서 path가 끝난 edge 사례는 exit 후보로만 기록했다. FOV 밖 실제 이동과 R1 peak 상실을 구별할 수 없기 때문이다. Pair 42 PA 120°에서 M2A1의 110.44–115.46 px retained evidence에는 current patch support가 없었다. Pair 44에는 그 PA의 mask가 비었고 PA 100°에서는 84.31–86.32 px의 안쪽 evidence가 남았다. Leading front 소실이 모든 trailing support 소실로 이어지지는 않았다.

## 2024 controls 및 날짜별 비교

| Target UTC date | M1 | M2A1 | M2A2 | M2A4 | M2B | Causal M2A1 | M2A1 current-patch overlap |
|---|---:|---:|---:|---:|---:|---:|---:|
| 20101212 | 4.7% | 13.0% | 19.0% | 28.8% | 50.0% | 8.2% | 62.0% |
| 20240503 | 2.4% | 6.9% | 10.9% | 17.4% | 27.9% | 3.3% | 99.0% |
| 20240510 | 5.2% | 13.8% | 18.8% | 26.3% | 45.6% | 7.9% | 68.4% |

Height 2에서 날짜별 원본 mass 합을 분모로 했다. QC 제외는 원본 archive에 보존되며 비교 분모에서 빠진다. 마지막 열만 P04가 제공된 frame의 **retained mass**를 분모로 한다. 같은 조건 M0의 overlap은 34.3%/56.6%/47.7%였다. M3A1의 전체 원본 대비 보존률은 8.2%/6.8%/9.4%로, current patch 교집합이 일부 남은 evidence도 제외함을 보여준다. M2A1 retained voxel의 인접 PA exact-bin overlap은 71.2%/74.6%/73.7%였다. Net motion과 angular coherence가 있어도 물리적 membership은 따로 확인해야 한다.

- **20240503** PA 110° Pair 100/121/124의 원본 Angular Sum은 5.11/0.72/5.24였고 M2A1은 모두 0이었다. Streamer 방향의 낮은 evidence를 억제했지만, 같은 구간의 약한 genuine structure도 R1 height 또는 duration 조건에서 빠질 수 있다. Target day의 평균 raw peak count는 M0 54.1에서 M2A1 1.5로 줄었다.
- **20240510** Pair 120은 3시간 gap 직후로 PA 24°의 모든 motion mask가 비었다. Slow NE CME 방향에서 Pair 132/134/137의 Angular Sum은 M0 67.09/79.70/90.38, M2A1 18.27/19.25/29.54, M2B 61.88/77.38/89.98이었다. 세 관측의 M2A1은 모두 current patch 위에 있었다. 이 사례의 slow motion은 보존됐다. Pair 134에서 보이는 다른 PA와 radial structure는 동일 ID로 합치지 않았다.
- **Sensitivity.** Height 1.5/2/5의 target M2A1 보존률은 2010년 15.9/13.0/4.2%, 20240503 7.9/6.9/0.3%, 20240510 16.0/13.8/3.1%였다. Height 5는 특히 약한 benchmark의 evidence를 대부분 잃었다. Height 2 확인 지연 중앙값은 세 날짜 모두 60분, 최대는 날짜순 90/60/120분이었다. Height 2의 eligible R1 path는 573/270/911개였고, D9에서 한 bin 이동이 초과로 표기된 경로는 해당 설정에서 3/0/3개였다.

## 연구 질문에 대한 답

1. **빠른 outer와 느린 trailing은 동시에 보존된다.** Pair 36 PA 100°와 합성 outer/trailing에서 확인했다. 같은 PA의 분리 radial support를 한 angular profile로 합산했다.
2. **Diffuse evidence가 크게 감소했다.** M2A1의 target evidence 보존률은 6.9–13.8%였다. Noise 합성에서는 상당한 허위 evidence가 남았다.
3. **Angular fragmentation은 일부 감소했다.** Pair 36 전역 raw peak 수는 35→6이지만 대표 CME 방향의 두 peak는 남았다.
4. **Ridge center만 쓰면 날짜별 94.8–97.6%의 원본 mass가 제외된다.** 합성 outer/trailing truth 보존률은 35.8%였다.
5. **Local support는 더 많은 evidence를 보존한다.** ±1이 합성 outer/trailing truth의 85.2%를 남겼고 ±2/±4에서 실제 reference와 전체 mass가 단계적으로 증가했다.
6. **Peak-basin이 주변 evidence를 넓게 포함하는 사례가 있었다.** Pair 36의 46-bin 연속 support와 Gaussian tail 합성의 낮은 radial IoU가 대표적이다. Retention을 높이면서 radial specificity를 낮췄다.
7. **일부 slow structure가 보존됐다.** NE PA 24°는 견고했지만 weak-near-strong 합성의 약한 ridge는 누락됐다.
8. **M2A1 retained mass의 62.0–99.0%가 P04 가용 target frames에서 current detection과 겹쳤다.** Pair 42 같은 후기 자료에서는 support가 크게 줄었다. ST0 양수 또는 patch 부재 하나만으로 물리적 관측 여부를 판정할 수 없다.
9. **Warm-up diffuse evidence가 감소했다.** 날짜별 warm-up M2A1 보존률은 1.7%/2.7%/3.9%였고 2010 Pair 15는 0이었다.
10. **Causal은 확인 이후만 남긴다.** 일반적으로 최소 60분이 필요했고 Pair 34–35의 초기 appearance를 놓쳤다. Retrospective profile을 실시간 성능으로 해석할 수 없다.
11. **Motion-supported profile은 one-Gaussian-per-CME 연구의 비교 입력이 될 수 있다.** M2A1의 sparse support와 M2B의 높은 coverage를 둘 다 남겼다. Gaussian 하나가 충분한지 또는 admission이 개선되는지는 미검증이다.
12. **Same-PA simultaneous independent events, 겹치는 radial basins, sequential identity swaps, memory와 현재 observation의 구분이 남는다.** Ridge와 peak는 supporting observation이다. Persistent CME identity는 별도 검증이 필요하다.

## 재현 및 시각화 열기

최종 결과는 [v04](experiments/ret_tracking/results/ret_d10_motion_supported_angular_evidence/v04/)에 있다. D8의 각 evidence_volume.npz와 날짜별 D10 motion_supported_evidence.npz를 함께 사용한다. NPZ mask axis는 (timing, mode, time, PA, packed radius)다. 각 height key에서 numpy.unpackbits(mask, axis=-1, count=shape[-1]).astype(bool)로 binary support를 복원하고 D8의 evidence를 곱하면 absolute evidence를 재현할 수 있다. Availability와 QC는 D8 metadata를 적용하고 M3에서는 patch_available도 적용한다.

지정된 순서로 새 run ID에 실행한다. 세 날짜를 별도 프로세스로 실행하면 개별 실행 시간 제한에 걸리지 않는다. v01–v03은 입력 검증과 실행 시간 제한 과정에서 중단된 별도 run이다.

    cd /home/aababc/stereo_cor2_ret
    export PYTHONPATH="$PWD:/home/aababc/stereo_cor2_clean"
    export MPLBACKEND=Agg MPLCONFIGDIR=/tmp/ret-d10-mpl
    RET_PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
    "$RET_PY" -m experiments.ret_tracking.run_d10_motion_evidence --run-id v05 --date 20101212
    "$RET_PY" -m experiments.ret_tracking.run_d10_motion_evidence --run-id v05 --date 20240503
    "$RET_PY" -m experiments.ret_tracking.run_d10_motion_evidence --run-id v05 --date 20240510
    "$RET_PY" -m experiments.ret_tracking.run_d10_motion_evidence --run-id v05 --assemble
    "$RET_PY" -m experiments.ret_tracking.summarize_d10_motion_evidence --run-id v05
    "$RET_PY" -m pytest -q tests/test_d{10_motion_masks,9_outward_ridges,8_evidence_volume,7_sequential_gaussian,6h_height_gaussian,6_angular_tracker,5_angular_profile_fitting}.py

아래 WSL 명령으로 overview, 주요 slice, 원본 RD 및 Angular Sum 비교, 대표 GIF·contact·ZIP을 열 수 있다. Figure의 RET scale은 날짜 안에서 공통이고 Angular Sum은 날짜별 raw absolute scale이다. PA–Time에서 gap이나 unavailable은 흰색, valid zero는 어두운 색, QC 제외는 cyan tint로 구분했다.

    OUT=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d10_motion_supported_angular_evidence/v04
    explorer.exe "$(wslpath -w "$OUT/20101212/Pair036_radial_RD.png")"
    explorer.exe "$(wslpath -w "$OUT/20101212/Pair036_review.png")"
    explorer.exe "$(wslpath -w "$OUT/20101212/PA100_radius_time.png")"
    explorer.exe "$(wslpath -w "$OUT/20101212/PA120_radius_time.png")"
    explorer.exe "$(wslpath -w "$OUT/20240503/PA110_radius_time.png")"
    explorer.exe "$(wslpath -w "$OUT/20240510/PA024_radius_time.png")"
    for DATE in 20101212 20240503 20240510; do
      explorer.exe "$(wslpath -w "$OUT/$DATE/PA_time_angular_sum.png")"
      explorer.exe "$(wslpath -w "$OUT/$DATE/PA_time_radial_regions_M2A1.png")"
      explorer.exe "$(wslpath -w "$OUT/$DATE/PA_time_radial_regions_M2B.png")"
      explorer.exe "$(wslpath -w "$OUT/$DATE/representative.gif")"
      explorer.exe "$(wslpath -w "$OUT/$DATE/representative_contact_01.png")"
      explorer.exe "$(wslpath -w "$OUT/$DATE/representative.zip")"
    done
    explorer.exe "$(wslpath -w "$OUT/diagnostic_pngs.zip")"

[Pair 36 RD 및 radial masks](experiments/ret_tracking/results/ret_d10_motion_supported_angular_evidence/v04/20101212/Pair036_radial_RD.png) · [Pair 36 Angular Sum](experiments/ret_tracking/results/ret_d10_motion_supported_angular_evidence/v04/20101212/Pair036_review.png) · [NE slow ridge](experiments/ret_tracking/results/ret_d10_motion_supported_angular_evidence/v04/20240510/PA024_radius_time.png) · [PNG ZIP](experiments/ret_tracking/results/ret_d10_motion_supported_angular_evidence/v04/diagnostic_pngs.zip)

## 추가 정량 검증과 보존 상태

Pairs 34–44의 unique reference patch를 각 frame 안에서 한 번만 셌다. Polar grid에 sampled positive input이 있는 patch를 분모로 사용했다. Outer 405개 중 M1/M2A1/M2B는 99/128/322개, trailing 256개 중 27/34/150개, T10 417개 중 115/154/334개와 교차했다. 원본 Cartesian reference의 frame별 합은 각각 406/256/418개다. 교차는 적어도 한 supported voxel이 있음을 뜻한다. [Reference patch coverage](experiments/ret_tracking/results/ret_d10_motion_supported_angular_evidence/v04/reference_patch_coverage.csv)

Gap 및 QC를 공유하지 않는 인접 frame에서 height 2 M2A1의 active PA-set Jaccard 중앙값은 retrospective 0.873/0.667/1.000, causal 0.763/0.333/0.992였다. 양쪽 support가 모두 빈 구간은 NA 처리했다. Sparse profile에서는 작은 공통 PA set의 지속만으로도 높은 값이 가능하다. [Adjacent-frame PA continuity](experiments/ret_tracking/results/ret_d10_motion_supported_angular_evidence/v04/adjacent_frame_pa_continuity.csv)

Height 2에서 양쪽 모두 edge에 닿아 중심 bin으로 돌아간 M2B ambiguity는 날짜별 2,813/1,103/4,437개의 고유 ridge-point profile 중 0건이었다. Minimum이 존재하더라도 그 위치까지 늘린 basin이 넓을 수 있다. Target-date M2A1에서 ST0 valid인 retained voxel 7,398/1,560/8,390개는 모두 ST0 양수였다. 같은 날 P04가 제공된 frame에 patch 지원 없이 남은 RET voxel은 3,688/20/3,232개였다. [Basin boundaries](experiments/ret_tracking/results/ret_d10_motion_supported_angular_evidence/v04/basin_boundaries.csv) · [Current observation support](experiments/ret_tracking/results/ret_d10_motion_supported_angular_evidence/v04/current_observation_support.csv)

최종 실행 시간은 **97.80초**였다. Synthetic 0.67초, 날짜별 36.67/27.84/32.31초와 ZIP 구축을 합산했다. Peak RSS는 날짜별 프로세스 최댓값 **669.26 MiB**다. 후처리 및 regression 시간은 별도다. 관련 regression은 구현 전 7개, 구현 후 16개가 통과했다. 저장 mask를 다시 unpack해 원본 valid/positive 범위, excluded frame, causal subset, M3 availability 및 frame evidence mass를 검증했다. 14/3/4-frame GIF와 각 날짜 PNG ZIP의 프레임 수가 일치했다. 전체 ZIP 66개 PNG의 CRC 검사를 통과했다. Protected main은 같은 HEAD에서 clean 상태였다. 이전 D7–D9 결과를 보존했고 commit/push는 없었다. [Runtime](experiments/ret_tracking/results/ret_d10_motion_supported_angular_evidence/v04/runtime.json) · [Regression](experiments/ret_tracking/results/ret_d10_motion_supported_angular_evidence/logs/regression_after.log) · [Export verification](experiments/ret_tracking/results/ret_d10_motion_supported_angular_evidence/logs/v04_verification.log)
