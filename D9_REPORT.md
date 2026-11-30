# RET-D9 | Spatiotemporal Outward Ridge Tracking

## 입력과 보존

RET branch experiment/ret의 HEAD `60441c3847c2d63893c1a6c1cbd00eb21448bfee`에서 D7/D8 보고서, handover/index, D8 회귀와 RET radial propagation을 검토했다. Protected main `a56e40cf1257cc1b9405b6afaa928c0196bd449f`는 읽기 전용이었다. D8 `v02/<DATE>/evidence_volume.npz`의 (time,PA,radius) 절대 positive RET evidence를 그대로 사용했다. D8 audit와 actual UTC, pair IDs, QC, ST0 archive timestamps/radial grid를 대조했다. D7, D8 결과를 보존했다. 새 RET 계산, 시간 보간, 시간 smoothing, frame normalization은 없다.

## 방법

유효한 evidence (V_t(\theta,r))만 대상으로 각 PA를 독립적으로 분석했다. D1-F1 velocity grid는 0–2000 km/s, 20 km/s 간격이다. Original positive projection은 (v>0)에서 계산됐지만, path에서는 bin quantization 때문에 한 step이 0일 수 있다. 허용 step은 (0\le j_t-j_{t-1}\le\lfloor v_{max}\Delta t/(\Delta r) +0.5\rfloor)이다. (v_{max})는 Rsun/px calibration과 기존 km/s 변환을 적용했고 (\Delta t)는 실제 UTC 차이다. Net displacement가 한 bin을 넘고 관측이 3개 이상인 경우를 outward summary에 포함했다. Bin 이하의 실제 저속 전파는 이 요약에서 구별되지 않는다. Inward step을 제외해도 noisy cell 사이의 outward hopping은 가능하다.

**R1.** Raw positive radial local maxima와 three-bin local evidence mass를 기록했다. Diagnostic height 1.5/2/5를 원본 RET units로 적용했다. 1.5는 D2의 2-D smoothed height와 비교하기 위한 값이다. 2/5는 D8 display levels다. 각 관측에서 one-to-one assignment는 허용 neighbor 사이 radial displacement를 최소화한다. 동일할 경우 높은 현재 evidence, 그 뒤 낮은 radial index를 우선한다. Unmatched 이전 path는 종료하고 unmatched 현재 peak는 새 path를 시작한다. Feature mixing이나 velocity penalty는 없다.

**R2.** Contiguous segment마다 4/6개 관측의 명시적 window를 사용했다. Start stride 2/3 observations이고 마지막 가능한 window를 포함했다. 각 PA에서 모든 observed valid radius가 search state다. (F_t(j)=V_t(j)+\max_{k\in\mathcal N_t(j)}F_{t-1}(k))를 최대화하고 저장한 predecessor로 traceback했다. 동점이면 작은 displacement를 택했다. Valid zero cell도 DP state이며 output에서는 unsupported evidence로 기록했다. Finite positive cumulative path만 내보냈다. Fixed interval 경계는 자동 birth/termination을 의미하지 않는다.

각 window/PA의 unsuppressed path를 보존한 뒤, 선택된 radial bin과 양옆 한 bin만 제외해 next path를 계산했다. 대표 PA에서는 선택 bin만 제외한 sensitivity도 계산했다. Secondary가 같은 ridge의 shoulder일 수 있다. Adjacent PA는 359°/0°까지 exact radial-bin coincidence를 검사한다. Path grouping이나 CME ID는 구현하지 않았다.

D8의 실제 `Δt > 1.5 × median cadence` gap, unavailable, QC-excluded를 segment break로 사용했다. R1은 peak 부재에서도 끊긴다. R2는 gap이나 QC를 건너지 않으나 window 안의 valid near-zero를 포함할 수 있다. Current ST0는 해당 frame의 spatially spread positive evidence이며 detected P04 grid는 원래 polar coordinate convention으로 샘플했다. 두 source 모두 같은 RD에서 유래한다. 누적 RET의 path를 current physical observation과 동일시하지 않았다.

## 합성 검증

R1 height 2와 R2 window 6을 비교했다. 각 셀은 outward / false-outward / 놓친 truth 수다. Truth 근접 판정은 2 px 이내다. 중첩 window 및 exclusion pass가 포함되므로 R2 경로 수는 고유 구조 수와 다르다.

| Case | R1 | R2 |
|---|---:|---:|
| Constant | 1 / 0 / 0 | 6 / 0 / 0 |
| Accelerating | 1 / 0 / 0 | 6 / 0 / 0 |
| Slow repeated bins | 1 / 0 / 0 | 5 / 0 / 0 |
| Stationary | 0 / 0 / 0 | 0 / 0 / 0 |
| Inward | 0 / 0 / 1 | 0 / 0 / 1 |
| Outer/trailing | 2 / 0 / 0 | 6 / 0 / 0 |
| Nearby ridges | 2 / 0 / 0 | 6 / 0 / 0 |
| Weak near strong | 1 / 0 / 1 | 6 / 0 / 1 |
| Noise | 5 / 5 / 0 | 6 / 6 / 0 |
| Temporary missing | 2 / 0 / 0 | 0 / 0 / 1 |
| Long gap | 2 / 0 / 0 | 0 / 0 / 1 |
| Sequential distinct | 1 / 0 / 0 | 6 / 0 / 0 |
| Persistent tails | 4 / 0 / 0 | 6 / 2 / 0 |

Constant와 accelerating에서 R1은 10개 관측, R2는 대표 window에서 6개를 맞췄다. Outer/trailing과 nearby ridges에서도 두 성분에 대해 각각 10개와 6개였다. Sequential distinct의 R1 경로 하나는 두 truth에 근접했다. Truth 근접 표본은 identity 보존과 별개다. 모든 설정의 위치·속도 오차와 전환 횟수는 synthetic_path_validation.csv에 있다.

## 실제 관측

| 날짜 | 방법 | Outward paths | 중앙 관측 수 | 중앙 mean evidence | Patch support 점 | Patch support가 전혀 없는 path |
|---|---|---:|---:|---:|---:|---:|
| 20101212 | R1 height 2 | 576 | 4 | 3.188 | 45.0% | 42.4% |
| 20101212 | R2 N6 unsuppressed | 5,734 | 6 | 0.248 | 8.6% | 82.6% |
| 20240503 | R1 height 2 | 270 | 4 | 2.743 | 66.8% | 30.4% |
| 20240503 | R2 N6 unsuppressed | 15,934 | 6 | 0.053 | 15.0% | 66.8% |
| 20240510 | R1 height 2 | 914 | 4 | 3.127 | 45.6% | 33.4% |
| 20240510 | R2 N6 unsuppressed | 14,042 | 6 | 0.193 | 12.5% | 72.9% |

집계는 warm-up을 포함한 volume 전체다. Warm-up에는 patch가 없을 수 있다. Current ST0 positive fraction의 path 중앙값은 여섯 행 모두 100%다. ST0의 공간적 spread와 작은 양수까지 포함한 기준으로 판별력이 낮다. 개별 표본의 ST0 magnitude와 validity는 path_observation_support.csv에 있다.

### 2010-12-12

| PA 100° path | Pair | Radial 이동 (px) | Descriptive speed (km/s) | Detected-patch support |
|---|---|---:|---:|---:|
| R1 outer | 34–40 | 75.38 | 594.81 | 4/7 |
| R1 inner | 35–39 | 18.09 | 214.13 | 4/5 |
| R2 early unsuppressed | 33–38 | 62.31 | 590.05 | 5/6 |
| R2 intermediate unsuppressed | 36–41 | 26.13 | 247.44 | 3/6 |
| R2 late unsuppressed | 39–44 | 30.15 | 285.51 | 0/6 |

Pair 33의 전체 RET 최대값은 1.18×10⁻⁶이다. R2 경로 20101212-023635의 값은 Pair 33에서 6.22×10⁻⁷, Pair 34에서 5.63이다. Window 시작과 strong evidence의 시작을 구분해야 한다. Pair 32→33의 4.5 h gap은 분리됐다. 빠른 outer와 완만한 inner 경로가 같은 PA에서 동시에 나타났다. R2는 window에 따라 outer에서 trailing 쪽으로 이동했다. Late 39–44 경로에는 해당 위치의 patch support가 없었다. Early secondary의 약 638 km/s 경로는 동일 outer ridge의 shoulder일 수 있다.

Retrospective B2 T7/T8 및 T9 patch와의 intersection은 R1에서 각각 7/6 frames, 304/97 points, R2 N6에서는 7/8 frames, 551/105 points였다. R2의 표본 교차는 window 중복을 포함한다. PA 40°는 background 비교, 80–130°는 각도별 구조 비교에 사용했다. 보고 속도는 경로의 projected radial displacement와 elapsed time으로 계산했다.

D7 T2 ID 2는 Pair 15에 assigned patch 0개, FWHM 137.05°, R1/R2 intersection 0개였다. Pair 32에도 assigned patch 0개였고 FWHM 262.50° 안에 R2 점 515개가 들어갔다. 같은 기존 D7 ID는 Pair 34와 36에 52개와 107개 patch를 얻었다. 넓은 PA footprint와의 교차만으로 warm-up identity의 계승을 뒷받침하기 어렵다.

### 2024 controls

- 20240503 PA 110° streamer 방향에서 R2 Pair 112–117은 약 109 km/s, mean 0.88, patch support 4/6이었다. Pair 133–138에도 약 310 km/s, mean 1.20, 4/6인 경로가 있었다. Streamer 방향에서 움직이는 경로가 나올 수 있으므로 실제 RD와 대조가 필요하다. PA 240° broad-region 진단에서 Pair 123–128의 mean은 0.38, support는 2/6이었고 비교 범위에서 height 2 R1이 없었다.
- 20240510 PA 24° NE CME에서 R2 Pair 132–137은 18.09 px, 약 164 km/s, mean 6.49, support 6/6이었다. R1 Pair 133–137은 약 148 km/s, mean 6.46, support 5/5였다. Pair 134의 떨어진 positive evidence는 국소 NE ridge와 함께 표시되며 physical association은 미확정이다. Pair 119→120의 3 h gap은 분리됐다.

## 연구 질문에 대한 결론

1. Angular Gaussian seed 없이 outward ridge를 얻었다. 2010년 outer/inner와 2024-05-10 NE 사례가 대표적이다.
2. R2가 window 안에서 연속 경로를 반환해도 noise hopping과 near-zero padding이 가능하다. 합성 missing/gap에서는 N6가 짧은 segment를 놓쳤다. 실제 연속성의 일반적인 향상은 입증되지 않았다.
3. Threshold 이하의 지속적인 후보도 보인다. Strong ridge 옆의 weak truth는 두 방법 모두 놓쳤고 persistent-tail 합성에서 R2의 false path가 2개였다.
4. PA 100°에 약 595와 214 km/s 경로가 시간상 겹쳤다. 동일 CME 내부의 여러 구조라는 해석과 양립한다.
5. 단순 stationary/inward의 outward count는 0이었다. Noise와 streamer 방향의 혼재 구조에서는 오탐 가능성이 남았다.
6. R1 cumulative–duration Pearson r은 날짜순 0.814/0.775/0.957이고 mean–duration r은 0.470/−0.033/0.152다. N6 unsuppressed의 cumulative r은 −0.083/0.102/−0.019이고 대부분 약 150분의 같은 길이다. 길이가 다른 window의 cumulative score는 duration 영향을 받는다.
7. 전체 194,389개 path summary에서 저장된 segment break를 가로지른 경로는 0개였다. Segment 내부에는 약하거나 없는 관측 support가 포함될 수 있다.
8. Gap에서 독립적으로 추출하므로 warm-up ID를 본 관측으로 연장하지 않는다. Gap 이후 재식별 성능은 미측정이다.
9. Adjacent PA의 exact radial-bin 공유율은 44.5%/45.0%/52.5%다. 강한 ridge가 여러 PA에서 함께 나타났다. 경사진 구조는 exact-bin 방식에서 overlap이 작아질 수 있다.
10. R2 N6의 66.8–82.6%에 detected-patch support가 없었다. Current ST0 양수 여부만으로는 이러한 경로를 구분하기 어려웠다.
11. Direct 3-D tracking은 후보 진단으로 검토할 근거가 있다. Angular coherence와 current observation support의 판별력은 추가 검증이 필요하다.
12. Physical identity에는 각도 간 연결, 현재 RD·patch와의 비교, outer/trailing 구분, gap 전후 재식별 근거가 필요하다. Path 수는 CME 수로 사용할 수 없다.

## 재현과 산출물

Runner 93.05 s, peak RSS 437.68 MiB. Synthetic 1.36 s, 날짜별 26.43/32.82/32.19 s였다. Regression은 12 passed (2.10 s). GIF는 날짜순 12/3/4 frames이며 개별 ZIP과 전체 PNG ZIP의 CRC를 확인했다. 전체 PNG ZIP에는 43개가 들어 있다.

    cd /home/aababc/stereo_cor2_ret
    export PYTHONPATH=/home/aababc/stereo_cor2_clean:/home/aababc/stereo_cor2_ret
    RET_PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
    MPLBACKEND=Agg "$RET_PY" -m experiments.ret_tracking.run_d9_spatiotemporal_ridges --run-id v02
    "$RET_PY" -m experiments.ret_tracking.summarize_d9_paths --run-id v02
    "$RET_PY" -m pytest -q tests/test_d9_outward_ridges.py tests/test_d8_evidence_volume.py tests/test_d7_sequential_gaussian.py tests/test_d5_angular_profile_fitting.py tests/test_d6_angular_tracker.py

재현 시 비어 있는 새 run ID를 사용한다. 검토 결과는 v01에 있다. 아래 WSL 명령은 대표 애니메이션, contact sheet, angle/time 및 3D 그림, 모든 pair 진단과 PNG archive를 연다.

    OUT=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d9_spatiotemporal_ridge_tracking/v01
    for FILE in "$OUT"/*/*.gif "$OUT"/*/*.png "$OUT"/*.png "$OUT"/*.zip "$OUT"/*/*.zip; do
      explorer.exe "$(wslpath -w "$FILE")"
    done

[결과와 정량 CSV](experiments/ret_tracking/results/ret_d9_spatiotemporal_ridge_tracking/v01/) · [Regression log](experiments/ret_tracking/results/ret_d9_spatiotemporal_ridge_tracking/logs/regression.log) · [Outer/trailing 대표 그림](experiments/ret_tracking/results/ret_d9_spatiotemporal_ridge_tracking/v01/20101212/outer_trailing_reference.png) · [전체 PNG ZIP](experiments/ret_tracking/results/ret_d9_spatiotemporal_ridge_tracking/v01/diagnostic_pngs.zip)
