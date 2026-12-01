# RET-D22 | Signed evidence와 recursive online RET

## 보존 및 실험 계약

D21 v01의 SHA-256 945개를 재검증하고 기존 회귀 65개를 다시 통과했다. D21 source, report, configuration 및 manifest는 로컬 commit `47c2dd43bf26f9f6c660e0294ecebcea61b26484`, annotated tag `ret-d21-verified`에 보존했다. Protected main은 `91dc8df242f4e88c6c114acc287bc9d399324477`이며 canonical renderer 두 파일의 SHA-256이 기존과 일치했다. GitHub push는 없었다.

## ST0 입력과 D8 baseline 감사

D8에서 쓰인 ST0 archive는 north-up running difference `north_up_RD_DNs_per_second.npy`와 `north_up_pair_valid_masks.npy`를 live input loader로 읽었다. WCS와 RD/P04 metadata, observation UTC 및 D4/QC는 기존 자료를 사용했다. Loader의 기본 Gaussian σ=1 px는 numerator와 validity denominator를 constant-zero convolution한 결과다. 원 RA/Dec grid의 valid 및 양수 denominator에서 RD를 복원한 뒤, 해당 frame의 유한 valid smoothed RD로 mean과 population standard deviation을 구해 global Z-score를 만들었다. 분산이 0이거나 support가 없으면 Z buffer는 0이다.

ST0는 **Cartesian Z에서 positive-only clip을 먼저 적용**한다. D22의 negative는 같은 위치에서 `max(-Z,0)`, absolute는 `abs(Z)`다. Invalid pixels에는 0을 저장하고 validity는 별도로 보존한다. 세 polarity가 공유하는 다음 단계는 σ=2 px mask-normalized spreading(원 valid 및 denominator >1e−6)과 polar bilinear sampling이다. Radius 22–122.5 px의 101개 grid, PA 0–359° 1° 격자, 좌표 `x=sx−r sin(PA), y=sy+r cos(PA)`를 그대로 썼다. Polar validity는 nearest-neighbor, 범위 밖은 constant zero이며 invalid polar samples는 정확히 0으로 설정한다. 각 날짜의 Cartesian 변환에서 absolute=positive+negative를 정확히 확인하고 polar에서 float32 rounding 차이 이내로 일치했다. Positive polar와 validity는 모든 원본 ST0 frame에서 bit-exact였다. Polarity별 정규화와 signed discrimination의 절댓값 변환은 적용하지 않았다.

ST0 archive의 입력은 시간 축으로 쌓인 **instantaneous** polar evidence다. D8 projection의 temporal 단계는 D1-F1이다. 현재 radius r과 각 양의 v에서 이전 radius `r+v(t_i−t)`를 한 번 linear interpolation한다. 두 radius 끝점을 포함하되 범위 밖은 제외하며, interpolated polar mask ≥0.5인 관측만 trajectory support에 포함한다. Decay는 실제 UTC에서 `w_i=exp((t_i−t)/τ)`다. Legacy window는 현재까지 6시간(경계 1초 tolerance), 75분을 초과한 cadence gap에서 원래 segment를 끊는다. 원본 archive 앞의 관측은 가정하지 않는다. Warm-up은 실제 이전 history로 쓰인다.

Outward statistic은 `S_out = Σ_valid w_i I_i(r_i)/sqrt(N_eff)`, `N_eff=(Σ_valid w_i)²/Σ_valid w_i²`다. Static 기준은 **동일 outward support 관측들의 교집합**에서 가능한 고정 radius를 탐색한다. 범위는 해당 outward trajectory가 방문한 최소/최대 radius이며 grid knots와 두 continuous endpoints를 평가한다. Static candidate는 선택된 모든 관측에서 valid여야 하며 같은 `sqrt(N_eff)`로 나눈 값의 최대를 쓴다. 원래 점수는 `D=S_out−S_static`이다. 최대 양의 속도 가설을 **signed D**에서 고른 뒤 `max(D,0)`를 저장했다. 선택 채널은 20–2,000 km/s step 20의 100개다. Final projection에는 current polar validity, 한 개 이상 trajectory support 및 finite D가 필요하다. 별도의 새 support/detection threshold를 추가하지 않았다. 원 engine에는 all-valid planes에서 절댓값이 1e−6 이하인 zero-fast-path가 있다.

| 구성 | Pole | History / QC |
|---|---|---|
| E0/E1/E2 | positive / negative / absolute | 6h, archived scoring에 쓰인 기존 QC history, QC-excluded frame은 publication에서 제외 |
| E3/E4/E5 | positive / negative / absolute | original cadence segment 내 모든 causal 관측, QC 제외 관측은 history에 넣지 않음 |

2024-05-10에서 archived E0는 target QC 제외 Pairs 099–110의 원래 polar validity를 history에 보존했다. 여기서 mask를 바꾸면 archived E0를 재현할 수 없다. 이후 accepted Pairs 111–119의 finite window는 이 관측 일부를 포함한다. 따라서 이 아홉 frame의 finite→unlimited 차이에는 QC history 정책도 포함된다. Positive finite strict-QC 대조를 별도로 계산해 그 효과를 구분했다. 2010 및 2024-05-03에는 이 차이가 없었다. Unlimited 계산은 원래 75분 segment reset을 유지하고 각 segment 내에 별도의 시간 절단을 두지 않는다.

## Direct unlimited와 bounded recursive 진단

원래 matched support와 static statistic을 그대로 계산한 direct unlimited를 E3–E5와 Gaussian 비교의 기준으로 사용했다. 재귀 실험은 이동좌표에서 `ΣwI, Σw, Σw², N`을 유지하고, 이전 속도별 상태에 이동 보간 후 각각 γ, γ, γ², 1을 적용한다. Current valid 관측만 추가한다. QC 제외 상태는 이동·감쇠하지만 support/evidence를 주입하지 않고 해당 시각 output도 unavailable이다. 원래 75분 cadence reset 외에 추가 reset은 없다. Radius는 constant out-of-grid zero이며 PA 간 혼합을 하지 않는다. `N_eff = W²/W2`로 복원한다. State는 float32 네 필드로 구성된다.

기존 static은 속도별 exact support 이력과 반경별 static eligibility 교집합을 요구한다. 이 정보는 네 outward moments만으로 복원할 수 없다. 기존 계산을 유지하기 위해 **재귀 outward + direct matched static**의 hybrid 진단을 저장했다. Hybrid는 outward의 interpolated soft support가 static의 exact support와 달라질 수 있어 primary score로 사용하지 않았다. 이 구현의 bounded state timing은 static 비용을 포함하는 end-to-end 속도 개선을 뜻하지 않는다.

Characteristic 관점에서 각 관측의 knot grid를 `r−v t_i`로 옮긴 상태에서 exact accumulated piecewise-linear 함수를 표현하면 fractional interpolation을 반복할 필요가 없다. 다만 서로 다른 UTC의 knot와 binary validity transitions가 계속 늘고, matched static도 동일한 선택 history를 알아야 한다. 원래 samples를 한 번만 보간하는 direct reference를 이 비교에서 사용했다. 정수 1-bin shift control은 outward와 N_eff가 원 통계와 일치했지만, 연속 0.5-bin shift 두 번은 단발 1-bin 이동과 달리 impulse를 세 bins에 분산시켰다. 따라서 complete, bounded, exact recursive score는 확보되지 않았다.

양의 최저 속도와 유한 FOV를 쓰므로 한 trajectory가 참조할 수 있는 가장 오래된 시각에는 물리적 상한이 있다. 그러나 그 범위에서도 irregular cadence의 knot와 support mask 수는 관측 수에 따라 달라진다. 네 moment의 고정 크기만으로 같은 정확도를 얻는다는 결론은 아니다.

### 합성 대조

14개 polar control에서 positive/negative/absolute, finite/unlimited, hybrid를 비교했다. 움직이는 밝은 front의 direct sum은 positive **40.42**, negative **0**, absolute **40.42**였다. 부호를 바꾼 front는 positive와 negative의 관계가 반대였다. 밝기 profile의 연속 두 시각 차로 만든 signed RD pair에서는 **39.86 / 39.82 / 30.48**이었다. 따라서 absolute input이 두 polarity의 최종 RET 합과 같지 않으며, 이 경우 각각의 단일 부호보다도 낮았다.

Stationary positive 및 inward control에서 direct outward evidence는 사실상 0이었지만 재귀 hybrid의 같은 polarity 합은 **0.046**, **1.622**였다. 이 false outward residual은 static parity와 재귀 support 불일치의 실제 실패다. Missing/QC, irregular cadence, FOV exit, long gap, weak neighbor, noise controls는 `synthetic/controls.csv`에 있다. 자료 소실과 history segment reset을 모델 persistence로 보정하지 않았다.

## 2010-12-12 대표 evidence

아래는 동일 valid grid의 raw RET score sum이다. Outer는 PA 87–135° 및 7≤r<12 R☉ 고정 구간, weak는 PA 200–220° 전 반경이다. 이 범위는 진단에만 사용했다.

| 설정 | Pair 034 전체 | Pair 036 전체 | Pair 036 outer | Pair 042 outer | Pair 044 outer | Pair 049 weak |
|---|---:|---:|---:|---:|---:|---:|
| E0 | 3,352 | 9,698 | 3,313 | 2,499 | 1,565 | 775.9 |
| E1 | 735 | 2,599 | 52 | 770 | 1,131 | 174.9 |
| E2 | 2,796 | 4,498 | 1,222 | 674 | 835 | 300.8 |
| E3 | 3,352 | 9,698 | 3,313 | 2,499 | 1,565 | 775.6 |
| E4 | 735 | 2,599 | 52 | 770 | 1,131 | 169.5 |
| E5 | 2,796 | 4,498 | 1,222 | 674 | 835 | 289.5 |

Pair 033 전체는 여섯 설정 모두 두 자리 소수에서 0이었다. Positive-only는 Pair 034의 초기 신호, Pair 036의 외곽 및 Pair 049의 weak 대역에서 가장 강했다. Negative-only의 Pair 036 outer는 거의 보이지 않았으나 Pair 044에는 1,131로 커졌다. 이 차이는 Z polarity가 다른 morphology에 민감함을 보여준다. 6시간 history가 이미 포함한 Pairs 034–044에서는 unlimited가 대표 변화를 바꾸지 않았다. Pair 049에서 E5는 E2보다 weak score가 낮았다.

2010 대상일에서 재귀 hybrid 대 direct의 frame별 relative L1 평균은 positive/negative/absolute **0.542/0.603/0.630**, 평균 상관은 **0.918/0.877/0.835**, 선택 속도 bin 일치는 **85.2%/84.2%/84.8%**였다. 매우 작은 양수 mass가 있는 frame에서는 relative error 분모도 작다. Pair 036의 positive relative L1은 **0.0464**였고 absolute는 **0.1849**였다. Absolute radial profile 표준편차는 direct **16.46 px**, hybrid **19.58 px**로 증가했다. D1-F1 체계에 대한 동등성으로 해석할 수 없는 차이다.

2024-05-10 legacy QC 대조에서 Pair 111 positive finite mass는 **5,906.15**, 같은 6시간 strict-QC에서 **0.00023**이었다. Pair 112에서도 12,580.94→4,655.36으로 감소했다. 이 구간에서 E0 대 E3 차이의 일부는 cutoff가 아니라 역사적 QC support의 제거다.

## D21 Gaussian 및 O2 비교

Gaussian 단계는 causal evidence를 입력으로 한 **retrospective** 적합이다. 모든 설정에 동일한 D21 M1 Sum, C0 ordinary normalized SSE, A2, K8 safety budget, O2, D2-I P04 scoring을 사용했다. Primary α는 .01이며 .005/.02는 민감도 대조다. E0를 포함한 모든 모드에서 archive 초기화 없이 residual-peak 출발과 exact embedding을 사용했다. 따라서 archive 초기화를 제공한 D21의 E0 대응 결과와 D22 E0의 선택이 달라질 수 있다. 이는 evidence parity 실패가 아니다. 실제 trial history, active count, solver status와 fallback을 보존했다. 선택 모델의 Gaussian centers와 widths는 `ownership.npz`의 `parameters`에서 segment 첫 UTC 기준 시간(hour)으로 복원한다.

| 2010 α=.01 | 대표 segment requested/active | Pair 036 주 ID의 outer / trailing / lower | Pair 036 전체 배정 | Target P04 배정 |
|---|---:|---|---:|---:|
| E0 | 2/2 | 101 / 34 / 0 | 169 | 3,730 |
| E1 | 6/4 | 66 / 29 / 35 | 131 | 3,918 |
| E2 | 4/4 | 97 / 34 / 0 | 170 | 3,845 |
| E3 | 2/2 | 101 / 34 / 0 | 169 | 3,706 |
| E4 | 6/6 | 68 / 30 / 27 | 126 | 3,742 |
| E5 | 4/4 | 95 / 34 / 0 | 168 | 3,825 |

Reference 전체 outer/trailing/lower는 102/34/35개이고 고립 patch 3개는 이 frame에서 여섯 설정 모두 미배정이었다. E1이 대상일 전체에 더 많은 patch를 배정했지만 대표 주 ID의 outer coverage와 낮은 PA 분리는 악화됐다. E2/E5는 두 속성이 유지되는 경우가 있었으나 E0의 outer count에 못 미쳤다. Pair 049에서 positive-only raw weak signal은 약 776이었지만 공통 cold-start의 E0/E3 K2가 이 약신호를 거의 설명하지 못했다. Gaussian fit의 약신호 누락과 입력 evidence 부족은 구분했다. 실제 O2 fractions는 full original radial evidence를 보존하며 residual competitor를 유지했다.

## 재현과 WSL 열기

```bash
cd /home/aababc/stereo_cor2_ret
export PYTHONPATH="$PWD:/home/aababc/stereo_cor2_clean"
export MPLBACKEND=Agg MPLCONFIGDIR=/tmp/ret-d22-mpl OPENBLAS_NUM_THREADS=1
export NUMBA_CACHE_DIR=/tmp/ret-d17-numba
PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
run() { "$PY" -m experiments.ret_tracking.run_d22_online_ret --run-id repro01 "$@"; }
review() { "$PY" -m experiments.ret_tracking.d22_ret_review --run-id repro01 "$@"; }
run setup
for DAY in 20101212 20240503 20240510; do
  run inputs --date "$DAY"
  run evidence --date "$DAY" --mode E0
done
review synthetic
for DAY in 20101212 20240503 20240510; do
  for MODE in E1 E2 E3 E4 E5; do
    run evidence --date "$DAY" --mode "$MODE"
  done
done
for MODE in E0 E1 E2; do review strict_qc --mode "$MODE"; done
for MODE in E3 E5; do
  for TAU in 1.5 6; do
    run evidence --date 20101212 --mode "$MODE" --tau "$TAU"
  done
done
"$PY" -m experiments.ret_tracking.d22_initialization_cost --run-id repro01
review tracking_sensitivity --date 20101212
for DAY in 20101212 20240503 20240510; do
  for STAGE in tracking summarize plots animate; do
    review "$STAGE" --date "$DAY"
  done
done
"$PY" -m pytest -q tests/test_d22_online_evidence.py \
  tests/test_ret_{pa_time_count,pa_time_overlap,pa_time_loss,pa_time_model,minimal_fuzzy,track_output,region_relationships,velocity_affinity,direct_fuzzy,fuzzy_connectivity,local_motion,region_connectivity}.py \
  tests/test_d{10_motion_masks,9_outward_ridges,8_evidence_volume,7_sequential_gaussian,6h_height_gaussian,6_angular_tracker,5_angular_profile_fitting}.py \
  > experiments/ret_tracking/results/ret_d22_signed_online_evidence/repro01/regression.log
review verify
```

```bash
OUT=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d22_signed_online_evidence/v01
open_wsl() { explorer.exe "$(wslpath -w "$1")"; }
for DAY in 20101212 20240503 20240510; do
  for FIG in six_way_evidence six_way_log_display polarity_decomposition \
      E3_recursive_comparison E4_recursive_comparison E5_recursive_comparison gaussian_projection_comparison; do
    open_wsl "$OUT/$DAY/figures/$FIG.png"
  done
  for KIND in evidence ownership; do
    open_wsl "$OUT/$DAY/animations/$KIND/tracking.gif"
    open_wsl "$OUT/$DAY/animations/$KIND/tracking.zip"
  done
done
open_wsl "$OUT/20101212/figures/representative_frames.png"
open_wsl "$OUT/20240510/finite_strict_QC_sensitivity.csv"
(cd "$OUT" && sha256sum -c --quiet artifacts.sha256)
```

## 계산 프로파일

2010 Pair 049의 동일 직접 score를 1/4/8/12/17개 causal 샘플에 재계산할 때 0.43/1.25/1.90/2.43/2.93초였다. 시점별 입력 snapshots의 data+valid 배열은 frame당 181,800 bytes다. Recurrence의 persistent outward state는 history 길이와 무관하게 **58,176,000 bytes (55.5 MiB)**였다. 이 크기에는 진단 배열, 임시 interpolation buffer, static matched-support 계산이 포함되지 않는다. Init benchmark에서 입력 읽기는 0.18초, outward 초기 상태 allocation은 약 0.00006초, 첫 update는 0.062초였다. 최초 direct 호출과 그 뒤 재호출은 cache 상태가 달라 직접 속도 우위로 해석하지 않았다. 날짜·설정별 `timing.csv`에 dispatch한 실제 history frame 수, update wall time 및 원 cadence segment가 있다.

2024 controls도 같은 저장 관측을 사용했다. 2024-05-03 Pair 121의 E0/E1/E2 전체 mass는 **361.8/591.5/535.2**, Pair 124는 **773.4/901.3/452.3**이었다. 2024-05-10 Pair 134는 **4,783.4/6,006.5/3,558.8**이었다. 특정 frame에선 negative-only가 더 큰 양의 motion discrimination을 냈다. 그 관측만으로 구분된 CME outer front의 개선을 인정하기는 어렵다. 세 날짜의 대상일 finite 합계에서 E2가 E0보다 작았고, 2010년의 약신호와 외곽 진단에서도 E2가 작았다.

재귀 오차는 날짜와 polarity에 따라 크게 달랐다. 예를 들어 2024-05-03 대상일의 absolute-input hybrid는 direct mass **26,771**에 대해 hybrid mass **96,266**이었다. 전체 valid 대상일 cell의 `Σ|hybrid−direct| / Σdirect`는 **2.656**이었다. Positive-input의 같은 비율도 **0.771**이었다. 이는 단순한 전체 계수 차이로 해결되지 않는다. 같은 날짜 absolute-input의 평균 frame map correlation은 0.474였다.

## 2024 archived interval 비교

기존 raw evidence 진단 구간인 2024-05-03 Pair 100–124와 2024-05-10 Pair 120–137을 사용했다. 각 셀의 값은 E0/E1/E2/E3/E4/E5 순이다.

| 날짜 | 양의 evidence 합계 | 인접 PA cosine | 평균 radial width (px) | 양의 cell에서 선택된 속도 평균 (km/s) |
|---|---|---|---|---|
| 20240503 | 39042 / 24504 / 13041 / 37775 / 23162 / 12263 | .86 / .82 / .79 / .85 / .79 / .77 | 23.44 / 25.76 / 23.23 / 22.80 / 25.46 / 21.53 | 609 / 642 / 608 / 785 / 821 / 816 |
| 20240510 | 71576 / 67814 / 48305 / 71215 / 67424 / 48547 | .94 / .95 / .92 / .94 / .95 / .92 | 22.72 / 24.05 / 21.11 / 22.70 / 23.88 / 20.96 | 435 / 421 / 453 / 440 / 425 / 460 |

두 날짜에서 absolute 입력의 구간 합계와 PA continuity가 positive baseline보다 낮았다. Negative-only의 평균 radial width는 넓었지만, motion discrimination이 검출한 폭이며 물리적 CME 폭으로 해석할 수 없다. 2024-05-03의 unlimited 모드에서 셀 평균 선택 속도가 모두 증가했다. 그 변화 역시 개별 CME의 속도 개선을 입증하지 않는다. 기존 P04 footprint와 양의 evidence의 겹침은 아래의 별도 표에 기록했다.

## 대상일 정량 비교

| 날짜 | 입력 | 직접 evidence 합계 | 감지 패치 바깥 비율 | 인접 PA cosine | 선택 K (segment 순) | O2 할당 patch-frame |
|---|---|---:|---:|---:|---|---:|
| 20101212 | E0 | 222,333.0 | 71.5% | 0.950 | 4/2/4/2/4/2/3 | 3,730 |
| 20101212 | E1 | 137,626.0 | 68.7% | 0.926 | 3/1/3/6/3/6/3 | 3,918 |
| 20101212 | E2 | 117,566.5 | 56.5% | 0.936 | 2/4/7/4/5/4/2 | 3,845 |
| 20101212 | E3 | 223,381.6 | 71.5% | 0.950 | 4/2/4/2/5/2/3 | 3,706 |
| 20101212 | E4 | 135,390.1 | 68.0% | 0.926 | 3/1/3/6/3/6/3 | 3,742 |
| 20101212 | E5 | 116,886.4 | 56.0% | 0.937 | 2/4/7/4/5/4/2 | 3,825 |
| 20240503 | E0 | 70,053.3 | 53.6% | 0.834 | 6/2 | 3,791 |
| 20240503 | E1 | 41,104.6 | 75.3% | 0.807 | 3/7 | 5,408 |
| 20240503 | E2 | 27,804.8 | 44.9% | 0.797 | 3/1 | 3,183 |
| 20240503 | E3 | 68,502.8 | 52.2% | 0.826 | 6/3 | 6,320 |
| 20240503 | E4 | 39,231.0 | 74.0% | 0.790 | 4/4 | 5,578 |
| 20240503 | E5 | 26,771.3 | 41.6% | 0.783 | 3/2 | 5,632 |
| 20240510 | E0 | 210,722.6 | 60.4% | 0.952 | 7/3/5 | 7,114 |
| 20240510 | E1 | 125,994.7 | 66.9% | 0.954 | 6/2/2 | 6,796 |
| 20240510 | E2 | 103,814.4 | 45.7% | 0.932 | 8/3/3 | 5,761 |
| 20240510 | E3 | 167,430.3 | 64.9% | 0.920 | 7/5/5 | 7,156 |
| 20240510 | E4 | 117,375.6 | 63.9% | 0.926 | 6/2/2 | 6,767 |
| 20240510 | E5 | 87,905.8 | 48.0% | 0.896 | 8/3/3 | 6,182 |

바깥 비율은 동일한 Cartesian raster에서 감지 patch 밖의 양의 evidence 질량 / 전체 질량이다. 미감지 CME와 배경을 포함한다. 인접 PA cosine은 같은 cadence 구간의 관측을 비교했다. K는 날짜별 cadence segment 전체에서 선택했고 patch-frame 합계는 target-day에서만 집계했다.

## τ 민감도 (2010-12-12)

| 모드 | τ (h) | Pair 34 outer | Pair 49 outer | 대상일 전체 mass | 선택 K (segment 순) |
|---|---:|---:|---:|---:|---|
| E3 | 1.5 | 11.9 | 77.1 | 123,198.7 | 4/2/5/2/5/2/5 |
| E3 | 3 | 13.4 | 194.0 | 223,381.6 | 4/2/4/2/5/2/3 |
| E3 | 6 | 14.3 | 525.5 | 321,084.0 | 4/2/3/4/3/6/3 |
| E5 | 1.5 | 20.7 | 90.8 | 70,014.6 | 2/4/4/4/4/5/2 |
| E5 | 3 | 22.8 | 197.0 | 116,886.4 | 2/4/7/4/5/4/2 |
| E5 | 6 | 23.8 | 407.6 | 163,808.8 | 2/4/5/6/5/4/2 |

## 실행 시간과 메모리

| 날짜 | E0–E5 전체 evidence 처리 (초) | Gaussian 처리 (초) | 영상 생성 (초) | evidence max RSS (MiB) | Gaussian RSS (MiB) |
|---|---|---:|---:|---:|---:|
| 20101212 | 83/87/86/103/105/103 | 70.7 | 12.0 | 849.8 | 299.0 |
| 20240503 | 298/346/378/1251/1347/1267 | 118.7 | 11.8 | 1209.5 | 447.8 |
| 20240510 | 301/342/376/1247/1335/1244 | 145.2 | 11.8 | 1157.9 | 435.9 |

작업은 일부 병렬로 실행했다. Evidence 시간에는 parity 계산과 압축 저장이 포함되며, 영상 시간은 GIF·PNG·ZIP export를 포함한다.

τ를 1.5→3→6 h로 늘렸을 때 E3의 Pair 049 약한 PA 200–220° signal mass는 365.5→775.6→1244.9로 증가했고, E5는 127.7→289.5→517.6이었다. E3의 인접 PA cosine도 .916→.950→.963으로 증가했다. 동시에 E3의 P04 외부 evidence 비율은 67.4→71.5→74.2%, E5는 52.6→56.0→60.1%로 증가했다. P04 외부 증가는 잔류 배경 가능성을 보여 주지만 실제 ghost와 미감지 전파를 분리하지 못한다. 이 결과로 최적 τ를 선정하지 않았다.

## 검증과 판단

- 원 D8 E0 339 frames에서 projection과 validity 일치. D21 checkpoint의 artifact 945개 및 기존 회귀 65개 검증. D22 통합 회귀 **70개 통과**, 결과 파일 **1,164개 SHA-256 일치**.
- 날짜별 두 GIF와 PNG ZIP을 검증했다. 영상당 frame 수는 33/43/43이고, 날짜 밖 관측 30/95/95개는 export에서 제외했다. 2024-05-10 대상일 QC 제외 12개는 상태를 표시해 남겼다. UTC·pair 순서, GIF frame 수, ZIP 파일 순서와 CRC가 일치했다.
- Absolute 입력은 일부 시점에서 초기 outer band의 수치를 올렸지만, 세 날짜의 대상일 mass는 모두 감소했다. 2010 Pair 036 주 ID의 outer patch는 E0 101개, E2 97개, E5 95개였다. Negative-only는 별도 구조를 드러내기도 했으나 대표 주 ID의 outer coverage를 낮췄다.
- Direct unlimited는 효과가 날짜와 구간에 따라 달랐다. 2010 positive continuity는 같은 수준이었고 2024-05-10은 QC history 차이까지 포함하면 떨어졌다. Direct 결과를 기준으로 삼았으며, recursive outward hybrid는 오차가 커 실험실 진단으로만 사용했다. Gaussian model selection과 O2 평가는 D21과 동일하게 retrospective다.
- 원래 PA×radius grid의 시간별 projection, 선택 속도, 두 hypothesis의 score와 support는 저장했다. Velocity channel별 전체 4D 배열은 저장하지 않았다. P04 footprint와 기존 참조 ID는 상대 비교용이며 물리적 ground truth는 없다.
- 이 실험에서는 E0를 대체할 근거를 얻지 못했다. Protected main HEAD 및 clean status를 재확인했다. D22는 로컬 변경 상태며 GitHub push는 없었다.
