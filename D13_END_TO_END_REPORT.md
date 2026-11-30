# RET D13 | End-to-end CME 추적 평가

D13 seed-independent 연결을 세 관측일의 **전체 339개 관측**에서 실행했다. 대상일과 원 archive warm-up을 모두 포함했다. D13-L/M/H(affinity 0.3/0.5/0.8)의 retrospective, causal을 독립적으로 내보냈다. 중앙 비교는 D13-M이며 운영 설정은 선택하지 않았다. 각 날짜의 side-by-side GIF와 causal/retrospective GIF에서 같은 UTC, Pair ID, QC 및 원본 RD를 비교할 수 있다.

## 구현과 검증

D16 v03의 102개 SHA-256 및 기존 회귀 36개를 검증했다. D16 보고서·설정·manifest의 local checkpoint는 **30969b45bcc150a22eea8607c2d95e54bdf4856a**, annotated tag는 **ret-d16-verified**다. End-to-end 실행 source는 **9ce13c72181c19c99328e24667636a16baa5a79c**다. [D16 보존 기록](experiments/ret_tracking/docs/RET_D16_CHECKPOINT.md)

D13 F1_S1_R2, D10 M2A1 height 2, hybrid M2B와 기존 chronological alias 로직을 재사용했다. Retrospective count는 세 날짜의 D13 sweep과 일치했다. 0.5/0.8의 저장 retrospective labels와 causal published snapshots는 정확히 재현됐다. D13-L causal은 저장 affinity의 기존 알고리즘을 0.3에서 실행한 결과다. Pair 036은 0.5의 ID 3/4가 288/30 core voxels, 0.8의 ID 8/9가 288/30이었다. Reference를 연결 입력에 쓰지 않았다.

Cartesian adapter는 canonical north-up pixel center에서 circular PA와 radius에 해당하는 가장 가까운 polar cell을 선택한다. RD/RET valid 및 radial cell extent를 모두 적용한다. Basin conflict의 부가 cell은 owner 0과 별도 mask로 보존한다. 기존 검출 P04의 4×4 footprint에 투영된 positive owner ID가 하나이고 conflict pixel이 없을 때 P04에 그 ID를 붙였다. 여러 ID 또는 basin conflict가 있으면 보류했다. Candidate ID, 겹친 pixel 수 및 무배정 이유를 CSV에 기록했다. Overlay의 색은 patch ID 배정을 보여준다. 개별 Cartesian region support는 별도 패널과 mask에 있다. 원 검출 밖에 새 P04를 만들거나 recovery를 적용하지 않았다.

CPA는 core RET mass의 circular mean, PA 양쪽 경계와 폭은 occupied bins를 포함하는 최단 원호다. Occupied bins는 별도 저장한다. Radial P10/P50/P90은 core RET mass의 weighted quantiles이고 leading 값은 실제 최대 지원 radius 및 그 위치의 PA다. RD의 dashed lines는 기하학 안내선, +는 observed core extremum이다. 인접 관측의 height difference를 실제 Δt 및 radial calibration으로 변환한 속도는 descriptive다. Causal merge에서는 과거 frame의 published ID를 유지하고 survivor/absorbed 및 최종 alias를 별도 저장했다. Motion confirmation은 그 frame에서 qualified archived R1 위치가 해당 ID에 들어온 경우만 기록했다.

## 전체 추적 결과

숫자는 날짜별 전체 sequence의 provisional ID이며 physical CME 수와 구분한다. P04는 target-day frame에서의 patch instance 합이다.

| 날짜 | Retrospective IDs L/M/H | Causal IDs L/M/H | D13-M retrospective P04 | D13-M causal P04 | 동일 입력 A5b B0 P04 |
|---|---:|---:|---:|---:|---:|
| 20101212 | 7 / 13 / 82 | 21 / 39 / 176 | 1,636 / 4,697 | 1,214 / 4,697 | 3,584 / 4,697 |
| 20240503 | 13 / 18 / 56 | 26 / 34 / 67 | 808 / 10,209 | 415 / 10,209 | 8,683 / 10,209 |
| 20240510 | 13 / 26 / 103 | 43 / 85 / 187 | 2,649 / 7,960 | 1,627 / 7,960 | 7,259 / 7,960 |

D13-M causal의 prior-ID merge는 22/6/41건이었다. D13-M retrospective의 관측당 최대 active IDs는 3/4/6, causal은 8/9/25였다. 전체 sequence에서 D13-M retrospective ID 중 한 번도 P04를 배정받지 못한 ID는 8/8/14개, causal은 26/16/39개였다. 한 관측짜리 causal IDs도 31/15/63개였으며 export에서 제거하지 않았다. D13-M retrospective core→hybrid는 original valid RET mass의 10.2→38.6%, 4.0→18.9%, 8.0→29.4%였다. Causal hybrid는 25.3/10.2/17.6%였다. 모든 ID의 birth/lifetime, forward gaps, FOV contact, conflict 및 unassigned evidence를 검토용 표에 남겼다.

- **2010-12-12.** Pair 15는 비었고 Pair 32의 warm-up ID는 4.5 h gap 뒤 Pair 33에 이어지지 않았다. Pair 036 D13-M retrospective에서 main ID 3은 118개 패치, 이웃 ID 4는 11개를 배정받았다. ID 3은 CPA 108.84°, width 74°, observed front 8.24 Rs였다. 같은 frame causal은 348/435/453에 총 90개 패치를 배정했고, Pair 37 이후 435/453이 348의 alias가 됐다. Pair 38–40의 약화된 outer reference overlap은 별도의 graph merge로 해석하기 어렵다. ID 3의 최대 supported radius는 Pair 41–42에서 약 15.0 Rs에 달했고 Pair 43에서 11.9 Rs로 떨어졌다. 이는 가장 바깥 지원이 바뀐 관측이며 물리적 후퇴 속도로 해석하지 않는다. Pair 49에서도 원래 D13 radial affinity를 적용했다.
- **2024-05-03.** Pair 100/121/124에는 각각 101/216/269개 P04가 있었지만 D13-M inherited core는 비었고 두 모드 모두 배정 0이었다. Region tracking의 분류 성능으로 셀 수 없는 upstream support loss다. A5b와 가장 큰 coverage 차이가 나므로 full-date 비교가 중요하다.
- **2024-05-10.** Pair 120은 gap 직후에 support가 없었다. Pair 134 D13-M retrospective의 NE ID 20은 CPA 22.90°, width 25°, 45개 배정이었다. Causal ID 6566은 CPA 22.89°, width 24°, 44개 배정이었다. Pair 137에서 여러 retrospective 구조가 나오지만 causal 노출 수는 더 작았다. 높은 affinity는 모든 날짜에서 provisional component를 늘렸고 target-day 배정량은 감소했다.

A5b 비교는 기존 E1 B0 pre-Recovery owners를 사용했다. 2010 pilot01, 20240503 matrix01, 20240510 matrix02에서 RD manifest, RD/valid 배열, WCS, 원 P04 및 QC metadata hashes가 일치했다. E1의 B0는 main A5b의 PA-width-weighted CPA, 최소 8개 P04 component, 4 px gate, max 1 missed frame 및 QC 종료 설정이다. 비교를 위해 다시 실행하지 않았다. 높은 A5b coverage가 물리 identity 정확도를 보증하지 않는다.

## 검토용 파일

날짜별 `comparisons/retrospective`와 `comparisons/causal`에 L/M/H side-by-side가 있다. `comparisons/causal_retrospective`는 D13-M 두 모드, `comparisons/a5b`는 D13-M causal 대 archived A5b다. `<D13-L|D13-M|D13-H>/<mode>/`에는 1440×584 PNG 전 프레임, GIF/PNG ZIP/contact sheets, complete track tables, ownership masks와 3D/lifetime/height-time overview가 있다. Native RD는 리사이즈 없이 삽입했다. 각 방법의 숫자 ID와 색 일치를 physical correspondence로 해석하지 않는다.

[결과 전체](experiments/ret_tracking/results/ret_d13_end_to_end_tracking/v01/) · [Configuration](experiments/ret_tracking/results/ret_d13_end_to_end_tracking/v01/configuration.json) · [요약 CSV](experiments/ret_tracking/results/ret_d13_end_to_end_tracking/v01/benchmark_summary.csv)

## 검증과 재현

회귀 테스트는 40개 모두 통과했다(3.35 s). 내보낸 GIF/ZIP 30쌍의 frame count, PNG 목록 및 ZIP CRC를 검사했다. manifest의 3,809개 SHA-256 항목도 모두 일치했다. 총 PNG 3,390개이며 대표 diagnostic frames를 직접 확인했다. 모든 트랙의 측정과 애니메이션은 저장되어 있으며 시각적으로 판단해야 할 physical associations는 연구자 검토가 필요하다. 높은 affinity에서 많은 provisional ID가 동시에 표시되어 라벨이 겹치는 프레임이 있다. 33개 단계의 누적 실행 시간은 481.87 s, 관측 peak RSS는 648.62 MiB였다. 누적 시간은 병렬 실행 시간을 합산한 값이다.

보존된 입력과 기록된 source revision에서 Bash로 재현한다. 기존 v01과 다른 run ID를 사용한다.

```bash
cd /home/aababc/stereo_cor2_ret
export PYTHONPATH="$PWD:/home/aababc/stereo_cor2_clean"
export MPLBACKEND=Agg MPLCONFIGDIR=/tmp/ret-track-mpl
export NUMBA_CACHE_DIR=/tmp/ret-d16-numba OPENBLAS_NUM_THREADS=1
PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
run() { "$PY" -m experiments.ret_tracking.ret_experiment regions --policy tracking --run-id repro01 "$@"; }
run --stage setup
for DAY in 20101212 20240503 20240510; do
  run --stage "$DAY"
  for KEY in D13-L D13-M D13-H; do
    for MODE in retrospective causal; do
      run --stage render --date "$DAY" --configuration "$KEY" --mode "$MODE"
    done
  done
  for KIND in retrospective causal causal_retrospective a5b; do
    run --stage comparison --date "$DAY" --comparison "$KIND"
  done
done
run --stage assemble
"$PY" -m pytest -q \
  tests/test_ret_{track_output,region_relationships,velocity_affinity,direct_fuzzy,fuzzy_connectivity,local_motion,region_connectivity}.py \
  tests/test_d{10_motion_masks,9_outward_ridges,8_evidence_volume,7_sequential_gaussian,6h_height_gaussian,6_angular_tracker,5_angular_profile_fitting}.py
```

다음 WSL 명령은 날짜별 기본 비교 GIF를 연다. `KIND`를 `causal`, `causal_retrospective`, `a5b`로 바꾸면 같은 날짜의 다른 비교가 열린다.

```bash
OUT=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d13_end_to_end_tracking/v01
KIND=retrospective
for DAY in 20101212 20240503 20240510; do
  explorer.exe "$(wslpath -w "$OUT/$DAY/comparisons/$KIND/comparison.gif")"
done
explorer.exe "$(wslpath -w "$OUT/20101212/D13-M/causal/whole_sequence_overview.png")"
explorer.exe "$(wslpath -w "$OUT/20101212/comparisons/causal_retrospective/comparison.zip")"
(cd "$OUT" && sha256sum -c --quiet artifacts.sha256)
```

Protected main은 clean 상태로 유지됐고 HEAD는 `91dc8df242f4e88c6c114acc287bc9d399324477`이다. GitHub push는 없었다.
