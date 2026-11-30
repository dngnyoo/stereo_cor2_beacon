# RET-D21 | Automatic Sequential Gaussian Model Count

## 결론

**한 번의 비개선 trial을 허용한 A2는 기존 D20 sweep의 최저 objective를 더 자주 찾았다.** 양의 α 비교 252쌍 중 A2는 34쌍에서 A1보다 낮은 J를 반환했다. 두 규칙 모두 놓친 경우가 남았고, 합성에서는 수치적으로 우수한 모델 수와 물리적 이벤트 수가 달라질 수 있었다. 최종 α와 λ는 선정하지 않았다. Retrospective 결과다.

## 보존과 실험 설정

D20 v01 SHA-256 5,300개와 기존 회귀 61개를 재검증했다. D20 source, report, configuration 및 manifest를 로컬 commit `7c01a5d4782668f75c134fdb548e1380bbc039cc`와 annotated tag `ret-d20-verified`에 보존했다. Protected main의 HEAD `91dc8df242f4e88c6c114acc287bc9d399324477`와 canonical renderer 두 파일의 hash가 일치했다. Protected main의 작업 내용과 이전 실험 산출물은 유지했고 GitHub push는 없었다.

D8 v02 원본과 검증된 PA–Time Sum을 재사용했다. 6시간 trailing history와 τ=3시간 decay를 포함한 RET 입력은 그대로 유지했다. D18 segment를 D8의 UTC, QC 및 gap으로 재구성해 일치시켰다. M1 symmetric PA–Time Gaussian과 기존 bounds, O2 및 D2-I patch sampler를 유지했다. D21의 새로운 절차는 모델 수 중단 규칙이다.

`J(K)=R+λP+αK`에서 R은 original-domain normalized SSE다. C0의 λ는 0, C1은 P_min λ=.3, C2는 P_cos λ=.1이다. Count penalty는 실제 active 수와 별개로 requested K에 적용한다. α=.001/.003/.005/.01/.02/.03/.05와 진단용 α=0을 모든 날짜와 합성에 사용했다. 절대 수치 허용 오차는 1e−12다. A1은 첫 비개선에서, A2는 연속 두 비개선에서 중단하고 best-so-far K를 반환한다. 중단과 K8 limit가 같은 trial에서 발생하면 실제 비개선 중단을 기록한다. 중단 조건에 닿지 않고 limit에 도달하면 `budget_limit`다.

## Archived replay와 실제 실행

세 날짜의 **12 accepted segments × 3 설정 × 8 α × 2 규칙 = 576회**를 D20 curve에서 replay했다. 각 기록에는 K, active count, J의 항, optimizer status, 검사한 K 수, 중단 사유, 최저 archived J와의 차이를 남겼다. K0도 검사한 count에 포함했다.

| α > 0 | A1 | A2 |
|---|---:|---:|
| Replay 수 | 252 | 252 |
| 전체 K=0–8의 최저 J를 놓친 경우 | 44 | 10 |
| 평균 검사 count | 5.718 | 6.861 |
| K8 budget-limited | 16 | 34 |
| 최대 objective gap | 0.05128 | 0.03027 |

A2는 34쌍에서 J를 개선하며 K도 바꿨다. 예를 들어 2010 segment 1, C2, α=.001에서 A1은 K2에서 돌아가 전체 sweep의 K5 대비 gap .05128을 남겼다. α=0을 포함하면 budget-limited는 A1 52회, A2 70회였다. A2는 추가 계산을 통해 더 다양한 K를 보므로 budget-limit 판정도 늘었다. 최저 archived J는 유한한 optimizer 후보의 최저값이다.

별도로 2010 대표 segment에서 α=.001/.01/.05의 18개 실제 fit을 실행했다. 각 K의 D20 bounded optimizer를 순차 호출하고 exact-zero embedding, residual 최대점, D19 동일 K 및 가능한 D20 이웃 λ의 동일 K 초기화를 검토한 뒤 조건 만족 즉시 멈췄다. 초기화 archive는 계산된 시작점이며, 이 시간은 archive 생성 비용을 포함하지 않는다. D20과 달리 D21 자체 실행에는 별도 exact-zero removal trial을 추가하지 않았다. Solver가 nonnegative bound에서 0을 반환할 수 있다. K별 solver 호출·종료·iteration·function evaluation은 JSONL에 보존했다.

18회 모두 대표 segment의 기존 sweep과 허용오차 내에서 동일한 penalized J를 반환했다. α=.01에서 C0/C1/C2 모두 K4 active 4였으며 A1은 K5, A2는 K6까지만 최적화했다. 실제 실행 평균은 A1 1.25초, A2 1.76초였고 검사 count 평균은 5.67과 6.67이었다. 실제 실행의 이 소범위에서는 A2가 선택을 개선하지 않았다. 전체 archived replay의 34회 개선과 별개 결과다.

### K8 한도 연장

양의 α에서 K8에 도달한 표적일 포함 segment를 실제로 재현하고 이미 계산한 prefix를 재사용해 K12까지 허용했다. 아래는 C0의 결과다.

| 날짜 / segment | α / 규칙 | K8 결과 K/active | 연장 결과 K/active | 마지막 계산 K | 종료 |
|---|---|---|---|---:|---|
| 20101212 / 4 | .001 / A1 | 8 / 7 | 10 / 9 | 11 | 첫 비개선 |
| 20101212 / 4 | .001 / A2 | 8 / 7 | 10 / 9 | 12 | 연속 두 비개선 |
| 20240503 / 1 | .001 / A2 | 8 / 7 | 10 / 8 | 12 | 연속 두 비개선 |
| 20101212 / 5 | 0 / A1 | 8 / 8 | 12 / 10 | 12 | budget-limited |

2010 segment 4의 J는 .12259→.12047, 20240503 segment 1은 .04627→.04533이었다. α=0의 K12는 자연 종료로 해석할 수 없다.

## 실제 P04와 대표 구간

선택된 archive 모델들의 O2 fraction을 원래 radial V에 곱했다. Component와 residual 합이 pixel 단위에서 V를 복원했고 detected P04 밖 배정은 없었다. 모든 archive 선택은 D20 P04 owner mask와 정확히 일치했다. 실제 refit 선택도 별도 ownership 및 patch 표에 남겼다. 각 K의 활성 성분이나 낮은 PA에 대한 성분 번호는 물리 ID로 해석하지 않았다.

Pairs 033–049의 α=.01 K4에서 C0/C1/C2 모두 Pair 036의 주 모델에 outer **101/102**, trailing **34/34**, 낮은 PA **3/35**개가 들어갔다. 전체 배정은 **169/175**, **164/175**, **164/175**, 고립 세 patch 중 배정은 **0/0/1**이었다. Pair 049 PA 200–220°의 원본 sum 775.94에 대해 각 재구성은 **779.73/778.56/775.62**였다. α=.02/.03의 같은 segment 선택 K3에서는 해당 대역의 fit이 사실상 0이었다. α=.001에서 C0의 K6은 Pair 036 outer/trailing 소유가 67/32개로 감소해, 낮은 count penalty가 주 구조의 조각화를 허용했다. 기존 reference는 사후 진단에만 사용했다.

아래는 α=.01에서 대상일만 집계한 P04 coverage다. D21은 recovery나 segmentation을 실행하지 않았다.

| 대상일 | 발견 P04 | C0 A1/A2 | C1 A1/A2 | C2 A1/A2 |
|---|---:|---:|---:|---:|
| 2010-12-12 | 4,697 | 3,815 / 3,815 | 3,817 / 3,791 | 3,827 / 3,790 |
| 2024-05-03 | 10,209 | 5,556 / 5,556 | 2,422 / 2,422 | 4,945 / 4,945 |
| 2024-05-10 | 7,960 | 7,049 / 7,129 | 6,523 / 6,543 | 6,582 / 6,582 |

## 합성 대조

D19/D20의 기존 합성 결과를 보존하고 같은 구조 정의를 재사용해 D21의 α grid에서 count를 평가했다. A2 α=.01의 C0/C1/C2는 빈 evidence에서 모두 K0, 분명히 떨어진 두 사건에서 모두 K2, 내부 peak가 있는 하나의 event에서 모두 K1을 선택했다. Adjacent 및 partially overlapping 두 사건은 C0 K2, C1/C2 K1이었다. Strong/weak 두 사건은 세 설정 모두 K1이었고 diffuse control은 K2/K1/K2였다. 순차 same-PA의 두 사건은 K2/K1/K2였다. 동일 PA–Time projection에 radial identity만 다른 두 사례는 모두 K1이었다. Count selection의 수치적인 성공으로 물리적인 사건 수를 식별할 수는 없다.

## 대상일 내보내기와 검증

세 날짜에서 각각 63/138/138개 원본 관측을 보존했다. 대상일 GIF와 ZIP은 manifest subset `EVALUATION`만 내보냈으며 fit 및 full-history retrospective PA–Time 배경은 그대로 유지했다. 2010년 대상일 내부 Pair 031/032는 원 QC label이 WARMUP이지만 manifest subset이 EVALUATION이라 포함했다. 2024-05-10에도 QC 제외 12개를 모두 유지했다.

| 날짜 | GIF당 대상일 frames | 생략한 대상일 외 warm-up | 첫 UTC | 마지막 UTC |
|---|---:|---:|---|---|
| 2010-12-12 | 33 | 30 | 00:24:24.018 | 23:54:24.005 |
| 2024-05-03 | 43 | 95 | 00:23:54.009 | 23:53:54.020 |
| 2024-05-10 | 43 | 95 | 00:23:54.004 | 23:53:54.017 |

각 export에 `target_manifest.csv`와 `export.json`을 남겼다. GIF **9개**, 순서 및 UTC가 일치한 PNG **357개**, ZIP CRC와 SHA-256 **945개**를 검증했다. 회귀 **65개**가 통과했다. 날짜별 replay·ownership 및 대표 actual 실행은 31.27/6.83/5.97초, fit 처리 peak RSS는 324.1 MiB, 렌더 포함 peak RSS는 339.2 MiB였다. 애니메이션은 α=.01의 archive replay를 비교한다. 작은 PA–Time 패널의 끝쪽 tick 일부가 잘릴 수 있으며 현재 UTC는 상단에 전체 표기했다.

## 재현과 WSL 열기

```bash
cd /home/aababc/stereo_cor2_ret
export PYTHONPATH="$PWD:/home/aababc/stereo_cor2_clean"
export MPLBACKEND=Agg MPLCONFIGDIR=/tmp/ret-d21-mpl OPENBLAS_NUM_THREADS=1
export NUMBA_CACHE_DIR=/tmp/ret-d17-numba
PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
run() { "$PY" -m experiments.ret_tracking.run_d21_count --run-id repro01 "$@"; }
run setup
run synthetic
for DAY in 20101212 20240503 20240510; do
  run day --date "$DAY"
  run render --date "$DAY"
done
"$PY" -m experiments.ret_tracking.run_d21_budget_extension --run-id repro01
run figures
"$PY" -m pytest -q \
  tests/test_ret_{pa_time_count,pa_time_overlap,pa_time_loss,pa_time_model,minimal_fuzzy,track_output,region_relationships,velocity_affinity,direct_fuzzy,fuzzy_connectivity,local_motion,region_connectivity}.py \
  tests/test_d{10_motion_masks,9_outward_ridges,8_evidence_volume,7_sequential_gaussian,6h_height_gaussian,6_angular_tracker,5_angular_profile_fitting}.py \
  > experiments/ret_tracking/results/ret_d21_automatic_model_count/repro01/regression.log
run verify
run assemble
```

```bash
OUT=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d21_automatic_model_count/v01
open_wsl() { explorer.exe "$(wslpath -w "$1")"; }
for F in automatic_count_curves.png count_penalty_sensitivity.png Pair036_comparison.png synthetic_counts.png; do
  open_wsl "$OUT/diagnostics/$F"
done
for C in C0 C1 C2; do
  for RULE in A1 A2; do
    open_wsl "$OUT/diagnostics/${C}_${RULE}_selected_components.png"
  done
  for DAY in 20101212 20240503 20240510; do
    open_wsl "$OUT/$DAY/renders/$C/tracking.gif"
    open_wsl "$OUT/$DAY/renders/$C/tracking.zip"
  done
done
open_wsl "$OUT/budget_extension.csv"
(cd "$OUT" && sha256sum -c --quiet artifacts.sha256)
```
