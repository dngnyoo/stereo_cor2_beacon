# RET 원본 3D evidence 투영과 시각 검토

**2010-12-12 Pair 034의 원본 RET에는 이미 뚜렷한 신호가 있다.** 이후 약 PA 100–120°에서 보이는 바깥쪽과 후행 신호는 PA–Time에서 겹치지만, 고정 PA의 Radius–Time 단면에서는 반경과 시간 변화가 다르게 나타난다. 이웃의 낮은 PA 신호는 별도 각도 대역으로 보이며 후반부에는 전체 Radius–Time max의 밝은 대각선에 크게 기여한다.

## 입력과 표시

D8 v02의 `evidence_volume.npz`를 세 날짜에 그대로 사용했다. 시간축은 원래 UTC이며, 그림에는 median cadence의 절반까지만 관측 cell을 늘려 관측 사이의 긴 공백을 회색으로 남겼다. QC 제외와 RET unavailable도 회색으로 표시한다. 검은 값은 유효한 0이다. PA는 0–359°의 circular 좌표, radius는 원본 R☉ 좌표다. 원래 px 좌표와 ns timestamps도 NPZ에 기록했다. P04와 RD는 애니메이션의 독립 패널에만 사용했다.

| 날짜 | 전체 archive | Accepted | Accepted warm-up¹ | 누적 interval | Interval 관측 수 |
|---|---:|---:|---:|---|---:|
| 2010-12-12 | 63 | 63 | 30 | Pairs 033–049 | 17 |
| 2024-05-03 | 138 | 138 | 95 | Pairs 100–124 | 25 |
| 2024-05-10 | 138 | 126 | 95 | Pairs 120–137 | 18 |

¹ Warm-up은 요청일 밖의 manifest subset 기준이다. 관측의 원 QC label은 별도로 저장했다. 2024-05-10의 QC 제외 12개 관측도 animation과 observation table에 남겼다. 두 2024 interval은 기존 검토 구간을 포괄하는 display selection이다.

Sum과 max는 원래 전체 해상도에서 valid samples만 사용해 계산했다. Support가 0인 곳의 sum/max는 NaN이다. PA–Time의 valid radial count, Radius–Time의 valid angular count, PA–Radius의 valid observation count를 `valid_support.png` 및 날짜별 `projections.npz`에 넣었다. PA–Radius time-sum은 관측값의 합이고 시간 간격으로 가중하지 않았다. Linear와 log-display는 패널마다 같은 절대 최댓값을 사용한다. Log는 `log1p` 표시이며 0도 표시한다. Interval과 전체 sequence는 날짜 안에서 같은 projection별 scale을 공유한다. 날짜가 다르면 colorbar의 수치를 기준으로 비교해야 한다.

3D 정적 그림에는 PA–Radius와 Radius–Time 단면, 5개 관측의 stacked planes, point cloud가 있다. Plane은 PA 4°/radius 3-bin 간격, cloud는 time/PA/radius index 2/6/4 간격으로 일정하게 샘플링했다. Point opacity는 해당 날짜의 스케일에서 `0.04 + 0.76 sqrt(score/max)`이며 valid zero도 포함했다. Interactive viewer는 별도의 규칙적 표시 격자 3/8/5를 사용한다. 이 샘플링은 원래 배열과 모든 수치 투영에 영향을 주지 않는다. 애니메이션 상단은 현재 관측, 하단은 미래 관측을 포함하는 retrospective context다.

## 관측에서 보이는 구조

- **Pair 034.** Pair 033은 동일 절대 스케일에서 거의 어둡다. 05:54 UTC Pair 034에는 PA 약 90–130°, 반경 약 4–6 R☉에서 밝은 구조가 나타난다. 이 시점의 신호는 projection이나 association을 추가하기 전 원본 slice에서 직접 확인된다.
- **PA–Time sum과 max.** 두 표시 모두 outer와 trailing이 공유하는 PA 90–130° 대역을 대체로 하나의 넓은 띠로 보인다. 낮은 PA 약 25–55°는 시각적으로 구별되고, 특히 max에서 나중에 강해진 좁은 띠가 잘 드러난다. Sum은 넓거나 희미한 증거를 누적하므로 띠가 더 넓어 보이고 diffuse background도 밝아진다. Max는 같은 PA에서 동시에 관측된 두 반경 중 밝은 값만 남긴다.
- **Radius–Time의 각도 의존성.** PA 100°/110°에서는 빠르게 큰 반경 쪽으로 이동하는 띠와 더 낮은 반경의 완만한 띠를 함께 볼 수 있다. 87°/96°에서는 바깥쪽 띠가 선명하고, 120°에서는 두 신호가 더 넓게 겹쳐 보인다. PA 40°에는 주 대역과 다른 시간과 반경에서 밝아지는 구조가 있다. Full angular max에서는 그 구조와 주 대역 사이의 출처가 사라진다. 2024-05-10에서는 관측 공백 뒤 PA 24°의 outward streak가 잘 보이며 PA 90°의 강한 신호는 주로 더 이른 시각에 나타난다.
- **Pairs 038–044.** PA 90–130°의 바깥쪽 증거가 큰 반경으로 이동하면서 희미해지고, 후행 증거는 더 안쪽에 남는다. 고정 진단 구간 PA 87–135°·7–12 R☉의 raw sum은 Pairs 038/040/042/044에서 약 5,499/3,680/2,499/1,565였다. 이 감소에는 신호가 고정 반경 범위를 통과하는 효과도 들어 있다. 같은 PA의 4–7 R☉ 합은 1,628/827/381/166으로 줄었고, 낮은 PA 25–55°의 전체 반경 합은 1,344/3,527/5,218/6,139로 늘었다. 이 수치는 고정 구간의 관측 증거이며 front strength, CME 질량, FOV exit의 판정값으로 사용하지 않았다.
- **시간 누적의 한계.** PA–Radius 누적에서는 앞서 나타난 주 대역, 뒤에 강해진 낮은 PA 대역, 약 210°의 희미한 구조가 함께 나타난다. Time-max도 각 위치의 최대가 언제 발생했는지 보존하지 않는다. 현재 구조의 공간 모양은 동기화한 RD와 단일 PA–Radius, 반경 방향 시간 변화는 PA별 Radius–Time에서 가장 잘 보였다. 어느 투영도 물리적 CME identity를 확정하지 않는다.

## 보존, 재현과 WSL 열기

D17 artifact SHA-256 1,599개를 확인했고 회귀 테스트 44개를 다시 통과했다. D17은 로컬 commit `26cfae5988fc617502205d34109656ecf35cad81` 및 annotated tag `ret-d17-verified`에 보존했다. E1 B2 OFF, D13-L, D17 결과는 입력 graph나 mask로 사용하지 않았다. Protected main HEAD는 `91dc8df242f4e88c6c114acc287bc9d399324477`이며 canonical renderer hashes가 일치했다. Push는 없었다.

```bash
cd /home/aababc/stereo_cor2_ret
export PYTHONPATH="$PWD:/home/aababc/stereo_cor2_clean"
export MPLBACKEND=Agg MPLCONFIGDIR=/tmp/ret-raw-mpl OPENBLAS_NUM_THREADS=1
PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
MOD=experiments.ret_tracking.render_raw_evidence_projections
"$PY" -m "$MOD" setup --run-id repro01
for DAY in 20101212 20240503 20240510; do
  "$PY" -m "$MOD" "$DAY" --run-id repro01 || break
done
"$PY" -m "$MOD" assemble --run-id repro01

# WSLg에서 3D 회전·확대와 관측·PA 슬라이더
MPLBACKEND=TkAgg "$PY" -m "$MOD" 20101212 --interactive
```

```bash
OUT=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_raw_evidence_projections/v01
open_wsl() { explorer.exe "$(wslpath -w "$1")"; }
for DAY in 20101212 20240503 20240510; do
  for F in orthogonal_projections_linear.png orthogonal_projections_log.png \
           valid_support.png evidence_volume_3d.png radius_time_PA_slices.png \
           representative.gif representative.zip; do
    open_wsl "$OUT/$DAY/$F"
  done
done
for F in Pairs033_049_projections.png Pairs033_049_observations.png \
         Pairs033_049_animation.gif Pair036_raw_evidence.png \
         Pair036_PA_radius_time_slices.png radius_time_PA_10deg_contact_sheet.png; do
  open_wsl "$OUT/20101212/$F"
done
for DAY in 20240503 20240510; do
  open_wsl "$OUT/$DAY/interval_projections.png"
done
(cd "$OUT" && sha256sum -c --quiet artifacts.sha256)
```

## 검증 결과

세 날짜의 모든 sum·max·support 배열을 원본 valid data의 직접 축 연산과 정확히 대조했다. Accepted 관측의 PA–Time 결과는 D8에 저장된 radial reductions와도 정확히 일치했다. 4개 GIF, 356개 sequence PNG와 각 ZIP의 frame count 및 CRC, 411개 artifact SHA-256을 모두 확인했다. 2024-05-03의 첫 렌더가 중단되어 분리된 임시 경로에서 다시 렌더했고, 검증이 끝난 결과만 v01에 넣었다. 성공한 날짜별 실행은 34.97 / 45.21 / 48.37초, 최대 RSS는 496.3 MiB였다. 3D viewer의 초기 렌더와 두 slider callback은 검증했다. WSLg 창에서의 마우스 조작은 직접 확인하지 않았다.
