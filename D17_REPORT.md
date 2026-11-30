# RET-D17 | Minimal Fuzzy Tracking

## 범위와 보존

D8 v02의 절대 RET를 입력으로 삼아 세 날짜 전체 339개 관측을 비교했다. 대상은 2010-12-12, 2024-05-03, 2024-05-10이며 같은 날짜의 D13-L retrospective와 causal을 각각 대조했다. Primary affinity cut은 세 날짜 공통 0.3이며 0.5와 0.8도 동일한 graph에서 계산했다.

D13 end-to-end v01의 SHA-256 3,809개와 변경 전 회귀 테스트 40개를 검증했다. Local checkpoint는 `558f01c2d17741c379c99235978463af663ef9b4`이고 annotated tag는 `ret-d13-end-to-end-verified`다. 이 checkpoint를 기반으로 실행했으며, D17 source 파일과 입력의 정확한 SHA-256을 v01 configuration에 남겼다. Protected main의 HEAD는 `91dc8df242f4e88c6c114acc287bc9d399324477`이다. Canonical visualization과 tracking comparison의 SHA-256은 각각 `bb8fa3061b6c6bfef058268f5c7ff72c4437a8b1ca93ef83959570d52d55077e`, `1aeb6dc8364e1ce1f2d6653d3d607ff69466ae6ddd13adae3ea9e3901f634948`였다.

## Graph와 patch ownership

Vertex는 원본 D8 evidence가 finite하고 원래 validity를 만족하며 값이 0보다 큰 voxel이다. D13 observation audit의 accepted segment를 그대로 사용했다. 같은 관측에서는 PA circular wrap을 갖는 8-neighbor의 `min(Vi,Vj)/max(Vi,Vj)`를 썼다. 시간 후보는 동일 valid segment의 연속 관측, PA ±1 bin, radial shift 0부터 2000 km/s 상한까지다. 기존 D13와 같이 UTC 간격과 radial pixel calibration에서 상한을 계산하고 nearest bin으로 반올림한 뒤 grid 길이로 제한했다. QC break, unavailable frame, observation gap은 segment 경계로 유지했다.

Temporal affinity는 정렬한 5×5 neighborhood에서 `Σ min(Vi,Vj)/Σ max(Vi,Vj)`다. D13 F1의 공통 지원 조건은 두 관측 모두 valid이고 양쪽 support가 양수인 대응 위치가 최소 2개라는 것이다. 원래 D13은 M2A1 이진 support를 사용했고 D17은 모든 valid positive RET support를 사용한다. Valid zero는 공통으로 관측된 값으로 분모에 반영되고, 한쪽이라도 invalid하거나 radius grid를 벗어난 위치는 합에서 제외된다. PA는 양쪽 window에서 모두 wrap한다. Neighborhood의 절대값을 유지했다.

각 cut 이상 edge를 모두 union-find에 반영했다. 이 component는 maximum-spanning forest를 동일 affinity에서 자른 결과와 동등하다. 시간 edge는 연속 관측의 한 shift씩 계산했다. 세 cut은 각 edge의 같은 affinity를 공유한다. Retrospective는 전체 관측이 연결된 뒤 ID를 기록한다. Causal은 각 관측까지의 graph에서 현재 voxel ID를 발행한다. 이미 발행한 ID 사이의 결합은 최소 원본 vertex ID를 survivor로 하여 merge·alias를 남긴다. 과거 mask 값은 그대로 보존한다. Singleton도 저장했다.

Cartesian projection과 P04 scoring은 D13 adapter를 재사용했다. Canonical north-up pixel center를 nearest polar cell로 옮기고 공통 RD·RET validity를 적용했다. 기존 4×4 detected P04 내부의 양수 owner가 한 ID에 일치하면 배정한다. 여러 ID가 만나면 ambiguity로 보류하고 positive support가 없으면 미배정한다. Graph에는 P04가 입력되지 않는다. 저장된 Cartesian support와 original detected P04 footprint는 별도 배열이다. Basin extension, recovery, evidence threshold 또는 시간·크기 gate를 추가하지 않았다.

## D14 대조

D14 E4B와 D17은 동일한 all-positive 활성 voxel, spatial min/max, PA ±1 및 outward 0–2000 km/s geometry, 5×5 공통 valid 위치와 최소 두 양수 대응점, threshold connected components를 공유한다. E4B는 temporal overlap을 rational membership `V/(1+V)`에서 계산하고 source top-1만 저장한다. D17은 absolute RET에서 겹침을 계산하고 모든 admissible edge를 허용한다. D14 E4C는 추가로 endpoint membership을 edge에 결합한다. D14 archive는 0/0.2/0.5/0.8을 평가했고, 동일 cut의 parity는 archived top-1 motion을 넣어 별도로 검증했다. D17과 archived E4B의 차이를 pruning 한 가지의 인과 효과로 해석할 수 없다.

## 연산 사전 집계

| 날짜 | 활성 voxel | Spatial 후보 | Temporal 후보 상한 | 16 B/edge 일괄 저장 추정 |
|---|---:|---:|---:|---:|
| 20101212 | 1,577,777 | 5,341,121 | 182,859,435 | 2.80 GiB |
| 20240503 | 3,379,752 | 11,640,765 | 449,950,815 | 6.88 GiB |
| 20240510 | 3,308,898 | 11,697,831 | 436,835,835 | 6.68 GiB |

Temporal 상한은 각 source positive voxel에 모든 허용 shift를 적용한 값이다. Target의 grid/validity/양수 조건을 적용한 실제 후보 및 공통 지원 통과 수는 날짜별 `edge_counts.csv`에 저장한다. 주요 스트리밍 buffer 사전 추정은 각각 119.7, 259.6, 257.2 MiB였다. 이 값은 입력 로더, plotting 및 catalog 출력을 포함하는 process RSS와 구분한다.

## 세 날짜 전체 결과

실제 temporal positive-endpoint 후보는 날짜 순서대로 108,875,124 / 253,180,669 / 268,363,031개였다. 5×5 common support 통과는 108,807,972 / 252,955,768 / 268,210,384개였다. 각 cut의 retained edge counts는 `edge_counts.csv`에서 확인할 수 있다.

표에서 R/C는 retrospective/causal이다. ID 수는 warm-up을 포함한 전체 관측의 provisional ID이며, P04는 target-day patch instance 수다. 최대 mass 비율은 날짜 전체의 accepted RET mass 중 단일 retrospective ID 또는 단일 published causal ID의 누적 비율이다. 따라서 causal alias로 묶인 그룹의 크기와는 다르다.

| 날짜 | Cut | ID R / C | 최대 mass R / C | 배정 P04 R / C | Causal merge |
|---|---:|---:|---:|---:|---:|
| 20101212 | 0.3 | 43,372 / 56,382 | 63.50% / 62.31% | 3,819 / 3,591 | 13,010 |
| 20101212 | 0.5 | 126,034 / 146,435 | 63.45% / 62.27% | 3,276 / 3,099 | 20,401 |
| 20101212 | 0.8 | 488,511 / 494,375 | 61.93% / 37.11% | 2,178 / 2,088 | 5,864 |
| 20101212 | D13-L | 7 / 21 | — | 1,666 / 1,249 | — |
| 20240503 | 0.3 | 69,301 / 99,708 | 86.37% / 85.38% | 7,215 / 6,425 | 30,407 |
| 20240503 | 0.5 | 228,644 / 274,746 | 86.25% / 85.14% | 5,310 / 4,736 | 46,102 |
| 20240503 | 0.8 | 967,275 / 982,094 | 81.38% / 75.17% | 2,394 / 2,259 | 14,819 |
| 20240503 | D13-L | 13 / 26 | — | 811 / 433 | — |
| 20240510 | 0.3 | 55,218 / 80,152 | 58.94% / 58.80% | 6,499 / 6,010 | 24,934 |
| 20240510 | 0.5 | 181,073 / 219,974 | 58.91% / 58.72% | 5,460 / 5,086 | 38,901 |
| 20240510 | 0.8 | 766,562 / 785,116 | 57.18% / 53.65% | 3,906 / 3,764 | 18,554 |
| 20240510 | D13-L | 13 / 43 | — | 2,664 / 1,705 | — |

P04 분모는 각각 4,697 / 10,209 / 7,960개다. 0.3의 causal ambiguity는 852 / 3,632 / 1,864개이고 causal single-voxel ID는 37,351 / 66,987 / 54,255개다. 같은 graph에는 고립된 수만 개 ID와 거대한 다중 구조 component가 공존했다. 0.8에서도 retrospective 최대 ID는 전체 mass의 57–81%를 차지했고, patch ambiguity는 각각 2,265 / 7,663 / 3,968개로 증가했다. Affinity를 올려도 연결된 배경의 mass가 큰 경우에는 분리가 제한적이었다.

배경 활성의 proxy로 detected P04 밖의 polar RET mass를 집계했다. 0.3 retrospective에서 그 mass의 99.96% / 99.97% / 99.99%가 관측별 최대 mass ID에 들어갔다. Causal에서는 99.37% / 99.33% / 99.48%였다. P04 밖의 증거에는 누적 CME 신호도 포함될 수 있으므로 이 비율을 background false positive rate로 해석할 수 없다.

## 우선 관측 진단

- **2010-12-12 Pair 033–034.** 05:54:24 UTC의 Pair 034에는 양수 voxel 23,225개, RET mass 3,352.20, peak 7.37이 있었다. D13-L causal은 active ID와 배정 P04가 모두 0이었다. D17 0.3 causal은 1,743개 active ID와 29,115개 Cartesian positive pixel을 발행했고 95개 중 42개를 배정했다. 51개는 mixed-ID로 보류했다. Dominant ID 819022가 mass의 92.57%를 설명했고 Pair 035에서 800639로 alias됐다. Retrospective는 74개를 배정했고 D13-L retrospective는 52개였다. 한 관측 앞선 Pair 033도 causal 9/45로 배정했다. Pair 034의 D13-L causal 누락은 원본 RET 부족으로 설명되지 않으며, D13의 inherited core가 비어 있던 결과다.
- **Pair 036.** D13-L retrospective는 두 ID에 129/175, causal은 세 ID에 90/175를 배정했다. D17 0.3은 159/175 및 152/175를 배정했고, causal에서 151개가 같은 T800639였다. Retrospective에서 원래 T7/T8 outer 5,590.65 mass 중 5,589.94, T9 trailing 1,033.30 중 1,033.30, T10 541.15 중 538.37이 같은 T800639에 들어갔다. Causal에서도 같은 ID가 세 참조 구역의 최대였고 frame 전체 mass의 99.92%를 가져갔다. Pair 036에서 0.5와 0.8 retrospective도 세 참조 구역의 dominant ID가 같았다. D14 E4B/E4C의 merger concern이 D17에서도 관측됐다.
- **Pairs 037–044.** 0.3에서 T800639가 두 모드 모두 관측별 최대 ID로 유지됐다. Causal 배정은 136/157, 97/112, 88/106, 97/105, 106/108, 121/124, 144/154, 193/203이었다. Pair 038 이후 D14가 기록한 outer reference 약화와 함께 보아야 한다. 이 ID는 이미 Pair 036부터 이웃 구조를 포함했으므로 continuity만으로 물리적 front 보존을 확인할 수 없다.
- **2024-05-03 PA 110°.** D13-L causal에서 배정이 없었던 Pairs 100/121/124에 D17은 각각 61/101, 64/216, 181/269를 배정했다. PA 110° positive bins는 55/59/94개다. Pair 100과 124의 해당 PA mass는 사실상 전부 관측별 최대 ID에 포함됐다. Pair 121 causal에서는 이 비율이 3.97%였지만 retrospective에서는 99.32%로 올라갔다. Streamer-like support와 인접 신호를 분리할 근거가 약하다.
- **2024-05-10 PA 24°.** Gap 뒤 Pair 120에서 causal은 원본 positive voxel 16,944개로 새 ID를 발행하고 53/338을 배정했다. Gap 전 ID는 이어지지 않았다. Pairs 132/134/137에서 causal은 76/121, 96/153, 209/247을 배정했다(D13-L 40/44/38개). 세 관측의 PA 24° mass는 전부 관측별 최대 ID 2844643이 포함했다. Pair 137에서는 같은 ID가 관측 전체 mass의 99.86%를 포함해 slow NE를 별개 사건으로 분리했다고 판단하기 어렵다.

D14 0.5 replay의 E4B component 수는 134,821 / 248,426 / 196,809, E4C는 1,518,820 / 3,331,289 / 3,200,104였다. 세 날짜 모두 archived temporal top-1과 D14 연결 코드에서 저장 labels 및 edge counts가 정확히 일치했다. E4B 최대 mass 비율은 63.43% / 86.22% / 58.90%였다. D17 0.5는 E4B보다 component 수가 줄었으나 최대 mass는 거의 같았다.

D17은 D13의 empty-core 구간에서 더 일찍 원본 RET와 실제 P04를 연결했다. 동시에 서로 다른 참조 구조를 한 ID로 붙이고, 작은 fragment를 대량 발행했다. 이 trade-off가 세 날짜와 affinity cut 전반에 나타났다. 물리적 association을 평가할 때 coverage와 ID 수를 독립 진단으로 사용해야 한다. 추가 tracking rule은 적용하지 않았다.

## 출력과 재현

결과는 `experiments/ret_tracking/results/ret_d17_minimal_fuzzy_tracking/v01/`에 있다. 날짜·cut·mode별로 polar 및 Cartesian masks, P04 owners와 ambiguity, patch별 후보 ID, track catalog, frame·track measurements, causal merge events를 저장했다. 비교 PNG에서 색과 ID는 각 방법 내부에서만 일관된다. 화면 하단은 배정 개수가 많은 최대 네 ID를 표시하며 전체 ID는 CSV와 masks에 남는다. Pair 034–040은 별도 PNG 이름으로도 내보냈다.

```bash
cd /home/aababc/stereo_cor2_ret
export PYTHONPATH="$PWD:/home/aababc/stereo_cor2_clean"
export MPLBACKEND=Agg MPLCONFIGDIR=/tmp/ret-d17-mpl
export NUMBA_CACHE_DIR=/tmp/ret-d17-numba OPENBLAS_NUM_THREADS=1
PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
run() { "$PY" -m experiments.ret_tracking.ret_experiment regions --policy minimal_fuzzy --run-id repro01 "$@"; }
run --stage setup
for DAY in 20101212 20240503 20240510; do
  run --stage "$DAY"
  for KIND in retrospective causal sensitivity_retrospective sensitivity_causal; do
    run --stage comparison --date "$DAY" --comparison "$KIND"
  done
done
"$PY" -m pytest -q \
  tests/test_ret_{minimal_fuzzy,track_output,region_relationships,velocity_affinity,direct_fuzzy,fuzzy_connectivity,local_motion,region_connectivity}.py \
  tests/test_d{10_motion_masks,9_outward_ridges,8_evidence_volume,7_sequential_gaussian,6h_height_gaussian,6_angular_tracker,5_angular_profile_fitting}.py \
  > experiments/ret_tracking/results/ret_d17_minimal_fuzzy_tracking/repro01/regression.log
run --stage assemble
```

WSL에서 전체 비교 GIF, sensitivity GIF 및 PNG ZIP을 열려면 다음을 사용한다.

```bash
OUT=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d17_minimal_fuzzy_tracking/v01
for DAY in 20101212 20240503 20240510; do
  for KIND in retrospective causal sensitivity_retrospective sensitivity_causal; do
    explorer.exe "$(wslpath -w "$OUT/$DAY/comparisons/$KIND/comparison.gif")"
  done
done
explorer.exe "$(wslpath -w "$OUT/20101212/comparisons/causal/comparison.zip")"
for P in 034 035 036 037 038 039 040; do
  explorer.exe "$(wslpath -w "$OUT/20101212/comparisons/causal/Pair${P}_comparison.png")"
done
(cd "$OUT" && sha256sum -c --quiet artifacts.sha256)
```

## 검증 결과

변경 후 회귀 44개가 통과했다(4.18 s). 세 날짜와 세 cut 모두 causal published ID에 final alias를 적용하면 retrospective ownership과 정확히 일치했다. Accepted positive RET support 전량, 검출 P04에 한정된 배정, ambiguous P04 무배정, 각 ID의 gap 경계, configuration의 입력·source SHA-256을 확인했다. GIF 12개와 대응 PNG ZIP의 frame count 및 CRC를 검증했다. 총 1,356개 sequence PNG가 포함됐고, 2010-12-12 Pair 036, 2024-05-03 Pair 124 및 2024-05-10 Pair 134를 직접 검토했다. SHA-256 manifest 1,599개가 모두 일치했다.

날짜별 graph·D14 replay·ownership 출력에 26.22 / 59.42 / 54.79 s가 걸렸다. 세 날짜 계산 및 12개 비교 렌더의 단계별 합은 259.38 s, peak RSS는 963.29 MiB였다. 여러 날짜를 병렬로 처리했으므로 단계별 시간 합은 wall-clock과 다르다. Protected main은 clean 상태로 유지했고 GitHub push는 없었다.
