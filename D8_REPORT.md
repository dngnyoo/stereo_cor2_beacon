# RET-D8 | Spatiotemporal Evidence Volume Analysis

## 결론

PA–Radius–Time volume은 Angular Sum에서 사라졌던 **서로 다른 반경의 ridge, outward slope, 실제 관측 공백**을 드러냈다. 2010년 Pair 34 이후에는 reference outer ridge와 더 안쪽 trailing evidence를 함께 볼 수 있었다. 반면 D7 ID 2의 warm-up 관측은 같은 outward ridge로 연결되지 않았다. 시간과 반경을 함께 표현하는 것은 후속 연구에 유용하지만, 누적 evidence의 연속성만으로 physical CME identity를 정할 수는 없다.

## D7 보존 checkpoint

RET branch `experiment/ret`의 로컬 checkpoint는 **`60441c3847c2d63893c1a6c1cbd00eb21448bfee`**이며 parent는 `fdebb6719693cdcd7d5ebabe8d4c53ff3cfac46a`다. D4–D7 및 E1 source, tests, reports, updated handover/index와 reproducibility 문서를 포함한 57개 파일, 총 1,341,412 bytes를 커밋했다. 대용량 generated results는 원래 위치에 유지했다. Checkpoint 전 D7 regression 9개가 통과했고 D7 v03의 35개 artifact SHA-256을 D8 후 다시 확인했다.

T1과 T2(0.1)는 대표 sequence의 continuity가 개선된 연구 구성으로 보존했다. 둘 다 production tracker로 승인되지 않았다. D8 소스와 결과는 이 커밋 이후 별도로 작성했다. Protected main `a56e40cf1257cc1b9405b6afaa928c0196bd449f`를 읽기 전용으로 사용했다. GitHub push는 하지 않았다.

## Volume 구성과 검증

저장된 D2-I `arrays/<DATE>_diagnostic_evidence.npz`의 `maps[:,0]`과 `valid`를 사용했다. 의미상 (V(\theta,r,t)=\max_{v>0}[D_t(\theta,r,v)]_+\), 저장 순서는 **(time, PA, radius)**다. Original positive outward-minus-static D1-F1 score 값을 수정하지 않았다. Z-score 기반 upstream score이며 voxel 자체를 표준정규 z 또는 RD DN/s로 해석하지 않았다. Frame maximum normalization, temporal smoothing 및 결측 보간을 하지 않았다.

| UTC 날짜 | Volume shape | Float32 / mask MiB | VALID / WARMUP / QC 제외 | Valid voxel | Saved q 관측 | 최대 간격 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 20101212 | 63×360×101 | 8.74 / 2.18 | 31 / 32 / 0 | 99.906% | 31 | 4.50 h |
| 20240503 | 138×360×101 | 19.14 / 4.79 | 89 / 49 / 0 | 99.429% | 3 | 3.00 h |
| 20240510 | 138×360×101 | 19.14 / 4.79 | 78 / 48 / 12 | 99.440% | 4 | 3.00 h |

각 archived pair timestamp는 RD manifest 및 ST0 timestamp와 일치했다. 순서 위반이나 duplicate timestamp/pair ID는 없었다. 339개 archived observation은 RD pair row가 있고, 이 중 12개는 별도로 QC 제외했다. Actual UTC gap은 timestamps 사이에 남겼다. Gap count는 median cadence의 1.5배 초과 구간 **6/1/1개**이며 이는 특정 수의 관측이 실제로 누락됐다는 추정치가 아니다. Valid mask에 포함된 zero cell 710,761 / 1,609,270 / 1,432,636개를 invalid와 구별했다.

PA는 [0°,360°)의 1° circular bins, radial grid는 22–122.5 px의 101 bins다. (R_\odot) calibration은 8.16300/8.51921/8.52501 px다. ST0 archive는 (time,radius,PA)로 저장돼 분석에서 명시적으로 transpose했다. 모든 volume slice는 원본 D2-I projection과 exact match였다. Valid radius sum과 max 모두 D6-B 저장 array와 모든 값 및 NaN mask가 일치했다. D6-H는 같은 Angular Sum을 소비하므로 저장 fit의 고유 raw peak 값을 추가 대조했다. Velocity q archive의 shape/valid/radius와 positive max를 대조했고, 기존 velocity bins와 pair-to-file map으로 원본 3D q 위치를 재현할 수 있게 했다. q가 없는 관측에는 대체 속도를 만들지 않았다.

## 시각화와 규모

- **PA–Time**은 valid radial sum, max, mean 동시 overview를 linear와 log로 저장했다. Projection별 최대 color scale은 세 날짜 공통이며, log lower display는 각 projection maximum의 (10^{-5})다. Invalid/unsampled는 blank, QC 제외 timestamp는 cyan tint다. Linear에서 valid zero는 검정에 가깝다. Display cell은 actual timestamps를 기준으로 양쪽 median cadence/2까지만 표시해 긴 interval을 채우지 않는다.
- **Radius–Time**은 0°부터 30° 간격 overview, 지정 PA 상세, sector별 valid-PA mean을 제공한다. 2010은 110°±10°, 110°±30° 및 40°±10°, 20240503은 110°±10° 및 240°±30°, 20240510은 24°±10° 및 ±30°다. 양 끝 bin을 포함한다. Figure의 cyan 선은 해당 관측 PA/r에서 저장 q가 제시한 v를 km/s에서 px로 바꾼 1시간 illustration이다. Ridge에 전체 속도를 fit한 선과 구별했다.
- **3D**는 absolute evidence 2와 5 이상의 voxel을 색으로 표시한 반투명 point plot 두 개다. 표시부의 점 수 상한을 위해 일정 stride로 subsampling했으며 임계값은 rendering only다. **Orthogonal PNG 및 offline HTML**은 PA–radius, PA–Time, Radius–Time을 동기화한다. HTML은 embedded Float32 payload, time/PA/radius slider, display max를 제공한다. Interactive 3D 대신 static 3D PNG를 저장했다. HTML payload는 원본 valid voxel과 대조했으며 별도 browser 실행 검증은 하지 않았다.

Positive voxel의 median score는 0.048/0.011/0.023, P95는 0.719/0.285/0.709였다. Sum–Max 상관은 0.905/0.886/0.833이었다. Sum–Mean은 0.99997 이상으로 이 archive의 대부분 PA에서 radial support가 거의 꽉 찬 영향을 받는다. 상대적으로 두꺼운 구조의 sum과 좁고 높은 ridge의 max가 다르게 보였다. 하지만 PA–Time의 어느 projection도 서로 다른 radius의 ridge를 직접 보여 주지 못한다.

## 대표 2010-12-12 구조와 D7 ID 2

**Warm-up birth.** D7 T2(0.1) ID 2는 Pair 15, 2010-12-11 13:54 UTC에 시작했다. Proposal은 residual peak PA 88°, height 15.35에서 재관측 조건을 통과했고, 추가 Gaussian은 center 136.59°, FWHM 137.05°로 넓어졌다. RET mass는 해당 FWHM sector에서 1581.17, radial peak 59.19 px였다. 이때 assigned patch는 0개다. 이후 여러 warm-up frame에서 Gaussian FWHM이 약 282.58°에 이르렀고 sector ridge max는 33–100 px 사이를 오갔다. 안정적인 outward precursor로 해석할 근거가 없다. Warm-up detection state 자체가 초기에는 patch를 공급하지 않았으므로 patch 0을 물리적 signal 부재로 해석하지 않았다.

**Discontinuity.** Pair 32→33은 4.50 h 공백이었다. Pair 32의 full RET mass는 약 2922.23, Pair 33은 약 0.0001로 감소했다. Pair 33은 current ST0 positive mass 약 10,258 및 detected patch 45개를 가졌지만 D7 ID 2는 그 관측에서 supported 상태가 아니었다. Pair 34가 되자 ID 2는 FWHM 약 43.48°, RET ridge 38.08 px 및 assigned patch 52개로 다시 나타났다. Pair 34–44는 dominant reference overlap이 이어졌지만 Pair 15–34에 하나의 연속 outward ridge는 확인되지 않았다. 관측 gap 안에서 실제 물리적 연속성을 증명하거나 배제할 수 없다.

**Outer 및 trailing.** B2의 T7/T8 patch-reference outer는 Pair 34, T9 trailing은 Pair 36부터 보인다. Pair 36에서 outer radial P90은 64.21 px, trailing은 45.12 px였다. 각각 broad PA 44–158°, 82–135°에 걸쳐 있어 angular projection으로는 겹친다. 초기 구간 P90의 descriptive linear slope는 outer Pair 34–37에서 20.50 px/h(약 485 km/s), trailing Pair 36–38에서 11.06 px/h(약 262 km/s)였다. 이 구간은 사후 선택한 초기 관측에 한정된다. 전체 reference series를 하나씩 fit하면 outer 약 67±99 km/s, trailing 약 100±40 km/s였다. Pair 38 이후 outer reference support가 3개 등으로 급감하고 39–43의 간헐적 footprint가 바뀌므로 전체 fit으로 물리적 속도 순서를 읽을 수 없다.

110°±10°에서는 absolute evidence display level 2를 넘는 최장 연속 관측 구간이 Pair 34–45의 5.5 h였다. Level 5에서는 Pair 34–39의 2.5 h였다. PA 40°±10°의 2-level 구간은 Pair 36–52의 8 h로 대표 outer와 시간상 겹쳤다. 이 지속시간은 sector 안에 적어도 한 valid voxel이 기준을 넘은 관측의 실제 first–last 시간을 뜻하며, component lifetime이나 detection threshold가 아니다. 단일 sector에서 신호가 번갈아 같은 기준을 통과해도 지속시간은 길 수 있다.

## 2024 controls와 evidence memory

- **20240503:** PA 110°±10° sector의 peak radius는 Pair 100/121/124에서 30.04/74.26/53.16 px, integrated mass는 81.74/11.30/82.19였다. Pair 121에는 detected patch 216개가 있었지만 전체 누적 RET mass는 361.78로 Pair 100의 994.61보다 작았다. 후보가 많던 frame이 이 sector의 강한 coherent outward ridge를 의미하지 않는다. PA 240°±30°의 level-2 evidence는 별개 4 h 지속 구간을 보였다. Stationary streamer나 이웃 CME의 소속은 독립적으로 확정하지 않았다.
- **20240510:** Pair 120은 실제 3 h gap 직후이며 ST0 positive mass 약 13,579와 detected patch 338개에 비해 accumulated mass는 약 0.0002였다. Pair 132/134/137의 24°±10° peak radius는 61.20/67.23/79.29 px로 순서대로 밖으로 이동했다. Slow NE direction의 장기 outward ridge와 일치하는 관측이다. 해당 PA sector level 2의 최장 구간은 6.5 h였다. 원본 RD/QC를 열어 별개의 PA 구조와 구별할 수 있게 했다.

**Memory 해석.** Current ST0는 해당 frame의 positive Z-derived evidence를 기존 2 px spatial spreading 및 polar sampling한 저장값이다. Signed instantaneous RET D1-F1이나 독립 physical truth가 아니다. D1-F1의 trailing 6 h/τ=3 h가 이미 누적됐다. ID 2 FWHM에서 Pair 36→42에 current ST0 peak radius는 60.19→91.35 px인 반면 RET ridge는 58.18→120.49 px였고, Pair 42에서 두 mass는 각각 약 982와 4183이었다. 두 수치의 계산 scale이 다르므로 mass ratio를 역사 기여율로 해석하지 않았다. Current positive ST0가 없는 같은 cell의 positive RET mass도 기록했다. ID 2 sector Pair 42에서는 28.60이었지만 spatial spreading으로 ST0 positivity가 넓어 이 수치가 작아도 기억 효과를 배제할 수 없다. Window 제거, counterfactual RET replay 또는 source decomposition을 하지 않았으므로 apparent continuity 중 몇 퍼센트가 6 h memory인지는 식별할 수 없다.

## 연구 질문에 대한 답

1. **Stack에서 outward ridge, 느린 내부 ridge, 겹치는 PA의 이웃 구조와 실제 gap이 나타났다.**
2. **Angular Sum이 지운 정보를 볼 수 있다.** Pair 36에서 겹치는 PA 범위 안에도 outer/trailing radial P90 차이가 약 19 px였다.
3. **일부 outward feature는 stationary 또는 patch 없는 diffuse evidence와 시각적으로 구별된다.** 2010 early ridge 및 2024 NE가 사례다. 모든 noise/structure를 자동으로 구별한 것은 아니다.
4. **빠른 early outer와 느린 early trailing을 같은 scene에서 검사할 수 있다.** 저장 q와 patch-referenced Radius–Time을 함께 볼 수 있고, 전체 CME에 같은 속도를 가정할 필요가 없다.
5. **D7이 숨긴 radial·temporal 단절이 있었다.** Warm-up ridge 이동과 폭 팽창, 4.5 h gap, near-zero Pair 33, Pair 34에서 나타난 inner-to-outer sequence가 확인됐다.
6. **ID 2의 warm-up부터 동일 CME였다는 주장은 지지되지 않는다.** Pair 34 이후 continuity는 더 분명했다. Gap을 건너 실제 물리적 membership을 확정할 수는 없다.
7. **Memory 기여량은 분리할 수 없다.** Current ST0보다 누적 RET ridge가 더 바깥까지 이어지는 사례가 있지만, 별도 counterfactual 없이 기여 비율을 말할 수 없다.
8. **다음 연구에는 full PA–Radius–Time과 Radius–Time slice의 조합이 가장 많은 정보를 유지한다.** PA–Time Sum/Max는 탐색과 시간 범위 확인에 적합하다.
9. **직접 spatiotemporal tracking은 연구할 가치가 있다.** 본 분석의 ridge·slope·gap은 angular-only에 없던 정보다. 추적이나 connected-component 규칙은 구현하지 않았다.
10. **Physical identity에는 현재-frame support, 관측 gap, overlapping windows, projection의 line-of-sight 혼합, reference mask 변화, sparse q의 한계가 남는다.** 연속적으로 보이는 volume 덩어리를 그대로 CME로 부를 근거가 없다.

## 재현 및 Windows에서 열기

최종 `v02`는 39.44초, peak RSS 604.64 MiB, 약 116 MiB를 기록했다. D8 및 관련 선택 regression **9개 통과**. 58개 PNG ZIP의 CRC, 대표 GIF 12 frames, 세 날짜 HTML embedded payload를 검증했다. `v01`은 ST0 archive의 radius/PA ordering을 잘못 가정해 중단됐고, `v02`에서 파일의 실제 ordering을 확인해 transpose했다. 기존 D7/D4–D6 결과 수정, RET 재계산, E1 재실행 및 원격 push는 없었다.

결과 루트는 `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d8_spatiotemporal_evidence_volume/v02/`다. 날짜별 `evidence_volume.npz`와 explorer/PNG, UTC·validity·availability audit, projection equivalence, evidence/memory statistics, radial slice/velocity coverage, D7 overlay/reference CSV와 metadata가 있다. 자세한 input paths와 q mapping은 `volume_metadata.json`, persistence는 `visible_persistence_summary.csv`, archive 및 HTML parity는 `d6h_and_explorer_verification.csv`에 있다.

```bash
cd /home/aababc/stereo_cor2_ret
export PYTHONPATH=/home/aababc/stereo_cor2_clean:/home/aababc/stereo_cor2_ret
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/e1-mpl
p=/home/aababc/stereo_cor2_clean/.venv/bin/python
e=experiments/ret_tracking
"$p" "$e/run_d8_evidence_volume.py" --run-id repro01
"$p" "$e/summarize_d8_persistence.py" --run-id repro01
"$p" "$e/verify_d8_evidence_volume.py" --run-id repro01
env -u PYTHONPATH "$p" -m pytest -q -p no:cacheprovider tests/test_d8_evidence_volume.py \
  tests/test_d7_sequential_gaussian.py tests/test_d5_angular_profile_fitting.py tests/test_d6_angular_tracker.py
```

```bash
v=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d8_spatiotemporal_evidence_volume/v02
wslview "$v/20101212/D7_tracks_PA_time.png"
wslview "$v/20101212/ID2_FWHM_radius_time.png"
wslview "$v/20101212/ID2_memory_and_reference_radius.png"
wslview "$v/20101212/Pair036_orthogonal.png"
wslview "$v/20101212/representative.gif"
for day in 20101212 20240503 20240510; do
  wslview "$v/$day/evidence_explorer.html"
  wslview "$v/$day/PA_time_linear.png"
  wslview "$v/$day/radius_time_detail.png"
  wslview "$v/$day/volume_3d.png"
done
explorer.exe "$(wslpath -w "$v")"
```
