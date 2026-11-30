# RET-D6 | Angular Gaussian Tracking

## 결론

**Angular Sum은 Pair 36의 T7/T8/T9 reference patch를 하나의 angular track에 배정했지만, 전체 대표 sequence에서는 하나의 지속적인 ID를 얻지 못했다.** Full ownership은 Pair 36에서 이웃 B2 track의 patch 35개를 포함했고, leading radius가 117.46 px로 과대 확장됐다. FWHM diagnostic은 그 유입을 제거하고 leading radius를 74.04 px로 되돌렸지만 outer reference 102개 중 29개가 빠졌다. 세 날짜 모두 전체 angular track 수가 B2보다 늘었다. 물리적 CME membership과 kinematics의 확인 없이 downstream에 적용할 근거는 부족하다.

## 입력 및 구현

RET branch `experiment/ret` HEAD `fdebb6719693cdcd7d5ebabe8d4c53ff3cfac46a`에서 D5 v04의 profile 정의와 fitter를 검토했다. D2-I diagnostic evidence archive의 `maps[:,0]`, `valid`, `radius`와 동일 RD/QC/detected P04를 읽었다. B2는 저장된 I1 masks와 track records다. D2-J archive에 실제 velocity evidence가 있는 관측만 RET velocity-mode 진단을 만들었다. ST0, R0, D1-E2 best-static 및 D1-F1 6 h/τ=3 h가 적용된 evidence를 그대로 사용했다. 새 RET volume은 계산하지 않았다.

- D6-A는 (A(\theta)=\max_{r\in\Omega_\theta}P(\theta,r))로 D5의 `profiles`를 통해 기존 D2 `a_max`를 재사용한다. D6-B는 (A(\theta)=\sum_{r\in\Omega_\theta}P(\theta,r)). 두 profile에 같은 validity를 적용했다.
- **Candidate policy는 실행 전 고정했다.** Profile을 그 frame의 positive maximum으로 나누고, legacy RET convention의 2° Gaussian smoothing 및 15° circular peak separation을 적용했다. 0.10 dimensionless prominence는 signed RET의 상대 prominence 기본값을 적용한 실험 설정이다. Legacy 절대 prominence는 두 profile에 공통으로 적용할 수 없어 사용하지 않았다. Circular smoothing은 valid samples로 나누어 mask edge에 따른 평활 편향을 줄였다. Support 없는 PA와 그에 인접한 peak, observed evidence 0인 peak는 제외했다. 2-D seed 수·위치 또는 T7/T8/T9 label은 fit 입력이 아니다. 반대로 약한 absolute evidence에서도 scale normalization 때문에 angular candidate가 살아남을 수 있다.
- Peak마다 한 성분을 초기화해 (G_k(\theta)=a_k\exp[-\operatorname{wrap}(\theta-\mu_k)^2/(2\sigma_k^2)])를 joint additive SSE로 fit했다. D5 Gaussian evaluator, σ [1.5°,120°], σ start 22°, amplitude [0,2×profile peak], circular center의 동일 범위, (10^{-8}) tolerances와 250 evaluations를 재사용했다. D6는 profile peak 위치로 초기화한 single joint start다.
- **Association**은 D2의 circular CPA distance (d), normalized Bhattacharyya similarity (s), angular contribution ((d/25°)^2+2(1-s))와 Hungarian one-to-one assignment를 사용한다. 기존 angular gate (d>45°\land s<0.35)만 적용한다. Radial/velocity term과 함께 보정됐던 D2 total-cost <10을 이식하지 않았다. 실제 UTC는 관측 순서, gap 진단과 speed에 쓰이며, 시간에 비례한 각도 이동 예측이나 elapsed-time gate는 적용하지 않았다.
- **Lifecycle**은 첫 탐지를 TENTATIVE, 두 번째 관측부터 ACTIVE, 최대 두 번 missed frame은 PREDICTED, 세 번째 miss는 TERMINATED로 처리한다. Predicted state는 직전 angular Gaussian을 유지한다. D2의 predicted radius가 FOV를 벗어나는 종료 항은 사용하지 않았다. Warm-up에서 angular evidence가 있으면 추적하고, QC-excluded frame에는 관측 candidate를 생성하지 않았다. Ready 상태에서 sequence가 끝난 뒤에는 right-censor로 기록했다. B2 archive는 termination event를 제공하지만 radial/missed 구분은 없다.
- **Ownership**은 D2-I circular bilinear sampling과 4×4 Cartesian footprint mean, normalized exclusive `assign`을 사용했다. 원본 detected patch의 유효 pixel 중 보간 RET evidence가 정확히 0보다 큰 부분만 평균에 참여한다. O1 score는 (G_k), O2 score는 (G_k/a_k)에 해당하는 unit-peak shape다. FWHM control은 해당 pixel의 circular PA가 component 반폭 안에 있을 때만 score를 유지한다. 동일 support에 대한 candidate score 정규화 후 최대값을 취하고 exact tie는 unassigned로 남긴다. Predicted-only ID는 scoring list에 없다. 이 값은 membership probability가 아니다.
- **Radial 측정**은 assignment 뒤에만 계산했다. 지원된 Cartesian footprint에서 최소/최대 r, radial extent와 circular containing PA interval을 구했다. 최대 patch radius는 observed leading proxy다. D2의 `compute_track_kinematics`로 actual UTC에 대한 unweighted linear slope/오차와 residual을 보고했다. Observed point가 세 개 미만이면 speed fit은 결측이다. 연속한 observed point 사이 increment는 UTC 차이를 사용하며 중간에 결측 frame이 있었을 수 있다. V-mode와 leading-front slope는 별개다.

## 세 날짜 전체 결과

아래는 target-day 집계다. Full archive frame 수는 각각 63, 138, 138이다. Target-day는 33, 43, 43 frame이며 그중 VALID는 31, 43, 31 frame이다. 20240510 target에는 GLOBAL_ACTIVATION 10개와 SPATIAL_QC 2개가 있다. B2 candidate 수는 archived observed track instances로, 새 angular detection과 upstream criterion 차이가 있다.

| UTC date | 방법 | 관측 후보 / distinct track | Birth / predicted / termination | Detected | O1 full assigned | O1 FWHM assigned |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 20101212 | B2 | 82 / 12 | 11 / 19 / 12 | 4697 | 2773 | — |
| 20101212 | D6-A | 139 / 20 | 14 / 38 / 9 | 4697 | 4481 | 4086 |
| 20101212 | D6-B | 126 / 21 | 18 / 40 / 11 | 4697 | 4481 | 3349 |
| 20240503 | B2 | 18 / 4 | 4 / 3 / 2 | 10209 | 2363 | — |
| 20240503 | D6-A | 184 / 25 | 17 / 82 / 26 | 10209 | 9946 | 6871 |
| 20240503 | D6-B | 223 / 28 | 20 / 80 / 25 | 10209 | 10119 | 6819 |
| 20240510 | B2 | 80 / 13 | 13 / 12 / 9 | 7960 | 6058 | — |
| 20240510 | D6-A | 172 / 25 | 14 / 68 / 20 | 7960 | 7903 | 6466 |
| 20240510 | D6-B | 195 / 26 | 16 / 61 / 20 | 7960 | 7903 | 6239 |

지원 pixel이 하나도 없는 detected patch 합계는 날짜별 216/90/57개였다. D6의 full policy는 대부분의 양수 지원 patch를 할당했다. FWHM에서 탈락했으나 full에서 할당된 patch는 날짜별 D6-A 395/3075/1437, D6-B 1132/3300/1664개였다. 이는 FWHM 밖 진단이며 실제 unrelated label이 아니다. Adjacent binary footprint IoU는 20240510 B2 0.451, D6-A/B O1 FWHM 0.381/0.369였다. Tracking consistency의 확실한 개선은 없었다. `same_id_pixels`는 Cartesian pixel 수가 아닌 native 4×4 grid의 patch 수를 기록한 필드다.

20240510 Pair 134에서 detected 153개, B2 할당 87개, D6-A/B O1 full 모두 152개였다. O1 FWHM에서는 각각 149개와 91개로 달라졌다. Positive support가 있다는 이유만으로 full Gaussian tail에 distant structure를 할당하는 문제가 재현됐다. 20240503 broad CME 및 인접 후보는 Pair 17/103/137 진단에 표시했다. Catalog 없이 그 후보의 물리적 소속을 판정하지 않았다.

## 2010-12-12 Pairs 33–44

Reference overlap은 **추적 후** B2 T7/T8(outer), T9(trailing) masks를 교차해 계산했다. Outer/trailing은 각각 406/256 patch-observations다. 여러 track이 가진 total retention과 각 frame의 최다-overlap track을 구분했다. Dominant tie는 작은 ID를 선택하며, switch는 overlap이 있던 연속 진단 기록의 ID 변화 수다.

| 방법·ownership | Outer 보존 | Trailing 보존 | 합산 overlap의 distinct ID | Dominant ID / switch |
| --- | ---: | ---: | ---: | ---: |
| B2 | 406/406 | 256/256 | 3 | 3 / 3 |
| D6-A O1 full | 406/406 | 256/256 | 4 | 3 / 2 |
| D6-A O1 FWHM | 337/406 | 251/256 | 4 | 3 / 2 |
| D6-B O1 full | 406/406 | 256/256 | 3 | 2 / 1 |
| D6-B O1 FWHM | 285/406 | 250/256 | 3 | 2 / 1 |

D6-B O1 full의 dominant overlap은 Pair 34–35 T17, Pair 36–44 T11이었다. FWHM은 Pair 35부터 T11이었다. T11은 2010-12-11 warm-up의 Pair 5에서 시작한 ID이며 Pair 45까지 관측, Pair 48에서 세 번째 miss로 종료됐다. 34 observed instance 중 어느 O1/O2 조건에서도 patch가 없는 경우가 21개였다. 1710분의 birth–last span은 물리적 CME 수명으로 해석할 수 없다. Angular association과 긴 trailing evidence가 duration inflation에 기여할 수 있지만, 이번 실험은 trailing window의 인과 효과를 분리하지 않았다.

Pair 36 D6-A는 40.72°, 85.08°, 122.57°에 angular component 3개를 fit했다. D6-B는 110.60°에 하나(T11, σ=22.89°, FWHM=53.91°)였다. Full T11은 B2 outer 102/102, trailing 34/34와 다른 B2 owner 35개를 포함했다. Assigned angular width는 229.06°, 최대 radius는 117.46 px였다. FWHM T11은 outer 73/102, trailing 34/34 및 다른 B2 owner 0개, assigned width 65.22°, 최대 radius 74.04 px였다. 같은 frame B2 T7/T8/T9의 RET velocity modes는 500/520/200 km/s였고, D6-B T11 FWHM mode는 520 km/s였다. 단일 대표 mode로 trailing의 속도를 대체할 수 없다.

Reference outer patch로 제한한 height-time slope는 D6-B T11 full 약 0.09 km/s(6 points, residual 13.62 px), FWHM −410.43 km/s(5 points, residual 15.26 px)였다. B2 T7의 해당 진단은 92.60 km/s(6 points, residual 13.11 px)였다. 값의 부호나 작은 속도보다, 비교마다 남은 outer footprint와 fit interval이 달라 동일 front를 계속 따라가지 못한다는 점이 중요하다.

## Synthetic temporal controls

기본 H2 fit 없이 PA/r separable Gaussian evidence를 만들었다. 매 30분 8 frames로 실측에 고정한 후보·association 설정을 그대로 적용했다. 알려진 event component의 PA에서 최고 angular Gaussian 값을 가진 observed track을 읽어 truth association diagnostic을 계산했다. 같은 PA의 component는 원래 반경으로 분리했으며 이 truth 정보는 tracker에 전달하지 않았다.

| Case | Truth events | D6-A IDs | D6-B IDs | 관찰 |
| --- | ---: | ---: | ---: | --- |
| Two outer peaks + trailing | 1 | 2 | 1 | Max fragmentation, Sum은 하나 유지 |
| Dominant radius change | 1 | 1 | 1 | Radius 변화는 ID 단절을 일으키지 않음 |
| Different radial slopes | 1 | 1 | 1 | 빠른 outer와 느린 trailing을 같은 ID로 유지 |
| Separated PA | 2 | 2 | 2 | 분리 유지 |
| Same PA, different radius | 2 | 1 | 1 | 8/8 frame 동시 충돌 |
| Same PA, three-frame gap | 2 | 2 | 2 | 첫 track 종료 후 새 ID |
| Same PA, consecutive intervals | 2 | 1 | 1 | Temporal identity collision |
| Temporary missing evidence, two frames | 1 | 1 | 1 | 동일 ID 재관측 |
| 0°/360° wraparound | 1 | 1 | 1 | Circular association 작동 |

두 방법 모두 독립 event가 두 개 있는 네 case 중 두 case에서 동일 ID로 묶었다. Synthetic temporal control은 angular identity의 반례를 검사하며 실제 물리적 속도 추정 정확도를 검증하지 않는다.

## 연구 질문에 대한 답

1. **Angular Sum은 Pair 36에서 한 Gaussian을 만들었다.** Angular Max는 해당 reference 각도에 두 성분과 이웃 성분 하나를 검출했다.
2. **대표 sequence 전체에서 하나의 지속적인 ID는 없었다.** D6-B가 Pair 36–44에서 dominant T11을 유지했지만 초기 T17에서 switch했고 부수 overlap도 남았다.
3. **부분적인 fragmentation 감소는 있었다.** D6-B의 reference dominant switch는 3 → 1이었다. 세 날짜의 observed track 수는 모두 B2보다 늘었으며 any-overlap ID 수가 reference에서 줄지는 않았다.
4. **Radius-independent ownership은 trailing을 한 ID로 모을 수 있었다.** Pair 36 Sum FWHM은 trailing 34/34를 유지했지만 sequence 합계는 250/256이었고 outer에서 손실이 컸다. Candidate 및 scoring도 함께 바꿨으므로 radial gate 제거만의 효과는 분리하지 못했다.
5. **차등 전파 성분의 ID를 유지할 수 있다.** Synthetic에서 확인했고 실측 Pair 36에는 B2의 다른 velocity mode들이 포함됐다. 한 ID가 그 속도 분포를 정확히 측정한다는 의미는 아니다.
6. **Pair 36 FWHM은 leading radius를 보존했지만 전체 trajectory는 불안정했다.** Full ownership은 같은 frame에서 약 43.4 px 더 바깥을 leading으로 잡았다.
7. **Unrestricted ownership은 distant/unrelated absorption이 컸다.** Pair 134와 Pair 36에서 확인됐다. FWHM는 유입을 줄이지만 일부 outer support도 잃는다.
8. **Sum이 대표 CME에는 더 유용했다.** 그 frame에서 T7/T8/T9를 하나로 표현하고 reference dominant switch를 줄였다. 다른 날짜의 track count 증가와 FWHM 민감도 때문에 보편적 우위는 없다.
9. **동시 radial independence와 연속 시간 independence에 취약했다.** 두 방법 모두 네 independent synthetic case 중 두 case에서 identity collision을 보였다.
10. **독립 사건 간 결측이 충분히 길면 별개 ID를 받았다.** 실험에서는 세 consecutive miss에서 종료한다. 실제 elapsed duration을 기준으로 분리하는 gate는 없다.
11. **Full downstream 평가로 바로 진행할 근거는 부족하다.** 다음 판단에는 angular duration·외곽 support·이웃 혼입을 분리한 비교가 필요하다. 이번 run에서 recovery, segmentation, catalog 또는 E1을 실행하지 않았다.

## 검증, 재현 및 보기

Replay 52.25초, peak RSS 731.68 MiB는 세 날짜 입력 로드·tracking·ownership·CSV 집계까지 포함하고 visualization은 별도다. 선택 regression **21개 통과**. 날짜당 8개 owner arrays가 detected-only 및 observed-only임을 검증했다. GIF/ZIP은 full archive 63/138/138 frame과 primary 12 frames를 포함하고 PNG ZIP CRC를 검사했다. Protected main `a56e40cf1257cc1b9405b6afaa928c0196bd449f`는 clean 상태였다. 기존 결과를 보존했으며 커밋·푸시는 하지 않았다.

`/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d6_angular_gaussian_tracking/v01/` 아래 날짜 디렉터리에 candidate parameter, association, angular history, lifecycle, patch 및 front, kinematic CSV, observed-only owner arrays가 있다. Root에는 `daily_tracking_summary.csv`, `reference_identity_summary.csv`, `reference_dominant_tracks_by_frame.csv`, `reference_dominant_outer_kinematics.csv`, `angular_stability_summary.csv`, `synthetic_temporal_summary.csv` 및 `runtime.json`이 있다. Root aggregate의 B2 lifecycle count는 별도 archive event log에서 채웠다. 원본 날짜별 history CSV는 B2 termination frame row를 생성하지 않는다. 종합 집계 시 reference 그룹 필터는 outer, trailing, combined별로 독립 적용했다.

```bash
cd /home/aababc/stereo_cor2_ret
export PYTHONPATH=/home/aababc/stereo_cor2_clean:/home/aababc/stereo_cor2_ret
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/e1-mpl
p=/home/aababc/stereo_cor2_clean/.venv/bin/python
s=experiments/ret_tracking
"$p" "$s/run_d6_angular_gaussian_tracking.py" --run-id repro01
"$p" "$s/run_d6_controls.py" --run-id repro01
"$p" "$s/summarize_d6_angular_tracking.py" --run-id repro01
for day in 20101212 20240503 20240510; do
  "$p" "$s/render_d6_angular_tracking.py" --run-id repro01 --day "$day"
done
"$p" "$s/verify_d6_angular_tracking.py" --run-id repro01
env -u PYTHONPATH "$p" -m pytest -q -p no:cacheprovider tests/test_d6_angular_tracker.py \
  tests/test_d5_angular_profile_fitting.py tests/test_d1f_and_d2.py tests/test_d2i_patch_ownership.py
```

```bash
o=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d6_angular_gaussian_tracking/v01
v="$o/20101212/visualizations"
wslview "$v/Pairs33-44.gif"
wslview "$v/Pairs33-44_contact_01.png"
wslview "$v/Pair036_angular_evidence.png"
wslview "$v/Pair33-44_height_and_coverage.png"
for day in 20101212 20240503 20240510; do
  wslview "$o/$day/visualizations/all_frames.gif"
  wslview "$o/$day/visualizations/temporal_angular_tracks.png"
done
wslview "$o/20240510/visualizations/Pair134_angular_evidence.png"
explorer.exe "$(wslpath -w "$o")"
```
