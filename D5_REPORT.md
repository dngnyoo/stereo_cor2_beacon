# RET-D5 | Angular Evidence Profile 기반 Gaussian fitting

## 기존 구현과 비교 범위

D1 score의 `a_t(θ)`는 valid outward velocity와 radius 전체의 max이고, D1-E signed differential의 `a_d(θ)`도 같은 max convention이다. D1-F1은 temporal weighting을 적용한 differential volume을 D2에 전달한다. D2의 positive `a_max`는 (\max_{r\in\Omega_\theta} P(\theta,r))와 같다. 이를 **P0**로 사용했다. D2의 `a_int`는 valid radial **mean**이다. 별도로 초기 ST0/RET renderer가 “Angular Evidence Profile”로 표시한 값은 radial integral `sum × dr`, optional valid-length normalization, circular smoothing을 거친 값이다. 동일한 명칭을 쓰는 두 계열을 구분해야 한다.

D5는 저장된 D2-J D1-F1 R0 positive projection과 validity에서 기존 `compute_d2_projections`의 `a_max`를 호출했다. 입력에 길이 1인 outward 축을 붙여 radial max만 재사용했고 기존 masked max와 float32로 정확히 일치함을 모든 case에서 확인했다. **P1**은 같은 valid radial bins의 합이다. Support가 없는 row는 NaN이며 fitting에서 제외했다. Valid observed zero는 포함했다. PA별 radial support count는 CSV에 있다. P0/P1에는 새로운 smoothing이 없다. Local maxima는 circular padding의 1-D local maxima이므로 기존 D2의 smoothing·suppression을 거친 2-D seed 수와 다르다.

Reference-conditioned scene은 각 frame에 실제 관측된 T7/T8/T9 seed만 사용했다. D4-F와 같이 다른 후보의 고정 archived H2를 빼고 0에서 clip한 후 공통 25°/16 px ROI를 사용했다. Unrestricted는 full valid frame에서 후보 제거 없이 fit했다. 모두 profile상의 local maxima와 circular intensity centroid만으로 초기화했다. Seed PA와 D2 CPA는 figure와 coverage의 평가 표식에만 쓰였다. Pair 33에 reference seed가 없어 unrestricted만 평가했으며, 후기 frame에서도 결측 reference seed를 보충하지 않았다.

(G(\theta)=A\exp[-\operatorname{wrap}(\theta-\mu)^2/(2\sigma^2)])를 K=1,2,3으로 동시에 additive fitting했다. D2-H와 같은 positive amplitude 범위 [0, 2 max(P)], angular σ [1.5°,120°], 기존 22° σ 초기값, least-squares 허용 오차 (10^{-8}), 최대 250 evaluations/start를 사용했다. 이 1-D 진단은 reference 위치로 중심을 제한하지 않았다. Circular PA를 구현하기 위해 μ 내부 범위는 −180°–540°, 저장 시 [0°,360°)다. 최대 5개 profile peak 조합, modal/equispaced, circular-centroid, 이전 K에 zero component를 더한 start를 비교했다. Normalized SSE는 Σ residual²/Σ profile², normalized L1은 Σ|residual|/Σ profile이며, FWHM=2√(2 ln 2)σ다. ‘Inside FWHM’은 진단 결과로만 기록했다.

원래 D4 synthetic 10개 및 **기존 G-S07 radial independent negative control**을 사용했다. 이 control을 추가한 이유는 같은 PA, 다른 r의 독립 구조를 명시적으로 검사하기 위해서다. 원본 layout과 label을 보존했다.

## Pair 36과 해석

Reference scene에서 단일 Gaussian은 T7/T8/T9의 seed PA 121°/89°/108°를 모두 FWHM 내부에 포함했다. P0의 fitted peak 대비 각 seed의 값은 97.1% / 71.1% / 98.2%, P1은 91.9% / 64.1% / 99.0%였다. T10 seed 41°는 두 profile 모두 FWHM 밖이다. 그러나 reference profile에서 P0/P1 각각 raw local maximum이 9개였고, 추가 Gaussian으로 residual이 크게 감소했다. 즉 세 seed가 공통 angular envelope에 들어왔지만 profile이 하나의 Gaussian 형태가 된 것은 아니다.

| Scene | Profile | K=1 nSSE | K=2 nSSE | K=3 nSSE | K=1 nL1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Reference | P0 max | 0.05764 | 0.00746 | 0.00360 | 0.24897 |
| Reference | P1 sum | 0.04369 | 0.00379 | 0.00071 | 0.21249 |
| Unrestricted | P0 max | 0.11784 | 0.05540 | 0.00679 | 0.38622 |
| Unrestricted | P1 sum | 0.06014 | 0.01619 | 0.00746 | 0.29523 |

Reference P0의 단일 fit 중심과 σ는 113.77°와 30.01°(FWHM 70.67°), P1은 111.30°와 23.62°(FWHM 55.62°)였다. K=2의 relative nSSE 감소는 reference P0 약 87.1%, P1 약 91.3%다. K=3은 K=1 대비 약 93.8%, 98.4%를 줄였다. 다른 K의 residual 크기는 물리적 CME 개수의 검증 지표로 쓰지 않았다.

Reference PA 131개에서 radial support는 29–53칸, unrestricted PA 360개에는 100–101칸이었다. P1은 Pair 36에서 좁은 단일 envelope와 낮은 nSSE를 보였지만, reference ROI의 PA별 support와 clipping도 profile shape에 영향을 준다. P0와 P1의 raw evidence mass 단위는 radial 집계가 달라 직접 비교할 수 없다. K=1에서 reference P0 observed mass 약 425.25 중 unexplained 53.94, excess 51.94였다. P1은 observed mass 약 8396.02 중 unexplained 852.11, excess 931.93이었다.

## 시간 연속성과 독립 구조 반례

Reference 중심은 Pairs 34–42에서 P0 약 107–114°, P1 약 107–113°였다. 그러나 P0 σ는 Pair 34의 20.5°에서 Pair 42의 44.2°로 넓어졌다. 후기 Pair 44의 단일 fit nSSE는 P0 0.201, P1 0.190이었다. Pair 44에는 T7/T8과 같은 원래 outer seeds가 유지되지 않았다. 이 후기 관측의 angular fit을 동일 외곽 구조의 안정적 추적으로 해석하기 어렵다. P1의 reference 단일 fit은 11개 중 9개 frame에서 P0보다 낮은 nSSE였고, 초기 Pair 34–35는 반대였다.

Unrestricted에서는 P0가 Pair 40의 약 68°에서 Pair 41에 46°로 옮겨 이후 그 주변에 머물렀다. P1은 Pair 39까지 약 108°를 유지했지만 Pair 43에서 약 46°로 이동했다. 두 경우 모두 최대 evidence가 있는 다른 angular structure로 single fit이 옮겨갈 수 있어, candidate membership을 알아내는 tracking 결과가 아니다.

**G-S07은 구별 불가능성의 직접 반례다.** 같은 PA 105°의 r=42/72 px에 독립 구조가 있지만, P0/P1은 모두 local maximum 1개와 수치상 거의 정확한 single Gaussian을 보였다. 반면 H-neighbors와 G-S14처럼 PA도 떨어진 독립 구조는 두 Gaussian으로 fit error가 크게 줄었다. 같은 CME label에서도 결과가 달랐다. G-S10 outer/trailing은 단일 nSSE가 거의 0이지만 H-multi_peak는 P0/P1 모두 약 0.092였고 K=3에서 약 0.0034로 감소했다. P1의 더 낮은 angular error로부터 2-D evidence recovery를 추론할 수 없다.

## 연구 질문에 대한 답

1. **기존 F1/D2 positive profile은 valid radius max다.** 같은 이름을 쓰는 초기 ST0 radial integral과 구분했다.
2. **T7/T8/T9는 하나의 넓은 각도 envelope에 들어왔다.** 그러나 reference angular profile에서도 여러 local maxima가 남았다.
3. **PA sum은 이 reference에서 더 일관된 단일 angular shape를 보였다.** Pair 36 및 대부분의 reference frame에서 normalized SSE가 작았다. Radial support와 projection의 intensity weighting에 영향을 받는다.
4. **단일 Gaussian은 reference의 거친 angular envelope를 표현할 수 있다.** 정밀 shape과 구조 보존에는 제한이 있다.
5. **K=2의 개선이 컸다.** Pair 36 reference nSSE는 P0 0.05764 → 0.00746, P1 0.04369 → 0.00379였다. K=3에서도 residual이 더 줄었다.
6. **시간적으로 제한된 안정성만 확인했다.** Reference 초기의 중심은 안정적이었지만 width와 후기 residual은 증가했다. Unrestricted fit은 이웃 구조 쪽으로 이동했다.
7. **Radial overlap의 물리적 모호성을 해소할 수 없다.** G-S07에서 두 독립 구조가 같은 one-Gaussian angular profile로 투영됐다.
8. **단일 H2 reconstruction은 검토할 수 있지만 membership 문제부터 해결해야 한다.** 현재 결과는 angular prior에 대한 진단 근거다. 2-D 재구성은 수행하지 않았다.

## 실행, 검증 및 산출물

최종 결과는 `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d5_angular_profile_fitting/v04/`에 있다. 204개 fit 중 202개에서 solver convergence를 확인했고, 2개는 best available fit과 nonconvergence flag를 보존했다. 8개 fit에 bound hit가 기록됐다. 최종 run은 37.14초, peak RSS 313.72 MiB였다. 관련 regression 12개 통과, PNG 27개와 ZIP CRC를 확인했다.

초기 실행의 projection 일치 검사는 synthetic Gaussian의 float32 subnormal rounding을 반영하지 않아 실패했다. 최종 검사는 기존 함수의 float32 출력을 동일 dtype의 masked max와 대조한다. 또한 dim Pair 33에서 절대 종료 오차로 초기값에 머무르는 현상을 피하려고 모든 profile을 자체 peak로 나눈 뒤 SSE를 최적화하고 amplitude를 원래 scale로 복원했다. 단일 profile에 공통 양수 scale을 사용하므로 SSE minimizer와 비교 정의는 같다. 초기 산출물은 별도 run ID로 보존했다.

각 CSV는 PA별 profile/valid support 및 local maximum, 모든 fit의 parameter와 metric, seed 및 관측 CPA의 fitted values, synthetic 및 temporal 요약을 제공한다. 누락 reference는 `unavailable.csv`에 있다. 구현 감사 문서는 상위 `angular_profile_implementation_audit.md`, 실행 및 테스트 로그는 상위 `logs/`에 있다. 이 실험에서 E1 또는 RET을 재실행하지 않았고 detection, tracking, H2 reconstruction, patch ownership을 변경하지 않았다. Protected main과 기존 결과를 보존했으며 commit/push를 수행하지 않았다.

```bash
cd /home/aababc/stereo_cor2_ret
export PYTHONPATH=/home/aababc/stereo_cor2_clean:/home/aababc/stereo_cor2_ret
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/e1-mpl
p=/home/aababc/stereo_cor2_clean/.venv/bin/python
"$p" experiments/ret_tracking/run_d5_angular_profile_fitting.py --run-id repro01
env -u PYTHONPATH "$p" -m pytest -q -p no:cacheprovider \
  tests/test_d5_angular_profile_fitting.py tests/test_d1f_and_d2.py tests/test_d2h_curved_gaussian.py
```

```bash
v=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d5_angular_profile_fitting/v04
for scene in reference unrestricted; do
  wslview "$v/figures/Pair36_${scene}_projection.png"
  wslview "$v/figures/Pair36_${scene}_fits.png"
done
wslview "$v/figures/Pairs33-44_temporal.png"
wslview "$v/figures/G-S07_radial_sep_same_pa_full_projection.png"
wslview "$v/figures/G-S07_radial_sep_same_pa_full_fits.png"
wslview "$v/figures/H-multi_peak_full_fits.png"
explorer.exe "$(wslpath -w "$v")"
```
