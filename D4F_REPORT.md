# RET-D4-F | Direct area-loss H2 fitting

## 결론

**Area loss를 직접 최적화해도 2010-12-12 Pair 36에서 whole-CME grouping을 뒷받침하지 못했다.** 동일 scene의 다섯 partition을 비교하면 F0–F4 모두 T7 | T8 | T9를 선호했다. Merged H2에서 T9 seed recovery는 36.2%에서 23.2%로, I3 trailing patch는 16/28에서 10/28로 감소했다. F3/F4는 일부 synthetic same-CME 사례에서 병합을 선호했지만, 그때의 nominal separate fit도 성분 하나가 사라졌다.

## 입력, 목적함수, 최적화

RET `experiment/ret` HEAD `fdebb6719693cdcd7d5ebabe8d4c53ff3cfac46a`에서 D4-O `v02`, D4-A `v01`의 저장된 데이터를 재사용했다. D2-H/J의 H2와 seed bounds, D4-O의 pair-specific clipped competitor subtraction, common 25°/16 px valid ROI를 사용했다. ST0 R0, D1-E2 best-static, D1-F1 6시간/τ=3 h를 적용한 저장 projection으로 평가했으며 evidence는 재계산하지 않았다. 분석 범위는 original synthetic 10개, separation sweep 10개, Pair 36의 9개 pairwise 비교와 5개 완전 partition이다.

(x=\operatorname{wrap}(\theta-\theta_0)), (f(x)=r_0+bx+cx^2),
(G=A\exp[-\tfrac12((x/\sigma_\theta)^2+((r-f(x))/\sigma_r)^2)]).
동일 domain에서 (S=\sum_iG_i), (E=\max_iG_i), (D=\sum (S-E)), (U(R)=\sum(P-R)_+), (O(R)=\sum(R-P)_+)다. Area는 uniform PA-radius grid에서 적분한 **evidence mass**다.

| 방법 | 최적화 목적함수 | Global 정규화 |
| --- | --- | --- |
| F0 | Σ(P−S)² | ΣP² |
| F1 | U(S)+O(S) | ΣP |
| F2 | U(E)+O(E) | ΣP |
| F3 | U(E)+O(E)+D | ΣP |
| F4 | U(S)+O(S)+D | ΣP |

Pairwise Δ는 separate−merged이며 양수일 때 병합 선호다. 서로 다른 목적함수 간 절대 magnitude는 직접 비교하지 않았다. Cross-evaluation CSV는 모든 fit을 F0–F4와 D로 평가한다. 전체 partition 비교에서 T10의 archived Gaussian을 고정해 공통 관측에서 빼고 clip했다. 두·한 성분 partition의 F0 값은 같은 scene에서 구한 D4-O fit을 재사용했다. 고정 T10 조건의 3-component additive SSE fit 한 건은 archive에 없어 기존 D2-J solver로 계산했다. 29개 pairwise에서 F0와 D4-A A0, F0를 F3로 평가한 결과와 D4-A A4가 수치 일치했다.

Area fit은 **unsmoothed bounded L-BFGS-B**다. 기존 H2 analytic Jacobian에 residual의 sign과 최대 component index의 derivative를 적용했다. Residual이 0일 때 sign=0, 최대값이 같은 경우 첫 component의 branch를 사용했다. ΣP와 unit-box 좌표로 optimizer 내부 scale만 조정했다. 공간 bounds는 기존 값(σθ 1.5–120°, σr 1–60 px, b ±2, c ±0.04, 중심 seed 범위 +8°/4 px padding)을 유지했다. SSE warm start 및 기존 seed/평균 multistarts, start당 maxfun/maxiter 250, ftol/gtol 10⁻⁸ 및 maxls 30을 적용했다. Solver terminal result보다 작은 exact objective를 계산한 feasible trial도 후보로 남겼다. SSE solution도 비교 후보이므로 최종 exact objective가 악화된 경우는 없다. 별개 component는 해당 목적함수 아래 joint fit했다. Single component의 (S=E), (D=0)에서 F1=F2=F3=F4가 성립하므로 동일 조건에서는 F1 한 번만 최적화했다.

검증은 (D\ge0), 2-component (D=\sum\min(G_A,G_B)), F3−F1=(2\sum\min((P-E)_+,S-E)), F4−F1=(D)를 포함한다. (P=S)면 F3−F4=D, (P=E)면 F3−F4=−D이므로 F3/F4의 보편적인 순서가 없다. Exact disjoint, 동일 성분, single 및 세 성분을 분석적으로 확인했다. Kink에서 떨어진 H2 point에서 F1–F4 gradient를 finite difference로 대조했다.

## Synthetic 및 separation controls

각 행은 수치상 **병합 선호 개수**다. Synthetic membership은 D4-O의 working layout label을 유지했다.

| 비교군 | 건수 | F0 | F1 | F2 | F3 | F4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Same-CME synthetic | 5 | 0 | 0 | 0 | 2 | 2 |
| Independent synthetic | 5 | 0 | 0 | 0 | 0 | 0 |
| Independent separation sweep | 10 | 0 | 0 | 2 | 2 | 3 |
| Pair 36 pairwise | 9 | 0 | 0 | 0 | 0 | 0 |

F3/F4가 병합을 고른 same-CME 사례는 G-S02와 G-S09였다. D4-A A4와 같은 두 사례지만 직접 최적화 후 **양쪽 objective의 nominal separate fit에서 두 번째 component amplitude 및 mass가 0**이 됐다. G-S02의 normalized Δ는 F3/F4 모두 약 +0.0740, G-S09는 약 +0.0101이었다. H-multi_peak, G-S10, H-outer_trailing은 모든 방법이 분리를 선호했다.

Separations 28°, 96°, 120°는 두 amplitude 조건에서 모든 직접 최적화 방법이 분리를 선호했다. F3은 20°에서 equal/unequal 두 case에 양수(+0.0212, +0.00000910)를 보였다. F4는 equal 20°(+0.00938) 및 두 4° case에서 양수였다. 4° F2/F4 양수는 3.5×10⁻⁸–8.8×10⁻⁷ 규모여서 optimizer 및 plateau 차이와 구별하기 어렵다. 별도의 경험적 threshold를 적용하지 않았다. D4-A A4의 같은 sweep subset에서는 두 amplitude 모두 4°/20°에서 병합이었다. 즉 F3는 4 → 2건으로 줄였지만 close-neighbor 오류를 없애지 못했다.

F1 merged fit은 G-S14 weak seed recovery를 개선하지 못했다. H-weak의 weak truth mass는 2.63% → 2.53%, H-outer_trailing의 trailing truth mass는 3.35% → 2.77%였다. Half-peak truth footprint IoU는 truth component map이 있는 사례에서 따로 저장했다.

## Pair 36

### Pairwise 비교

모든 값은 동일 loss 정의 안의 normalized Δ다. T7/T8/T9는 같은 CME라는 working hypothesis를 유지했으며 T10 소속은 불확실하다.

| 비교 | F0 | F1 | F2 | F3 | F4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| T7 vs T8 | −0.0584 | −0.1554 | −0.1559 | −0.0786 | −0.1043 |
| T7 vs T9 | −0.0744 | −0.1628 | −0.1487 | −0.1130 | −0.1321 |
| T8 vs T9 | −0.1674 | −0.2303 | −0.2293 | −0.2134 | −0.2173 |
| T7 vs T10 | −0.0461 | −0.0745 | −0.0745 | −0.0745 | −0.0745 |
| T8 vs T10 | −0.0979 | −0.1095 | −0.1122 | −0.1074 | −0.1053 |
| T9 vs T10 | −0.2267 | −0.1899 | −0.1899 | −0.1899 | −0.1899 |
| (T7,T8) vs T9 | −0.0697 | −0.1006 | −0.0896 | −0.0567 | −0.0692 |
| (T7,T9) vs T8 | −0.0869 | −0.1434 | −0.1393 | −0.0979 | −0.1116 |
| (T8,T9) vs T7 | −0.0760 | −0.1425 | −0.1334 | −0.0782 | −0.0985 |

### 동일 scene의 5개 partition

모든 수치는 각 column의 normalized loss다. 낮을수록 좋다. 같은 domain·T10 subtraction에서 계산한 결과다.

| Partition | F0 | F1 | F2 | F3 | F4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| T7 \| T8 \| T9 | 0.01858 | 0.12308 | 0.13465 | 0.22610 | 0.18795 |
| (T7,T8) \| T9 | 0.07557 | 0.27530 | 0.28625 | 0.31915 | 0.30666 |
| (T7,T9) \| T8 | 0.05832 | 0.23246 | 0.23651 | 0.27799 | 0.26422 |
| T7 \| (T8,T9) | 0.06922 | 0.23337 | 0.24242 | 0.29763 | 0.27734 |
| (T7,T8,T9) | 0.14522 | 0.37586 | 0.37586 | 0.37586 | 0.37586 |

전체 별개가 모든 column의 최솟값이었다. 두 성분만 허용해도 이 scene의 최솟값은 (T7,T9) | T8이었다. 이는 CME의 물리적인 grouping 권고로 해석할 수 없다. 기본 Pair 36에서 D4-A A4는 (T7,T8) vs T9를 +0.00241로 근소하게 병합했지만, 직접 최적화한 F3는 −0.05671로 분리했다.

### 단일 H2 patch 결과

Pair 36 merged hypothesis의 F1–F4는 같은 solution을 사용했다. Polar seed recovery와 I3 Cartesian ownership을 분리해 해석했다. I1/I3 모두 기존 D2-I allocation의 additive component input을 사용했다. F2/F3의 optimized reconstruction은 envelope다.

| 단일 H2 | T7/T8/T9 seed recovery | I3 outer | I3 trailing | I3 leading r | I3 unassigned |
| --- | --- | ---: | ---: | ---: | ---: |
| F0 | 78.3% / 75.2% / 36.2% | 98/98 | 16/28 | 74.04 px | 28 |
| F1–F4 | 81.9% / 77.0% / 23.2% | 97/98 | 10/28 | 73.26 px | 38 |

I1은 동일하게 outer 102/102, trailing 34/34인 반면 competitor patch 9개도 포함했다. I3 competitor absorption은 3개였고 angular footprint 111.88°는 유지됐다. I1의 완전 patch retention은 T9 observed evidence를 단일 H2가 설명했다는 근거로 사용할 수 없다.

## 최적화 안정성과 한계

162회 direct optimizer 호출 중 122회에서 SSE 시작값 대비 exact loss가 감소했고 40회는 SSE solution을 유지했다. 최종 선택된 start에서 SciPy가 성공을 보고한 것은 116회였다. 나머지 46회에는 SSE fallback 40회와 더 좋은 feasible point를 찾았지만 solver 성공으로 끝나지 않은 6회가 포함된다. 실제 선택된 direct fit 19회에서 parameter bound를 기록했다. Method별 wall median은 약 0.09–0.10초, 최대 약 0.45초였다. 모든 start 결과 메시지, 평가 횟수, 최종 bound parameter는 CSV에 있다. Exact nonsmooth objective와 local search 특성상 global optimality를 주장할 수 없다.

Nominal separate 및 joint partition에서 F1 최소 final/initial mass ratio는 0.738이었다. F2/F3/F4는 0인 사례가 있었고 최대 PA center 이동이 약 9.77°였다. F1 최대 PA center 이동은 3.89°였다. Duplicate penalty와 envelope objective는 성분을 다른 구조로 옮기거나, amplitude를 0으로 만들어 nominal K보다 적은 effective components를 남길 수 있다. 이를 막기 위한 새로운 제약이나 seed-recovery gate는 사용하지 않았다.

## 연구 질문에 대한 답

1. **Direct fit은 grouping을 바꿀 수 있다.** D4-A의 Pair 36 outer+trailing 근소한 병합은 F3 직접 fit에서 분리로 바뀌었다. Synthetic A4→F3의 same-CME 병합 2/5와 independent 병합 0/5는 그대로였다.
2. **F1은 약한 성분과 trailing evidence를 개선하지 않았다.** Pair 36 T9 seed와 I3 patch, 주요 synthetic weak truth recovery 모두 감소하거나 유지됐다.
3. **F3는 same-CME 병합률을 높이지 않았다.** Independent synthetic 0/5를 유지했지만 selected sweep의 20°에 false merge 두 건이 남았다.
4. **F4가 F3보다 나은 균형을 보였다는 근거는 없다.** Same-CME 결과는 같고 sweep 양수는 F3 2건, F4 3건이었다. 일부 양수는 수치상 매우 작았다.
5. **Collapse와 이동은 실제로 관찰됐다.** G-S02/G-S09에서 F3/F4의 second component가 사라졌고, F2에서도 sweep collapse가 있었다.
6. **Pair 36 T7/T8 병합은 어느 목적함수도 지지하지 않았다.**
7. **Pair 36 T7/T8/T9 단일 H2도 지지하지 않았다.** Whole-scene 최적 partition은 세 성분 별개였다.
8. **이 frame에서는 direct pairwise와 전체 scene의 결론이 합치했다.** 전자가 모든 pair에서 분리를, 후자가 가장 세분된 partition을 지지했다. D4-A의 기존 pairwise 근소한 병합은 재현되지 않았다.
9. **검증한 단일 모델은 outer와 trailing을 함께 충분히 보존하지 못했다.** Outer가 유지된 경우에도 T9 evidence와 residual-aware trailing patch가 줄었다.
10. **비용은 제한된 diagnostic에는 적절했으나 안정성에 한계가 있다.** Bound, zero amplitude, nonsmooth 종료 및 초기값 의존성이 남았다.
11. **자동 CME grouping은 보류한다.** Spatial reconstruction이 어느 구조가 하나의 물리적 CME에 속하는지 결정하기에는 부족했다. 세 성분 별개라는 수치상 선호는 세 CME의 발견을 의미하지 않는다.

## 재현과 산출물

최종 `v02`는 29개 pairwise case와 5개 whole-scene partition을 완료했다. Wall time 50.49초, peak RSS 331.96 MiB였다. `v01`은 기존 결과와 별도의 초기 실행으로 보존했다. `v02`에는 A0 archive 일치 검사, F0 reference objective와 outer 합산 seed region을 추가했다. 관련 regression **30개 통과**, diagnostic PNG **27개와 ZIP CRC 확인**. Protected main은 `a56e40cf1257cc1b9405b6afaa928c0196bd449f` clean 상태였다. 기존 산출물과 tracking/recovery/segmentation을 변경하지 않았다. 커밋·푸시는 하지 않았다.

```bash
cd /home/aababc/stereo_cor2_ret
export PYTHONPATH=/home/aababc/stereo_cor2_clean:/home/aababc/stereo_cor2_ret
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/e1-mpl
p=/home/aababc/stereo_cor2_clean/.venv/bin/python
"$p" experiments/ret_tracking/run_d4f_direct_area_fitting.py --run-id repro01
env -u PYTHONPATH "$p" -m pytest -q -p no:cacheprovider \
  tests/test_d4f_direct_area_fitting.py tests/test_d4a_area_grouping.py \
  tests/test_d4o_overlap_loss.py tests/test_d2h_curved_gaussian.py \
  tests/test_d2i_patch_ownership.py tests/test_d2j_whole_cme_h2.py
```

`/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d4_direct_area_fitting/v02/`에 `direct_fit_parameters.csv`, `optimization_diagnostics.csv`, `cross_evaluation_matrix.csv`, `pairwise_grouping_results.csv`, `three_seed_partition_results.csv`, `synthetic_grouping_summary.csv`, `separation_controls.csv`, `seed_coverage_diagnostics.csv`, `patch_ownership_diagnostics.csv`, `component_degeneracy_diagnostics.csv`, `mathematical_verification.csv`, `runtime.json`, `figures/` 및 `diagnostic_pngs.zip`을 저장했다. `../logs/`에 실행 및 regression 결과가 있다.

```bash
v=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d4_direct_area_fitting/v02
wslview "$v/figures/20101212_p036_7_vs_8.png"
wslview "$v/figures/20101212_p036_7-8_vs_9.png"
wslview "$v/figures/Pair36_three_seed_partitions.png"
wslview "$v/figures/Pair36_F3_evidence_diagnostics.png"
wslview "$v/figures/Pair36_component_diagnostics.png"
wslview "$v/figures/Pair36_merged_F0_rd.png"
wslview "$v/figures/Pair36_merged_F3_rd.png"
wslview "$v/figures/G-S14_distant_weak.png"
wslview "$v/figures/H-outer_trailing.png"
explorer.exe "$(wslpath -w "$v")"
```
