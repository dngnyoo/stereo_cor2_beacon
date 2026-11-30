# RET-D4-A | Gaussian area-based grouping

## 실험과 수학적 검증

D4-O `v02`의 additive-SSE fit을 고정하고, Gaussian reconstruction의 squared error 대신 **unexplained evidence, excess evidence, duplicate coverage**를 적분하면 grouping 판단이 달라지는지 평가했다. 대상은 기존 실측, synthetic controls, equal/unequal-amplitude separation sweep 전부다. 2010년 T7/T8/T9 동일 CME 소속은 working hypothesis로, 2024년 대조군과 이웃 구조의 실제 membership은 미확정으로 유지했다.

실행은 RET `experiment/ret`, HEAD `fdebb6719693cdcd7d5ebabe8d4c53ff3cfac46a`에서 했다. D4-O의 `fit_log.csv`에 저장된 parameter로 H2 map을 재생성했다. D2-J의 저장된 RET projection, 원본 validity, D2-I seeds 및 고정 competitor, D4-O의 common domain과 clipped subtraction을 그대로 사용했다. No-subtraction과 10°/8 px 및 45°/28 px margin은 고정 fit의 평가 sensitivity다. 모든 domain/subtraction에서 D4-O L0의 denominator와 별개·병합 SSE를 수치 대조했다. RET evidence 계산, parameter fitting, tracking, recovery 및 segmentation의 재실행은 없었다.

유효 PA-radius domain Ω에서 (S=\sum_i G_i, E=\max_i G_i), (D=\sum_\Omega(S-E)). (U(R)=\sum_\Omega(P-R)_+), (O(R)=\sum_\Omega(R-P)_+). 아래 면적은 같은 uniform PA-radius grid의 **integrated evidence mass**다. 물리적 Cartesian CME 면적 단위로 환산하지 않았다.

| Loss | 식 | Global 분모 |
| --- | --- | --- |
| A0 | Σ(P−S)² | ΣP² |
| A1 | U(S)+O(S) | ΣP |
| A2 | U(E)+O(E) | ΣP |
| A3 | D | ΣP |
| A4 | U(E)+O(E)+D | ΣP |

`Δ = separate − merged`이며 양수는 병합 선호다. A3는 single-H2에서 항상 0이므로 duplicate 진단으로만 해석했다. Raw loss, full-evidence normalized loss와 함께 원본 full-frame projection의 동일 peak로 나눈 Δ를 저장했다. A0는 peak²로 나눈다. 분모가 0이면 normalized 결과는 결측이며 비교를 unsupported로 기록한다. Numerical tie에는 Float64 ε에 해당하는 오차만 허용했다. Empirical merge threshold 또는 tuned coefficient는 사용하지 않았다.

(q=S-E\geq 0), (z=P-E)라 두면 cell별 추가 penalty는 다음과 같다.

[
|z|+q-|z-q|=2\min(z_+,q).
]

따라서 A4≥A1이며, **관측 evidence가 envelope를 초과하는 overlap cell**에서만 A4가 A1보다 커진다. (P=S)라면 A1은 0이고 A4는 정확히 2D다. (P=E)라면 A1=A4=D다. 독립 구조의 legitimate additive superposition도 이 penalty의 대상이다. (K=3)이고 세 성분이 동일하면 D는 단일 component mass의 두 배다. Pairwise minima 세 개를 더하면 세 배가 되어 중복 계산한다. 분석 제어 사례에서 S−E의 비음수성, U+O=L1 residual norm, 2-component D=Σmin, A4−A1의 spatial identity를 검증했다.

## 정량 결과

기본 25°/16 px, clipped subtraction에서 각 방법이 **병합을 선호한 비교 수**다. A0와 A1은 이 기본 조건에서 모든 비교에 대해 분리를 선호했다. A3의 선호는 duplicate mass가 0인 merged model의 구조적 결과로, 판별 성능 집계에서 제외했다.

| 비교 집합 | 전체 | A1 | A2 | A4 | D4-O L2 | D4-O L3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthetic same-CME layout | 5 | 0 | 2 | 2 | 4 | 4 |
| Synthetic independent | 5 | 0 | 0 | 0 | 4 | 3 |
| Synthetic separation sweep | 20 | 0 | 5 | 6 | 14 | 14 |
| 2010 working same-CME pair | 24 | 0 | 0 | 4 | 18 | 17 |
| 2010 reference vs neighbor | 45 | 0 | 1 | 2 | 43 | 31 |
| 2010 grouping order, 2단계 | 21 | 0 | 0 | 3 | 21 | 21 |
| 2024 uncertain membership | 8 | 0 | 1 | 1 | 5 | 3 |

D4-O는 sweep L2/L3에서 3개, 2024 실측 L2/L3에서 2개를 unsupported로 기록했다. A4는 full-domain P mass가 모두 양수여서 전부를 평가했다. 이웃 실측 비교에서 양수 개수는 오류율이 아니다.

### Separation과 약한 성분

- 두 amplitude 조건 모두 A4는 4°, 12°, 20°에서 독립 Gaussian의 병합을 선호했고 28–150°에서는 모두 분리를 선호했다. A2 대비 A4는 이 sweep에서 false merge를 하나 더 만들었다. A1은 20/20에서 분리를 선호했다.
- Equal amplitude의 96°, 120°, 150° A4 normalized Δ는 각각 약 −0.500이었다. Unequal amplitude는 약 −0.167이었다. D4-O에서 극소 tail 때문에 96°/120°에 merge 선호가 돌아온 현상은 사라졌다. 일반적으로 (0\le A4-A1\le2D)이므로 (D/\sum P\to0)이면 normalized A4−A1도 0으로 수렴한다. 이 sweep의 먼 거리에서 남은 음수는 merged fit이 버린 성분의 global evidence mass다.
- G-S14 distant weak peak는 A4 Δ̂ = −0.173, H-neighbors는 −0.189, H-weak는 −0.080, H-outer_trailing은 −0.237로 모두 분리였다. Broad two shallow peaks G-S02는 +0.371, curved arc G-S09는 +0.388이었다. H-multi_peak는 −0.072라 같은 CME layout에서도 병합을 놓쳤다.
- Analytical (P=S)에서 예시 D=18.1842일 때 A1=0, A4=36.3683이었다. Exact disjoint에서는 D=0이고 A4=A1=0. Wide separation Gaussian에서는 D≈1.33×10⁻¹⁵, 추가 penalty≈2.66×10⁻¹⁵였다. 공통 grid의 evidence가 합으로 정확히 재현돼도 overlap가 있으면 A4는 해당 fit을 벌점 처리한다.

### 2010-12-12 Pair 36

아래는 globally normalized Δ다. A0의 denominator는 squared evidence이며 A1–A4와 수치 magnitude를 직접 비교하지 않았다.

| 비교 | A0 | A1 | A2 | A3 | A4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| T7 vs T8 | −0.05836 | −0.15804 | −0.12849 | +0.05551 | −0.07297 |
| T7 vs T9 | −0.07438 | −0.19327 | −0.17045 | +0.03457 | −0.13588 |
| T8 vs T9 | −0.16742 | −0.28630 | −0.28222 | +0.01307 | −0.26916 |
| T7 vs T10 | −0.04610 | −0.07381 | −0.07382 | +0.00000 | −0.07381 |
| T8 vs T10 | −0.09787 | −0.10899 | −0.11121 | +0.00463 | −0.10658 |
| T9 vs T10 | −0.22670 | −0.18815 | −0.18815 | +0.00000 | −0.18815 |
| (T7,T8) vs T9 | −0.06966 | −0.10711 | −0.07562 | +0.07803 | +0.00241 |
| (T7,T9) vs T8 | −0.08691 | −0.14896 | −0.13157 | +0.04188 | −0.08969 |
| (T8,T9) vs T7 | −0.07601 | −0.12982 | −0.10846 | +0.04784 | −0.06063 |

T7/T8에서 A4는 9개 공유 frame 중 3개(Pair 34, 40, 42)만 병합을 선호했다. (T7,T8) vs T9에서는 7개 중 Pair 36만 병합이었다. Pair 36의 별개·병합 raw A4는 각각 3327.10, 3306.86으로 차이는 +20.24였다. 10°/8 px에서는 +212.54(Δ̂ +0.03614), 45°/28 px에서는 −129.49(−0.01470)로 부호가 바뀌었다. Pair 36의 T9/T10은 Δ raw −384.89, Δ̂ −0.18815였다. D4-O L2의 overlap-local Δ̂ +3786.37에 해당하는 tail 증폭은 없었다.

두 단계 모두 A4가 병합을 지지한 순서는 데이터의 21개 기본 비교 중 0개였다. T7/T8 첫 비교에서 분리를 선호한 Pair 36은 outer 결합을 가정한 두 번째 비교에서 병합을 선호했다. 이 결과는 순차 자동 그룹화의 근거가 되기 어렵다. 전체 128개 중 subtraction을 끄면 A4 상태가 3개 바뀌었고, 좁은 margin에서는 3개, 넓은 margin에서는 7개가 바뀌었다. Full-frame peak 또는 full-evidence mass를 공통 양수로 적용하는 normalization은 이론상 부호를 바꾸지 않는다.

### Coverage와 failure cases

- **Pair 36 outer vs T9.** A4의 근소한 병합 승리에도 T9 seed evidence recovery가 87.2% → 36.2%로 감소했다. I3에서 trailing patch가 28/28 → 16/28, outer patch는 92/98 → 98/98, leading radius는 73.26 → 74.04 px였다. I1은 양쪽 hypothesis 모두 outer 102/102, trailing 34/34를 보존했지만 참조 competitor 유입이 5 → 9개였다. 병합 H2는 σθ=26.44°, σr=10.16 px였다.
- **Pair 43 T7 vs T10.** 기본 A4 Δ̂ +0.00976에서 병합이 이겼으나 T7 seed 회수율은 99.65% → 0.00%였다. No-subtraction에서는 Δ̂ −0.04972로 반전됐다. 이웃의 물리적 membership은 불확실하지만, component evidence 손실은 수치로 확인된다.
- **Unequal sweep 20°.** 두 독립 structure의 A4 Δ̂ +0.05384에서 병합이 이겼고 weak truth recovery는 100% → 69.5%였다.
- **2024 controls.** A4가 병합 선호한 것은 20240503 Pair 17 T1/T3 한 건이었다. T3 seed recovery는 93.3% → 77.7%였다. 20240510 slow NE를 포함한 4개 comparison은 모두 분리였다. 외부 catalog 및 속도 gate는 사용하지 않았다.

A4가 병합을 선호한 case뿐 아니라 모든 case의 seed 및 patch diagnostics를 원본 D4-O에서 가져와 기본 A4 결과와 결합했다. 두 hypothesis별 width와 bound status가 함께 있다. 이 patch count는 기존 masks와의 overlap이며, synthetic truth evidence recovery와 구분된다.

## 연구 질문에 대한 답

1. **먼 독립 구조의 잘못된 병합은 감소했다.** 28–150°에서는 두 amplitude 모두 분리였고, 4–20°에서는 false merge가 남았다.
2. **T7/T8 병합을 일관되게 지지하지 않았다.** 3/9만 병합이었다.
3. **Outer와 trailing의 전체 병합도 일관되지 않았다.** 1/7만 병합이었고 그 frame은 ROI에 민감했다.
4. **Duplicate term의 기여는 양면적이었다.** A2 대비 일반 synthetic의 2/5 same-CME, 0/5 independent 결과를 개선하지 않았고 sweep false merge를 5 → 6으로 늘렸다. 실측 working same-CME에서는 A2의 0 → 4건으로 늘었지만 실제 정확도는 미확정이다.
5. **Legitimate additive evidence도 penalize한다.** 관측 P=S에서 A4−A1=2D다.
6. **Global normalization은 overlap-local tail 증폭을 피했다.** 형식적으로 A4와 A1의 normalized 차이는 2D/ΣP 이하이며 실제 먼 거리 sweep도 이를 따랐다.
7. **Weak/trailing component 보존을 보장하지 않는다.** 주요 약한 synthetic 쌍의 분리를 선호했지만, Pair 36 T9와 Pair 43 T7 손실 사례가 남았다.
8. **Frame·순서에 안정적이지 않았다.** T7/T8 선호가 frame별로 달랐고, 두 단계 모두 병합인 기본 경로는 없었다.
9. **L2/L3 대비 독립 synthetic에 더 보수적이었다.** False merge는 4/5 또는 3/5에서 0/5로 줄었으나 same-CME merge도 4/5에서 2/5로 줄었다. 10개 case만으로 이 trade-off를 일반화할 수 없다.
10. **자동 기준으로 채택할 근거는 부족하다.** Global area와 U/O/D는 diagnostic으로 유용하다. 이번 비교는 SSE-fitted models에 한정되므로 area로 직접 fit했을 때도 실패할지는 알 수 없다. Area-loss fitting을 검토한다면 고정 synthetic과 Pair 36을 대상으로 한 별도 소규모 실험에서 A1과 A4를 직접 비교해야 한다.

## 재현과 산출물

최종 `v01`에서 128개 case, 3,840 loss row, 0 refit을 기록했다. 실행 15.84초, peak RSS 307.69 MiB였다. D4-A/O 및 D2-H/I/J 선택 regression **27개 통과**. 25개 PNG, ZIP CRC, protected main clean 상태를 확인했다. E1 및 D4-O를 포함한 이전 산출물을 그대로 보존했고 commit/push는 하지 않았다.

```bash
cd /home/aababc/stereo_cor2_ret
export PYTHONPATH=/home/aababc/stereo_cor2_clean:/home/aababc/stereo_cor2_ret
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/e1-mpl
p=/home/aababc/stereo_cor2_clean/.venv/bin/python
"$p" experiments/ret_tracking/run_d4a_area_grouping.py --run-id repro01
env -u PYTHONPATH "$p" -m pytest -q -p no:cacheprovider \
  tests/test_d4a_area_grouping.py tests/test_d4o_overlap_loss.py \
  tests/test_d2h_curved_gaussian.py tests/test_d2i_patch_ownership.py tests/test_d2j_whole_cme_h2.py
```

`/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d4_area_grouping/v01/`에 loss와 breakdown, separation sweep, synthetic/real summary, seed 및 patch coverage, grouping order, normalization sensitivity, mathematical verification CSV와 runtime JSON을 저장했다. 실행 및 regression 로그는 상위 `logs/`에 있다. Cartesian RD 소스는 D4-O에서 corrected canonical renderer로 생성한 동일 frame을 복사했다. `figures/`에는 각 우선 사례의 `*_area.png`, `*_residuals.png`, `*_breakdown.png`가 있고 ZIP에도 포함되어 있다.

```bash
v=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d4_area_grouping/v01
wslview "$v/figures/synthetic_separation_sweep.png"
wslview "$v/figures/20101212_p036_7_vs_8_breakdown.png"
wslview "$v/figures/20101212_p036_7-8_vs_9_area.png"
wslview "$v/figures/20101212_p036_7-8_vs_9_residuals.png"
wslview "$v/figures/20101212_p036_7-8_vs_9_rd.png"
wslview "$v/figures/20101212_p036_9_vs_10_breakdown.png"
for name in G-S14_distant_weak H-outer_trailing H-neighbors H-weak; do
  wslview "$v/figures/${name}_breakdown.png"
done
explorer.exe "$(wslpath -w "$v")"
```
