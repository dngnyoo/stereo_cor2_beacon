# RET-D28 | Evidence-qualified velocity-guided tracking

## 결론

**Absolute owned-mass qualification은 조사한 near-zero birth를 제거하면서 대표 weak structure를 보존했다.** 독립적으로 지정한 ideal velocity가 있을 때는 V1–V3 모두 exhaustive alignment의 우연한 연결을 거부했다. 같은 control을 원 RET engine으로 처리한 뒤에는 잘못된 연결이 세 방법에서 다시 통과했다. 실자료에는 독립 event label이 없으므로, 이번 결과는 **E1-V0를 가장 단순한 유지 기준**으로 지지한다. 이상적 differential motion에 이점이 있는 V2는 후속 대조군으로 남긴다.

## 보존과 archive parity

D27 결과 355개 SHA-256과 기존 회귀 100개를 재검증했다. D27 문서·source·configuration·manifest는 commit `bad141f7ad44054eac52f73a5d9042680c1e949c`와 annotated tag `ret-d27-verified`에 보존했다. Protected main HEAD `91dc8df242f4e88c6c114acc287bc9d399324477`와 canonical RD/detection renderer를 확인했다.

D24 F0가 참조한 D23 S0-P에서 positive evidence와 velocity를 동일 파일의 동일 frame에서 읽었다. D22 E0와 UTC, pair, publication validity, evidence, winner velocity, count/support 배열이 정확히 일치했다. 실제 V1–V3에 사용한 속도는 positive valid RET cell의 원 100개 가설에 속한다. 속도 검색은 20–2,000 km/s이고 polar radial grid 및 solar-radius pixel calibration은 원 archive 값이다. Positive-only preprocessing, τ=3 h, 6 h trailing history, original matched maximum static과 D4/P04는 그대로다. 2024-05-10의 대상일 QC 제외 12개는 기존 RET history 계약을 따르지만 graph node/patch assignment에는 들어가지 않는다.

모든 방법이 D26 G1의 동일 독립 Gaussian fit을 공유한다. E0-V0와 T3-original의 IDs 및 P04 owners는 모든 날짜에서 archived D27 T2/T3와 정확히 일치했다. 실제 RET 계산은 재실행하지 않았다. Synthetic RET-estimator control에만 원 D1-F1 engine을 실행했다.

## Evidence-mass qualification

O2의 `W=G/max(Y,ΣG)`와 `Q=VW`를 사용해 `M_k=Σ_valid Q_k`를 계산했다. Fitted amplitude나 integral은 audit 열로만 사용했다. E1은 **M ≥ 0.1**일 때만 객체가 temporal association 및 ID 생성에 참여한다. Rejected Q는 original residual에 그대로 더하고 surviving Q에는 정규화를 다시 적용하지 않았다. 매 frame에서 accepted Q 및 residual 합의 보존을 확인했다. Qualifying을 위해 Gaussian을 refit하지 않았다.

실자료 평가 전에 synthetic mass grid **.001/.01/.1/1**을 비교했다. .001/.01/.1 모두 numerical 10/10개를 제외하며 ideal weak outward 8/8개를 유지했다. 1은 numerical을 제외했지만 ideal weak 8개를 모두 제거했다. 이 로그 grid에서 weak control을 전부 보존하는 가장 큰 값인 .1을 고정했다. 단위는 frozen RET의 절대 O2 mass이며 다른 score normalization에 그대로 옮길 수 없다. Background control에서도 .1 이상인 fitted object 31개가 남았다. Measured empty frame은 객체가 없고, random/transient/stationary contamination은 이 cutoff만으로 제거되지 않는다. 전체 audit의 amplitude, fitted angular integral, actual mass, maximum Q, effective spatial support `(ΣQ)²/ΣQ²`, P04 support 및 temporal support는 각 날짜의 CSV에 있다.

## Velocity transport와 association

| 모드 | 비교 방법 |
|---|---|
| V0 | D27의 direct 및 100 outward 가설에 대한 최대 full-mass fuzzy overlap |
| V1 | 이전 Q가 가중한 RET winner 속도의 median으로 전체 이전 field를 한 번 transport |
| V2 | 이전 Q cell별 archived winner로 forward radial deposition |
| V3 | V2 forward score와 current velocity→previous의 backward score 중 작은 값 |

V1은 유효 속도 mass에서 대표값을 구하고 값이 있으면 전체 Q에 동일 속도를 쓴다. 이는 V1의 대표값 정의에 따른 것이다. V2/V3에서 unsupported velocity는 missing mass로 남긴다. 각 source cell은 실제 Δt를 반영해 인접 두 radial bin에 선형 분배하며 다른 PA로 이동하지 않는다. 동일 destination의 기여는 더하고 강도를 clip하지 않는다. Mass는 valid in-domain, FOV 밖, invalid destination, unsupported velocity의 네 범주를 합해 검사했다. Uniform valid grid에서는 interior linear backward interpolation과 일치하며, 경계 partial deposition은 외부 mass를 따로 기록한다. 수치 허용 오차는 `rtol=2e-11, atol=2e-12`다. Backward transport는 같은 두 관측에서의 consistency 비교다.

Intersection은 destination의 valid 공간에서 `Σ min`으로 계산했다. 분모는 **이동 전 원 source mass + 현재 원 mass − intersection**으로 유지한다. 동일 .25 cutoff와 D27 유일한 admissible prior ID 및 경쟁 anchor 보류 규칙을 모든 방법에 적용했다. .15/.35는 synthetic sensitivity에서만 평가했다. 미해결 객체는 residual에 남고 새 provisional ID는 admissible prior가 없을 때만 생성한다. D27의 QC 및 >75 min reset을 유지했다.

T3는 원 6 h graph와 두 distinct prior witness 정책을 유지하고 original, mass-qualified V0, mass-qualified V2를 비교했다. V2는 ideal differential control에서 이동 구조를 직접 보존했으므로 사전 graph 대조군으로 지정했다. 가장 우수한 물리 tracker라는 의미는 아니다. Older edge에서는 historical velocity를 실제 elapsed time 동안 그대로 extrapolate했다. 이 graph는 Gaussian-guided component graph다.

## Synthetic 제어와 실패

Ideal velocity는 위치/속도 fixture에서 독립적으로 지정하고 bias, variability, missing samples 및 competing restart를 따로 구성했다. 35개 ideal control과 8개 original-RET estimated control을 사용했다. 후자의 evidence와 winner velocity는 동일 unchanged D1-F1 pass에서 얻었다. Known physical labels를 보정이나 tracker 입력으로 사용하지 않았다. 정답은 각 Q의 truth footprint와 가장 큰 soft overlap을 가진 reference로 정의했으며 ambiguity 또는 empty support는 별도 진단이다.

- **Accidental restart**에서 V0는 ideal field를 **960 km/s**로 맞춰 overlap **.939**를 얻었다. 지정한 대표 속도는 약 **150 km/s**였고 V1/V2/V3 모두 약 **10⁻⁶**으로 돌아가 잘못된 연결을 거부했다.
- 같은 synthetic brightness를 **원 RET engine**으로 처리한 결과, 해당 edge는 V0/V1/V2/V3 **.596/.594/.689/.657**이었다. RET 추정치가 모두 통과할 정도로 두 관측의 positive RET field와 velocity를 만들었다. Ideal positional validation만으로 실제 추정 속도의 식별력을 판단할 수 없다.
- **Differential motion**의 ideal median은 V0/V1/V2/V3 **.729/.735/.970/.970**이었다. Outer/trailing에 다른 속도를 주면 V2가 공간 모양을 더 잘 보존했다. 동일 유형의 RET-estimated median은 **.744/.738/.688/.687**로 순위가 바뀌었다. 재료 속도와 winning RET hypothesis의 차이가 남는다.
- 낮은 map coverage, bias, noise, 급가속 및 FOV 축출은 transport 및 score 손실로 관찰됐다. V3의 min score는 정의상 V2보다 클 수 없으며 같은 source/current 객체의 양방향 불일치에 따른 추가 기각이다. False-positive edge가 줄 수 있지만 낮은 backward score가 실제 motion의 불연속을 반드시 뜻하지 않는다. Full-mass score는 evidence가 크게 성장하거나 감쇠하는 경우에도 작아진다.

## 2010-12-12 집중 진단

**Pair 033.** 두 positive-mass Gaussian의 실제 owned mass는 약 **0.000097**과 **0.000015**였다. E1은 두 Q를 residual로 돌렸고 provisional ID를 생성하지 않았다. 이는 관측 0이 아닌 작은 수치 input을 qualification이 처리한 사례다. 모든 실제 날짜에서 대상일 기준 4개씩 제외됐다.

**Pair 035→036.** 주 객체 edge를 같은 원 Q로 비교했다.

| 값 | 결과 |
|---|---:|
| Direct overlap | .320225 |
| V0 best overlap / velocity / displacement | .616959 / 500 km/s / 10.56 px |
| Q-weighted p10 / median / p90 | 180 / 420 / 660 km/s |
| V1 overlap | .601660 |
| V2 forward overlap | .646124 |
| Backward overlap | .689894 |
| V3 min / directional disagreement | .646124 / .043770 |
| Forward valid transported / FOV lost mass | 5,649.451 / 10.560 |
| Forward invalid-destination / missing-velocity mass | 0 / 0 |

Primary link의 양쪽 Q는 E1에 남았다. E1-V0/V1/V2/V3의 주 ID는 각각 46/50/45/46이며 각 모드 안에서 Pair 034의 해당 주 ID를 이어갔다. 모든 8 pairwise 구성과 3 graph 구성에서 Pair 036의 주 ID가 **outer 102/102**, **trailing 34/34**, lower 9/35를 소유했다. Isolated 3개는 모두 미배정이었다. 총 배정은 145/175다. Pixelwise transport는 주 edge의 score를 높였지만 이 구간에서 outer/trailing의 최종 ID와 P04 결과를 바꾸지 않았다.

**Pairs 037–044.** 경쟁 객체로 인해 Pair 037에 이전 주 ID가 바로 이어지지 않은 경우가 있었다. Pair 038의 주 슬롯은 E1-V0/V1/V2/V3 모두 새 birth였다. Qualified V2 graph는 두 prior frame의 지지를 사용해 기존 주 ID 45를 복원했다. 다른 시점에서도 V2 graph가 original/V0 graph의 모든 복원 edge를 유지하지는 못했다. 남은 P04 배정과 ID role의 일관성은 동일 physical CME 검증을 뜻하지 않는다.

**Pairs 047–049.** 약한 210–213° 객체의 owned mass는 약 **1,023.7 / 848.1 / 692.5**라 모두 cutoff를 통과했다. E1-V0/V1/V2/V3에서 Pair 047의 새 ID는 52/56/51/52였고 각각 Pair 049까지 유지됐다. Qualified V2 graph도 새 ID 50을 이어갔다. 평가한 PA band와 track 분리는 확인했으나 별개 CME인지는 독립적으로 확인할 수 없다.
## 합성 association 집계

| 입력 / 모드 | 동일 reference 연결 | 잘못된 연결 | missed birth | ambiguous | ID switch |
|---|---:|---:|---:|---:|---:|
| ideal / E0-V0 | 272 | 34 | 0 | 0 | 2 |
| ideal / E0-V1 | 270 | 23 | 2 | 0 | 4 |
| ideal / E0-V2 | 270 | 23 | 2 | 0 | 4 |
| ideal / E0-V3 | 270 | 23 | 2 | 0 | 4 |
| ideal / E1-V0 | 272 | 25 | 0 | 0 | 2 |
| ideal / E1-V1 | 270 | 14 | 2 | 0 | 4 |
| ideal / E1-V2 | 270 | 14 | 2 | 0 | 4 |
| ideal / E1-V3 | 270 | 14 | 2 | 0 | 4 |
| ideal / T3-original | 269 | 37 | 0 | 2 | 2 |
| ideal / T3-qualified-V0 | 269 | 28 | 0 | 2 | 2 |
| ideal / T3-qualified-V2 | 271 | 15 | 2 | 1 | 3 |
| RET / E0-V0 | 47 | 1 | 8 | 0 | 0 |
| RET / E0-V1 | 47 | 1 | 8 | 0 | 0 |
| RET / E0-V2 | 47 | 1 | 8 | 0 | 0 |
| RET / E0-V3 | 47 | 1 | 8 | 0 | 0 |
| RET / E1-V0 | 46 | 1 | 8 | 0 | 0 |
| RET / E1-V1 | 46 | 1 | 8 | 0 | 0 |
| RET / E1-V2 | 46 | 1 | 8 | 0 | 0 |
| RET / E1-V3 | 46 | 1 | 8 | 0 | 0 |
| RET / T3-original | 47 | 1 | 8 | 0 | 0 |
| RET / T3-qualified-V0 | 46 | 1 | 8 | 0 | 0 |
| RET / T3-qualified-V2 | 46 | 1 | 8 | 0 | 0 |

Missed birth는 직전에도 해당 reference가 있었는데 새 ID가 만들어진 수다. Ambiguous와 질량 rejection은 이 수와 분리했다.

| Historical ideal edge Δt | V0 median / same miss / other pass | V2 median / same miss / other pass |
|---|---|---|
| (0.0, 0.75] h | 0.915 / 0.0% (42) / 50.0% (2) | 0.970 / 0.0% (42) / 0.0% (2) |
| (0.75, 1.5] h | 0.835 / 0.0% (60) / 50.0% (10) | 0.970 / 20.0% (60) / 0.0% (10) |
| (1.5, 3.0] h | 0.650 / 0.0% (41) / 81.8% (22) | 0.001 / 43.9% (41) / 0.0% (22) |
| (3.0, 6.0] h | 0.555 / 0.0% (9) / 100.0% (7) | 0.000 / 22.2% (9) / 0.0% (7) |

괄호는 각 subset의 edge 수다. 이 표는 six-hour 고정 속도 extrapolation의 edge screen이며 확정 track 성공률은 아니다.

## 대상일 실자료 비교

| 날짜 | fitted / qualified / rejected | accepted / rejected mass |
|---|---|---|
| 20101212 | 95 / 91 / 4 | 190,142.4 / 0.000252 |
| 20240503 | 128 / 124 / 4 | 57,197.7 / 0.000047 |
| 20240510 | 119 / 115 / 4 | 183,317.1 / 0.000155 |

| 날짜 / 방법 | birth / continuation | ambiguous split / merge | single-observation tracks | median duration h | assigned patches | residual mass |
|---|---|---|---:|---:|---:|---:|
| 20101212 / E0-V0 | 34 / 58 | 2 / 1 | 20 | 0.00 | 4,021 | 45,062 |
| 20101212 / E0-V1 | 37 / 55 | 2 / 1 | 23 | 0.00 | 4,021 | 45,062 |
| 20101212 / E0-V2 | 34 / 59 | 2 / 0 | 19 | 0.00 | 4,106 | 42,684 |
| 20101212 / E0-V3 | 35 / 58 | 2 / 0 | 21 | 0.00 | 4,106 | 42,684 |
| 20101212 / E1-V0 | 30 / 58 | 2 / 1 | 16 | 0.00 | 3,827 | 45,062 |
| 20101212 / E1-V1 | 33 / 55 | 2 / 1 | 19 | 0.00 | 3,827 | 45,062 |
| 20101212 / E1-V2 | 30 / 59 | 2 / 0 | 15 | 0.50 | 3,912 | 42,684 |
| 20101212 / E1-V3 | 31 / 58 | 2 / 0 | 17 | 0.00 | 3,912 | 42,684 |
| 20101212 / T3-original | 30 / 61 | 2 / 2 | 19 | 0.00 | 3,975 | 45,789 |
| 20101212 / T3-qualified-V0 | 26 / 61 | 2 / 2 | 15 | 0.00 | 3,781 | 45,789 |
| 20101212 / T3-qualified-V2 | 29 / 60 | 2 / 0 | 15 | 0.25 | 3,912 | 42,684 |
| 20240503 / E0-V0 | 68 / 56 | 0 / 4 | 43 | 0.00 | 8,061 | 13,917 |
| 20240503 / E0-V1 | 70 / 54 | 0 / 4 | 45 | 0.00 | 8,061 | 13,917 |
| 20240503 / E0-V2 | 73 / 51 | 0 / 4 | 48 | 0.00 | 8,061 | 13,917 |
| 20240503 / E0-V3 | 73 / 51 | 0 / 4 | 48 | 0.00 | 8,061 | 13,917 |
| 20240503 / E1-V0 | 64 / 56 | 0 / 4 | 39 | 0.00 | 7,811 | 13,917 |
| 20240503 / E1-V1 | 66 / 54 | 0 / 4 | 41 | 0.00 | 7,811 | 13,917 |
| 20240503 / E1-V2 | 69 / 51 | 0 / 4 | 44 | 0.00 | 7,811 | 13,917 |
| 20240503 / E1-V3 | 69 / 51 | 0 / 4 | 44 | 0.00 | 7,811 | 13,917 |
| 20240503 / T3-original | 65 / 59 | 0 / 4 | 42 | 0.00 | 8,061 | 13,917 |
| 20240503 / T3-qualified-V0 | 61 / 59 | 0 / 4 | 38 | 0.00 | 7,811 | 13,917 |
| 20240503 / T3-qualified-V2 | 66 / 54 | 0 / 4 | 42 | 0.00 | 7,811 | 13,917 |
| 20240510 / E0-V0 | 43 / 74 | 0 / 2 | 26 | 0.00 | 7,391 | 30,302 |
| 20240510 / E0-V1 | 47 / 70 | 0 / 2 | 29 | 0.00 | 7,391 | 30,302 |
| 20240510 / E0-V2 | 45 / 72 | 0 / 2 | 27 | 0.00 | 7,391 | 30,302 |
| 20240510 / E0-V3 | 45 / 72 | 0 / 2 | 27 | 0.00 | 7,391 | 30,302 |
| 20240510 / E1-V0 | 39 / 74 | 0 / 2 | 22 | 0.00 | 7,065 | 30,302 |
| 20240510 / E1-V1 | 43 / 70 | 0 / 2 | 25 | 0.00 | 7,065 | 30,302 |
| 20240510 / E1-V2 | 41 / 72 | 0 / 2 | 23 | 0.00 | 7,065 | 30,302 |
| 20240510 / E1-V3 | 41 / 72 | 0 / 2 | 23 | 0.00 | 7,065 | 30,302 |
| 20240510 / T3-original | 41 / 76 | 0 / 2 | 24 | 0.00 | 7,391 | 30,302 |
| 20240510 / T3-qualified-V0 | 37 / 76 | 0 / 2 | 20 | 0.50 | 7,065 | 30,302 |
| 20240510 / T3-qualified-V2 | 40 / 72 | 0 / 3 | 23 | 0.00 | 6,922 | 32,782 |

Single-observation 및 duration은 대상일 접촉 ID의 원 전체 기간에서 계산했다. P04 assignment는 patch-frame 합계다.

| 날짜 | T3 원본 / qualified V0 / qualified V2에서 직전보다 오래된 link만으로 복원한 수 |
|---|---|
| 20101212 | 4 / 4 / 1 |
| 20240503 | 3 / 3 / 3 |
| 20240510 | 2 / 2 / 1 |

## Runtime 및 transport

| 날짜 | median / max update s | V0 / representative / forward / backward 누적 s | overlap / association / assignment 누적 s | qualification / weighted quantile median ms | archive 로드·parity s / checkpoint serialize s | peak RSS MiB |
|---|---|---|---|---|---|---:|
| 20101212 | 0.215 / 0.615 | 9.666 / 0.438 / 0.868 / 0.485 | 0.223 / 0.067 / 1.143 | 0.387 / 3.154 | 0.80 / 0.173 | 398 |
| 20240503 | 0.289 / 0.675 | 29.250 / 1.915 / 1.758 / 1.706 | 0.907 / 0.192 / 3.745 | 0.403 / 3.417 | 1.95 / 0.311 | 461 |
| 20240510 | 0.355 / 0.593 | 31.839 / 1.989 / 1.822 / 1.899 | 1.163 / 0.295 / 3.252 | 0.440 / 4.458 | 2.02 / 0.169 | 459 |

Qualification/quantiles은 기존 frame 입력을 읽어 별도로 재계측했다. Archive 로드/검증은 전체 input loading을 포함한다. V1/V2 field는 가능한 current 객체 비교에서 재사용했다. 누적 시간은 같은 full graph edge 집합에서 측정한 phase 값이며 독립적인 end-to-end speedup은 아니다.

## 연구 판단

1. **Numerical-background birth.** 고정 .1 cutoff는 이번 numerical controls 및 실제 Pair 033을 제거했다. 다른 noise/transient/stationary의 질량과는 겹침이 남았다.
2. **Weak signal.** Ideal weak 8/8개와 real Pair 047–049의 대역을 유지했다. RET-estimated 전체에서는 E1 적용 때 정답 연결 하나가 줄어, 약한 증거의 손실 가능성도 확인됐다.
3. **Accidental alignment.** 독립 ideal velocity를 보존하면 V1–V3가 V0의 false match를 거부했다. Original RET가 같은 잘못된 edge를 support한 반례가 있다.
4. **Representative velocity.** Ideal primary counts가 V2/V3와 같았으며 Pair 036과 weak band 연결에는 충분했다. Real accepted continuation은 V0보다 적은 날짜가 있어, 독립 물리 정답 없이 V1이 우수하다고 결론낼 수 없다.
5. **Pixelwise.** Ideal differential motion에서 overlap 증가가 뚜렷했다. RET-estimated differential의 score와 실자료 continuity는 개선이 일관되지 않았다.
6. **Bidirectional.** V3가 V2의 일부 edge를 추가 기각했지만 ideal 및 RET-estimated primary synthetic 집계의 false/missed count는 같았다. 2010 E1에서는 V2보다 birth 1개를 늘렸다. 추가 작업을 정당화할 precision 개선은 확인되지 않았다.
7. **T3 recovery.** Qualified V2 graph는 원하는 Pair 038을 복원했지만 전체 대상일 bridge는 원본 4/3/2 대비 1/3/1로 줄었다. 고정 historical velocity가 긴 gap에서 model drift를 줄인다는 근거는 없었다.
8. **RET velocity의 한계.** False link에서 original RET scores가 함께 높아지고, controlled differential에서 ideal과 estimated의 순위가 바뀌었다. Smeared outward support, FOV exit, missing velocity와 본래의 evidence growth/decay를 물리 acceleration 하나로 해석할 수 없다.
9. **선택.** E1-V0를 가장 단순한 baseline으로 보존하는 것이 합리적이다. V2는 differential motion control에 유용하나 production 선택에 앞서 velocity reliability가 독립 data에서 검증돼야 한다. Qualification은 observed-grid absolute scale에 의존하므로 .1을 보편 기준으로 채택하지 않았다.

## 최종 검증

- 339개 원 관측의 F0/velocity/fit alignment와 D27 T2/T3의 원 ID·owner 배열을 검증했다. 날짜별 3개, 총 **9개 causality check**가 exact였다. Independent truncation, serialized checkpoint resume, future evidence·velocity·UTC mutation에 대해 후보 scores, state counters, immutable owners와 patch scores의 동일성을 검사했다.
- 기존 회귀 100개 및 신규 포함 **106개**가 통과했다. 결과 **628개 파일**의 SHA-256과 source/input/canonical renderer hash를 확인했다.
- GIF와 PNG ZIP은 각각 12개다. 날짜별 영상마다 33/43/43개 frame, 제외된 off-date warm-up 30/95/95개, retained target QC 제외 0/0/12개를 확인했다. Pair/UTC 정렬, ZIP CRC, 원 PNG bytes가 일치했다. Causal T3 volume은 최대 6 h를 표시하고 panel당 strongest 1,800개 셀을 시각화용으로만 잘랐다.
- Protected main은 동일한 clean 상태다. D28은 로컬 변경으로 남겼고 GitHub push는 없었다.

## 재현과 WSL 열기

```bash
cd /home/aababc/stereo_cor2_ret
export PYTHONPATH="$PWD:/home/aababc/stereo_cor2_clean"
export MPLBACKEND=Agg MPLCONFIGDIR=/tmp/ret-d28-mpl OPENBLAS_NUM_THREADS=1
export NUMBA_CACHE_DIR=/tmp/ret-d28-numba
PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
RUN=repro01
OUT="experiments/ret_tracking/results/ret_d28_velocity_guided_tracking/$RUN"
"$PY" -m experiments.ret_tracking.d28_review synthetic --run-id "$RUN"
for DAY in 20101212 20240503 20240510; do
  "$PY" -m experiments.ret_tracking.run_d28_velocity --run-id "$RUN" --date "$DAY"
  "$PY" -m experiments.ret_tracking.d28_review review --run-id "$RUN" --date "$DAY"
done
"$PY" -m experiments.ret_tracking.d28_diagnostics --run-id "$RUN"
"$PY" -m pytest -q tests/test_d{22_online_evidence,23_static_ablation,24_polarity_fusion,25_causal_gaussian,26_angular,27_volume,28_velocity}.py \
 tests/test_ret_{pa_time_count,pa_time_overlap,pa_time_loss,pa_time_model,minimal_fuzzy,track_output,region_relationships,velocity_affinity,direct_fuzzy,fuzzy_connectivity,local_motion,region_connectivity}.py \
 tests/test_d{10_motion_masks,9_outward_ridges,8_evidence_volume,7_sequential_gaussian,6h_height_gaussian,6_angular_tracker,5_angular_profile_fitting}.py > "$OUT/regression.log"
"$PY" -m experiments.ret_tracking.d28_review verify --run-id "$RUN"
(cd "$OUT" && sha256sum -c --quiet artifacts.sha256)
```

```bash
OUT=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d28_velocity_guided_tracking/v01
open_wsl() { explorer.exe "$(wslpath -w "$1")"; }
open_wsl "$OUT/synthetic/mass_audit.png"
open_wsl "$OUT/synthetic/prediction_controls.png"
open_wsl "$OUT/20101212/figures/Pair036_velocity.png"
for DAY in 20101212 20240503 20240510; do
  for KIND in qualification qualified_methods velocity causal_volume; do
    open_wsl "$OUT/$DAY/animations/$KIND/tracking.gif"
    open_wsl "$OUT/$DAY/animations/$KIND/tracking.zip"
  done
  for FIG in mass_audit pa_time T3_orthogonal bidirectional_support exhaustive_only directional_disagreement; do
    open_wsl "$OUT/$DAY/figures/$FIG.png"
  done
done
```
