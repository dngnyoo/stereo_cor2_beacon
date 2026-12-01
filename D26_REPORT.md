# RET-D26 | Online 1D PA Gaussian tracking

## 결과

Current-frame 1D fit은 2010-12-12 Pair 034에서 주 CME를 맡은 ID를 Pair 036까지 유지했고, Pair 047부터 PA 200–220°의 약한 구조를 설명했다. D25 2D online에서는 Pair 036에 새 주 ID가 생겼고 Pair 049에도 weak band의 fitted mass가 거의 없었다. 이에 비해 D26은 아주 작은 evidence에서도 ID를 만들고, persistent slot을 누적하며, 같은 PA의 두 사건을 하나의 ID로 이어 붙일 수 있었다. G3 amplitude-first의 안정성 이득도 날짜마다 달랐다.

## 보존과 입력

D25의 결과 파일 644개와 회귀 테스트 89개를 다시 검증했다. Source, config, 보고서, 결과 manifest는 commit `6f5d3654747030801b5560360529e243195bdcae`와 로컬 annotated tag `ret-d25-verified`에 보존했다. Protected main HEAD는 `91dc8df242f4e88c6c114acc287bc9d399324477`이며 canonical RD/detection renderer hashes를 확인했다.

D24 F0가 참조한 D23 S0-P archive를 사용했다. Positive signed-Z clip, 원 interpolation, 6 h history, τ=3 h, effective support, exact matched maximum static, velocity channels, D4/QC, P04 footprint와 D2-I sampling을 유지했다. F0 scoring은 재계산하지 않았다. 각 시점의 radial PA Sum을 다시 계산해 저장 projection과 정확히 비교했다. 2024-05-10 QC 제외 12개 frame은 legacy F0 history에 기여할 수 있지만 Gaussian observation과 O2 할당에서는 제외했다. 원 F0와 G0 source archive hash는 각 날짜의 `inputs.json`에 있다.

## 방법과 비교 규칙

각 관측에서 PA가 valid인 bin 집합만 fitting에 사용한다. Circular difference는 `((θ−μ+180) mod 360)−180`이다. Component는 `A exp(−0.5(d_PA/σ)²)`이고 저장 parameter 순서는 center PA, width, amplitude다. Width 1–180°, amplitude ≥0을 유지한다. `R=Σ(Y−ΣG)²/ΣY²`와 `J=R+.01K`를 현재 관측에서 비교한다. Current maximum은 L-BFGS-B/NNLS 수치 conditioning에만 쓰고 output을 원 단위로 복원한다. Measured zero는 0 loss와 zero active amplitude로 처리하고 invalid observation은 fitting에서 건너뛴다.

| 구성 | Current-frame fitting |
|---|---|
| G0 | D25 G2의 immutable online ownership과 lineage의 그대로인 참조 |
| G1 | K0부터 D21 residual peak, exact-zero embedding 및 A2. 번호는 snapshot-local |
| G2 | 기존 slot 전체를 공동 L-BFGS-B로 갱신하고 feasible 이전 해를 보존 후보에 포함. 이후 A2 |
| G3 | 기존 shape에 NNLS amplitude-only 수행. Joint angular update의 ΔR이 .01 + 1e−12를 초과하면 선택. 이후 A2 |

D21과 같은 110-iteration budget 및 angular analytic gradient를 썼다. 추가 count의 trial에서는 `J`가 1e−12를 초과해 개선될 때만 best가 바뀌고 연속 2회 동결이면 끝난다. Requested K와 active K를 분리했다. 기본 K8이며 포화 진단은 2010-12-12와 2024-05-03의 K12 재실행으로 제한했다. G3 angular-refit cost .01은 같은 K에서 비교하는 provisional heuristic이다. 전체 단계의 하나의 objective로 결합하지 않았다. Additions는 추가 Gaussian을 포함해 모든 slot을 다시 공동 최적화하므로 H0 amplitude-only 선택이 최종 shape 동결을 보장하지 않는다. R/J와 accepted stage는 `staged_objectives.csv`와 `trials.csv`에 저장했다.

기존 D25의 causal reset은 알려진 앞 cadence의 median×1.5 및 unavailable frame 뒤에 적용했다. G2/G3는 이전의 같은 slot에 같은 ID를 보존하고 새 active slot에만 증가하는 ID를 부여한다. Zero-amplitude slot은 무소유로 남기고 재활성화는 기록한다. State에 현재 profile, accepted parameter/ID, cadence history를 유지한다. 이전 PA images나 전체 segment의 endpoint를 현재 objective에 포함하지 않았다.

O2에서 `O_k=V_t G_k/max(Y_t,ΣG_j)`를 계산하고 residual competitor와 같은 4×4 P04 sampler를 사용했다. `online.npz`는 publish한 ownership, 현재 profile, slot ID, stacked reconstruction/residual을 담는다. PA–Time figure의 색은 dominant published slot을 나타내며 frame별 개별 contribution은 같은 파일의 `profiles`와 `ids`에서 확인할 수 있다. Online history에는 stage별 parameter, accepted/rejected trial, runtime과 birth가 남는다. G0 archive는 검증과 평가용으로만 읽었다.

## 2010-12-12 집중 진단

**Pair 033**에서 PA Sum mass는 **1.376×10⁻⁴**, energy는 **2.060×10⁻¹⁰**, peak amplitude는 수 µ 단위였다. 세 1D fit 모두 K2를 선택했고 G2/G3 각각 두 ID가 생성됐다. 상대 J 개선은 약 .889였다. Numerical background 크기에서 physical birth를 배제하지 못했다. **Pair 034**에서는 G2 ID 26과 G3 ID 27이 이미 만들어진 slot이었다. 두 slot의 주 Gaussian amplitude는 Pair 034→036에서 **72.8→156.8**, **69.1→159.3**, width는 **17.6→21.9°**, **19.4→22.6°**로 증가했다. 이 구간의 진폭 증가와 각폭 확장은 두 방법에서 새 slot 없이 반영됐다.

| Pair 036 | 주 ID | Outer / trailing / lower 주 ID 배정 | Outer를 나눈 ID 수 | Isolated 배정 | 전체 배정 / 미배정 |
|---|---:|---|---:|---:|---|
| G0 | 27 | 101 / 34 / 4 | 2 | 0 | 165 / 10 |
| G1 | 1 (snapshot) | 102 / 34 / 9 | 1 | 0 | 145 / 30 |
| G2 | 26 | 101 / 34 / 1 | 2 | 0 | 162 / 13 |
| G3 | 27 | 101 / 34 / 4 | 2 | 0 | 165 / 10 |

Reference 전체가 outer 102, trailing 34, lower 35, isolated 3개다. G2/G3는 Pair 034의 주 ID로 Pair 036의 outer와 trailing을 함께 설명했다. **Pairs 038–044**에서 G2 ID 26과 G3 ID 27은 유지됐으나 계속 같은 footprint를 지배하지는 않았다. 예를 들어 G2에서는 Pair 039부터 일부 outer-reference 소유자 역할이 달라졌고, G3는 Pair 037에 추가 ID 29를 만들고 후기에 주 PA 인근 두 slot을 유지했다. G3 ID 27의 angular width는 Pair 047에서 약 107°로 커졌다. Temporal envelope를 지워도 angular restructuring과 duplicate slot이 남았다.

**Pair 047**에서 G2 ID 30은 210.2°, G3 ID 32는 212.3°에 생성됐다. **Pair 049**의 weak-band 관측 mass 775.94에 대해 G1/G2/G3 fitted mass는 **754.64 / 758.44 / 763.70**이었다. G0는 거의 0이었다. G2가 Pair 049에 추가한 ID 31은 175.6°의 다른 slot이고, weak band는 앞서 생성된 ID 30이 담당했다. 이는 current-frame objective가 D25에서 약했던 구조를 각도상 표현했다는 증거다. 이 reference가 별도의 물리 CME인지 확인할 ground truth는 없다.

## Synthetic validation과 수치 규모

20개 control에 empty, near-zero background, random background, transient, fixed geometry/variable amplitude, broadening, drift, multiple peaks, weak 및 adjacent events, same-PA sequential events, disappearance/reappearance, irregular cadence, missing와 circular wrap을 포함했다. Known event supports는 평가에만 썼다. Synthetic patch는 실제 P04에 대응하는 PA sample proxy라 Gaussian tail의 배정도 발생한다.

- Fixed-geometry amplitude가 .01→100으로 바뀌어도 G2/G3는 하나의 ID를 유지했다. 동일 profiles에 1, 10⁻⁶, 10⁻¹², 10⁻¹⁸을 곱할 때 세 1D 모두 K1을 유지했고 first-birth penalized gain은 약 .99였다. 실제 0에서 K0이고 near-zero nonzero에서는 false birth가 발생했다.
- Random background에서 G2/G3가 K8까지 갔고 isolated transient에서 새 ID가 하나 생겼다. Disappearance/reappearance에서는 measured zero 동안 slot이 inactive였다가 같은 ID로 돌아왔다. Missing frame과 cadence reset 뒤에는 새 ID를 사용했다.
- Strong event 이후 weak separate event는 G2/G3에서 지정 onset 1 h 뒤 처음 배정됐다. Strong event와 동시인 weak case에서는 두 방법 모두 miss했다. 분리된 다른 PA의 second event는 0.5 h 늦었고, partially overlapping에서는 G3의 주 ID가 바뀐 사례가 있었다.
- 같은 PA에서 순차적으로 일어난 두 사건은 G2/G3 모두 K1과 같은 ID로 이어졌다. Weak/overlap/crossing 결과는 합성 timeline에 대한 진단이며 물리 event 분리 정확성을 입증하지 않는다. PA 0/360° crossing에서는 두 1D persistent 방법이 하나의 ID를 유지했다.
## 대상일 정량 비교

| 날짜/방법 | 유효 관측 | max requested / active K | ID births | Budget stop | 배정 / 검출 patch-frame | O2 residual mass | G0와 binary mask IoU |
|---|---:|---|---:|---:|---|---:|---:|
| 20101212/G0 | 33 | 8 / 7 | 8 | 2 | 3,666 / 4,697 | 56,767 | — |
| 20101212/G1 | 33 | 5 / 5 | — | 0 | 4,253 / 4,697 | 32,191 | 0.866 |
| 20101212/G2 | 33 | 8 / 8 | 16 | 12 | 4,257 / 4,697 | 33,020 | 0.857 |
| 20101212/G3 | 33 | 8 / 8 | 16 | 11 | 4,334 / 4,697 | 30,747 | 0.863 |
| 20240503/G0 | 43 | 8 / 7 | 8 | 38 | 7,100 / 10,209 | 32,684 | — |
| 20240503/G1 | 43 | 6 / 6 | — | 0 | 8,220 / 10,209 | 12,856 | 0.609 |
| 20240503/G2 | 43 | 8 / 8 | 8 | 40 | 9,265 / 10,209 | 8,789 | 0.689 |
| 20240503/G3 | 43 | 8 / 8 | 8 | 41 | 9,249 / 10,209 | 9,134 | 0.672 |
| 20240510/G0 | 31 | 8 / 8 | 13 | 17 | 6,883 / 7,960 | 42,266 | — |
| 20240510/G1 | 31 | 6 / 6 | — | 0 | 7,402 / 7,960 | 27,406 | 0.831 |
| 20240510/G2 | 31 | 8 / 8 | 13 | 19 | 7,519 / 7,960 | 25,426 | 0.845 |
| 20240510/G3 | 31 | 8 / 7 | 13 | 16 | 7,471 / 7,960 | 27,644 | 0.856 |

G1의 component 번호는 snapshot-local이다. IoU와 배정 수는 real physical truth가 없는 진단이다.

| 날짜/방법 | Median absolute PA / width change (deg) | Max absolute PA change (deg) | Shape IoU median | Zero slot-frame | Reactivations | H0 amplitude only / unrestricted |
|---|---|---:|---:|---:|---:|---|
| 20101212/G2 | 0.98 / 0.75 | 87.6 | 0.877 | 19 | 2 | 0 / 31 |
| 20101212/G3 | 0.46 / 0.36 | 79.1 | 0.950 | 13 | 3 | 14 / 17 |
| 20240503/G2 | 0.14 / 0.10 | 117.2 | 0.994 | 84 | 38 | 0 / 42 |
| 20240503/G3 | 0.44 / 0.32 | 75.6 | 0.938 | 83 | 37 | 4 / 38 |
| 20240510/G2 | 0.64 / 0.77 | 37.5 | 0.922 | 33 | 14 | 0 / 29 |
| 20240510/G3 | 0.35 / 0.34 | 77.1 | 0.982 | 47 | 11 | 7 / 22 |

Shape IoU는 amplitude를 1로 맞춘 angular profile overlap 진단이다. 알려진 물리적 ID와 비교한 지표가 아니다.

## K12 sensitivity

| 날짜/방법 | 최대 K8 → K12 | 대상일 Budget stop | K8 → K12 배정 patch-frame |
|---|---|---|---|
| 20101212/G2 | 8 → 11 | 12 → 1 | 4,257 → 4,283 |
| 20101212/G3 | 8 → 12 | 11 → 2 | 4,334 → 4,330 |
| 20240503/G2 | 8 → 12 | 40 → 37 | 9,265 → 9,458 |
| 20240503/G3 | 8 → 12 | 41 → 37 | 9,249 → 9,481 |

## 계산 비용

| 날짜/방법 | Median / max update (s) | PA Sum+profile / NNLS / angular / additions / selection 누적 s | O2 / state 누적 s | Calls | State max KiB |
|---|---|---|---|---:|---:|
| 20101212/G0 | 0.191 / 0.635 | D25 archive | D25 archive | — | — |
| 20101212/G1 | 0.056 / 0.201 | 0.02 / 0.00 / 0.00 / 4.54 / 0.00 | 0.06 / 0.01 | 614 | 8.9 |
| 20101212/G2 | 0.033 / 0.140 | 0.02 / 0.00 / 0.78 / 2.10 / 0.00 | 0.05 / 0.01 | 293 | 9.0 |
| 20101212/G3 | 0.059 / 0.179 | 0.01 / 0.01 / 0.81 / 2.92 / 0.00 | 0.05 / 0.02 | 317 | 9.0 |
| 20240503/G0 | 0.123 / 0.740 | D25 archive | D25 archive | — | — |
| 20240503/G1 | 0.051 / 0.247 | 0.03 / 0.00 / 0.00 / 9.53 / 0.01 | 0.13 / 0.03 | 1370 | 9.8 |
| 20240503/G2 | 0.022 / 0.165 | 0.03 / 0.00 / 2.54 / 0.79 / 0.00 | 0.15 / 0.04 | 200 | 10.0 |
| 20240503/G3 | 0.021 / 0.146 | 0.03 / 0.02 / 2.29 / 0.46 / 0.00 | 0.13 / 0.04 | 184 | 10.0 |
| 20240510/G0 | 0.267 / 0.716 | D25 archive | D25 archive | — | — |
| 20240510/G1 | 0.085 / 0.236 | 0.03 / 0.00 / 0.00 / 11.97 / 0.01 | 0.12 / 0.03 | 1418 | 9.8 |
| 20240510/G2 | 0.020 / 0.155 | 0.03 / 0.00 / 1.99 / 0.95 / 0.00 | 0.10 / 0.03 | 229 | 10.0 |
| 20240510/G3 | 0.023 / 0.195 | 0.03 / 0.02 / 2.31 / 1.25 / 0.00 | 0.11 / 0.03 | 241 | 10.0 |

G0는 D25 수치로 계측 부하와 추가 진단이 달라 엄밀한 paired benchmark는 아니다. D26 전체 run은 causal replay 검증을 포함하며 위 latency와 분리했다.

- 20101212 전체 run 48.4 s, RSS 283 MiB, 시각화 30.7 s / 388 MiB.
- 20240503 전체 run 77.9 s, RSS 397 MiB, 시각화 37.4 s / 509 MiB.
- 20240510 전체 run 91.1 s, RSS 393 MiB, 시각화 31.7 s / 503 MiB.

## 합성 결과 요약

| Case | G1/G2/G3 최대 K | G2/G3 새 ID | G2/G3 재활성화 |
|---|---|---|---|
| PA_broadening | 1 / 1 / 1 | 1 / 1 | 0 / 0 |
| PA_center_drift | 1 / 1 / 1 | 1 / 1 | 0 / 0 |
| internal_peaks | 1 / 1 / 1 | 1 / 1 | 0 / 0 |
| independent_different_times | 2 / 2 / 2 | 2 / 2 | 0 / 0 |
| partially_overlapping | 1 / 1 / 2 | 1 / 2 | 0 / 0 |
| sequential_same_PA | 1 / 1 / 1 | 1 / 1 | 0 / 0 |
| strong_then_weak | 2 / 2 / 2 | 2 / 2 | 0 / 0 |
| weak_during_strong | 1 / 1 / 1 | 1 / 1 | 0 / 0 |
| temporary_missing | 1 / 1 / 1 | 2 / 2 | 0 / 0 |
| irregular | 1 / 1 / 1 | 1 / 1 | 0 / 0 |
| cadence_reset | 1 / 1 / 1 | 2 / 2 | 0 / 0 |
| empty | 0 / 0 / 0 | 0 / 0 | 0 / 0 |
| numerical_background | 1 / 1 / 1 | 1 / 1 | 0 / 0 |
| random_background | 6 / 8 / 8 | 8 / 8 | 15 / 15 |
| isolated_transient | 1 / 1 / 1 | 1 / 1 | 0 / 0 |
| fixed_geometry_rising | 1 / 1 / 1 | 1 / 1 | 0 / 0 |
| declining | 1 / 1 / 1 | 1 / 1 | 0 / 0 |
| irregular_amplitude | 1 / 1 / 1 | 1 / 1 | 0 / 0 |
| disappearance_reappearance | 1 / 1 / 1 | 1 / 1 | 1 / 1 |
| PA_wrap | 1 / 1 / 1 | 1 / 1 | 0 / 0 |

## 결정

Temporal Gaussian을 제거한 G2/G3에서는 2010년 Pair 034–036의 주 ID 전환과 Pair 049의 weak-band 누락이 완화됐다. 두 방법의 median update는 날짜별 **20–59 ms**로 D25 G0의 **123–267 ms**보다 짧았다. 계측 부하, retained K 및 cap에서 수행한 trial 수도 다르므로 순수한 optimizer 속도비로 해석하지 않는다. Current-frame fit은 clean amplitude evolution을 잘 따랐으나 near-zero birth, 동일 PA의 사건 구분, 약한 동시 사건의 miss와 ID 역할 변경이 남았다.

Amplitude-first G3는 2010과 2024-05-10에서 median 각도/폭 이동이 감소했다. 2024-05-03에서는 G2보다 median 이동이 컸고 amplitude-only 선택은 대상일 42개 existing-component update 중 4개뿐이었다. G3에 일관된 identity 이득은 확인되지 않았다. K12에서도 2024-05-03의 G2/G3가 각 37개 대상일 frame에서 budget stop을 기록했다. Retained inactive slots 및 reactivation도 흔했다. 이 실험을 근거로 G2나 G3를 새 물리 event tracker 기본값으로 채택하지 않았다.

## 검증과 재현

- 세 날짜 원 **339개 관측**에서 G1/G2/G3 각각 3회 independent truncation, future mutation, checkpoint resume을 수행했다. 총 **45개** 비교가 parameter, requested/active K, accepted IDs, current ownership 및 patch scores를 포함해 정확히 일치했다. Future 테스트에서는 cutoff 뒤 evidence와 UTC를 바꾸고 마지막 미래 frame을 unavailable 처리했다. 이 검증은 frozen F0 archive를 쓰는 Gaussian/O2 단계다.
- 기존 89개와 신규 통합 **95개 회귀**를 통과했다. D26 결과 **596개 SHA-256**, source·input·canonical renderer hash, G0 복사 mask를 검증했다.
- GIF와 PNG ZIP 각 6개를 검증했다. 날짜별 각 영상 frame 수는 33/43/43이다. Export에서 날짜 밖 warm-up 30/95/95개를 제외했고 2024-05-10 target QC-excluded 12개는 남겼다. UTC·pair·ZIP 순서, CRC와 PNG 원 bytes를 확인했다.
- Protected main HEAD와 clean 상태를 확인했다. D26은 로컬 변경으로 남겼고 push는 없었다.

### 새 결과 폴더에서 재현

```bash
cd /home/aababc/stereo_cor2_ret
export PYTHONPATH="$PWD:/home/aababc/stereo_cor2_clean"
export MPLBACKEND=Agg MPLCONFIGDIR=/tmp/ret-d26-mpl OPENBLAS_NUM_THREADS=1
export NUMBA_CACHE_DIR=/tmp/ret-d26-numba
PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
RUN=repro01
OUT="experiments/ret_tracking/results/ret_d26_online_angular_gaussian/$RUN"
mkdir "$OUT"
for DAY in 20101212 20240503 20240510; do
  "$PY" -m experiments.ret_tracking.run_d26_angular --run-id "$RUN" --date "$DAY"
  "$PY" -m experiments.ret_tracking.d26_review review --run-id "$RUN" --date "$DAY"
done
for DAY in 20101212 20240503; do
  "$PY" -m experiments.ret_tracking.run_d26_angular --run-id "$RUN" --date "$DAY" --budget 12
done
"$PY" -m experiments.ret_tracking.d26_review synthetic --run-id "$RUN"
"$PY" -m pytest -q tests/test_d{22_online_evidence,23_static_ablation,24_polarity_fusion,25_causal_gaussian,26_angular}.py \
  tests/test_ret_{pa_time_count,pa_time_overlap,pa_time_loss,pa_time_model,minimal_fuzzy,track_output,region_relationships,velocity_affinity,direct_fuzzy,fuzzy_connectivity,local_motion,region_connectivity}.py \
  tests/test_d{10_motion_masks,9_outward_ridges,8_evidence_volume,7_sequential_gaussian,6h_height_gaussian,6_angular_tracker,5_angular_profile_fitting}.py \
  > "$OUT/regression.log"
"$PY" -m experiments.ret_tracking.d26_review verify --run-id "$RUN"
(cd "$OUT" && sha256sum -c --quiet artifacts.sha256)
```

### WSL에서 결과 열기

```bash
OUT=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d26_online_angular_gaussian/v01
open_wsl() { explorer.exe "$(wslpath -w "$1")"; }
open_wsl "$OUT/synthetic/identity_controls.png"
open_wsl "$OUT/20101212/figures/Pair033_angular.png"
open_wsl "$OUT/20101212/figures/Pair049_angular.png"
for DAY in 20101212 20240503 20240510; do
  for TOPIC in tracking angular; do
    open_wsl "$OUT/$DAY/animations/$TOPIC/tracking.gif"
    open_wsl "$OUT/$DAY/animations/$TOPIC/tracking.zip"
  done
  for FIG in pa_time count_and_runtime parameters; do
    open_wsl "$OUT/$DAY/figures/$FIG.png"
  done
done
```
