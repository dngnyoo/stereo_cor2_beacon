# RET-D40-I | Positive Evidence와 Joint Motion Verification의 역할 분리 연구 보고서

> **실험 식별자**: `RET-D40-I` (`ret_d40i_role_separated_motion_verification/v01`)  
> **작업 브랜치**: `experiment/ret` (`/home/aababc/stereo_cor2_ret`)  
> **보존 기준선**: `ret-d40h-verified` (`d7147ecdddd4372aeab288be8e3d034b57db279d`), protected main [`91dc8df242f4e88c6c114acc287bc9d399324477`](file:///home/aababc/stereo_cor2_clean) (변경 없음)  
> **결과 디렉토리**: [`v01/`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40i_role_separated_motion_verification/v01)

---

## 1. 핵심 결론 요약 (Executive Summary)

D40-H는 정방향 시차 정렬 positive–negative joint evidence에 동일한 B2 Maximum Static 감산을 적용함으로써 local relaxation 계수 없이도 가려진 outward 가설을 복구할 수 있음을 보였으나, **최종 RET 크기로 joint polarity magnitude 자체를 사용하면서 negative RD가 약하거나 상쇄·지연되는 실제 CME 핵심부까지 약화·단편화**되는 근본적 한계를 노출했다.

D40-I는 이 한계를 해결하기 위해 **크기/공간 표현(Positive RET)**과 **추가 운동 검증(Joint Polarity Verification)**의 역할을 수학적으로 분리하고, 5가지 모드(`I0`–`I4`)와 3개 primary verifier(`PN_min_S2`, `PC_min_S2`, `PN_mean_S3sep`)를 synthetic 43개 + sequential A+B 96개(총 139개) 시나리오와 3개 관측일 339개 실데이터 프레임(`2010-12-12`, `2024-05-03`, `2024-05-10`)에서 검증하였다.

1. **Weak-Negative 민감도 해소 여부**: **조건부 해결**. Positive magnitude를 보존하는 `I4__PN_mean_S3sep` (`max(E_P, O_P * q_J)`)는 `I0`를 100% 하한으로 보장(`I4 >= I0`)하므로 D40-H와 `I3`의 bright CME 소실 문제(`target_day` 총 RET `2010-12-12 -59.2%`, `2024-05-03 -68.8%`, `2024-05-10 -75.5%` 감소)를 완전히 피한다. 반면 `I3 = O_P * q_J`는 positive magnitude를 쓰더라도 `q_J`가 곱으로 결합되어 있어 D40-H와 동일한 weak-negative 손실을 겪는다.
2. **Pair 038 상단 좌측 구조 복원 및 가우시안/트래킹**: `I4__PN_mean_S3sep`는 Pair 038 `focused_box` RET를 `209.70 -> 563.25` (`+168.6%`), `2010-12-12 target_day` 전체 `focused_box_ret`를 `8,573.63 -> 9,355.89` (`+9.1%`) 증가시켰고, Pair 038 상단 좌측 가우시안 폭을 `sigma = 6.82 -> 9.85` (`focused_box_q = 60.19 -> 346.28`)로 자연 확장하면서도 주 CME와의 결합 개수(`k = 2`)와 `track_id = 6`을 유지했다.
3. **치명적 구조적 한계 (`O_P / O_J` 증폭 함정과 `Q2` 비선택성)**:
   - `I3`와 `I4`가 사용하는 `O_P(v) * q_J(v)`는 무차원 검증 비율 `q_J = max(0, O_J - B_J) / O_J ∈ [0, 1]`을 `O_P`에 적용하지만, **`O_J`가 매우 작고 `O_P`가 큰 정지/잡음 셀에서 `(O_P / O_J) * S_J` 증폭**이 발생한다.
   - Strict AND verifier(`PN_min_S2`, `PC_min_S2`)는 합성 43시나리오에서 `max(O_P/O_J) = 35,335,524`에 달하며 복원량의 **`92.0%~93.1%`가 false RET**였다. Stage 2에서 `bounded_stat_leak` 기준 통과로 탈락했다.
   - Primary 후보 `PN_mean_S3sep`도 실데이터 최대 비율은 `32.72`(`2024-05-03`), 합성은 `176.92`로 억제되지만, 합성 복원 RET(`50,311.3`)의 **`92.8%` (`46,675.1`)가 여전히 outside-truth false RET**이며, `Q2_joint_only`에서 `true_cme_ret`는 `76.4`에 불과한 반면 false leakage(`stationary + artifact + inward`)는 `2,779.3`에 달한다.
4. **운용 채택 권고**: Joint polarity verification 단독 점수(`D40-H`, `I3`)를 primary RET로 채택하는 것은 **부적합**하다. 역할 분리형 합집합 `I4__PN_mean_S3sep`가 현 체계에서 가장 안전한 형태이나, `I4 >= I0` 제약상 **정지 구조(`stationary_ctrl_ret`)를 추가로 억제하지 못하고**(`2010-12-12 +6.8%`, `2024-05-03 +14.2%`, `2024-05-10 +1.0%`), Pair 040에서 UL `track_id` 전환(`6 -> 0`)이 발생하는 등 트래킹 연속성을 일관되게 개선하지 못한다. 따라서 D40-I는 **최종 대체 해법이 아니라, `I0`를 보존한 보조 검증(`I4`)의 유효성과 스칼라 `q_J` 곱셈의 한계(`O_P/O_J` 증폭, `Q2` 잡음 편향)를 규명한 진단 단계**로 결론짓는다.

---

## 2. 수학적 정식화 및 구현 계약

모든 계산은 D40-H의 고정 과학 계약을 그대로 승계한다 ([`d40i_roles.py`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/d40i_roles.py)).

- **입력 및 격자**: Canonical exposure-normalized signed RD, D22 symmetric preprocessing(`P = pos`, `N = neg`, `|RD|`), native `(101, 360)` polar grid, `VELOCITY = 20..2000 km/s (step 20)`, `6 h` trailing window, `3 h` exponential decay, `sqrt(N_eff)` normalization.
- **분리된 두 원천 볼륨 (시각 $t$, 격자 $(p,r)$, 속도 $v$)**:
  - **Positive 원천 (`I0` == `H0` == `G0` == `E0` == `F0`)**: $(O_P, B_P, S_P)$ 및 B2 segment-start half-static(`is_first -> c = 0.5`, 그 외 `1.0`).
  - **Joint Verifier 원천 (`PN_min_S2`, `PC_min_S2`, `PN_mean_S3sep`)**: $(O_J, B_J, S_J)$. 이때 **`q_J` 산출에는 항상 full Static (`c = 1.0`)을 강제**하여 segment-start 프레임(`is_first`)에서 인공적인 half-static motion confirmation(`q_J > 0`)이 발생하지 않도록 했다.
  - Joint verification 가용성 마스크 `joint_avail(p, r, v)`: 직전 대응 프레임 체인(`chain_ok`) 유효 및 `O_J >= 0, B_J >= 0` 일 때 `True` (`O_J == 0 -> q_J = 0.0`, 불가 셀 `J_unavail`과 구별).
- **무차원 Joint Verification Fraction**:
  $$q_J(p, r, v) = \begin{cases} \dfrac{\max(0,\, O_J(p, r, v) - B_J(p, r, v))}{O_J(p, r, v)}, & \text{if } \text{joint\_avail} \land O_J > 0 \\ 0, & \text{otherwise} \end{cases}$$
  마찬가지로 $q_P = \max(0, S_P) / O_P$로 정의하면 대수적 항등식 $O_P \max(q_P, q_J) \equiv \max(E_P, O_P q_J)$가 성립한다.
- **5가지 역할 분리 모드 (`I0`–`I4`)**:
  - **`I0` (Positive Only)**: $E_{I0} = \max_v \max(0, S_P(v))$
  - **`I1` (Joint Velocity Selection + Positive Evaluation)**: $v_J^* = \arg\max_v S_J(v)$를 선택한 뒤, **원래 $S_P(v_J^*)$의 부호가 음수이면 `I0`로 fallback**하는 운용형 `I1`과 순수 $\max(0, S_P(v_J^*))$인 진단형 `I1_strict`를 함께 평가
  - **`I2` (Independent Union)**: $E_{I2} = \max(E_{I0},\, E_J)$ (`E_J = max_v max(0, S_J)`)
  - **`I3` (Positive Magnitude $\times$ Joint Fraction)**: $E_{I3} = \max_v [O_P(v) \cdot q_J(v)]$
  - **`I4` (Positive + Joint-Verified Positive Union)**: $E_{I4} = \max_v \max\bigl(\max(0, S_P(v)),\, O_P(v) \cdot q_J(v)\bigr)$
- **Matched-Support 귀속 진단 (`_compute_matched_positive_numba`)**: Positive $(O_P, B_P)$를 joint verifier와 정확히 동일한 trailing valid/chain 시간 지지집합에서만 재평가한 $(O_{P,\text{matched}}, B_{P,\text{matched}})$를 별도 산출하여, 복원 효과가 **joint polarity coupling** 때문인지 **시간 지지집합 축소에 따른 $B_P$ 감소** 때문인지 정량 분리했다.

---

## 3. Stage 1: Pair 038 상세 감사 & Matched-Support 귀속

Stage 1 결과([`pair038_role_separation_audit.csv`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40i_role_separated_motion_verification/v01/pair038_role_separation_audit.csv), [`role_separation_audit.csv`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40i_role_separated_motion_verification/v01/role_separation_audit.csv), [`matched_support_attribution.csv`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40i_role_separated_motion_verification/v01/matched_support_attribution.csv))는 모든 수학적 불변식을 오차 `0.0`으로 확인했다.

- **수학적 불변식 및 경계 (`role_separation_audit.csv`)**:
  - `identity_max_diff = 0.0`, `i4_ge_i0_always = True`, `e_le_op_always = True` (전체 3개 verifier $\times$ 5개 모드).
  - Segment start **Pair 033 (`is_first = True`, `joint_avail_cells = 0`)**: 3개 verifier 모두 `q_j_max = 0.0`, **`I3 = 0.0`**, **`I4 = I0 = 5,129.15625`** (`full_frame`), `focused_box = 89.937`로 artificial half-static joint 확인이 완전히 차단되었다.
- **Pair 038 대표 픽셀 `(PA=51°, R=47.125 px)` (`Q2_joint_only` 셀)**:
  - 전 속도 구간에서 $S_P(v) \le 0$ 이므로 **`I0 = 0.000`, `I1 = 0.000`**이다 (`I1`은 $S_P \le 0$인 억압 셀을 복구할 수 없음).
  - 반면 **`PN_mean_S3sep`**(`v = 300 km/s`)에서 $O_P = 12.369, B_P = 13.485$ ($S_P = -1.117$)이고 $q_J = 0.332$가 산출되어 `I2 = 2.668`, **`I3 = I4 = 4.101`**로 복원된다 (`PN_min_S2` `v = 320`: `q_J = 0.466`, `I2 = 1.916`, `I3 = I4 = 5.685`).
- **Matched-Support 귀속 (`matched_support_attribution.csv`, Pair 038)**:

| ROI (`PN_mean_S3sep`) | `I0` (full $B_P$) | `P_matched` | 지지집합 변화 효과 | D40-H Joint | `I3` (full $O_P$) | `I3` (matched $O_P$) | `I4` (full $O_P$) | `I4` (matched $O_P$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `full_frame` | 13,055.00 | 8,213.44 | -4,841.55 | 4,410.60 | 5,561.09 | 4,999.53 | 13,579.67 | 13,484.89 |
| **`focused_box`** | **209.70** | **488.37** | **+278.67** | 412.27 | 542.71 | 531.34 | **563.25** | 550.96 |
| `upper_left` | 2,722.49 | 2,485.07 | -237.42 | 1,529.29 | 2,003.27 | 1,928.48 | 3,100.71 | 3,085.52 |
| `main_cme` | 8,316.63 | 4,221.02 | -4,095.61 | 1,736.76 | 2,276.55 | 2,015.41 | 8,323.46 | 8,319.74 |
| `stationary_ctrl` | 341.17 | 293.59 | -47.58 | 248.01 | 185.48 | 133.36 | 420.30 | 378.16 |

  - **핵심 해석**: Pair 038 `focused_box`에서는 joint와 동일한 시간 지지집합만 써도(positive 단독 `P_matched`) $B_P$가 `13.485 -> 8.589`로 감소해(`v=300`) RET가 `209.70 -> 488.37` (`+278.67`)로 크게 뛴다. 즉 Pair 038 `focused_box` 복원의 상당 부분은 **joint-polarity 고유의 물리 결합만이 아니라 matched support 축소에 의한 $B_P$ 완화**도 함께 기여했다. 동시에 `I4` full `O_P` (`563.25`)와 matched `O_P` (`550.96`) 차이는 `12.29`(`full_frame` 차이 `94.78`)로 작아 `O_P` 불일치 자체의 왜곡은 `PN_mean_S3sep`에서 경미하다(`PN_min_S2`: `full_frame` 차이 `235.81`, `PC_min_S2`: `436.01`).

- **Pair 038 ROI별 `I0`–`I4` (`PN_mean_S3sep`)**: `I1`은 `full_frame = 9,481.84`, `main_cme = 5,696.17`, `focused_box = 151.43`으로 `I0` 대비 크게 하락했고, `I3`는 `main_cme`를 `8,316.63 -> 2,276.55`(`-72.6%`)로 잃었으나 `I4`는 `main_cme = 8,323.46`, `focused_box = 563.25`, `upper_left = 3,100.71`을 모두 유지·복원했다 (`stationary_ctrl`은 `341.17 -> 420.30`, `+23.2%`).

관련 시각화: [Viz A (분리된 Positive/Joint 및 $q_J$)](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40i_role_separated_motion_verification/v01/20101212/figures/viz_a_separate_pos_and_joint.png), [Viz B ($I_0$–$I_4$ 비교)](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40i_role_separated_motion_verification/v01/20101212/figures/viz_b_role_separated_i0_to_i4.png), [Viz C (4-Quadrant 지도)](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40i_role_separated_motion_verification/v01/20101212/figures/viz_c_four_quadrant_maps.png), [Viz D (속도 선택 비교)](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40i_role_separated_motion_verification/v01/20101212/figures/viz_d_velocity_comparison.png), [Viz E (증폭 감사)](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40i_role_separated_motion_verification/v01/20101212/figures/viz_e_amplification_audit.png)

---

## 4. Stage 2: 43개 합성 제어·적대적 시나리오 및 96개 순차 CME A+B 스윕

### 4.1 43개 핵심·적대적·역할분리 제어 시나리오

전체 후보 순위 및 선정([`candidate_selection.csv`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40i_role_separated_motion_verification/v01/candidate_selection.csv)), 시나리오군별 요약([`synthetic_summary.csv`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40i_role_separated_motion_verification/v01/synthetic_summary.csv)), per-scenario 상세([`synthetic_per_scenario.csv`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40i_role_separated_motion_verification/v01/synthetic/synthetic_per_scenario.csv)):

1. **D40-I 역할 제어 시나리오 (`i_ctrl_01`–`i_ctrl_13`) 핵심 수치**:

| 시나리오 (검증 항목) | `I0` | `D40H PN_min_S2` | `D40H PN_mean_S3sep` | `I1 PN_mean_S3sep` | `I3 PN_mean_S3sep` | `I4 PN_mean_S3sep` | `I4 PN_min_S2` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`i_ctrl_01` (`strong_pos_weak_neg`, true_cme)** | 53,451.2 | 14,706.8 | 26,901.8 | 52,750.0 | 43,331.7 | **53,451.2** | 53,451.2 |
| **`i_ctrl_02` (`temp_zero_neg`, true_cme)** | 42,062.6 | 23,695.9 | 28,144.9 | 41,644.3 | 34,162.8 | **42,062.8** | 42,146.4 |
| **`i_ctrl_03` (`later_cme_cancels_neg`, true_cme)** | 55,382.2 | 35,787.3 | 38,327.9 | 52,695.8 | 43,382.3 | **55,849.1** | 56,394.2 |
| **`i_ctrl_10` (`broad_slow_cme`, true_cme)** | 58,674.0 | 14,840.1 | 8,200.1 | 32,696.2 | 7,256.1 | **58,927.4** | 65,349.6 |
| **`i_ctrl_04` (`weak_stat_pos+strong_neg`, stat_leak)** | 206.6 | 0.0 | 0.0 | 206.6 | 0.0 | 206.6 | 208.4 |
| **`i_ctrl_05` (`strong_stat_pos+weak_joint`, stat_leak)** | 2,624.6 | 211.0 | 64.1 | 2,600.9 | 66.6 | 2,662.7 | **3,629.2** |
| **`i_ctrl_06` (`hist_joint_no_cur_pos`, stat_leak)** | 31,695.3 | 19,041.6 | 25,160.3 | 28,615.6 | 24,736.4 | 31,805.8 | 32,037.9 |
| **`i_ctrl_07` (`art_1frame_bright`, art_leak)** | 42.1 | 28.3 | 23.0 | 26.9 | 31.3 | 45.4 | **279.3 (I3)/284.1** |
| **`i_ctrl_09` (`shared_obs_noise`, stat_leak)** | 49,210.8 | 27,930.4 | 23,385.8 | 33,689.8 | 23,486.3 | 53,451.6 | 61,621.4 |

   - `i_ctrl_01`–`03`, `i_ctrl_10`–`13`에서 D40-H는 `true_cme_ret`의 `30%~86%`를 상실(`i_ctrl_10`: `58,674 -> 8,200`)했으나 `I4__PN_mean_S3sep`는 `I0` 이상(`53.5k / 42.1k / 55.8k / 58.9k`)을 100% 방어했다.
   - 반면 **`i_ctrl_05`**(`amp_ctrl05` trap)에서 `I4__PN_min_S2` (`3,629.2`, `I0` 대비 `+38.3%`)와 `I3__PN_min_S2` (`1,037.4` vs `D40H 211.0`)가 급증하여 `PN_min_S2`/`PC_min_S2` 계열의 `I3/I4`는 모두 Stage 3 후보에서 탈락했다. `I4__PN_mean_S3sep` (`2,662.7`, `I0 2,624.6`)와 `I3__PN_mean_S3sep` (`66.6`), `I1__PN_mean_S3sep` (`2,600.9`) 3개만 Stage 3에 진출했다.
2. **합성 증폭 감사 (`joint_amplification_audit.csv`)**:
   - `PN_min_S2`: 복원 `4,881,353`셀, `max(O_P/O_J) = 35,335,524`, `mean = 15,470.9`, 복원 RET `244,937.9` 중 **false = `225,291.1` (`92.0%`)** (`weak_oj_lt_0p5`에서 `109,709.3` 중 `108,112.0`).
   - `PC_min_S2`: 복원 `5,872,626`셀, `max(O_P/O_J) = 35,335,524`, `mean = 17,108.1`, 복원 RET `290,815.8` 중 **false = `270,656.2` (`93.1%`)**.
   - `PN_mean_S3sep`: `max(O_P/O_J) = 176.92`, `mean = 0.748`로 비율은 안정적이나 복원 RET `50,311.3` 중 **false = `46,675.1` (`92.8%`)** (`weak_oj_lt_0p5` `3,697.2` 전량 false).
3. **합성 4-Quadrant 감사 (`hypothesis_quadrant_audit.csv`, 43시나리오 합계)**:
   - `PN_mean_S3sep`: `Q1_both` (`true_cme = 957,902.7`, `stat = 110,451.3`), **`Q2_joint_only` (`true_cme = 76.4`, `stat = 2,759.1`, `art = 8.5`, `inward = 11.7`, 총 `I4_ret = 12,380.2`)**, `Q4_pos_only` (`true_cme = 65,599.4`, `stat = 17,695.6`). 즉 합성 기준 `Q2`는 진짜 CME보다 거짓 누출(`stationary + inward + artifact + radial smear`)을 압도적으로 많이 잡는다.
4. **속도 선택 오차 (`velocity_selection_audit.csv`, 합성 평균 `v_err_abs`)**:
   - `PN_mean_S3sep`: `I0 = 60.23 km/s`, `I1 = 64.48 km/s` (`I1_strict = 30.11 km/s`), `I3 = 22.88 km/s`, `I4 = 58.77 km/s`. Joint velocity는 `I3`나 `I1_strict`에서 정밀도를 높이지만, 실제 `S_P(v_J)`가 0 이하로 떨어지는 픽셀을 fallback하는 운용형 `I1`에서는 오히려 속도 오차가 악화(`64.5~68.4 km/s`)되었다.

### 4.2 96개 순차 CME A+B 스윕 (`80 end_to_end_RD` vs `16 idealized_positive`)

D40-E와 동일한 `(6.0 px, 0.35)` 트랙 매처로 재집계한 [`conditional_event_separation.csv`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40i_role_separated_motion_verification/v01/conditional_event_separation.csv) 요약 (참고: `D40E__E0`와 `I0`는 전 96개 시나리오 모든 수치 완전 일치):

| 입력군 (수) | Estimator | `cme_a_ret` | `cme_b_ret` | `a_det` | `b_det` | `both_det` | `uncond_merge` | `cond_merge` (`both_n`) | `wrong_tracks` | `id_sw` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`end_to_end_RD` (80)** | `I0` (`== D40E__E0`) | 32,605.8 | 23,119.9 | 0.900 | 0.513 | 0.413 | 0.338 | 0.818 (33) | 0.350 | 0.250 |
|  | `D40E__E3` | 39,368.4 | 25,576.1 | 0.950 | 0.588 | 0.538 | 0.500 | 0.930 (43) | 0.363 | 0.263 |
|  | `D40H__PN_mean_S3sep` | 22,599.4 | 17,365.5 | 0.800 | 0.525 | 0.325 | 0.238 | 0.731 (26) | 0.250 | 0.225 |
|  | `D40H__PN_min_S2` | 20,939.3 | 16,147.6 | 0.775 | 0.538 | 0.313 | 0.250 | 0.800 (25) | **0.088** | 0.225 |
|  | `I1__PN_mean_S3sep` | 30,897.0 | 21,976.7 | 0.900 | 0.538 | 0.438 | 0.388 | 0.886 (35) | 0.213 | 0.313 |
|  | `I3__PN_mean_S3sep` | 25,833.5 | 19,370.8 | 0.813 | 0.513 | 0.325 | 0.250 | 0.769 (26) | 0.213 | 0.225 |
|  | **`I4__PN_mean_S3sep`** | **33,184.1** | **23,239.4** | **0.913** | 0.513 | 0.425 | 0.350 | **0.824 (34)** | 0.363 | 0.250 |
| **`idealized_pos` (16)** | `I0` (`== D40E__E0`) | 11,702.6 | 20,218.0 | 0.875 | 0.563 | 0.438 | 0.250 | 0.571 (7) | 0.000 | 0.250 |
|  | `D40H__PN_min_S2 / PC_min_S2` | **0.0** | **0.0** | 0.000 | 0.000 | 0.000 | 0.000 | - (0) | 0.000 | 0.000 |
|  | `D40H__PN_mean_S3sep` | 4,951.3 | 8,585.8 | 0.750 | 0.500 | 0.250 | 0.125 | 0.500 (4) | 0.000 | 0.000 |
|  | `I3__PN_mean_S3sep` | 10,116.6 | 17,735.1 | 0.750 | 0.500 | 0.250 | 0.125 | 0.500 (4) | 0.000 | 0.000 |
|  | **`I4__PN_mean_S3sep`** | **12,139.4** | **20,280.5** | 0.875 | 0.500 | 0.375 | 0.375 | 1.000 (6) | 0.000 | 0.313 |

- **`idealized_positive` (negative 0인 순수 양신호)**에서 `D40H__PN_min_S2`/`PC_min_S2`는 `0.0`으로 완전 붕괴하고 `D40H__PN_mean_S3sep`는 `4,951.3`으로 절반 이상 깎이지만, **`I4__PN_mean_S3sep`는 `12,139.4`로 `I0`를 완전 보존**한다.
- **`80 end_to_end_RD`**에서 `I3__PN_mean_S3sep`는 `conditional_ab_merge_rate = 0.769`로 낮으나 `a_det = 0.813`로 CME A 탐지 자체가 떨어지고, `I4__PN_mean_S3sep`는 `cme_a_ret`와 `a_det`(`0.913`)를 약간 회복하되 `cond_merge = 0.824`로 `I0` (`0.818`) 대비 분리 개선은 없었다. (D40-H 보고서의 `wrong_tracks=0.000` vs E0 `0.400` 차이는 매처 허용오차 `(8.0px, 0.30)` vs `(6.0px, 0.35)` 차이였음이 통일 재실행으로 재확인됨.)

---

## 5. Stage 3: 3일 실데이터 (339프레임) 비교 및 가우시안·트래킹 감사

[`real_data_metrics.csv`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40i_role_separated_motion_verification/v01/real_data_metrics.csv)와 [`gaussian_comparison.csv`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40i_role_separated_motion_verification/v01/gaussian_comparison.csv)의 `target_day` (`2010-12-12`: 33프레임, `2024-05-03`: 43프레임, `2024-05-10`: `EVALUATION` 43프레임 중 QC `accepted=True` 31프레임, 전일 합계 valid 327프레임) 핵심 비교는 다음과 같다:

| 관측일 (`target_day`) | Mode | `total_ret` | `single_sample_ret` (`frac`) | `stationary_ctrl_ret` | `mean_k` | `mean_sigma` | `confirmed` (`cont/birth`) | `focused_box_ret` / `main_cme_ret` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`2010-12-12` (33f)** | `I0` | 233,252.1 | 10,919.1 (`4.68%`) | 32,094.4 | 2.18 | 14.90 | 8 (`2.00`) | 8,573.6 / 86,674.6 |
|  | `I3__PN_mean_S3sep` | **95,206.8** | 1,270.9 (`1.33%`) | 11,065.9 | 1.85 | 12.98 | 9 (`1.67`) | 6,769.7 / **22,283.6 (-74.3%)** |
|  | `I1__PN_mean_S3sep` | 176,690.5 | 10,919.1 (`6.18%`) | 24,156.6 | 2.27 | 14.02 | 13 (`1.15`) | 7,011.6 / 60,542.3 |
|  | **`I4__PN_mean_S3sep`** | **242,283.3** | 12,190.0 (`5.03%`) | **34,277.6 (+6.8%)** | 2.03 | 15.15 | 9 (`1.75`) | **9,355.9 (+9.1%)** / **87,869.3** |
|  | `D40H_PN_mean_S3sep` | 95,579.0 | 0.0 (`0.00%`) | 10,573.4 | 1.61 | 15.53 | 6 (`3.17`) | 7,850.1 / 19,483.6 |
| **`2024-05-03` (43f)** | `I0` | 72,092.9 | 2,039.6 (`2.83%`) | 3,181.1 | 1.23 | 14.66 | 9 (`0.89`) | - |
|  | `I3__PN_mean_S3sep` | **22,520.6** | 1,200.2 (`5.33%`) | 1,494.6 | 0.67 | 13.45 | 5 (`0.80`) | - |
|  | `I1__PN_mean_S3sep` | 57,303.5 | 2,039.6 (`3.56%`) | 2,186.6 | 1.16 | 14.49 | 8 (`1.88`) | - |
|  | **`I4__PN_mean_S3sep`** | **78,707.4** | 3,239.8 (`4.12%`) | **3,634.2 (+14.2%)** | 1.47 | 13.43 | 9 (`1.22`) | - |
|  | `D40H_PN_mean_S3sep` | 20,015.0 | 0.0 (`0.00%`) | 1,595.0 | 0.63 | 9.99 | 4 (`1.25`) | - |
| **`2024-05-10` (31f)** | `I0` | 217,512.3 | 6,789.7 (`3.12%`) | 59,298.7 | 2.45 | 13.54 | 11 (`2.73`) | - |
|  | `I3__PN_mean_S3sep` | **53,342.0** | 1,629.1 (`3.05%`) | 9,987.9 | 1.81 | 13.63 | 10 (`1.60`) | - |
|  | `I1__PN_mean_S3sep` | 149,978.5 | 6,789.7 (`4.53%`) | 36,810.8 | 2.35 | 13.32 | 16 (`1.06`) | - |
|  | **`I4__PN_mean_S3sep`** | **226,934.9** | 8,418.8 (`3.71%`) | **59,910.9 (+1.0%)** | 2.35 | 14.54 | 11 (`2.45`) | - |
|  | `D40H_PN_mean_S3sep` | 56,430.2 | 0.0 (`0.00%`) | 10,352.8 | 1.90 | 13.72 | 8 (`2.63`) | - |

### Pair 038–041 가우시안 피팅 & 트래킹 상세 (`gaussian_comparison.csv`, [`pair038_gaussians_and_tracks.png`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40i_role_separated_motion_verification/v01/20101212/figures/pair038_gaussians_and_tracks.png))

- **`I0`**: Pairs 038–041에서 `k = 2, 2, 3, 2`. 상단 좌측(`slot 1`)은 Pair 038 `cpa = 33.36°, sigma = 6.82°, owned_q = 1,260.5, focused_box_q = 60.19, track_id = 6` -> Pair 039 `sigma = 10.23°` (`track_id = 6`) -> Pair 040 `sigma = 13.94°` (`track_id = 6`) -> Pair 041 `sigma = 14.53°` (`track_id = 6`).
- **`I4__PN_mean_S3sep`**: Pairs 038–041에서 `k = 2, 2, 2, 2`로 **비단편화 유지**. Pair 038 상단 좌측은 `cpa = 36.20°, sigma = 9.85°` (**`+44.4%` 자연 확장**), `owned_q = 1,597.0, focused_box_q = 346.28` (**`5.75배` 회복**), `track_id = 6` -> Pair 039 `sigma = 10.81°, track_id = 6`. 그러나 Pair 040에서 `cpa = 40.54°, sigma = 13.90°` 성분이 주 CME 대신 `track_id = 0`으로 흡수되어 `ul_unique_confirmed_tids_33_45 = 4.0` (`I0: 3.0`, `ul_pairs_covered_33_45 = 13.0` 동일)으로 트랙 ID 일관성은 완전히 안정화되지 않았다.
- **`I3__PN_mean_S3sep`**: Pairs 038–041에서 `k = 5, 3, 4, 4`로 **과분할**. Pair 038 상단 좌측도 `34.55° (sigma=6.50)`과 `54.78° (sigma=4.76)`으로 쪼개지고 주 CME 중심부가 소실된다(`track_id = 3, 0, 5, 4`).
- **`I1__PN_mean_S3sep`**: Pairs 038–041에서 `k = 3, 4, 4, 3`. Viz B에서 보듯 주 CME 내부에 `S_P(v_J) <= 0`로 인한 검정 dropouts(인공 절단)이 발생해 `ul_unique_confirmed_tids_33_45 = 4.0`, `confirmed = 13` (`2010-12-12`), `16` (`2024-05-10`)으로 파편 트랙이 증가한다.

### 실데이터 4-Quadrant & 증폭 감사 (`hypothesis_quadrant_audit.csv`, `joint_amplification_audit.csv`)

- **실데이터 4-Quadrant (`PN_mean_S3sep`, 전 valid 프레임 합계)**:
  - `2010-12-12`: `Q1_both` `i0=213,224 -> i4=224,054` (`stat=42,368`), `Q2_joint_only` `i4=4,726.9` (`stat=1,451.5`, `30.7%`; `focused_box=190.9`), `Q4_pos_only` `82,038.5` (`stat=19,123.9`), `J_unavail` `36,546.5`.
  - `2024-05-03`: `Q1_both` `i0=154,738 -> i4=164,057` (`stat=51,904`), `Q2_joint_only` `i4=4,983.0` (`stat=532.3`), `Q4_pos_only` `71,885.0`.
  - `2024-05-10`: `Q1_both` `i0=364,401 -> i4=379,871` (`stat=71,526`), `Q2_joint_only` `i4=6,120.9` (`stat=538.0`), `Q4_pos_only` `139,285.1`.
  - **핵심**: 실데이터에서 **`Q4_pos_only` (`S_P > 0, S_J <= 0`)가 전체 `I0`의 `26.9%~31.3%`**를 차지하므로 `I3`/D40-H는 이 거대한 정방향 CME 영역을 버린다. 반면 `I4`의 신규 순수 `Q2` 복원은 `1.1%~2.2%` 소폭이며(`Q1` 내 $O_P q_J > S_P$ 보강이 더 큼), `2010-12-12`의 경우 `Q2` 복원량의 `30.7%`가 `stationary_ctrl`에 속한다.
- **실데이터 증폭 (`PN_mean_S3sep`, `all_restored` 누적)**:
  - `2010-12-12`: `max(O_P/O_J) = 14.24`, `mean = 0.909`, 총 복원 `15,557.0` 중 `stat_ctrl = 4,289.8` (`27.6%`), `weak_oj_lt_0p5` 복원 `3,436.0` 중 `stat_ctrl = 1,626.1` (`47.3%`).
  - `2024-05-03`: `max = 32.72`, `mean = 0.970`, 총 복원 `14,301.0` 중 `stat_ctrl = 2,076.1` (`14.5%`).
  - `2024-05-10`: `max = 22.64`, `mean = 0.933`, 총 복원 `21,589.7` 중 `stat_ctrl = 1,863.0` (`8.6%`).

---

## 6. 17개 결론 질문에 대한 직접 답변 (Section 27 체크리스트)

1. **`I3`/`I4`가 D40-H의 weak-negative 감도를 피하는가?** `I4`는 `max(E_P, O_P*q_J) >= E_P`로 완벽히 회피한다(`i_ctrl_01..03` 및 3개 관측일 모두 `I0` 손실 0%). 반면 `I3 = O_P * q_J`는 `q_J`가 0으로 수렴할 때 여전히 positive CME를 소실(`2010-12-12 main_cme -74.3%`, `2024-05-03 -68.8%`, `2024-05-10 -75.5%`)하므로 **피하지 못한다**.
2. **`I1` (Joint `v` 선택 + Positive 평가)은 어떤 거동을 보이는가?** Pair 038 `(51, 47.125)`처럼 전 속도 $S_P \le 0$인 억압 셀을 전혀 복구하지 못하고(`I1 = 0`), $v_J^*$에서 $S_P$가 음수인 셀이 `I0` fallback과 충돌해 **주 CME 내부 dropouts, 가우시안/트랙 과분할(`confirmed 13/16`), 합성 속도 오차 악화(`64.5 km/s`)**를 유발한다.
3. **`O_P * q_J`가 실제 물리량 크기를 과대증폭하는가?** **그렇다.** `O_J`가 작고 `O_P`가 큰 셀에서 $(O_P/O_J)\cdot S_J$ 증폭이 발생하며, `PN_min_S2`/`PC_min_S2`는 `max(O_P/O_J) = 3.53e7`, false 복원 `92%~93%`로 폭주한다. `PN_mean_S3sep`도 `176.9`배(합성)/`32.7`배(실데이터)와 합성 false 복원 `92.8%`, `2010-12-12` `weak_oj_lt_0p5` `47.3%` stationary 누출을 보인다.
4. **Matched-support 귀속에서 Joint Coupling vs Static Support 변화의 비중은?** Pair 038 `focused_box`에서 support만 `joint`와 맞춘 `P_matched`가 `209.70 -> 488.37` (`+278.67`)를 설명하고 `I4`(`563.25`)와의 추가 차이는 `74.88`이다. 즉 **시간 지지집합 축소에 따른 $B_P$ 감소가 1차 기여자**이며, `PN_mean_S3sep`에서 full `O_P` vs matched `O_P` 차이는 `12.29` (`full_frame 94.78`)로 작다.
5. **Pair 038 `PA 40–60°, R 40–60`이 긍정적·안정적으로 복원되는가?** `I4__PN_mean_S3sep`는 `focused_box_ret` `209.70 -> 563.25` (`target_day` `8,573.6 -> 9,355.9`), 상단 좌측 `sigma` `6.82 -> 9.85`로 안정적으로 복원한다. 단 `I1`은 복원 실패, `I3`는 `main_cme` 희생 대가가 크다.
6. **`I3`와 `I4` 중 어느 쪽이 전체 CME 형태·PA Sum·가우시안 피팅·트래킹 연속성을 더 잘 보존하는가?** **`I4__PN_mean_S3sep`**이 압도적으로 우수하다(`I0`의 주 CME 형태와 `k=2` 비단편화를 보존하면서 상단 좌측 폭을 확장). `I3`는 3일 모두 주 CME·PA Sum을 `59%~76%` 축소시키고 `k=5`로 분할시킨다.
7. **2010-12-12 상단 좌측 트랙이 `I3` 또는 `I4` 하에서 Pair 039 이후를 지나 안정적으로 지속되는가?** 둘 다 `ul_pairs_covered_33_45 = 13.0`(`I3: 11.0`, `I0: 13.0`)으로 `I0`를 넘지 못했고, `I4`는 Pair 040에서 상단 좌측 가우시안이 `track_id 6 -> 0`으로 합류·전환되어 `ul_unique_confirmed_tids_33_45 = 4.0`(`I0: 3.0`)이 되었다. 트래킹 연속성 근본 해결에는 이르지 못했다.
8. **96개 순차 CME A+B (`80 RD` vs `16 idealized_pos`)에서 분리 개선 여부**: `I4__PN_mean_S3sep`는 `80 RD`에서 `cme_a_ret` (`33,184` vs `32,606`), `a_det` (`0.913` vs `0.900`) 소폭 상승 외에 `cond_merge = 0.824` (`I0: 0.818`)로 **분리 개선이 없고**, `I3`는 `cond_merge = 0.769`이나 `a_det` 하락(`0.813`)을 동반한다. `16 idealized_pos`에서 `I4`는 `12,139`로 `I0` (`11,703`)를 완전 방어(`D40H PN_min_S2`: `0.0`).
9. **3개 Verifier(`PN_min_S2`, `PC_min_S2`, `PN_mean_S3sep`)의 역할 분리 안정성 비교**: `PN_min_S2`와 `PC_min_S2`는 `O_J -> 0` 부근 증폭(`3.53e7`, `i_ctrl_05` 폭발)으로 **역할 분리에서 불합격**이며, 평균 분모 + 엄밀 기저선 `S3sep`를 쓰는 **`PN_mean_S3sep`만이 유일하게 bounded amplification을 만족**했다.
10. **Strict Joint Verification vs `I4` Union 정지·단일프레임 누출 제어**: `I3`/D40-H는 `stationary_ctrl`을 크게 줄이지만(`-66%~-83%`) 정상 CME도 함께 깎는다. `I4 >= I0`는 구조적으로 `I0`의 정지/단일프레임 누출을 줄이지 못하고 오히려 `PN_mean_S3sep` 기준 `2010-12-12 +6.8%`, `2024-05-03 +14.2%`, `2024-05-10 +1.0%` 증가시킨다.
11. **Single-sample fraction (`Is_first` 제외한 진성 단일프레임 및 segment-start 기여)**: `target_day` `single_sample_frac`는 `I0` (`4.68% / 2.83% / 3.12%`), `I4` (`5.03% / 4.12% / 3.71%`), `I3` (`1.33% / 5.33% / 3.05%`)로 `I3`조차 `O_P`의 `N_valid=1` 기여 때문에 D40-H (`0.00%`)처럼 단일프레임 누출이 `0`이 되지 않는다(`2024-05-03 1,200.2`).
12. **Segment-start (`is_first`)에 `c=1.0` 강제가 유효했는가?** **완벽히 유효했다.** Pair 033에서 `q_j_max = 0.0`, `I3 = 0.0`, `I4 = I0`이 확인되어 시작 프레임에서 `c=0.5` 기반 허위 joint confirmation을 원천 차단했다.
13. **3개 관측일(`2010-12-12`, `2024-05-03`, `2024-05-10`) 일관성 및 `I0 == E0/F0/G0/H0` 일치 여부**: 339프레임 전수 parity 검사에서 `E0, G0, H0` 대비 오차 **`0.0`**, `F0` 대비 `max <= 1.42e-14`, `108`개 causality 검사 100% 통과. cross-date 패턴도 `I3` 대규모 손실(`-59%~-76%`), `I1` 분할(`confirmed` 최다), `I4` 보수적 증가(`+3.9%~+9.2%`)로 3일 모두 동일하다([`cross_date_stage3_summary.png`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40i_role_separated_motion_verification/v01/20101212/figures/cross_date_stage3_summary.png)).
14. **4-Quadrant(`Q1`–`Q4`) 분해가 실제 CME vs 누출을 가르는가?** **`Q4` (`S_P > 0, S_J <= 0`) 보존이 필수적**임은 입증(`I0`의 ~30%)되었으나, **`Q2` (`S_P <= 0, S_J > 0`)는 합성(`true 76.4` vs `false 2,779.3`)과 실데이터(`2010-12-12 stat 30.7%`) 모두 비특이적 누출 비율이 높아 스칼라 필터로 불충분**하다.
15. **물리적 장점이 복잡성 없이 실현되었는가?** 역할 분리 공식 자체는 학습 파라미터 없이 `I0..I4` 대수로 단순하고 `I4`는 Pair 038 복원을 달성했으나, `q_J`의 `O_P/O_J` 스케일 결합 문제와 `I4 >= I0`의 비억제 성질이라는 구조적 트레이드오프가 확인되었다.
16. **Joint Polarity Verification을 최종 주 RET 점수로 채택해야 하는가?** **아니오.** 단독 점수(`D40-H`, `I3`)는 주 CME 소실이 치명적이고, 합집합 `I4__PN_mean_S3sep`조차 정지 억제 개선 및 트랙 ID 안정화가 제한적이며 소폭의 증폭 누출을 동반한다.
17. **정지 억제·단순성·일관성 개선을 위해 무엇을 더 조사해야 하는가?** (a) 시간 지지집합 일치(`P_matched`) 자체가 Pair 038을 `+278.67` 복원했으므로, `q_J` 곱셈 증폭 대신 **궤적/가설 단위 유효 지지 조건 및 정지 가설 구조 개선**, 또는 (b) 픽셀 스칼라 `O_P * q_J`가 아닌 **이벤트/트랙 단계(후단) 검증 신호**로서의 joint verification 활용이 다음 연구 과제로 자연스럽게 도출된다(본 실험에서는 D41 설계를 포함하지 않음).

---

## 7. 검증·재현성·산출물 목록

- **코드 및 테스트 파일**:
  - [`d40i_roles.py`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/d40i_roles.py), [`d40i_stage1.py`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/d40i_stage1.py), [`d40i_synthetic.py`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/d40i_synthetic.py), [`d40i_pipeline.py`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/d40i_pipeline.py), [`d40i_figures.py`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/d40i_figures.py), [`d40i_verify.py`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/d40i_verify.py), [`test_d40i_role_separated_motion_verification.py`](file:///home/aababc/stereo_cor2_ret/tests/test_d40i_role_separated_motion_verification.py)
- **무결성 및 테스트 결과**:
  - `d40i_verify.py`: `[verify] parity=339, causality=108, exports=24, source=7, artifacts=964` (`verified_exports.csv` 전 24개 애니메이션/GIF/ZIP/contact sheet `exact=True`)
  - SHA-256 검증: [`source.sha256`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40i_role_separated_motion_verification/v01/source.sha256) (7/7 OK), [`artifacts.sha256`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40i_role_separated_motion_verification/v01/artifacts.sha256) (964/964 OK)
  - 전체 회귀 테스트 (`pytest -q tests/test_d[1-9]*.py`): **`265 passed, 1 warning, 3 subtests passed in 78.47s`**
- **주요 시각화 및 애니메이션**:
  - Stage 1/3 그림: [`viz_a_separate_pos_and_joint.png`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40i_role_separated_motion_verification/v01/20101212/figures/viz_a_separate_pos_and_joint.png), [`viz_b_role_separated_i0_to_i4.png`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40i_role_separated_motion_verification/v01/20101212/figures/viz_b_role_separated_i0_to_i4.png), [`viz_c_four_quadrant_maps.png`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40i_role_separated_motion_verification/v01/20101212/figures/viz_c_four_quadrant_maps.png), [`viz_d_velocity_comparison.png`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40i_role_separated_motion_verification/v01/20101212/figures/viz_d_velocity_comparison.png), [`viz_e_amplification_audit.png`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40i_role_separated_motion_verification/v01/20101212/figures/viz_e_amplification_audit.png), [`pair038_gaussians_and_tracks.png`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40i_role_separated_motion_verification/v01/20101212/figures/pair038_gaussians_and_tracks.png), [`cross_date_stage3_summary.png`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40i_role_separated_motion_verification/v01/20101212/figures/cross_date_stage3_summary.png), [`syn_role_controls_grid.png`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40i_role_separated_motion_verification/v01/synthetic/figures/syn_role_controls_grid.png)
  - 5대 주제 실데이터 애니메이션 (`20101212` 33f, `20101212/focused_033_049` 17f, `20240503` 43f, `20240510` 43f) 및 합성 4종(`phys_01`, `i_ctrl_02`, `i_ctrl_05`, `i_ctrl_06`) 전량 export 검증 완료.
