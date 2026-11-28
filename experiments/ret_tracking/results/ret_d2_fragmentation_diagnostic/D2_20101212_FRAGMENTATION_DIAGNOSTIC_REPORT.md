# D2 Diagnostic: Track Fragmentation Analysis on 2010-12-12 (05:00–14:00 UTC)

## 1. Executive Verdict

1. **`D1-F1_tau3h` T7 & T8 (and `D1-E2_F0` T6 & T7) are artificial angular fragmentation of a single continuous outer CME front (`T40`).**
   - At `05:54 UTC` (Pair 34), both originate at the **exact same radius** (`rep_r = 40.00` vs `39.76 px`; `r_front = 43.27` vs `43.01 px`) and **exact same velocity** (`380.0` vs `380.0 km/s`), with `pa_bhat_AB = 0.908`.
   - Across `05:54–09:54 UTC`, their radial separation remains `< 0.94 px` (`|d_r_front| <= 0.36 px`) and velocity difference `<= 20.0 km/s`.
   - **Root cause**: The continuous `T40` arc (`PA 75°–135°`) exhibits two shallow angular sub-peaks (`PA 97°` and `PA 117°` at `r = 39 px`) separated by a shallow inter-mode valley (`PA ~ 104°`, smoothed score `~5.1` vs peaks `5.4` and `6.4`). Because `|117° - 97°| = 20.0°` is **not strictly less than** `min_pa_sep_deg = 20.0°` (and `sigma_pa = 4.0°` does not smooth out a `20°` bimodal structure), `extract_cme_candidates_at_t` emits two separate candidates, and Gaussian responsibilities (`sigma_pa = 22°`) split the single CME into two persistent tracks.
2. **`D1-F1_tau3h` T9 (and `D1-E2_F0` T8) is a genuinely distinct slower inner/trailing component of the same CME.**
   - At `06:54 UTC` (Pair 36), `T9` emerges at `PA 108°, r = 43 px` (`v = 240 km/s`), separated from the outer front (`PA 89°/121°, r = 58–59 px, v = 500–520 km/s`) by `dr >= 15 px` and `dv = 260–280 km/s`.
   - Its radial separation from `T7` grows monotonically from `7.86 px` (`06:54`) to `36.94 px` (`09:54`), matching the two-component `T40` structure previously observed in ST2/ST3.
3. **`D1-E2_F0` T7 exhibits a late-stage ID switch at `12:54 UTC` (Pair 48).**
   - Under `F0`, `T7` persists until `12:54 UTC` and jumps from `CPA = 70.75°` to `38.93°` (hijacking the `T41` NE CME). Under `F1/F2`, `T7` and `T8` terminate cleanly at `10:24` / `09:54 UTC` without ID switching.

---

## 2. Exact Parameters Involved (Unmodified)

- **Localization (`extract_cme_candidates_at_t`)**: `min_peak_score = 1.5`, `smooth_pa_sigma = 4.0°`, `smooth_r_sigma = 1.8 px`, `maximum_filter(size=(7, 5))`, merge rule `|dPA| < 20.0° and |dr| < 15.0 px`, soft Gaussian responsibility `sigma_pa = 22.0°`, `sigma_r = 14.0 px`.
- **Association & Lifecycle (`D2ContinuousTracker`)**: `max_pa_dist_deg = 45.0°` (or `sim_pa >= 0.35`), `max_r_resid_px = 22.0 px`, `max_v_diff_kms = 550.0 km/s`, `max_missed_frames = 2`, termination if `r_pred > 122.5 px` or `missed_streak > 2`.

---

## 3. Output Paths & WSL Explorer Commands

```bash
# Open diagnostic directory:
explorer.exe "$(wslpath -w /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2_fragmentation_diagnostic)"

# Open synchronized 6-panel diagnostic animations (05:00-14:00 UTC):
explorer.exe "$(wslpath -w /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2_fragmentation_diagnostic/D1-F1_tau3h/D1-F1_tau3h_fragmentation_6panel.gif)"
explorer.exe "$(wslpath -w /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2_fragmentation_diagnostic/D1-E2_F0/D1-E2_F0_fragmentation_6panel.gif)"
```
