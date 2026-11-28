# RET-D2: Continuous Evidence CME Tracking — Technical Report

## 1. Implementation Summary

RET-D2 implements causal CME-level tracking directly on the continuous 3D motion-evidence score volume $D_t(\theta, r, v)$ without reconstructing the ST1–ST3 ridge/surface/family pipeline:

- **D2-A Localization** ([`d2_continuous_localization.py`](file:///wsl.localhost/Ubuntu/home/aababc/stereo_cor2_ret/experiments/ret_tracking/d2_continuous_localization.py)): Forms $Q_t(\theta, r, v) = \max(D_t(\theta, r, v), 0)$, projects $P_r(\theta, r)$, $P_v(\theta, v)$, $P_{rv}(r, v)$, and both max-based and support-normalized integrated PA profiles. Smooths $P_r$ circularly ($\sigma_\theta = 4^\circ, \sigma_r = 1.8\text{ px}$), finds 2D local maxima above `min_peak_score = 1.5` separated by `(20°, 15 px)`, and assigns continuous Gaussian responsibilities $R_k(\theta, r)$ across all positive pixels.
- **D2-B Causal Tracker** ([`d2_continuous_tracker.py`](file:///wsl.localhost/Ubuntu/home/aababc/stereo_cor2_ret/experiments/ret_tracking/d2_continuous_tracker.py)): Predicts $\hat{r}_t = r_{t-1} + v_{t-1}\Delta t$ using physical UTC timestamps, associates candidates via Hungarian matching (`linear_sum_assignment`) on circular PA distance, Bhattacharyya PA-distribution overlap, radial residual, and velocity difference, and distinguishes `TENTATIVE`, `ACTIVE`, `PREDICTED`, and `TERMINATED` states (`max_missed_frames = 2`).
- **D2-C Fronts & Kinematics** ([`d2_front_kinematics.py`](file:///wsl.localhost/Ubuntu/home/aababc/stereo_cor2_ret/experiments/ret_tracking/d2_front_kinematics.py)): Uses canonical north-up, east-left `x = sx - r sin(PA)`, `y = sy + r cos(PA)`, extracts `r_peak`, `r_centroid`, `r_q90`, and `r_front` (90th radial quantile at supported PAs only), and computes `v_score`, observed-only `v_front_t`, and weighted linear `v_fit`.

---

## 2. Synthetic Validation (20 Cases `T01`–`T20`)

Full table: [d2_synthetic_20_cases.csv](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/d2_synthetic_20_cases.csv)

- **18/20 cases** achieved exact physical event counts (`1/1`, `2/2`, or `0/0`) with **`0.00°` CPA error** on all single-CME and same-PA dual-CME cases (`T01`–`T08`, `T10`, `T12`–`T17`) and `1.50°–1.95°` on overlapping-PA `T09`.
- **Artifacts & Streamers**: `T17` (streamer + weak CME) yielded `1/1` track (`0.00°` CPA error, `3.8 km/s` velocity error); `T18` (current-frame artifact) and `T19` (historical artifact) yielded **`0/0` tracks**.
- **Documented Failure Modes**:
  - `T11_broad_multipeak`: A `70°`-wide CME with internal modulated sub-peaks separated by `> 20°` split into **3 tracks** instead of 1.
  - `T20_disappearance`: Track persisted for **7 frames** after CME disappearance because historical evidence remained in the 6h trailing window above `1.5`.

---

## 3. Real-Data Tracking Results (`D1-E2_F0` Baseline)

Tables: [d2_track_summaries.csv](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/d2_track_summaries.csv), [d2_per_observation_tracks.csv](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/d2_per_observation_tracks.csv)

- **`20101212`**: 15 total tracks (`13` with $\ge 2$ obs). `T41` (`PA 39.3°/47.4°`) tracked for `17`/`14` obs (`6.5–8.0 h`, `v_score = 305/277 km/s`, `v_fit = 261/275 km/s`). `T40` (`PA 87°–117°`) fragmented into 3 overlapping tracks (`14–15` obs, `v_score = 264–447 km/s`, `v_fit = 215–257 km/s`).
- **`20240503`**: 17 total tracks (`17` with $\ge 2$ obs). **0 false tracks** on the `PA 110°` stationary streamer. Broad CME (`PA 225–242°`) tracked for `8–12` obs (`4.0–5.5 h`, `v_score = 393–558 km/s`, `v_fit = 242–481 km/s`).
- **`20240510`**: 46 total tracks (`41` with $\ge 2$ obs). Slow NE CME (`PA 20.1°`) tracked cleanly as Track 40 (`11` obs, `5.0 h`, `v_score = 138.2 km/s`, `v_fit = 181.5 ± 5.4 km/s`, residual `1.14 px`, `ACTIVE`).

---

## 4. Tracking Animations (`D1-E2_F0`)

- [20101212_D1-E2_F0_tracking_6panel.gif](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/20101212_D1-E2_F0_tracking_6panel.gif)
- [20240503_D1-E2_F0_tracking_6panel.gif](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/20240503_D1-E2_F0_tracking_6panel.gif)
- [20240510_D1-E2_F0_tracking_6panel.gif](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/20240510_D1-E2_F0_tracking_6panel.gif)
