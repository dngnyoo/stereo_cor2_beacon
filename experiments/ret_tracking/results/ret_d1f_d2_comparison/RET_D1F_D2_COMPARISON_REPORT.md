# RET-D1-F & D2: Controlled Tracking Comparison Report

## 1. Controlled Comparison (`D1-E2_F0` vs `D1-F1_tau3h` vs `D1-F2_tau3h`)

Applying the exact same causal `D2ContinuousTracker` across all three dates:

| Dataset | Method | Total Tracks | Tracks $\ge 2$ obs | Key Event Behavior |
|---|---|---:|---:|---|
| `20101212` | `D1-E2_F0` | 15 | 13 | T40 (`87°–117°`) persists `7.0 h` (`05:54–13:54`), `v_fit=215–257 km/s` |
| `20101212` | `D1-F1_tau3h` | 17 | 11 | T40 terminates at `10:54` (`4.0–4.5 h`), `v_score=480–498` matches `v_fit=436–496 km/s` |
| `20101212` | `D1-F2_tau3h` | 17 | 11 | Identical to `F1` on `20101212` due to cadence-gap resets |
| `20240503` | `D1-E2_F0` | 17 | 17 | Broad CME (`225–242°`) `4.0–5.5 h`; `PA 110°` streamer = **0 tracks** |
| `20240503` | `D1-F1_tau3h` | 14 | 14 | Cleaner track count (`14` vs `17`); Broad CME `2.0–2.5 h` (`v_fit=408–723 km/s`) |
| `20240503` | `D1-F2_tau3h` | 14 | 14 | Nearly identical to `F1` |
| `20240510` | `D1-E2_F0` | 46 | 41 | Slow NE CME (`PA 20.1°`) cleanly separated (`v_score=138.2, v_fit=181.5 km/s`) |
| `20240510` | `D1-F1_tau3h` | 22 | 20 | **52% fewer tracks** (`22` vs `46`), but NE CME (`29.0°`) over-widened to `149.6°` |
| `20240510` | `D1-F2_tau3h` | 24 | 21 | Similar to `F1`; 2x score computation cost |

Direct comparison GIFs: [20101212](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/20101212_e2_vs_f1_comparison_6panel.gif), [20240503](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/20240503_e2_vs_f1_comparison_6panel.gif), [20240510](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/20240510_e2_vs_f1_comparison_6panel.gif)

---

## 2. Runtime & Memory (`d1f_d2_runtime_memory.csv`)

| Dataset | Method | Score (s) | Loc (s) | Track (s) | Anim (s) | Latency (ms/obs) | Peak RSS (MB) |
|---|---|---:|---:|---:|---:|---:|---:|
| `20101212` (63) | `D1-E2_F0` | 81.25 | 6.39 | 0.42 | 19.56 | 1397.8 | 745.22 |
| `20101212` (63) | `D1-F1_tau3h` | 76.03 | 3.63 | 0.24 | 18.46 | 1268.2 | 773.88 |
| `20101212` (63) | `D1-F2_tau3h` | 80.04 | 3.96 | 0.26 | 17.86 | 1337.4 | 776.00 |
| `20240503` (138) | `D1-E2_F0` | 284.68 | 8.40 | 0.25 | 16.86 | 2125.5 | 893.78 |
| `20240503` (138) | `D1-F1_tau3h` | 279.23 | 7.35 | 0.13 | 16.21 | 2077.5 | 908.07 |
| `20240503` (138) | `D1-F2_tau3h` | 582.37 | 7.52 | 0.13 | 17.86 | 4275.5 | 934.68 |
| `20240510` (138) | `D1-E2_F0` | 281.43 | 9.64 | 0.83 | 17.61 | 2115.2 | 934.68 |
| `20240510` (138) | `D1-F1_tau3h` | 272.04 | 8.14 | 0.37 | 15.09 | 2033.0 | 934.68 |
| `20240510` (138) | `D1-F2_tau3h` | 557.11 | 8.35 | 0.38 | 15.50 | 4100.3 | 936.36 |

---

## 3. Explicit Answers to Section 25 Questions

1. **Can D1-E2 support stable CME-level tracking?** Yes, major CMEs (`T40`, `T41`, `20240503 Broad`, `20240510 NE`) form multi-hour persistent tracks without ST1–ST3 fragmentation.
2. **Can major CMEs be followed without ridge/surface association?** Yes, via continuous 2D mode-basins and soft Gaussian responsibilities.
3. **Are multiple CMEs at different PAs tracked independently?** Yes (`T08` 2/2 tracks, `0.00°` CPA error).
4. **Can overlapping CMEs be distinguished using radial/velocity info?** Yes (`T09` and `T10` both yield 2/2 tracks).
5. **Does a broad CME produce duplicate tracks?** Smooth broad CMEs (`T03`) yield 1/1 track, but multi-peaked broad CMEs (`T11`) with peaks $> 20^\circ$ apart split into 3 tracks.
6. **Are CPA and PA boundaries stable?** Yes on isolated CMEs (`0.00°` CPA error, `5°–6°` width error), though overlapping events can widen boundaries (`20240510` under `F1`: `149.6°`).
7. **Does leading front correspond to CME geometry?** Yes, `r_front` (`q90` at supported PAs) tracks the outer envelope, though it can expand faster than `r_peak` during early window buildup.
8. **How closely do score-derived and observed-front velocities agree?** Within `4–25 km/s` on constant/slow synthetic CMEs and close on `20101212` `F1` (`v_score=480–498` vs `v_fit=436–496 km/s`), but diverge when front widths change (`T10`, `20240510 F1`).
9. **Does exponential decay improve identity continuity?** It cuts spurious/short tracks by ~50% on `20240510` (`46 -> 22`) and improves `v_score` vs `v_fit` agreement on `T40`, though it can shorten weak outer tails (`20240503`: `5.5h -> 2.5h`).
10. **Does decay reduce historical ghost tracks?** Yes on real data (`T40` terminates 3h earlier in `F1` than `F0`), though in synthetic `T20` (`amp=6`) `min_peak_score=1.5` still persists `7` frames.
11. **Does decay reduce abrupt termination / score discontinuities?** Yes, `T07_exit_outer_fov` velocity error drops from `59.4` (`F0`) to `20.8 km/s` (`F1/F2`).
12. **Does decay negatively affect slow or broad CMEs?** Mildly: `20240510` NE CME (`138–143 km/s`) is still tracked for `14` obs (`6.5h`), though peak score drops from `14.85` (`F0`) to `7.38` (`F1`).
13. **Are improvements from weighting, normalization, or extended memory?** Primarily **weighting** (`F1` vs `F0`), since `F1` and `F2` produce nearly identical tracks while `F2` doubles compute cost.
14. **Can it operate causally at Beacon cadence?** Yes: `1.27–2.13 s/obs` (`F0/F1`) vs 30-min (1800s) Beacon cadence.
15. **Remaining failure modes?** Broad multi-peak splitting (`T11`), post-disappearance window persistence (`T20`), and wide angular merging in busy superstorms (`20240510 F1`).
