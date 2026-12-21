# Adaptive Normalization Research Log (STEREO-A COR2)

- **Branch**: `experiment/adaptive-normalization`
- **Base commit (`main`)**: `3e386599b552fd413086a294c24d79655e6b8f6b`
- **Initial driver commit**: `76deb51212745867bdaa73ac87a8e3ad616d6cbe`
- **Status**: Phase P0 (Baseline Reproduction) and Phase P1 (Normalization-only Diagnostics) **complete**. Production default remains `global_zscore` (`_smooth_and_z()`).

## 1. Research Motivation & Existing Limitations

In the production STEREO-A COR2 Beacon pipeline (`cme_pipeline/stages/detection/detection.py`), `_smooth_and_z()` applies valid-mask-normalized Gaussian smoothing (`sigma=1.0`) followed by global Z-scoring:

$$Z = \frac{S - \mu(S)}{\sigma(S)}$$

A few extreme pixels (e.g., cosmic rays, edge dipoles, moving stars/planets) inflate $\sigma(S)$ far above the background noise scale, collapsing $Z$ across the entire frame below the causal `T24` threshold and the `absolute_p04_floor = 0.5`. Additionally, overlapping bright and faint CME structures motivate evaluating whether adaptive histogram normalization improves signal visibility and downstream separation without degrading simple CME controls.

### Downstream Normalization Dependencies Audited

Static inspection of `cme_pipeline/stages/` revealed that normalization is **not** isolated to `detection.py`:

- `cme_pipeline/stages/detection/detection.py`: `_smooth_and_z()` (`float64` RD).
- `cme_pipeline/stages/detection/p16_spatial_diagnostics.py`: calls `_smooth_and_z()` (line 129).
- `cme_pipeline/stages/tracking/live_tracking_input.py`: independently recomputes `smoothed` and `z_global` from `float32` RD (lines 113–126) and caches both in `frame_cache`.
- `cme_pipeline/stages/tracking/score_weighted.py`: reads `f_cache["z_global"]` to compute patch scores via `np.partition(blocks, 14, axis=2)[..., 14]` and compares against `effective_threshold_p04` (lines 184–193).
- `cme_pipeline/stages/segmentation/segmentation.py`: thresholds `raw_core = roi_eff & (z_glob > 0.0)` (line 98). **Consequence**: unsigned `[0, 1]` CDF maps (e.g., N2) are fundamentally incompatible with segmentation if substituted directly into `z_global`.
- `cme_pipeline/stages/recovery/{ownership_based,ownership_based_reference,pa_based}.py`: read both `fc["smoothed"]` and `fc["z_global"]`.

Therefore, in Phase P2, physical smoothed RD, detection-normalized activity, tracking confidence score, and segmentation signed signal must remain conceptually separated.

## 2. Environment & Data Provenance

- **Environment**: WSL Ubuntu, Python `3.12.3`, `numpy 2.4.4`, `scipy 1.17.1`, `matplotlib 3.10.8`, `pandas 3.0.2`, `pytest 9.2.0` (`scikit-image` and `opencv` not installed; shared `.venv` unmodified).
- **Read-only baseline runs** (`~/stereo_cor2_demo_light/runs/`):
  - `colleague_20091216_verify` (143 frames, 256×256; B01, B02, B03)
  - `colleague_20091216_17_verify` (191 frames, 256×256; B04)
  - `colleague_20101212_verify` (97 frames, 256×256; B05)

## 3. Methods Evaluated in P1 (Read-only, Post-Gaussian RD)

All methods operate on the exact same masked-Gaussian-smoothed RD (`sigma=1.0`):

- **N0 (`global_zscore`)**: Production `(S - mean(S)) / std(S)` on valid pixels.
- **N1 (`global_median_mad`)**: `(S - median(S)) / (1.4826 * MAD(S))` on valid pixels.
- **N2 (`reference_clahe`)**: Unmasked NumPy reference CLAHE (`tile=32`, `bins=256`, `clip_limit=0.01`, `percentile=99.5`, invalid filled with `0.0`, unsigned `[0, 1]` CDF). *Note: not a scikit-image/OpenCV equivalence claim; `q` is computed from valid pixels while invalid pixels enter tile/global histograms.*
- **N3 (`masked_signed_clahe`)**: Masked, zero-anchored signed CLAHE (`tile=32`, `bins=256`, `clip_limit=0.01`, `percentile=99.5`, output in `[-1, 1]`, invalid pixels excluded and preserved as `NaN`).
- **Ablation — `C_clip_z`**: Clip smoothed RD to `±P99.5(|S|)`, then apply global Z-score. Isolates percentile clipping from MAD scaling and CDF equalization.
- **Ablation — `N3_global`**: Global (non-tiled, `tile=256`) masked zero-anchored signed clipped CDF. Isolates local tiling adaptivity from global CDF shape compression.

## 4. Reproduction Commands

```bash
source ~/stereo_cor2_demo_light/.venv/bin/activate
PYTHONPATH=. pytest -q tests/test_live_detection.py tests/test_cpe_period_qc.py tests/test_adaptive_normalization.py
PYTHONPATH=. python scripts/experiment_adaptive_normalization.py \
  --runs "$HOME/stereo_cor2_demo_light/runs" \
  --out "$HOME/stereo_cor2_normalization/results/p0_p1_001" \
  --replay-baseline
PYTHONPATH=. python scripts/analyze_p1_diagnostics.py \
  --runs "$HOME/stereo_cor2_demo_light/runs" \
  --p1-dir "$HOME/stereo_cor2_normalization/results/p0_p1_001"
```

## 5. Phase P0 Results — Baseline Reproduction

All three archived runs reproduced **exactly** in raw detection:

| Run | `patch_state_p04.npy` | `patch_component_labels.npy` | `frame_detection_summary.csv` |
|---|---|---|---|
| `colleague_20091216_verify` | Exact match (`True`) | Exact match (`True`) | Equal (`rtol=atol=1e-10`) |
| `colleague_20091216_17_verify` | Exact match (`True`) | Exact match (`True`) | Equal (`rtol=atol=1e-10`) |
| `colleague_20101212_verify` | Exact match (`True`) | Exact match (`True`) | Equal (`rtol=atol=1e-10`) |

*Scope caveat*: P0 verifies raw detection output equality; downstream QC, tracking, and segmentation were read-only inputs and were not re-executed in P0.

## 6. Phase P1 Results — Quantitative Summary (56 Frames, B01–B05)

### Real-Data Numerical Invariants (N3)
- Frames checked: **56 / 56**
- Failures (NaN mask, finiteness, exact zero, sign non-reversal, `[-1, 1]` bounds): **0**

### Benchmark-Level Summary (`results/p0_p1_001/diagnostics/p1_case_summary.csv`)

| Case | Frames | Smoothed SD/MAD (med / max) | Smoothed `P99.5` (med, DN/s) | Baseline union px | `N0` contrast (`P99/med`) | `C_clip_z` contrast | `N1` contrast | `N3g` contrast | `N3` contrast |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B01 | 13 | 1.69 / 7.28 | 68.8 | 456 | 6.79 | 6.79 | 6.78 | 3.25 | 3.11 |
| B02 | 9 | 4.15 / 6.62 | 254.0 | 5,043 | 22.81 | 22.85 | 23.18 | 10.05 | 10.35 |
| B03 | 17 | 15.09 / 32.31 | 81.5 | 0 | 6.77 | 7.02 | 7.02 | 3.41 | 3.31 |
| B04 | 7 | 14.51 / 20.31 | 106.0 | 1,622 | 8.93 | 8.93 | 9.00 | 4.41 | 4.30 |
| B05 | 10 | 4.95 / 6.64 | 439.7 | 9,024 | 25.71 | 26.17 | 28.26 | 12.35 | 13.05 |

*Note*: `N2` is unsigned `[0, 1]`, so its `P99/median` ratio (~1.6–1.8) is not comparable to signed methods.

### Key Quantitative Findings

1. **Signal-dependent background stretching in `P99.5`-scaled methods** (`p995_vs_abs_med_corr` across 56 frames):
   - **`N1` (Median/MAD)**: `r = +0.044` (constant background floor `median(|Z|) ≈ 0.6745` independent of CME brightness).
   - **`N0` (Global Z)**: `r = -0.103` (suppressed into two clusters: `0.02–0.09` during B03/B04 outlier events vs `0.11–0.19` during bright B02/B05 CMEs).
   - **`C_clip_z`**: `r = -0.951` (strong inverse dependence on `P99.5`).
   - **`N3_global`**: `r = -0.903` (strong inverse dependence on `P99.5`).
   - **`N3` (local signed CLAHE)**: `r = -0.907` (strong inverse dependence on `P99.5`).
   - *Implication*: In B02/B05, `N3` looks visually calmer than `N1` only because the bright CME pushes `q = P99.5(|S|)` to 250–580 DN/s, compressing background noise into small CDF values. In quiet/faint frames (B01/B03), `q` shrinks to 60–95 DN/s and `N3` stretches background noise strongly upward.

2. **B03 failure mode is cross-frame amplitude collapse, not loss of intra-frame shape**:
   - Under matched `±P99` display (`matched_p99_B03_0954.png`), `N0` (`±0.47`) and `N1` (`±6.31`) show nearly identical relative spatial structure (`P99/med`: 6.77 vs 7.02).
   - `N0` fails because `smoothed_std` spikes to `156.5 DN/s` (`09:54`), `422.0 DN/s` (`10:54`), and `389.9 DN/s` (`11:24`) — `13.3×` to `32.3×` MAD — collapsing the entire frame below causal `T24` and the `0.5` floor.

3. **Gaussian smoothing (`sigma=1.0`) diffuses extreme outliers before normalization**:
   - B03 `09:54`: peak raw pixel at `(x=3, y=103)` is `-62,100.55 DN/s`; after Gaussian smoothing peak magnitude drops to `-13,489.91 DN/s` (`|RD| > 500` expands `24 → 30 px`).
   - B03 `10:54`: `|RD| > 500` expands `40 → 77 px` (`SD = 422.0 DN/s`, `SD/MAD = 32.3`).
   - B03 `11:24`: `|RD| > 500` expands `33 → 77 px` (`SD = 389.9 DN/s`, `SD/MAD = 31.0`).
   - B04 `23:24`: `|RD| > 500` expands `39 → 61 px` (`SD = 139.3 DN/s`, `SD/MAD = 12.6`).
   - *Implication*: Normalization alone after Gaussian smoothing cannot erase the ~7×7 px outlier blobs visible in `b03_outlier_diffusion.png`; pre-smoothing outlier suppression (e.g., median/despike) is a separate factor to test later without confounding normalization experiments.

4. **Local tiling in N3 adds modest gain over global signed CDF (`N3_global`)**:
   - Across all 5 cases, `N3` and `N3_global` yield very similar contrast ratios (`3.31` vs `3.41` on B03; `10.35` vs `10.05` on B02; `13.05` vs `12.35` on B05) and nearly identical empirical CDFs.
   - Tile-boundary jump ratios remain near `1.00` (`0.99–1.03`), confirming bilinear interpolation avoids seam artifacts.

5. **B05 overlapping CME structures (`FAM_T15` vs `FAM_T16`)**:
   - At `2010-12-12 06:54 UTC` (archived: `FAM_T15 = 1,729 px`, `FAM_T16 = 12 px`), the `r=38–46 px` PA profile shows distinct positive peaks at PA ~40° (~325 DN/s), ~70° (~180 DN/s), ~100–115° (~450 DN/s), and ~145° (~150 DN/s), separated by zero/negative cavities at PA ~48–56° and ~76–96°.
   - At `08:54 UTC`, `N0` drops the fainter southern loop while keeping the bright northern core (because `SD` rises to `92.0 DN/s`, `SD/MAD = 5.40`). Both `N1` and `N3` preserve the southern loop alongside the bright core.
   - Because production detection uses `score_mode: abs`, negative depletion cavities also score high and can bridge adjacent positive CME lobes during 8-connected patch labeling. Normalization alone may not fully resolve B05 merging.

6. **Negative results / caveats in P1**:
   - **`N2` (unmasked unsigned CLAHE)**: Loses sign and physical zero (incompatible with `z_glob > 0` in segmentation) and shifts invalid-adjacent border tiles slightly via zero-filling.
   - **Temporal correlation artifact in `N0`/`N1`**: On B03/B04, pixelwise consecutive-frame correlation is `+0.86` for `N0`/`N1` (dominated by stationary extreme-pixel artifacts) vs `-0.25 to -0.33` for outlier-clipped methods (`C_clip_z`, `N2`, `N3`, `N3_global`), which reflects the expected running-difference anti-correlation.
   - **B01**: Already clean under `N0` (`SD/MAD ≈ 1.4–2.0` except final two frames); `N1` and `N3` visibly boost background granulation alongside the weak westward transient.
   - **P1 scope**: These are signal-level diagnostics only — no detection-level or event-level improvement is claimed yet.

## 7. Recommendations for Phase P2 (Detection Integration)

1. **Prioritize `N1` (`global_median_mad`) as the primary P2 candidate**:
   - Directly solves B03/B04/B05-08:54 global variance inflation with a frame-independent background floor (`r = +0.044`), full scale compatibility with `detection.py` (`T24`, `outer_p95`, `z_glob > 0`), and minimal added complexity.
2. **Include `C_clip_z` (`clipped_global_zscore`) as a lightweight ablation control** to isolate clipping vs MAD scaling (and verify whether keeping `std` after clipping handles B03 without losing background stability — noting its strong `P99.5` coupling).
3. **Evaluate `N3` (`masked_signed_clahe`) AND `N3_global` only with dedicated score-scale calibration**:
   - Because `N3` is bounded in `[-1, 1]` and compresses dynamic range relative to `Z`-scores, reusing `absolute_p04_floor = 0.5` or `normalized_weighted_tile_variance_min = 1.5` directly is invalid.
   - Keep `N2` as a negative-control reference only; do not integrate unsigned CDF into segmentation.
4. **Separate architecture concerns in P2**:
   - Keep `global_zscore` as default.
   - Separate `smoothed` physical RD, detection-normalized activity, tracking confidence score, and segmentation signed signal (`smoothed > 0` or `z_glob > 0`).
   - Run **Normalization-only** (fixed threshold settings) separately from **Threshold-calibrated** and **QC-adjusted** experiments.
   - Also keep any future **pre-Gaussian despiking / outlier suppression** (for B03 `~7×7 px` blobs) and **`score_mode: positive`** (for B05 negative-cavity bridging) as strictly separate experiments.

---

# Phase P2 — Detection Integration & Score-Compatible Evaluation

- **Status**: P2-A (production thresholds), P2-B (warmup-calibrated `absolute_p04_floor`), and P2-B2 (bounded-CDF warmup-calibrated `t24_mad_multiplier`) **complete**.
- **Production default**: `global_zscore` (`N0`) preserved; `main` untouched; P0/P1 artifacts untouched.
- **Unchanged stages**: Tracking, Association, Filtering, Recovery, Segmentation, and `score_mode: abs` remain unchanged. No pre-Gaussian despiking added.

## P2.1 Implementation & Signal Separation

- New module: `cme_pipeline/stages/detection/normalization.py`
  - Methods: `global_zscore` (`N0`), `global_median_mad` (`N1`), `clipped_global_zscore` (`C1`, `P99.5`), `masked_signed_clahe` (`N3`, `P99.5`), `global_masked_signed_cdf` (`N3G`, `P99.5`), `robust_masked_signed_clahe` (`N3R4`/`N3R6`/`N3R8`, fixed physical-zero-centered histogram domain `[-k * sigma_MAD, +k * sigma_MAD]` with `k in {4, 6, 8}`, keeping `0.0 DN/s` anchored at `0.0` rather than `median(S)`).
  - Explicit `NormalizationBundle` separates `physical_rd`, `smoothed_rd`, `detection_activity`, `tracking_confidence`, and `segmentation_signal` (preserving baseline `N0` signed signal independently for segmentation safety).
- Integrated optional `normalization_method` and `normalization_params` into `cme_pipeline/stages/detection/detection.py` and `cme_pipeline/stages/detection/p16_spatial_diagnostics.py`.
- `frame_detection_summary.csv` schema is unchanged; `detection_metadata.json` records normalization provenance for all non-default methods and omits the new keys for canonical `N0`.

## P2.2 Regression Verification

- Unit & regression suite (`test_detection_normalization.py`, `test_adaptive_normalization.py`, `test_live_detection.py`, `test_cpe_period_qc.py`, `test_d4_absolute_floor.py`, `test_live_tracking_input.py`): **29 passed, 3 subtests passed**.
- Archived baseline raw-detection parity (`results/p2_detection_001/p2_n0_regression.json`):
  - `colleague_20091216_verify`: `patch_state_equal=True`, `labels_equal=True`
  - `colleague_20091216_17_verify`: `patch_state_equal=True`, `labels_equal=True`
  - `colleague_20101212_verify`: `patch_state_equal=True`, `labels_equal=True`

## P2.3 Threshold & QC Compatibility Finding (P2-A vs P2-B vs P2-B2)

1. **Additive `T24 = median + 3.0 * 1.4826 * MAD` is mathematically incompatible with bounded `[-1, 1]` CDF methods**:
   - In both P2-A (`floor = 0.5`) and P2-B (warmup-quantile-calibrated `floor`: `N3 = 0.42–0.45`, `N3G = 0.40–0.43`, `N3R4 = 0.63–0.70`, `N3R6 = 0.49–0.56`, `N3R8 = 0.39–0.45`), **all five bounded CDF methods produced `0` active P04 patches** because `T24` itself fell in **`[1.02, 1.34] > 1.0`**.
   - Notably, `N3R6` P16 maps clearly lit up the B02/B03 CME structures, proving the zero output was strictly a threshold-ceiling incompatibility rather than absence of signal.
2. **P2-B2 (causal warmup-calibrated `t24_mad_multiplier`)**:
   - Solving `median_warmup + k_cal * sigma_MAD_warmup = quantile(warmup, q_N0)` strictly on warmup frames (zero future leakage) gave:
     - `N3`: `k_cal = 1.56` (`20091216`), `1.75` (`20101212`), warmup `T24 = 0.87–0.88`
     - `N3G`: `k_cal = 1.48` (`20091216`), `1.73` (`20101212`), warmup `T24 = 0.86–0.88`
     - `N3R6`: `k_cal = 1.51` (all 3 runs), warmup `T24 = 0.90`
3. **`N0` causal history collapse on B03/B04**:
   - On B03, `N0`'s effective P04 threshold declined from `~2.2` to `~1.1` as outlier-inflated frames entered the 24h history; by B04, `N0` sat flat on `absolute_p04_floor = 0.5` for all 7 frames. In contrast, `C1` stayed stable near `2.8–3.0` across B01–B05.
4. **P16 normalized weighted tile variance QC (`>= 1.5`)**:
   - `C1` (`1.65–7.96`) and `N1` (`2.43–6.51`) largely pass, though `C1` rejects 3/12 valid B01 frames (`p16_nwtv_med = 1.65`).
   - `N3R6` compresses `p16_nwtv_med` (`1.54–2.70`), triggering extra QC rejections: B01 `8/13`, B03 `12/17` (including `11:24`), B04 `4/7`.

## P2.4 Benchmark Summary Across B01–B05 (P2-B for Z-like; P2-B2 for bounded CDF)

| Case | Method | Phase | QC pass / frames | Active P04 sum | Tracking input sum | Active P04 med | Comps med | Eff. thr med | `p16_nwtv` med |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| B01 | N0 | P2-B | 11 / 13 | 730 | 630 | 65.0 | 9.0 | 2.10 | 2.52 |
| B01 | C1 | P2-B | 9 / 13 | 824 | 600 | 67.0 | 14.0 | 2.81 | 1.65 |
| B01 | N1 | P2-B | 12 / 13 | 819 | 819 | 67.0 | 14.0 | 3.65 | 2.43 |
| B01 | N3 | P2-B2 | 10 / 13 | 873 | 677 | 81.0 | 11.0 | 0.87 | 1.84 |
| B01 | N3R6 | P2-B2 | 8 / 13 | 830 | 583 | 68.0 | 16.0 | 0.90 | 1.54 |
| B02 | N0 | P2-B | 9 / 9 | 497 | 497 | 50.0 | 2.0 | 2.22 | 8.58 |
| B02 | C1 | P2-B | 9 / 9 | 665 | 665 | 67.0 | 3.0 | 2.93 | 5.41 |
| B02 | N1 | P2-B | 9 / 9 | 1,302 | 1,302 | 146.0 | 11.0 | 3.61 | 5.03 |
| B02 | N3 | P2-B2 | 9 / 9 | 258 | 258 | 30.0 | 2.0 | 0.92 | 8.39 |
| B02 | N3R6 | P2-B2 | 9 / 9 | 1,110 | 1,110 | 133.0 | 12.0 | 0.90 | 2.27 |
| B03 | N0 | P2-B | 17 / 17 | 79 | 79 | 5.0 | 1.0 | 1.96 | 15.00 |
| B03 | C1 | P2-B | 16 / 17 | 1,192 | 1,155 | 55.0 | 10.0 | 2.95 | 1.83 |
| B03 | N1 | P2-B | 16 / 17 | 1,709 | 1,535 | 87.0 | 15.0 | 3.63 | 6.51 |
| B03 | N3 | P2-B2 | 17 / 17 | 411 | 411 | 23.0 | 6.0 | 0.94 | 3.04 |
| B03 | N3R6 | P2-B2 | 12 / 17 | 1,668 | 1,267 | 93.0 | 18.0 | 0.90 | 1.63 |
| B04 | N0 | P2-B | 7 / 7 | 264 | 264 | 38.0 | 7.0 | 0.50 | 8.71 |
| B04 | C1 | P2-B | 6 / 7 | 475 | 385 | 71.0 | 9.0 | 2.81 | 2.65 |
| B04 | N1 | P2-B | 7 / 7 | 685 | 685 | 105.0 | 15.0 | 3.61 | 2.78 |
| B04 | N3 | P2-B2 | 7 / 7 | 236 | 236 | 31.0 | 6.0 | 0.89 | 3.31 |
| B04 | N3R6 | P2-B2 | 4 / 7 | 690 | 424 | 97.0 | 20.0 | 0.90 | 1.58 |
| B05 | N0 | P2-B | 10 / 10 | 978 | 978 | 90.0 | 2.0 | 2.26 | 9.72 |
| B05 | C1 | P2-B | 10 / 10 | 972 | 972 | 99.5 | 2.5 | 2.96 | 7.96 |
| B05 | N1 | P2-B | 10 / 10 | 3,047 | 3,047 | 344.0 | 10.5 | 3.61 | 5.68 |
| B05 | N3 | P2-B2 | 10 / 10 | 103 | 103 | 0.0 | 0.0 | 0.99 | 8.16 |
| B05 | N3R6 | P2-B2 | 10 / 10 | 2,562 | 2,562 | 287.5 | 11.5 | 0.90 | 2.70 |

### B03 ROI Separation (`09:54` / `10:54` / `11:24`, CME sector vs outlier blob)
- `N0`: `0 / 0 / 0` CME-sector patches (all `2 / 7 / 7` active patches lie on the outlier blob).
- `C1`: **`84 / 48 / 47`** CME-sector patches (`11 / 31 / 25` near outlier blobs; `15 / 7 / 7` other).
- `N1`: **`125 / 74 / 64`** CME-sector patches (`11 / 36 / 34` near outlier blobs; `32 / 18 / 12` other).
- `N3` (P2-B2): `17 / 10 / 11` CME-sector patches (`6 / 14 / 15` near outlier blobs).
- `N3R6` (P2-B2): `102 / 61 / 63` CME-sector patches (`11 / 36 / 35` near outlier blobs; `11:24` rejected by P16 QC).

### B05 Component Separation (`05:24` / `06:54` / `08:54`)
- `N0`: `05:24` separate (`35 px`), `06:54` merged (`160 px`, `largest_frac=0.99`), `08:54` separate (`89 px`, `south=9`).
- `C1`: `05:24` merged (`45 px`), `06:54` merged (`142 px`, `largest_frac=0.99`), `08:54` separate (`99 px`, `south=17`).
- `N1`: **merged at all three timestamps** (`143 / 301 / 382 px`, `7–14` components).
- `N3` (P2-B2): `06:54` separate (`north=18, south=12`), but `05:24` misses north lobe and `08:54` drops to `0 px` due to `eff_thr = 0.99` ceiling.
- `N3R6` (P2-B2): `05:24`/`06:54` merged (`128 / 260 px`), `08:54` separate (`310 px`, `20` components).

## P2.5 Recommendations for P3 / P4

1. **Primary P3/P4 candidate: `C1` (`clipped_global_zscore`, `P99.5`)** — best overall balance: strong B03 CME-sector recovery (`84 / 48 / 47`), clean B02 control preservation (`665 px`, `3.0` comps vs `497 px`, `2.0` comps for N0), stable causal thresholds (`2.8–3.0`), and minimal B05 over-activation. Monitor the 3 B01 P16-QC rejections (`p16_nwtv_med = 1.65`).
2. **Secondary P3/P4 candidate: `N1` (`global_median_mad`)** — highest B03/B04 raw recovery (`125 / 74 / 64` CME-sector patches; `685` B04 patches), but must be evaluated in full tracking/filtering to see whether its higher B02/B05 background activation (`2.6–3.1×` N0 patches) causes track fragmentation or false tracks.
3. **Do not advance `N3`/`N3G` as primary replacement**: even after P2-B2 calibration, `P99.5` ceiling saturation severely degrades B02 (`258 px`) and B05 (`103 px`).
4. **Keep `N3R6` as an exploratory control** only if P16 QC calibration is studied separately (currently loses B01/B03-11:24/B04 frames under `nwtv >= 1.5`).
5. **Separate follow-up experiments** (do not mix into normalization):
   - Pre-Gaussian despiking (to suppress the `6–36` outlier-blob patches seen across all methods in B03).
   - `score_mode: positive` (to test whether negative cavities drive B05 `06:54` component merging).
