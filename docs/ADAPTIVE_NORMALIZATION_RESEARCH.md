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

---

# Phase P3/P4 — Full-Pipeline Evaluation (E0–E3)

- **Status**: Complete across `colleague_20091216_verify`, `colleague_20091216_17_verify`, and `colleague_20101212_verify` (evaluating B01–B05).
- **Production default**: `global_zscore` (`E0`/`N0`) preserved; `main` untouched; P0/P1/P2 artifacts untouched.
- **Unchanged variables**: `score_mode: abs`, Gaussian smoothing (`sigma=1.0`), pre-size gate (`min_component_patches=8`, 8-connectivity), tracking (`a5b_nr2`), association (`identity`), filtering (`birth_max_radius_px=30.0`, `consecutive_size_qualified`, `min_detected_patches=10`, `min_observed_pairs=3`), recovery (`identity`), segmentation (`IslandFirstSegmentationStage`). No pre-Gaussian despiking added.

## P3/P4.1 Terminology Correction (P2 `tracking_input` Metric)

In P2 (`scripts/experiment_p2_detection.py`), the column named `tracking_input_patches` reported **QC-surviving P04 detection patches** *before* the pre-tracking connected-component size gate (`min_component_patches = 8`). Consequently, B03 `N0` showed `79` patches instead of `0`.

In P3/P4, all summaries strictly separate:
1. `raw_active_p04_patches`: raw detection P04 active patches.
2. `qc_surviving_p04_patches`: P04 active patches surviving P16 spatial QC.
3. `actual_tracking_input_patches`: actual `tracking_input_activation_p04.npy` patches after the `8-connected, min_component_patches=8` pre-size gate.

## P3/P4.2 Downstream Score Semantics & Signal Separation

- `cme_pipeline/stages/tracking/live_tracking_input.py`:
  - Preserves exact original `float32` code path for `global_zscore` (`E0`).
  - For non-default methods (`E1`/`E2`/`E3`), reads `normalization_method` and `normalization_params` from `detection_metadata.json`, computes `NormalizationBundle` in `float64`, supplies matching `tracking_confidence` in `frame_cache["z_global"]` (so `score_weighted.py` compares matching score scales against `effective_threshold_p04`), and stores baseline `N0` signed signal independently in `frame_cache["segmentation_signal"]`.
- `cme_pipeline/stages/segmentation/segmentation.py`:
  - Reads `z_glob = fc.get("segmentation_signal", fc["z_global"])`, ensuring all four experiments (`E0–E3`) segment using the identical signed `N0` signal criterion (`> 0.0`).
- `cme_pipeline/stages/detection/p16_spatial_diagnostics.py`: uses `normalization_method` and `normalization_params` from `detection_metadata.json`.
- Regression tests (`tests/test_downstream_signal_separation.py` + existing suites): **18 passed in 6.10s**.

## P3/P4.3 Full-Pipeline E0 Baseline Regression

Verified across all 3 archived runs (`results/p3_p4_full_pipeline_001/e0_baseline_regression.json` and `e0_family_mask_parity.json`):
- `qc_patch_state`, `qc_labels`, `tracking_input_act`, `tracking_input_lbl`, `track_ownership`, `seg_union`: **all `True` (bit-exact)** on all 3 runs.
- `filtering_rows_equal`: **`True`** on all 3 runs.
- `family_pixel_masks.npz`: archived files prefix keys with `mask_` (e.g., `mask_FAM_T02`) whereas `IslandFirstSegmentationStage` writes `FAM_T02`; ignoring that prefix, **`family_keys_equal_ignoring_prefix = True` and `family_masks_bit_exact = True` on all 3 runs**.

## P3/P4.4 Benchmark Comparison (B01–B05)

| Case | Exp (Method) | QC fail | Raw P04 | QC-surv. P04 | Actual Track In | Active seg fr | Seg union px | Active families | Union IoU vs E0 |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| B01 | E0 (N0) | 1 | 730 | 630 | 350 | 3 | 456 | `FAM_T02` | 1.000 |
| B01 | E1 (C1) | **3** | 824 | 600 | 294 | **0** | **0** | none | 0.000 |
| B01 | E2 (N1) | 0 | 819 | 819 | 396 | 7 | 982 | `FAM_T01;FAM_T06` | 0.223 |
| B01 | E3 (N3R6) | **4** | 830 | 583 | 270 | **0** | **0** | none | 0.000 |
| B02 | E0 (N0) | 0 | 497 | 497 | 475 | 9 | 5,043 | `FAM_T13` | 1.000 |
| B02 | E1 (C1) | 0 | 665 | 665 | 594 | 9 | 6,325 | `FAM_T19` | **0.763** |
| B02 | E2 (N1) | 0 | 1,302 | 1,302 | 1,053 | 9 | 11,489 | `FAM_T18` | 0.439 |
| B02 | E3 (N3R6) | 0 | 1,110 | 1,110 | 879 | 9 | 9,596 | `FAM_T15` | 0.526 |
| B03 | E0 (N0) | 0 | 79 | 79 | **0** | 0 | 0 | none | 1.000 |
| B03 | E1 (C1) | 1 | 1,192 | 1,155 | **698** | 9 | 2,116 | `FAM_T19;FAM_T23` | 0.000 |
| B03 | E2 (N1) | 1 | 1,709 | 1,535 | **989** | 11 | 3,423 | `FAM_T18;FAM_T21;FAM_T26` | 0.000 |
| B03 | E3 (N3R6) | 5 | 1,668 | 1,267 | **775** | 7 | 2,713 | `FAM_T15;FAM_T23` | 0.000 |
| B04 | E0 (N0) | 0 | 264 | 264 | 128 | 6 | 1,622 | `FAM_T14` | 1.000 |
| B04 | E1 (C1) | 1 | 475 | 385 | 251 | 6 | 2,835 | `FAM_T29` | 0.434 |
| B04 | E2 (N1) | 0 | 685 | 685 | 456 | 7 | 4,607 | `FAM_T32;FAM_T36` | 0.352 |
| B04 | E3 (N3R6) | 3 | 690 | 424 | 276 | 4 | 2,911 | `FAM_T27;FAM_T28` | 0.330 |
| B05 | E0 (N0) | 0 | 978 | 978 | 958 | 10 | 9,024 | `FAM_T15;FAM_T16` | 1.000 |
| B05 | E1 (C1) | 0 | 972 | 972 | 943 | 10 | 8,946 | `FAM_T15` | **0.871** |
| B05 | E2 (N1) | 0 | 3,047 | 3,047 | 2,857 | 10 | 29,049 | `FAM_T13;FAM_T14` | 0.311 |
| B05 | E3 (N3R6) | 0 | 2,562 | 2,562 | 2,321 | 10 | 23,472 | `FAM_T16;FAM_T17;FAM_T18` | 0.384 |

## P3/P4.5 Key Scientific Findings

1. **B01 (Uncatalogued transient — negative QC result for `E1`/`E3`)**:
   - `E1 (C1)` rejected `2009-12-15 02:54`, `04:24`, `05:24` via P16 QC (`normalized_weighted_tile_variance < 1.5`), completely terminating `FAM_T02` (`0` seg px).
   - `E3 (N3R6)` rejected `02:24`, `02:54`, `04:54`, `05:24` (`0` seg px).
   - `E2 (N1)` had `0` QC rejections and preserved/extended the transient (`FAM_T01`: 6 frames, `763 px`, IoU `0.274` with `FAM_T02`).
2. **B02 (Simple-CME control)**:
   - `E1 (C1)` best preserves `FAM_T13` (`1` family, 9/9 frames, `6,325 px`, **IoU `0.763`**).
   - `E2 (N1)` expands to `11,489 px` (`2.28×` N0, IoU `0.439`) and `E3 (N3R6)` to `9,596 px` (`1.90×` N0, IoU `0.526`).
3. **B03 (Previously missed east-limb structure — critical tracking-continuity finding)**:
   - All three experimental methods pass the `min_component_patches=8` gate and produce admitted families + final segmentation on the east-limb structure (`E1`: `698` track-in, `2,116 px`; `E2`: `989`, `3,423 px`; `E3`: `775`, `2,713 px`) vs `0` for `E0`.
   - **Artifact isolation (`figures/B03_cme_vs_artifact.png`)**: at `10:54 UTC`, **`E1 (C1)` excludes the far-left edge extreme-pixel blob** (`tin=48, seg=136`), whereas `E2 (N1)` and `E3 (N3R6)` both pull that artifact blob into final segmentation.
   - **Track merging caveat**: `E1`'s `FAM_T19` spans `pairs 101–120` (20 consecutive pairs) and `E3`'s `FAM_T15` spans `pairs 101–117` (17 consecutive pairs) — meaning **both merged B02 (`02:54–06:54`) continuously into B03 (`08:24–12:24`)**! In contrast, `E2 (N1)` broke at pair `113` and created a separate `FAM_T21` (`pairs 114–120`, 7 consecutive pairs). Therefore, **do not claim an independent MVCC CME recovery from family count alone**.
4. **B04 (Faint slow CME)**:
   - `E1 (C1)` retains 1 clean family (`FAM_T29`, 6 frames, `2,835 px`, IoU `0.434` vs `FAM_T14`).
   - `E2 (N1)` tracks 7 frames (`4,346 px`, IoU `0.373`) plus a second small candidate (`FAM_T36`, `261 px`).
   - `E3 (N3R6)` loses continuity to 3 P16 QC rejections (4 frames on `FAM_T27`).
5. **B05 (Multiple/overlapping CME separation)**:
   - **None of `E1`, `E2`, or `E3` separated the eastern northern/southern CME pair** (`figures/B05_merging_audit.png`).
   - `E1 (C1)` kept morphology closest to `E0` (`union IoU = 0.871`, `8,946 px`) but merged `FAM_T16` into `FAM_T15` (`1` family).
   - `E2 (N1)` (`29,049 px`, `3.22×` N0) and `E3 (N3R6)` (`23,472 px`, `2.60×` N0) remained merged on the east limb while admitting separate **western/peripheral** blob families (`T14`, `T17`, `T18`).

## P3/P4.6 Recommended Next Experiment

1. **Controlled `score_mode: positive` ablation** (holding normalization fixed on `E0` and `E1 (C1)`) to test directly whether negative depletion cavities cause both the **B05 eastern-pair merging** and the **B02→B03 track continuation/merging**.
2. **Controlled pre-Gaussian despiking experiment** (holding normalization fixed) to suppress isolated extreme pixels before `sigma=1.0` diffusion (`E2`/`E3` still segment the `10:54` far-left edge outlier blob).
3. **Independent validation (`B06` 2024 period, `B07` quiet period)** before considering any change to the official default (`global_zscore`).

---

# Phase P5-A — Positive-Only Scoring & CME Merging Analysis

- **Status**: Complete across `A0`–`A3` (`N0`/`C1` × `abs`/`positive`).
- **Production default**: `global_zscore` + `score_mode: abs` preserved; `main` untouched.
- **No confounding changes**: No N1/N3R6, no pre-Gaussian despiking, no tracking/filtering/recovery changes.

## P5-A.1 Score-Semantics Audit & Fixes

- `detection.py`: already applies `np.maximum(z, 0.0)` consistently across P16/P08/P04, causal `T24`, and `outer_p95` when `score_mode="positive"`.
- `p16_spatial_diagnostics.py`: already reads `score_mode` from `detection_metadata.json`.
- `live_tracking_input.py`: **updated** to propagate `score_mode` into `frame_cache` and `dataset_metadata`.
- `score_weighted.py`: **fixed** hardcoded `np.abs(z_glob)` (line 188) to respect `f_cache.get("score_mode", "abs")`, preventing silent comparison of `abs` tracking scores against `positive` detection thresholds.
- `segmentation.py`: continues to use baseline signed `segmentation_signal > 0.0`.
- *Definition note*: Under mean-centered normalization (`N0`, `C1`), `z > 0` means `smoothed > mean` (or `clipped_mean`), not strictly `physical RD > 0`.
- Regression tests (`test_downstream_signal_separation.py`, `test_live_tracking_input.py`, `test_live_detection.py`, `test_detection_normalization.py`): **18 passed in 6.33s**.

## P5-A.2 Benchmark Comparison (`A0`–`A3`, Full Pipeline)

| Case | Exp | Method / Mode | QC fail | Raw P04 | QC-surv. P04 | Actual Track In | Active seg fr | Seg px | Active families | IoU vs A0 |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| B01 | A0 | N0 / abs | 1 | 730 | 630 | 350 | 3 | 456 | `FAM_T02` | 1.000 |
| B01 | A1 | N0 / positive | 0 | 341 | 341 | 121 | **0** | **0** | none | 0.000 |
| B01 | A2 | C1 / abs | 3 | 824 | 600 | 294 | 0 | 0 | none | 0.000 |
| B01 | A3 | C1 / positive | 0 | 333 | 333 | 90 | **0** | **0** | none | 0.000 |
| B02 | A0 | N0 / abs | 0 | 497 | 497 | 475 | 9 | 5,043 | `FAM_T13` | 1.000 |
| B02 | A1 | N0 / positive | 0 | 404 | 404 | 379 | 8 | 5,764 | `FAM_T09` | 0.790 |
| B02 | A2 | C1 / abs | 0 | 665 | 665 | 594 | 9 | 6,325 | `FAM_T19` | 0.763 |
| B02 | A3 | C1 / positive | 0 | 455 | 455 | 401 | 9 | 6,152 | `FAM_T12` | 0.732 |
| B03 | A0 | N0 / abs | 0 | 79 | 79 | 0 | 0 | 0 | none | 1.000 |
| B03 | A1 | N0 / positive | 0 | 64 | 64 | 0 | 0 | 0 | none | 1.000 |
| B03 | A2 | C1 / abs | 1 | 1,192 | 1,155 | 698 | 9 | 2,116 | `FAM_T19;FAM_T23` | 0.000 |
| B03 | A3 | C1 / positive | 0 | 552 | 552 | **163** | **2** | **408** | `FAM_T12` | 0.000 |
| B04 | A0 | N0 / abs | 0 | 264 | 264 | 128 | 6 | 1,622 | `FAM_T14` | 1.000 |
| B04 | A1 | N0 / positive | 0 | 198 | 198 | 108 | 6 | 1,633 | `FAM_T10` | **0.933** |
| B04 | A2 | C1 / abs | 1 | 475 | 385 | 251 | 6 | 2,835 | `FAM_T29` | 0.434 |
| B04 | A3 | C1 / positive | 0 | 388 | 388 | 249 | 7 | 3,661 | `FAM_T22` | 0.432 |
| B05 | A0 | N0 / abs | 0 | 978 | 978 | 958 | 10 | 9,024 | `FAM_T15;FAM_T16` | 1.000 |
| B05 | A1 | N0 / positive | 0 | 689 | 689 | 671 | 10 | 9,740 | `FAM_T11` | 0.828 |
| B05 | A2 | C1 / abs | 0 | 972 | 972 | 943 | 10 | 8,946 | `FAM_T15` | 0.871 |
| B05 | A3 | C1 / positive | 0 | 651 | 651 | 623 | 10 | 9,180 | `FAM_T11` | 0.818 |

## P5-A.3 B05 Connectivity Bridge Evidence & Hypothesis Outcome

- **Hypothesis FALSIFIED**: At `2010-12-12 06:54 UTC`, removing negative-only patches (`41` in `N0`, `40` in `C1`) eliminates the inner negative cavity (`figures/B05_bridge_analysis_0654.png`), **but leaves the northern and southern lobes connected by a continuous pure-positive outer arc** (`pos_shared = True`, `pos_separate = False`, `rm_neg_only_separate = False` for both `N0` and `C1`).
- Full-pipeline `A1` and `A3` both **merge B05 into a single family (`FAM_T11`)** across all 10 frames (losing `A0`'s `FAM_T16`).
- At `08:54 UTC`, positive-only scoring removes `51` (`N0`) / `60` (`C1`) negative-only patches in the expanding southern loop (`pos_separate = False`).

## P5-A.4 B02→B03 Continuation & Artifact Behavior

- `A2 (C1/abs)`: `FAM_T19` spans `pairs [101..120]` (`20` consecutive pairs).
- `A3 (C1/positive)`: `FAM_T12` spans `pairs [101..113]` (`13` consecutive pairs) — truncating the continuation by `7` pairs, **but still not producing a separate B03 family**.
- B03 CME-sector raw patches drop ~5× (`84/48/47` → `16/9/16`) because the B03 structure carries strong negative RD behind its moving front, while positive outlier blobs remain active (`15–21` patches at `10:54`/`11:24`).

## P5-A.5 Conclusion & Next Step

- **`score_mode: positive` is NOT recommended** as a replacement for `abs`: it fails to separate B05, drops B01 (`FAM_T02`) completely even with `0` QC rejections, and collapses B03 CME-sector recovery.
- Proceed next to **P5-B (controlled Pre-Gaussian despiking experiment)** and evaluate B05 separation via **morphology/watershed/track-level splitting** rather than sign suppression.

---

# Simple Adaptive Histogram Normalization Comparison (`S0` vs `S1` vs `S2`, ref `E3`)

- **Status**: Complete across `B01`–`B05`.
- **Production default**: `global_zscore` (`S0`) preserved; `main` untouched.

## S2 Implementation Decisions (`basic_signed_ahe`)

- Added `basic_signed_ahe()` in `cme_pipeline/stages/detection/normalization.py` (`tile=32`, `min_sign_samples=32`).
- **Separate positive/negative local ECDFs**: `+ECDF_pos(S)` for `S > 0`, `-ECDF_neg(|S|)` for `S < 0`, exact `0.0` for `S == 0`.
- **Tie handling**: symmetric mid-rank ECDF `0.5 * (searchsorted(left) + searchsorted(right)) / n` in `(0, 1]`.
- **Sparse-tile fallback**: when a tile has `< 32` valid samples of a given sign, that sign falls back deterministically to the valid-pixel global ECDF (or `0.0` if globally empty).
- **Interpolation**: bilinear interpolation across the four surrounding tile-center transformations.
- **No** intensity clipping, histogram clipping, clip limit, fixed bins, MAD histogram range, radial/polar geometry, or extra denoising.
- Unit & regression tests (`tests/test_basic_signed_ahe.py` + existing suites): **24 passed in 6.53s**.

## Threshold Compatibility & Full-Pipeline Results

- **`S2-A` (existing thresholds `t24_mad_multiplier=3.0`, `floor=0.5`)**: `eff_thr_med = 1.258–1.268 > 1.0` → **`0` active P04 patches** on all 3 runs.
- **`S2-B` (causal warmup-calibrated `t24_mad_multiplier ≈ 1.00`, `warmup T24 ≈ 0.987`, `floor ≈ 0.790`)**: raw P04 activates (`298–621` patches per case), **but unclipped local ECDFs amplify every quiet background tile to `±1.0`**, collapsing P16 normalized weighted tile variance (e.g., `0.645 < 1.5` at pair `99`). P16 Spatial QC rejects `12/12` B01, `9/9` B02, `17/17` B03, `7/7` B04, and `9/10` B05 frames → **`0` actual tracking input, `0` tracks, `0` families, `0` segmented pixels across all five benchmarks**.

| Case | Method | QC fail | Raw P04 | QC-surv. P04 | Actual Track In | Active seg fr | Seg px | Active families | IoU vs S0 |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| B01 | S0 (N0) | 1 | 730 | 630 | 350 | 3 | 456 | `FAM_T02` | 1.000 |
| B01 | S1 (N1) | 0 | 819 | 819 | 396 | 7 | 982 | `FAM_T01;FAM_T06` | 0.223 |
| B01 | S2 (AHE) | **12** | 508 | **0** | **0** | **0** | **0** | none | 0.000 |
| B01 | E3 (N3R6) | 4 | 830 | 583 | 270 | 0 | 0 | none | 0.000 |
| B02 | S0 (N0) | 0 | 497 | 497 | 475 | 9 | 5,043 | `FAM_T13` | 1.000 |
| B02 | S1 (N1) | 0 | 1,302 | 1,302 | 1,053 | 9 | 11,489 | `FAM_T18` | 0.439 |
| B02 | S2 (AHE) | **9** | 332 | **0** | **0** | **0** | **0** | none | 0.000 |
| B02 | E3 (N3R6) | 0 | 1,110 | 1,110 | 879 | 9 | 9,596 | `FAM_T15` | 0.526 |
| B03 | S0 (N0) | 0 | 79 | 79 | 0 | 0 | 0 | none | 1.000 |
| B03 | S1 (N1) | 1 | 1,709 | 1,535 | 989 | 11 | 3,423 | `FAM_T18;FAM_T21;FAM_T26` | 0.000 |
| B03 | S2 (AHE) | **17** | 621 | **0** | **0** | **0** | **0** | none | 1.000 |
| B03 | E3 (N3R6) | 5 | 1,668 | 1,267 | 775 | 7 | 2,713 | `FAM_T15;FAM_T23` | 0.000 |
| B04 | S0 (N0) | 0 | 264 | 264 | 128 | 6 | 1,622 | `FAM_T14` | 1.000 |
| B04 | S1 (N1) | 0 | 685 | 685 | 456 | 7 | 4,607 | `FAM_T32;FAM_T36` | 0.352 |
| B04 | S2 (AHE) | **7** | 306 | **0** | **0** | **0** | **0** | none | 0.000 |
| B04 | E3 (N3R6) | 3 | 690 | 424 | 276 | 4 | 2,911 | `FAM_T27;FAM_T28` | 0.330 |
| B05 | S0 (N0) | 0 | 978 | 978 | 958 | 10 | 9,024 | `FAM_T15;FAM_T16` | 1.000 |
| B05 | S1 (N1) | 0 | 3,047 | 3,047 | 2,857 | 10 | 29,049 | `FAM_T13;FAM_T14` | 0.311 |
| B05 | S2 (AHE) | **9** | 298 | **31** | **0** | **0** | **0** | none | 0.000 |
| B05 | E3 (N3R6) | 0 | 2,562 | 2,562 | 2,321 | 10 | 23,472 | `FAM_T16;FAM_T17;FAM_T18` | 0.384 |

## Answer to Central Research Question

**No.** Unclipped local ECDF adaptive histogram equalization (`S2`) provides **no advantage** over global Median/MAD (`S1`) for STEREO-A COR2 CME detection or segmentation. By stretching quiet tiles to full `±1.0` dynamic range, it destroys spatial contrast between CME and background noise, causes scattered noise-patch detections, and triggers near-total P16 spatial QC rejection. Between the remaining enhanced candidates (`S1` vs `E3`), global Median/MAD (`S1`) is simpler, parameter-free, preserves B01/B04 continuity far better, and suffers only `1` QC rejection across B01–B05 (vs `12` for `E3`), while producing visually comparable enhancement.

---

# Controlled P16 Spatial QC Ablation Study (`Q0`–`Q7`)

- **Status**: Complete across `S0`, `S1`, `S2`, and `E3` (`N3R6`) with P16 Spatial QC `ON` vs `OFF`.
- **Production default**: `global_zscore` + P16 Spatial QC `ON` preserved; `main` untouched.
- **Controlled design**: `Q1`, `Q3`, `Q5`, `Q7` disable **only** the `p16_normalized_weighted_tile_variance < 1.5` rejection step. Global activation QC (`0.70`), warmup, causal `T24`, outer/absolute floors, pre-size gate (`8`), tracking (`a5b_nr2`), association, filtering, recovery, and baseline-derived signed segmentation signal remain identical.

## Raw Parity Verification (`q_pair_raw_parity.csv`)

- **12 / 12 `(pair, run)` checks PASS**: `raw_patch_state_equal = True`, `raw_labels_equal = True`, `raw_summary_equal = True` for `Q0/Q1`, `Q2/Q3`, `Q4/Q5`, and `Q6/Q7` across all three source runs.

## P16 Normalized Weighted Tile Variance Mechanism (`p16_nwtv_mechanism.csv`)

| Case | `S0` (median [min, max]) | `S1` (median [min, max]) | `S2` (median [min, max]) | `E3` (median [min, max]) |
|---|---|---|---|---|
| B01 | 2.52 [1.48, 15.00] | 2.43 [1.60, 6.68] | **0.80** [0.43, 1.13] | 1.54 [1.26, 2.37] |
| B02 | 8.58 [3.97, 14.11] | 5.03 [2.60, 10.98] | **0.58** [0.45, 0.79] | 2.27 [1.60, 5.04] |
| B03 | 15.00 [7.01, 15.00] | 6.51 [1.44, 12.88] | **0.91** [0.40, 1.43] | 1.63 [0.82, 2.55] |
| B04 | 8.71 [5.67, 13.42] | 2.78 [2.34, 3.82] | **0.52** [0.40, 1.04] | 1.58 [0.87, 2.10] |
| B05 | 9.72 [6.49, 14.68] | 5.68 [4.48, 6.89] | **1.17** [0.68, 1.79] | 2.70 [1.96, 3.24] |

Because `NWTV = Var(tile_means) / Mean(tile_means)^2` measures spatial concentration of threshold excess, local CDF equalization inherently flattens it (`S2` collapses to `0.52–1.17`; `E3` hugs the `1.5` cutoff on B01, B03, and B04).

## Full-Pipeline ON vs OFF Results (`qc_ablation_case_summary.csv`)

| Case | QID | Method | QC | P16 rej. | Raw P04 | QC-surv. P04 | Actual Track In | Active seg fr | Seg px | Active families | IoU vs Q0 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| B01 | Q0 | S0 | ON | 1 | 730 | 630 | 350 | 3 | 456 | `FAM_T02` | 1.000 |
| B01 | Q1 | S0 | OFF | 0 | 730 | 730 | 413 | 6 | 704 | `FAM_T02` | 0.648 |
| B01 | Q2 | S1 | ON | 0 | 819 | 819 | 396 | 7 | 982 | `FAM_T01;FAM_T06` | 0.223 |
| B01 | Q3 | S1 | OFF | 0 | 819 | 819 | 396 | 7 | 982 | `FAM_T01;FAM_T06` | 0.223 |
| B01 | Q4 | S2 | ON | 12 | 508 | 0 | **0** | **0** | **0** | none | 0.000 |
| B01 | Q5 | S2 | OFF | 0 | 508 | 508 | **0** | **0** | **0** | none | 0.000 |
| B01 | Q6 | E3 | ON | 4 | 830 | 583 | 270 | 0 | 0 | none | 0.000 |
| B01 | Q7 | E3 | OFF | 0 | 830 | 830 | 353 | **2** | **207** | `FAM_T03` | 0.000 |
| B02 | Q0/Q1 | S0 | ON/OFF | 0/0 | 497 | 497 | 475 | 9 | 5,043 | `FAM_T13` | 1.000 |
| B02 | Q2/Q3 | S1 | ON/OFF | 0/0 | 1,302 | 1,302 | 1,053 | 9 | 11,489 | `FAM_T18`/`T19` | 0.439 |
| B02 | Q4 | S2 | ON | 9 | 332 | 0 | **0** | **0** | **0** | none | 0.000 |
| B02 | Q5 | S2 | OFF | 0 | 332 | 332 | **8** | **0** | **0** | none | 0.000 |
| B02 | Q6/Q7 | E3 | ON/OFF | 0/0 | 1,110 | 1,110 | 879 | 9 | 9,596 | `FAM_T15`/`T19` | 0.526 |
| B03 | Q0/Q1 | S0 | ON/OFF | 0/0 | 79 | 79 | 0 | 0 | 0 | none | 1.000 |
| B03 | Q2 | S1 | ON | 1 | 1,709 | 1,535 | 989 | 11 | 3,423 | `FAM_T18;T21;T26` | 0.000 |
| B03 | Q3 | S1 | OFF | 0 | 1,709 | 1,709 | 1,127 | 10 | 3,839 | `FAM_T19;T26` | 0.000 |
| B03 | Q4 | S2 | ON | 17 | 621 | 0 | **0** | **0** | **0** | none | 1.000 |
| B03 | Q5 | S2 | OFF | 0 | 621 | 621 | **10** | **0** | **0** | none | 1.000 |
| B03 | Q6 | E3 | ON | 5 | 1,668 | 1,267 | 775 | 7 | 2,713 | `FAM_T15;T23` | 0.000 |
| B03 | Q7 | E3 | OFF | 0 | 1,668 | 1,668 | 941 | **12** | **3,454** | `FAM_T19;T27` | 0.000 |
| B04 | Q0/Q1 | S0 | ON/OFF | 0/0 | 264 | 264 | 128 | 6 | 1,622 | `FAM_T14` | 1.000 |
| B04 | Q2/Q3 | S1 | ON/OFF | 0/0 | 685 | 685 | 456 | 7 | 4,607 | `FAM_T32;T36` | 0.352 |
| B04 | Q4 | S2 | ON | 7 | 306 | 0 | **0** | **0** | **0** | none | 0.000 |
| B04 | Q5 | S2 | OFF | 0 | 306 | 306 | **0** | **0** | **0** | none | 0.000 |
| B04 | Q6 | E3 | ON | 3 | 690 | 424 | 276 | 4 | 2,911 | `FAM_T27;T28` | 0.330 |
| B04 | Q7 | E3 | OFF | 0 | 690 | 690 | 411 | **7** | **4,149** | `FAM_T32;T34` | 0.391 |
| B05 | Q0/Q1 | S0 | ON/OFF | 0/0 | 978 | 978 | 958 | 10 | 9,024 | `FAM_T15;T16` | 1.000 |
| B05 | Q2/Q3 | S1 | ON/OFF | 0/0 | 3,047 | 3,047 | 2,857 | 10 | 29,049 | `FAM_T13;T14` | 0.311 |
| B05 | Q4 | S2 | ON | 9 | 298 | 31 | **0** | **0** | **0** | none | 0.000 |
| B05 | Q5 | S2 | OFF | 0 | 298 | 298 | **0** | **0** | **0** | none | 0.000 |
| B05 | Q6/Q7 | E3 | ON/OFF | 0/0 | 2,562 | 2,562 | 2,321 | 10 | 23,472 | `FAM_T16;T17;T18` | 0.384 |

## Answers to Research Questions

1. **Does basic AHE (`S2`) remain ineffective without P16 Spatial QC?** **Yes.** Even with QC disabled (`Q5`), `S2` yields `0` tracks, `0` families, and `0` segmented pixels across all five benchmarks (`actual_tracking_input` = `0 / 8 / 10 / 0 / 0`).
2. **Was `S2`'s failure primarily due to QC incompatibility?** **No.** Unclipped local ECDF equalization destroys spatial coherence intrinsicaly so patches fail the `min_component_patches >= 8` tracking gate.
3. **Does robust CLAHE (`E3`) recover meaningful CME structures when QC is disabled?** **Yes.** `Q6 → Q7` restores B01 (`0 → 207 px`, 2 frames), extends B03 (`2,713 → 3,454 px`, 12 frames), and restores B04 continuity (`2,911 → 4,149 px`, 7 frames).
4. **Does `S1` (Global Median/MAD) remain comparable or better with less complexity?** **Yes.** Under QC-OFF, `S1` matches or exceeds `E3` on B01 (`982` vs `207 px`), B03 (`3,839` vs `3,454 px`), and B04 (`4,607` vs `4,149 px`), with no extra histogram parameters and much stronger NWTV separation (`2.43–6.51` vs `1.54–2.70`).
5. **Does disabling QC affect `S1` B02→B03 merging?** Yes: removing the single pair-113 QC break merges B03 back into B02 (`3 → 2` families in `Q3`).
6. **Is P16 Spatial QC measuring a property suppressed by local equalization?** **Yes.** Local CDF equalization inherently compresses tile-excess coefficient of variation (`NWTV`).

---

# Phase P6 — Independent Validation (`B06` & `B07`)

- **Status**: Complete for `V0` (`global_zscore`), `V1` (`global_median_mad`), and `V2` (`robust_masked_signed_clahe`, `N3R6`), all with P16 Spatial QC `ON` (`cutoff=1.5`).
- **Production default**: `global_zscore` preserved; `main` untouched.

## P6-A Benchmark Manifest (Selected Prior to V1/V2 Evaluation)

| Case | Role | Eval Date | Source Sequence | Total Pairs | Warmup | Eval Pairs | Max Gap (min) | Cached Catalogs |
|---|---|---|---|---:|---:|---:|---:|---|
| **B06** | Independent active 2024 period | `2024-05-10` | `may20240510_c3_test` | 138 | 48 | 43 | 180.0 | CACTus (4 events), SEEDS (40 frame rows) |
| **B07** | Independent low-activity control | `2010-12-21` | `cor2_20101221` | 138 | 48 | 48 | 180.0 (0 on eval day) | None cached (control, **not** CME-free ground truth) |

- **B06 raw RD profile**: `std med = 51.0 DN/s` (max `484.3`), `MAD med = 29.1`, `SD/MAD med = 1.70` (max `19.20`), `P99.5 med = 247.0 DN/s` (max `664.8`).
- **B07 raw RD profile**: `std med = 40.3 DN/s` (max `100.2`), `MAD med = 18.0`, `SD/MAD med = 2.03` (max `5.66`), `P99.5 med = 111.5 DN/s` (max `487.9`).

## P6-B Warmup-Only Causal Calibration (`p6_warmup_calibration.csv`)

| Case | Method | Warmup `n` | `t24_mad_k` | Calibrated `floor` | Warmup P04 med | Warmup P04 P95 |
|---|---|---:|---:|---:|---:|---:|
| B06 | V0 | 48 | 3.0000 | 0.5000 | 0.1363 | 0.7068 |
| B06 | V1 | 48 | 3.0000 | 4.5062 | 1.3384 | 6.4018 |
| B06 | V2 | 48 | 1.3344 | 0.9066 | 0.5327 | 1.0000 |
| B07 | V0 | 48 | 3.0000 | 0.5000 | 0.8709 | 2.1334 |
| B07 | V1 | 48 | 3.0000 | 1.0677 | 1.5748 | 3.5666 |
| B07 | V2 | 48 | 1.5333 | 0.4664 | 0.6335 | 0.8889 |

*Key observation*: On `B06`, extreme warmup storms collapsed `V0`'s warmup P04 median to `0.136`, triggering **10 `GLOBAL_ACTIVATION` + 2 `P16 Spatial QC` rejections** during evaluation. `V1` and `V2` both eliminated **all 12** QC rejections (`43/43` active frames).

## P6-B Consolidated `B01`–`B07` Comparison (Development vs Independent)

| Set | Case | Method | P16 rej. | GlobAct rej. | Raw P04 | Actual Track In | Active seg fr | Seg px | Families | `NWTV` med | IoU vs N0/V0 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dev | B01 | S0 (N0) | 1 | 0 | 730 | 350 | 3 | 456 | 1 | 2.52 | 1.000 |
| Dev | B01 | S1 (N1) | 0 | 0 | 819 | 396 | 7 | 982 | 2 | 2.43 | 0.223 |
| Dev | B01 | E3 (N3R6) | 4 | 0 | 830 | 270 | 0 | 0 | 0 | 1.54 | 0.000 |
| Dev | B02 | S0 (N0) | 0 | 0 | 497 | 475 | 9 | 5,043 | 1 | 8.58 | 1.000 |
| Dev | B02 | S1 (N1) | 0 | 0 | 1,302 | 1,053 | 9 | 11,489 | 1 | 5.03 | 0.439 |
| Dev | B02 | E3 (N3R6) | 0 | 0 | 1,110 | 879 | 9 | 9,596 | 1 | 2.27 | 0.526 |
| Dev | B03 | S0 (N0) | 0 | 0 | 79 | 0 | 0 | 0 | 0 | 15.00 | 1.000 |
| Dev | B03 | S1 (N1) | 1 | 0 | 1,709 | 989 | 11 | 3,423 | 3 | 6.51 | 0.000 |
| Dev | B03 | E3 (N3R6) | 5 | 0 | 1,668 | 775 | 7 | 2,713 | 2 | 1.63 | 0.000 |
| Dev | B04 | S0 (N0) | 0 | 0 | 264 | 128 | 6 | 1,622 | 1 | 8.71 | 1.000 |
| Dev | B04 | S1 (N1) | 0 | 0 | 685 | 456 | 7 | 4,607 | 2 | 2.78 | 0.352 |
| Dev | B04 | E3 (N3R6) | 3 | 0 | 690 | 276 | 4 | 2,911 | 2 | 1.58 | 0.330 |
| Dev | B05 | S0 (N0) | 0 | 0 | 978 | 958 | 10 | 9,024 | 2 | 9.72 | 1.000 |
| Dev | B05 | S1 (N1) | 0 | 0 | 3,047 | 2,857 | 10 | 29,049 | 2 | 5.68 | 0.311 |
| Dev | B05 | E3 (N3R6) | 0 | 0 | 2,562 | 2,321 | 10 | 23,472 | 3 | 2.70 | 0.384 |
| **Indep** | **B06** | **V0 (N0)** | **2** | **10** | 8,751 | 7,319 | 28/43 | 60,091 | 4 | 3.65 | 1.000 |
| **Indep** | **B06** | **V1 (N1)** | **0** | **0** | 7,621 | 6,733 | **43/43** | 57,643 | 5 | **6.62** | 0.567 |
| **Indep** | **B06** | **V2 (N3R6)** | **0** | **0** | 7,679 | 6,201 | **43/43** | 54,065 | **8** | 3.40 | 0.516 |
| **Indep** | **B07** | **V0 (N0)** | 0 | 0 | 3,817 | 3,142 | 42/48 | 22,729 | 4 | 6.03 | 1.000 |
| **Indep** | **B07** | **V1 (N1)** | 0 | 0 | 5,408 | 4,099 | 48/48 | 30,869 | **1** | 4.22 | 0.617 |
| **Indep** | **B07** | **V2 (N3R6)** | 0 | 0 | 4,950 | 3,379 | 48/48 | 25,288 | **1** | 3.09 | 0.590 |

## Final Recommendation (P6 Decision Criteria)

- **Outcome**: **Retain multiple candidates (`global_zscore` as unchanged official default; `global_median_mad` as the leading research candidate). Do NOT advance `robust_masked_signed_clahe` (`N3R6`) or `basic_signed_ahe` (`S2`).**
- **Evidence**:
  1. `V1` (`global_median_mad`) clearly generalizes on extreme-outlier / solar-maximum storm periods (`B03`, `B04`, `B06`: eliminates all `12` `B06` QC rejections with `NWTV = 6.62` and `43/43` active frames) and outperforms `V2` on simplicity, `NWTV` margin, `B01`/`B04` continuity, and less `B06` fragmentation (`5` vs `8` families).
  2. `V1` still expands footprints on calm/multi-CME cases (`B02`: `2.28×`, `B05`: `3.22×`, `B07`: `1.36×` and merges `4 → 1` families) and slightly under-captures the faint southern halo skirt at `B06 08:53 UTC` (`4,005` vs `7,090 px` for `V0`).
  3. Therefore, keeping `global_zscore` as default while advancing `global_median_mad` (alongside earlier `C1` clipped Z-score) for future event-level/quiet-sky and pre-Gaussian despiking studies is the most scientifically justified path.

## Phase N7 — Meeting-Driven Adaptive Normalization Benchmark Pilot (9 Cases × 3 Variants)

Continuing from `3600165`, the frozen 38-case `adaptive_normalization_benchmark_v2.csv` (from `experiment/lasco-validation` commit `def0e81`) was audited and a **9-case × 3-variant stratified pilot** (**27 full-pipeline runs**) was executed under `results/n7_meeting_benchmark_pilot_001/`.

- **Scripts**: `scripts/build_n7_pilot_inputs.py`, `scripts/run_n7_pilot.py`
- **Tests**: `tests/test_n7_pilot.py`
- **Upstream inputs**: 999 unique frames extracted read-only via DMLab memory-mapped extractor (`143.37 MiB` compressed NPZ, `34.26 s`), providing **64–96 causal warmup frames** (`48h` preceding context) per case.
- **Baseline reproduction audit (`baseline_reproduction_audit.csv`)**: `N0` (`global_zscore`) uses exact production stages and parameters as a **matched-window 48h-warmup baseline**; exact annual tracking-state equivalence is explicitly **not** claimed.
- **Total pilot runtime / storage**: `735.98 s` (~12.3 min) for 27 full runs + 9 synchronized panels; `862 MiB` on disk.

### Key Pilot Findings (`pilot_variant_comparison.csv`)

| Case | Category | `N0` px (fam) | `N1` px (fam, IoU) | `N3R6` px (fam, IoU) |
|---|---|---:|---:|---:|
| `LF_007_S1` | Simple isolated | 6,721 (7) | 14,842 (8, 0.434) | 11,166 (14, 0.392) |
| `LF_051_S2` | Fast ≥1,000 km/s | 23,334 (4) | 44,837 (13, 0.512) | 33,403 (12, 0.396) |
| `LF_009_S3` | Slow ≤300 km/s | 5,042 (2) | 17,798 (6, 0.283) | 22,091 (5, 0.228) |
| `LF_029_S7` | Narrow ≤30° | 12,918 (7) | 31,820 (6, 0.399) | 31,506 (14, 0.392) |
| `LF_033_S8` | Multiple ≤2h | 7,561 (11) | 20,466 (8, 0.369) | 18,105 (18, 0.257) |
| `LF_039_S9` | Complex | 18,163 (8) | 26,868 (6, 0.665) | 32,404 (11, 0.533) |
| `LF_065_S10R` | Catalog-quiet | 306 (4) | **982 (3, 0.209)** | **0 (0, 0.000)** |
| `FAINT_HIST_B01` | Faint screening | 428 (4) | **1,158 (4, 0.198)** | **0 (8, 0.000)** |
| `HIST_20101212_B05` | Hist. multiple | 9,017 (9) | 28,184 (9, 0.320) | 27,385 (10, 0.329) |

### Decision Gate & Limitations
- **STOP after pilot** (full 38-case benchmark not launched yet).
- **N1 (`global_median_mad`)**: Increases coverage on faint/slow/multiple cases, **but** triples quiet-day pixels (`306 -> 982 px` on `LF_065_S10R`) and fragments `LF_051_S2` (`4 -> 13` families, `R²: 0.692 -> 0.202`).
- **N3R6 (`robust_masked_signed_clahe`)**: Completely suppresses `LF_065_S10R` (`0 px`), **but** also drops `FAINT_HIST_B01` to `0 px` and ran at fallback `t24_k=1.0, abs_floor=0.0` (must fix `_fit_k_for_quantile` calibration before full 38-case evaluation).
- **Metric audit caveat**: `qc_pass_frames` / `qc_reject_frames` columns recorded `0` due to a summary column-name mismatch (`qc_status`); inspect `normalized_qc_decisions.csv` directly before full benchmark.
- Human visual review remains `PENDING_HUMAN_REVIEW`.

## Phase N7-AHE-T — Simple Signed AHE with Percentile-Based Causal T24 Threshold

Continuing from `2a4a17f`, an optional causal `percentile` T24 threshold (`T24 = quantile(history, q)`) was added in `cme_pipeline/stages/detection/temporal_threshold.py` (leaving production `median_mad` untouched) and tested across **5 pilot cases × 5 variants (25 full-pipeline runs)** under `results/n7_simple_ahe_percentile_001/`.

- **Warmup-only calibration (`percentile_calibration.csv`)**: Target `N0` warmup raw P04 activation rate = **`1.484%`**. Frozen primary percentile for `basic_signed_ahe`: **`q* = 0.90`** (`warmup rate = 1.328%`, `median T24_p04 = 0.9723`).
- **Authoritative QC source**: `normalized_qc_decisions.csv` (resolving the N7 reporting mismatch).

### 5×5 Pilot Comparison (`pilot_variant_comparison.csv`)

| Case | `V0` Z+MAD px (qcrej) | `V1` Z+P90 px (qcrej) | `V2` Med/MAD px (qcrej) | `V3` AHE+MAD raw/px | `V4` AHE+P90 raw / qcrej / px |
|---|---:|---:|---:|---:|---:|
| `LF_007_S1` | 6,622 (0) | 9,648 (3) | 14,794 (0) | 0 / 0 | **880** / **22/24** / **0** |
| `LF_051_S2` | 23,491 (0) | 23,475 (0) | 45,113 (0) | 0 / 0 | **1,103** / **22/24** / **0** |
| `LF_065_S10R` | 306 (0) | 0 (13) | 982 (1) | 0 / 0 | **1,893** / **43/48** / **0** |
| `FAINT_HIST_B01` | 428 (1) | 913 (5) | 1,158 (0) | 0 / 0 | **509** / **12/12** / **0** |
| `HIST_20101212_B05` | 9,017 (0) | 11,257 (0) | 28,348 (0) | 0 / 0 | **333** / **9/10** / **0** |

### Decision Gate Answers
1. **Does percentile T24 resolve the raw AHE detection failure?** **Yes** — `V3` had `T24_p04 = 1.26–1.32 > 1.0` (100% frames saturated, `0` raw patches), whereas `V4` (`q*=0.90`, `abs_floor=0.0`) reduced `T24_p04` to `0.967–0.973` (`0%` > 1.0) and restored `333–1,893` raw active patches across all 5 cases.
2. **Which remaining pipeline mechanisms block `V4`?** **P16 Spatial QC** rejected **108 / 118 eval frames (`91.5%`)**, resulting in **`0` final segmented pixels** on all 5 cases. In addition, `outer_p95` (`0.984–0.987`) exceeded `T24_p04` (`0.967–0.973`) on every case, compressing scores near the `1.0` ceiling.
3. **Background amplification:** `V4` generated **`1,893`** raw patches on catalog-quiet `LF_065_S10R` (more than `LF_007_S1` `880` and `LF_051_S2` `1,103`), demonstrating strong local background equalization noise on quiet frames.
4. **Effect of T24 alone (`V0` vs `V1`):** Switching `global_zscore` to `P90` increased `B01` (`428 -> 913 px`) and `S1` (`6,622 -> 9,648 px`) while suppressing quiet `LF_065_S10R` (`306 -> 0 px`).
5. **Recommendation:** Do **not** replace `global_zscore` with `basic_signed_ahe` for the full 38-case benchmark without first resolving P16 Spatial QC incompatibility and quiet-day over-activation.

## Phase N7-AHE-Q — Simple Signed AHE without Detection QC (5-Case Pilot)

Continuing from `cf6484c`, `V0`/`V4` were reused and three QC-free conditions were executed under `results/n7_simple_ahe_noqc_001/` (`scripts/experiment_n7_ahe_noqc.py`):
- **`V5`**: `basic_signed_ahe` + `P90` T24 (`abs_floor=0.0`), **P16 Spatial QC OFF** (Global QC ON).
- **`V6`**: `basic_signed_ahe` + `P90` T24 (`abs_floor=0.0`), **ALL detection QC OFF**.
- **`V7`**: `global_zscore` + `MAD k=3.0` (`abs_floor=1.0`), **ALL detection QC OFF**.

*(Implementation note: `p16_qc_tracking_input.py` rejects frames with `var < cutoff`, so P16 Spatial QC was truly disabled by passing `det_raw` directly into `load_live_tracking_input(det_raw)`.)*

### Definitive Results (`pilot_variant_comparison.csv`)

| Case | `V4` AHE+QC ON raw / ti / px | `V5` AHE No-P16 raw / ti / px | `V6` AHE No-QC raw / ti / px | `V7` Z No-QC raw / ti / px |
|---|---:|---:|---:|---:|
| `LF_007_S1` | 880 / 0 / 0 | 880 / **0** / **0** | 880 / **0** / **0** | 953 / **701** / **6,622** |
| `LF_051_S2` | 1,103 / 9 / 0 | 1,103 / **9** / **0** | 1,103 / **9** / **0** | 3,327 / **2,954** / **23,491** |
| `LF_065_S10R` | 1,893 / 0 / 0 | 1,893 / **0** / **0** | 1,893 / **0** / **0** | 1,053 / **198** / **306** |
| `FAINT_HIST_B01` | 509 / 0 / 0 | 509 / **0** / **0** | 509 / **0** / **0** | 772 / **426** / **667** |
| `HIST_20101212_B05` | 333 / 0 / 0 | 333 / **0** / **0** | 333 / **0** / **0** | 977 / **957** / **9,017** |

### Scientific Conclusion (Case Closed on Simple Signed AHE)
- Even with **ALL detection-level QC completely disabled (`V5` & `V6`)**, **`basic_signed_ahe` produces `0` final segmented pixels across ALL 5 pilot cases.**
- Out of **`4,718` total raw active P04 patches**, **only `9` patches (`0.19%`)** survive the pre-tracking minimum connected-component gate (`min_component_patches = 8`).
- Under identical QC-free conditions, **`V7` (`global_zscore`) preserves full coherent CME segmentation** (`306–23,491 px`).
- Therefore, simple signed AHE's failure is **not** solely caused by `T24` saturation or P16 Spatial QC — it is an **intrinsic loss of spatial coherence** under unclipped local ECDF equalization.
