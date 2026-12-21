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
