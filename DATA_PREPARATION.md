> **Calibration update (November 2026):** The production STEREO-A pipeline
> uses `Calibration/cor2A_mask.fts` exclusively as its default raw-FITS mask.
> The older `cor2_mask.fts` was incorrectly used for historical comparisons;
> its results are retained for provenance, not as the official scientific
> baseline. Any archived frozen-reference numeric comparison must be
> interpreted accordingly. See [Quick Start](QUICK_START.md).
>
## Frozen Stage 26 source reconciliation (2010-12-12)

The uploaded original `run_historical_d7_segmentation.py` is the 2010
reproduction source. The current code now uses its **native 2048x2048
`Calibration/cor2_mask.fts`**, block-average to 256x256 (>=0.95), isolates
the central connected invalid occulter, reprojects the mask and occulter
using **each source FITS image WCS**, and combines the projected pair masks.
The mask FITS itself has no WCS and must never be separately interpreted
as a celestial WCS. North-up target is the median original world-to-pixel
solar center and absolute input `CDELT`; it does not negate X.

Pass `--frozen-reference-pairs` to reconstruct only the exact 60 pairs
from the original frozen RD manifest (28 warmup pairs on Dec 11 and
32 evaluation pairs on Dec 12). It also activates the reference's
23.9-hour numeric-jitter warmup guard for historical C0 only. The 60
selected pairs are drawn from available source FITS by filename with
strict 30-minute tolerance. This is a *reproduction mode*, not the
general month/date analysis selection policy.

**Current behavior:** all newly computed raw-FITS preprocessing defaults to
the verified `Calibration/cor2A_mask.fts`. Historical `cor2_mask.fts` runs
are archived for old-mask reproducibility only. Do not replace COR2-A
with a similarly named old mask when processing STEREO-A observations.

**Validation is pending execution:** these changes have been committed to
the development branch, but real FITS numerical equivalence to the
frozen RD, validity mask, T24 and detection masks has not been demonstrated.

## 2010-12-12 independent C0 reproduction check

The frozen reference manifest uses a **24m24s** phase, not the May 2024
default of 23m54s. Always specify `--phase-sec 1464` for this check:

```bash
python -m cme_pipeline prepare-data --date 20101212 \
  --source download --phase-sec 1464 --warmup-days 2 \
  --frozen-reference-pairs --preprocess --detect c0 --denoiser gaussian

python scripts/validate_20101212_c0.py \
  --science-dir runs/data_prep_20101212_d7/preprocessed \
  --detection-dir runs/data_prep_20101212_d7/detection_c0_gaussian \
  --output-dir runs/c0_20101212_validation
```

Inspect `summary.json` and `per_pair_comparison.csv`.
The reference includes 60 pairs across December 11 and 12; compare
December 12 pairs by UTC timestamps, with December 11 reference rows
retaining their global frozen-array index. This validation is not
already executed. Exact C0 patch equality cannot be expected unless
the physical RD, WCS, denoising, patch activity and hierarchy all
match the frozen recipe. A scalar comparison is diagnostic only and
does not prove equivalence between DN/s and the frozen DN array.

# Data Preparation: Input Contract and Integration Plan

**Development status:** the `feature/data-preparation` branch implements **d7 acquisition, strict cadence selection, No-MSB North-up RD and an initial C0/C3 detector replay**. A numerical reference comparison and availability-aware Tracking handoff are still required; the `main` Frozen Benchmark is unchanged.

## Target workflow

```text
Date (YYYYMMDD)                         Researcher-supplied COR2 FITS
       |                                           |
  NASA STEREO archive                          Local input folder
       |                                           |
       +------------------+------------------------+
                          |
                Data acquisition & inventory
                          |
           FITS calibration, timestamp ordering,
             image QC and WCS normalization
                          |
           North-up running-difference (RD) +
           valid-pixel masks + observation manifest
                          |
         Per-scale patch P95 statistics + causal T24
                          |
       C3 QC-first 16 -> 8 -> 4 hierarchical detection
                          |
           DetectionOutput shared interface
                          |
     A3/A4/A5b Tracking -> Recovery -> Family Association
              -> Gates -> Segmentation
              -> CME Products -> External Validation*
```

*External validation currently expects the frozen 2010-12-12 reference catalogs and will require a separate **date-aware optional mode** for other dates.

## Current commands (implemented)

Select **d7 only** from a local COR2 FITS directory, validate `DATE-OBS` against
the timestamp in the FITS filename, and record strict 30-minute pairs and gaps:

```bash
python -m cme_pipeline prepare-data --date 20240510 \
  --source local --input-dir /path/to/d7_images --preprocess
```

Download only `_d7c2` image files from the NASA STEREO-A INS_DATA
`L0/a/img/cor2/<YYYYMMDD>/` archive, then run the same selection:

```bash
python -m cme_pipeline prepare-data --date 20240510 --source download --preprocess
```

The default `--product d7` is now the intended data stream; an explicit
`--phase-sec 1434` reproduces the historic May 2024 phase (23m54s).
This default phase is **not validated as universal**. Changing the date alone
does not guarantee a usable cadence, and a mismatch intentionally raises an error.

Output is `runs/data_prep_<date>_d7/input_manifest.json`, including all
qualified d7 FITS files, selected observations, strict 30-minute pairs and
nonbridged gaps. Downloads reside in `raw/d7/<date>/` within the same run.
The manifest is marked `INVENTORIED_NOT_PREPROCESSED`.

**Not implemented yet:** availability-aware Recovery/Association/Gates/Segmentation/Products on live dates. C0/C3 and RD preprocessing code is implemented but requires a real-data numerical regression run. Do not
treat an input manifest as a detector result.

## No-MSB / North-up outputs (`--preprocess`)

The new science arrays appear under
`runs/data_prep_<date>_d7/preprocessed/`:

```text
north_up_RD_DNs_per_second.npy     # float32 [N,256,256] DN/s
north_up_pair_valid_masks.npy     # bool [N,256,256]
target_wcs_header.txt             # fixed solar-centered North-up WCS
01_rd_manifest.csv                # pair UTC start/end, source paths, dt
preprocessing_metadata.json       # units, method provenance, status
```

`Calibration/cor2_mask.fts` must have a valid WCS and must reproject
to a usable mask on the selected grid. Override with `--mask-path` when
necessary; do not bypass occulter masking silently.

The calibration path follows legacy `scc_img_trim`, EXPTIME correction,
SEBIP and bias removal; **get_calfac(MSB) is never called**.
Registered North-up imaging is performed before pair subtraction.
Only exactly matched 1800 +/- 2 s pairs enter the RD stack; missing
30-minute intervals are recorded but never bridged.

**Scientific verification still required:** legacy FITS trim orientation,
solar WCS plate-scale fidelity, occulter mask footprint, and a framewise
comparison to previously generated No-MSB RD. The output is explicitly
named `DNs_per_second` to avoid misrepresenting it as frozen 2010 raw DN.

**24-hour warmup warning:** Selecting a single date alone does not
supply a full preceding 24-hour score history. A date-window or
previous-day warmup fetch must be added before C3 can provide routine
valid detections throughout the requested day.

## C0 / C3 detector runs (newly implemented, unverified on NASA FITS)

Run **C3 (default target detector)** on a requested day, with the preceding
two UTC days fetched for causal T24 warmup:

```bash
python -m cme_pipeline prepare-data --date 20240510 \
  --source download --preprocess --detect c3
```

To compare C0 **on exactly the same RD arrays** without downloading or
preprocessing a second time:

```bash
python -m cme_pipeline detect-data \
  --preprocessed-dir runs/data_prep_20240510_d7/preprocessed \
  --method c0 --date 20240510
```

A separate C3 replay on the same RD is also available via
`detect-data --method c3`, provided that detector's output directory
does not already exist (writes are intentionally overwrite-protected).
For local FITS, use `--source local --input-dir /path/to/three_days_of_d7`
on the initial preparation command.

The `--detect` flag defaults to **two preceding UTC dates** (configurable
with `--warmup-days`). A local directory must include those earlier dates
itself; files are selected from the requested window using FITS `DATE-OBS`.
With no warmup, frames are explicitly marked `WARMUP` and not silently
represented as usable detections. The 2010 Frozen Baseline is unchanged.

New detector artifacts:

```text
runs/data_prep_<date>_d7/detection_c3_gaussian/
  patch_state_p04.npy           # [N,64,64] signed int8: -1, 0, 1
  patch_component_labels.npy    # [N,64,64]; -1 on unavailable frames
  frame_detection_summary.csv   # UTC, T24, floor, activation QC, status
  detection_metadata.json       # detector, warmup and provenance
```

`--detect c0` writes `detection_c0_gaussian/` instead. Alternative
`--denoiser median` is supported. Detector runs cover warmup and analysis
observations; `in_requested_date` in the summary identifies requested
day rows. The C0 output uses an explicit unavailable sentinel during warmup
for interface safety, unlike legacy archival C0 saved-empty convention.

**Scientific qualification:** C0 and C3 are **algorithmic reimplementations**
from research source, not yet numerically regression-matched to the frozen
C0/C3 reference masks. Preprocessing and detection have not yet been tested
end-to-end on real NASA FITS. Tracking is not wired to the new arrays; its
active-mask contract currently cannot represent C3 `-1` observations
without an availability-aware adapter. Do not treat these results as a
validated finished CME catalog.

## Availability-aware live Tracking (A3/A4/A5b)

Once C3 Detection exists, run the currently supported live tracking methods
**without loading the frozen 2010 inputs**:

```bash
python -m cme_pipeline track-data \
  --date 20240510 \
  --detection-dir runs/data_prep_20240510_d7/detection_c3_gaussian \
  --method a5b
```

Use `--method a3` or `--method a4` to compare tracking algorithms.
`track-data` invokes the existing tracking stages with an explicit
`DetectionOutput`; it never loads the 2010 E1 frozen track table.

The `live_tracking_input.py` adapter enforces the detector tri-state
contract: valid frames contain 0/1 patch observations, while `WARMUP`,
`NO_HISTORY`, `MISSING_DATA`, and `GLOBAL_ACTIVATION` frames retain -1
unavailability in component labels and status metadata. The downstream
tracker's Boolean patch grid is intentionally always false on unavailable
frames **but not interpreted as valid no-CME evidence**. On an unavailable
observation, A3/A4/A5b skip track matching and do not increment missed
frames; the next usable observation still applies the original maximum
cadence-gap timeout measured since the previous usable observation.
An actual VALID frame with no detections continues to count as a missed
observation. Frozen 2010 inputs without status fields retain unchanged
tracking behavior.

Outputs under `runs/live_20240510_c3_a5b/` include:
`tables/live_observation_manifest.csv`, `tables/live_tracking_states.csv`,
and `tracking_metadata.json`. These are Tracking artifacts only, not
an independently validated CME catalog.

**Caution:** This is a first integration. C0/C3 regression against the
historical reference masks, real NASA FITS end-to-end test and downstream
Recovery/Association/Gates/Segmentation/Products validation remain pending.
Warmup days contribute eligible tracking observations as well as threshold
history, so analysis-window attribution must be verified before catalog
publication. Original Frozen 2010 benchmark remains unchanged.

## Intended detector variants

- `c0` — baseline Dynamic-T detector from
  `stereo_cor2_dev/segmentation_pipeline/05_run_dynamicT_detection.py`
  (historical neighboring-parent refinement).
- `c3` — intended **default** for future science runs, from
  `one_month_preprocessing_detection_survey/09_frame_median_floor_qc/`
  (pure hierarchy, pre-floor global-activation QC, p04-only floor, -1 unavailable).
- Frozen 2010 benchmark — unchanged in `main`; loading frozen masks is not
  equivalent to replaying either algorithm on new FITS.

## Canonical acquisition and preparation sources

1. `stereo_cor2_dev/download_1M.py` identifies STEREO-A COR2 `_d7c2`
   files from INS_DATA. This filtering is reused in the current entry point.
2. `stereo_cor2_dev/segmentation_pipeline/01_select_d7_30min.py` checks
   header/filename timestamps and the 1800 ± 2 second cadence. This
   algorithm is adapted to arbitrary requested dates with configurable phase.
3. `segmentation_pipeline/16_no_MSB_preprocessing.py`: trim, EXPTIME,
   SEBIP, bias correction. Preserve **DN/s**, do not multiply MSB factor.
4. `handover_archive/preprocessing/reproject.py`: fixed North-up WCS and
   footprint. Reprojection order and calibration provenance require a
   science regression test before use.
5. `segmentation_pipeline/17_no_MSB_RD.py`: strictly paired RD, no gap bridge.
6. C0 from stage 05 and C3 from its isolated experiment; implement with
   shared RD/P95/T24 inputs so scientifically meaningful comparisons are possible.

## Existing code surveyed

| Existing component | What it actually does | Gap before new-date detection |
| --- | --- | --- |
| Historical `preprocessing/download.py` | Downloads separate Beacon/science image and sequence archive products for a hard-coded date / interactive prompt | Reusable API, strict date handling, explicit product selection and provenance |
| Historical `preprocessing/1_beacon_gcs.py` | Raw Beacon image Z-score RD | Not scientifically equivalent to frozen 2010 north-up RD DNs |
| Historical `preprocessing/2_beacon_cmad.py` | Sequence L1 / CMAD pB synthesis + Z-score RD | Depends on background/calibration availability; groups every three sorted FITS without independent polarization/time checks |
| Historical `preprocessing/3_science_hv.py` | Science raw trim + exposure-normalized simple running difference | Not the frozen calibration/geometry process |
| Historical `preprocessing/4_science_cmad.py` | Science sequence pB / CMAD + Z-score RD | Same calibration, polarization grouping and alignment concerns |
| `cme_pipeline/stages/detection/frozen_detection.py` | Loads 2010-12-12 north-up `RD_DNs.npy`, valid masks, thresholds, and precomputed patch grids/labels | Hardcoded 2010 paths; does **not** generate detector inputs from raw data |
| `feature/c3-detection-stage` | Pure per-frame QC-first 16/8/4 gating and 8-connected components | No FITS loading, multiscale P95 scoring, causal T24 history, or dataset adapter |
| `cme_pipeline/stages/tracking/v01_baseline_tracking.py` | E1 tracking uses **frozen precomputed track-state CSV** | Cannot be used to track previously unseen observations |
| A3/A4/A5b tracker stages | Implement actual detection-component tracking from `DetectionOutput` when supplied | Need an upstream detector stage to supply a date-specific `DetectionOutput` |

## Next integration steps

1. Choose a documented **canonical science-image stream** (e.g., L0 science raw vs polarization sequences) and reproduce an exact North-up RD DN preprocessing path with WCS, cadence gaps, valid masks and instrument calibration. Avoid reusing display-only Z-score images as detector inputs.
2. Build multiscale patch scores and strictly causal trailing T24 thresholds; call the already-isolated C3 kernel, retaining explicit `WARMUP`, `NO_HISTORY`, `MISSING_DATA` and `GLOBAL_ACTIVATION` states rather than encoding them as empty detections.
3. Map complete resulting arrays, manifests and WCS to `DetectionOutput`. Verify shapes: `(N, 256, 256)` RD/masks, `(N, 64, 64)` 4-pixel grid and components.
4. Add source-mode dispatch to the pipeline while leaving `frozen` the default; only allow `a3`, `a4`, `a5b` on new data until E1 is generalized. Do not fall back to 2010 files for a non-2010 date.
5. Make external validation optional when date-specific catalogs have not been provided. Run a controlled end-to-end new-date experiment, check provenance, and document exact data requirements.

No numbers from the frozen 2010 benchmark are claimed for new dates. Installation, the local-input tests and the download HTTP path still require runtime verification.


## Optional RD diagnostic PNGs (read-only)

Preprocessing continues to save the unchanged RD and validity mask arrays by
default. To request diagnostic PNGs **during a new preparation run**, add
`--visualize-rd` alongside `--preprocess`; this saves three evenly spaced
frames from the requested UTC date (warmup excluded). Add
`--rd-all-frames` to render every requested-date RD pair.

For **existing preprocessed data**, such as the May 2024 raw-replay test,
do not rerun preprocessing:

```bash
python -m cme_pipeline visualize-rd \
  --preprocessed-dir runs/may2024_raw_test/preprocessed \
  --date 20240509
```

To choose another sampling density, pass `--max-frames 5`; to render all
requested-date RD frames, pass `--all-frames`. Optional
`--output-dir` selects a different image destination.

Existing images can be explicitly replaced with `visualize-rd --overwrite` (this\nonly changes diagnostic PNG files, never the underlying science arrays).\n\nImages are stored in `<run>/visualizations/rd/` by default, outside the
preprocessed science data. Diagnostic style follows the white-background inspection plot: square image,\nX/Y pixel axes, vertical colorbar, UTC end-time title, `coolwarm`,\ninvalid/nonfinite pixels black, fixed `[-600,+600]` DN/s scale. Saturated
display colors are not numeric clipping of the saved arrays. Existing PNGs are not silently overwritten unless `--overwrite` is used. This functionality has no effect on C0/C3 detection or tracking.
