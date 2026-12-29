# SOHO/LASCO Temporal Validation Research (Phase L0–L2)

- **Branch**: `experiment/lasco-validation` (branched from `origin/main` at `3e386599b552fd413086a294c24d79655e6b8f6b`)
- **Worktree**: `~/stereo_cor2_lasco`
- **Results Directory**: `~/stereo_cor2_lasco/results/l0_l2_catalog_investigation_001/`
- **Scope**: Phase L0–L2 only (catalog investigation, coverage/outage audit, and exploratory B01–B07 cross-check). No final matching algorithm, optimized tolerance, annual-scale matching, or ground-truth precision/recall/F1 metrics are implemented in this phase.

> **Scientific Interpretation Rule**: SOHO/LASCO CDAW is an **independent reference catalog**, **not** definitive ground truth for STEREO-A COR2 detection or segmentation. Temporal proximity is not proof of event identity; unmatched STEREO-A events are not automatically false positives; unmatched LASCO events are not automatically false negatives; direct cross-spacecraft pixel-mask IoU is inappropriate.

---

## 1. Phase L0 — Official SOHO/LASCO CDAW v2 Catalog Investigation

### 1.1 Data Sources & Acquisition Provenance

Official monthly machine-readable text tables from CDAW `UNIVERSAL_ver2`:

- Base URL: `https://cdaw.gsfc.nasa.gov/CME_list/UNIVERSAL_ver2/text_ver/`
- Catalog index: `https://cdaw.gsfc.nasa.gov/CME_list/` (archived locally to `external_catalogs/lasco_cdaw/documentation/cdaw_cme_list_index.html`, 39 KB)
- Monthly index: `https://cdaw.gsfc.nasa.gov/CME_list/UNIVERSAL_ver2/text_ver/` (archived to `cdaw_ver2_index.html`, 76,693 bytes)
- Acquisition note: `cdaw.gsfc.nasa.gov` intermittently resets rapid/default Python `urllib` connections (`RemoteDisconnected`). Downloading via `curl -4 --http1.1` with a browser-like `User-Agent` and retry/backoff succeeded reliably.

| Month | Raw File | Bytes | SHA-256 (prefix) | Parsed Events | Status |
|---|---|---:|---|---:|---|
| `2009_12` | `external_catalogs/lasco_cdaw/raw/univ2009_12.txt` | 9,531 | `253dfef616b3` | 77 | Downloaded & parsed |
| `2010_12` | `external_catalogs/lasco_cdaw/raw/univ2010_12.txt` | ~15 KB | `9ecc6e72895c` | 122 | Downloaded & parsed |
| `2024_05` | `external_catalogs/lasco_cdaw/raw/univ2024_05.txt` | ~22 KB | `df099b41cb0b` | 192 | Downloaded & parsed |
| **Total** | `processed/lasco_cdaw_benchmark_months.csv` | — | — | **391** | Combined normalized table |

Full metadata and SHA-256 checksums are recorded in `external_catalogs/lasco_cdaw/metadata/download_manifest.json`.
Header of `univ2009_12.txt` reports `LAST UPDATED: 2026/11/19 18:48`.

### 1.2 Catalog Structure & Field Definitions

Each event row in `univYYYY_MM.txt` uses fixed-format whitespace columns:

| Col | Name | Normalized CSV Field | Units / Convention |
|---:|---|---|---|
| 0 | Date | `first_appearance_utc` | `YYYY/MM/DD` → ISO-8601 UTC |
| 1 | Time | `first_appearance_utc` | `HH:MM:SS` UTC (first LASCO appearance, **not** physical solar launch time) |
| 2 | Central PA | `cpa_deg`, `is_halo` | Degrees CCW from solar North; `Halo` sets `cpa_deg=NaN, is_halo=True` |
| 3 | Width | `angular_width_deg` | Degrees (`360` for Halo CMEs) |
| 4 | Linear Speed | `linear_speed_km_s` | km/s (plane-of-sky linear fit) |
| 5–7 | 2nd-order speeds | `speed_2nd_{init,final,20rsun}_km_s` | km/s (initial, final, at 20 R☉) |
| 8 | Acceleration | `acceleration_m_s2` | m/s² (`*` marks uncertain fit → `measurement_uncertain=True`) |
| 9 | Mass | `mass_g` | g (`-------` preserved as `NaN`) |
| 10 | Kinetic Energy | `kinetic_energy_erg` | erg (`-------` preserved as `NaN`) |
| 11 | MPA | `mpa_deg` | Measurement Position Angle (deg) |
| 12+ | Remarks | `quality_remarks` + boolean flags | `is_poor_event`, `is_very_poor_event`, `is_only_c2`, `is_only_c3`, `is_partial_halo` |

Missing values (`----`, `-------`, etc.) are strictly preserved as `NaN` with no invented replacements.

### 1.3 Temporal-Offset Physics & Geometry Factors (Why Fixed `Δt` Cannot Be Assumed Yet)

Cross-spacecraft first-appearance differences `Δt = t_LASCO - t_STEREO` are affected by:

1. **Coronagraph FOV & occulting disk**: LASCO C2 (`~2–6 R☉`) and C3 (`~3.7–30 R☉`) vs STEREO-A COR2 (`~2.5–15 R☉`).
2. **Observation cadence**: STEREO-A beacon RD cadence is ~30 min in these runs; LASCO C2/C3 cadence is typically ~12 min (C2) when healthy, with occasional gaps.
3. **Spacecraft viewing angle & projection**: Plane-of-sky height, apparent speed, and CPA differ depending on the separation angle between STEREO-A and SOHO (e.g., ~63° in Dec 2009 per MVCC metadata `sepAngle=63`, near-quadrature in Dec 2010, and close to Sun-Earth line in May 2024).
4. **Detection criteria & catalog completeness**: Automated beacon detection vs manual CDAW inspection; faint/narrow/C2-only events may be flagged `Poor` or `Very Poor`.
5. **Observation gaps / outages**: A gap at either spacecraft shifts or suppresses the recorded first-appearance timestamp.

Therefore, this phase uses **broad exploratory windows** (`±24 h` for nearby-event listing, `±12 h` for pairwise comparison rows) without fixing a final matching tolerance.

---

## 2. Phase L1 — Observation Availability & Outage Audit

### 2.1 STEREO-A COR2 Coverage (from `01_rd_manifest.csv`)

| Benchmarks | RD Pairs | Start UTC (pair end) | End UTC (pair end) | Median Δt / Cadence | Max Gap (min) | Gaps > 60 min | Gaps > 180 min |
|---|---:|---|---|---|---:|---:|---:|
| B01, B02, B03 | 143 | `2009-12-14T00:54Z` | `2009-12-16T23:54Z` | 30.0 / 30.0 min | 30.0 | 0 | 0 |
| B04 | 191 | `2009-12-14T00:54Z` | `2009-12-17T23:54Z` | 30.0 / 30.0 min | 30.0 | 0 | 0 |
| B05 | 97 | `2010-12-10T00:54Z` | `2010-12-12T23:54Z` | 30.0 / 30.0 min | **270.0** | **9** | **5** |
| B06 | 138 | `2024-05-08T00:53Z` | `2024-05-10T23:53Z` | 30.0 / 30.0 min | **180.0** | **1** | **1** |
| B07 | 138 | `2010-12-19T00:54Z` | `2010-12-21T23:54Z` | 30.0 / 30.0 min | **180.0** | **1** | **1** |

Key benchmark-overlapping STEREO-A gaps:
- **B05 (`colleague_20101212_verify`)**: **270-minute (4.5 h) gap** at `2010-12-12T00:54Z → 05:24Z` immediately **before** the B05 evaluation window, plus a 240-min gap at `2010-12-12T14:54Z → 18:54Z`. This directly truncates early onset visibility for B05.
- **B06 (`may20240510_c3_test`)**: **180-minute (3.0 h) gap** at `2024-05-10T11:53Z → 14:53Z` right in the **middle** of the B06 evaluation day, separating pre-gap (`FAM_T15`/`T18`) and post-gap (`FAM_T18`/`T26`) families.
- **B07 (`cor2_20101221`)**: 180-min gap occurred during warmup (`2010-12-20T00:54Z → 03:54Z`); the evaluation day `2010-12-21` has 0 gaps.

Full gap list: `results/l0_l2_catalog_investigation_001/stereo_gaps.csv`.

### 2.2 SOHO/LASCO C2/C3 Observation Availability (Limitation)

- The optional CDAW `data_gap.txt` URLs (`UNIVERSAL/text_ver/data_gap.txt` and `UNIVERSAL_ver2/text_ver/data_gap.txt`) were **unavailable** (connection reset / not present).
- No official image-level LASCO C2/C3 FITS observation manifest was downloaded in this phase.
- **Strict L1 distinction**:
  - When a CDAW event exists inside a window, we label availability `EVENT_PRESENT_INDEX_UNAVAILABLE` (proves LASCO observed at least around that event, but does not establish completeness).
  - When no CDAW event exists, we label availability `UNKNOWN_INDEX_UNAVAILABLE` (**never** inferred as an outage or confirmed CME-free sky).
- **Recommended outage handling for Phase L3**: acquire official SOHO/LASCO image-level observation indexes (e.g., SDAC/VSO/CDAW `C2`/`C3` daily file lists) before classifying any unmatched STEREO-A event.

---

## 3. Phase L2 — Benchmark Cross-Check (B01–B07)

All outputs are saved under `results/l0_l2_catalog_investigation_001/`:
- `stereo_family_events.csv` (STEREO-A admitted families from `E0`/`V0` Global Z-score and `E2`/`V1` Global Median/MAD)
- `lasco_nearby_events.csv` (63 nearby LASCO CDAW events within `±24 h` of B01–B07 windows)
- `same_spacecraft_catalog_events.csv` (36 cached CACTus/SEEDS/MVCC events)
- `l2_benchmark_comparison.csv` (117 exploratory pairwise rows with signed `Δt = t_LASCO - t_STEREO`)
- Timeline figures:
  - `figures/timeline_B01_B04.png`
  - `figures/timeline_B05.png`
  - `figures/timeline_B06.png`
  - `figures/timeline_B07.png`

### 3.1 Summary of Specific Benchmark Findings

| Case | Window (UTC) | STEREO-A E0/V0 (Z-score) | STEREO-A E2/V1 (Median/MAD) | Nearby LASCO CDAW v2 Events | Same-Spacecraft Cache | Interpretation |
|---|---|---|---|---|---|---|
| **B01** | `2009-12-15 00:24–06:24` | `FAM_T02` (`01:54`, 456 px) | `FAM_T01` (`01:24`, 763 px), `FAM_T06` (`05:24`, 219 px) | **None within ±12 h** (nearest: `12-14 08:54`, `12-15 21:30 PA262 124 km/s`) | **SEEDS** `P250` (`01:24`); no CACTus/MVCC | No LASCO counterpart in ±12 h; **not** evidence of a false positive (index unavailable, and SEEDS reports an event at `01:24`). |
| **B02** | `2009-12-16 02:54–06:54` | `FAM_T13` (`02:54`, 5,043 px) | `FAM_T18` (`02:54`, 15,515 px) | **`2009-12-16 04:30 HALO`** (`276 km/s`, `Δt = +1.59 h`) | CACTus `P80`, SEEDS `P77`, MVCC `P73` | Strong multi-catalog agreement across all four sources around the simple-CME control. |
| **B03** | `2009-12-16 08:24–16:24` | **0 admitted families** | `FAM_T21` (`09:24`, 2,472 px) (+ `FAM_T18` tail) | **None inside window** (nearest: `04:30 HALO` at `Δt = -4.91 h`, `18:06 PA087/PA335` at `Δt = +8.69 h`) | SEEDS `P79`, MVCC `1147.9125_0A` (`09:54`) | LASCO does not show a separate midday event between `04:30` and `18:06`; thus B02→B03 continuation remains ambiguous with LASCO alone. |
| **B04** | `2009-12-16 22:54 – 12-17 01:54` | `FAM_T14` (`23:24`, 1,622 px) | `FAM_T32` (`21:54`, 10,226 px), `FAM_T36` (`00:54`, 1,253 px) | `12-17 01:31 PA192` (`Very Poor; Only C2`, `Δt = +2.12 h` vs `T14`), `12-16 18:06 PA087` (`-5.31 h`) | CACTus, SEEDS `P113`, MVCC `P113` | Weak/C2-only LASCO candidate near the faint slow CME; not a definitive match due to quality and PA offset. |
| **B05** | `2010-12-12 04:39–10:00` | `FAM_T15` (`05:24`, 7,011 px), `FAM_T16` (`05:24`, 6,235 px) | `FAM_T13` (`05:24`, 36,679 px), `FAM_T14` (`05:54`, 1,076 px) | **Multiple eruptions**: `01:25 PA087` (`144 km/s`, Poor/Only C2), `02:48 PA248` (`543 km/s`, std), `05:00 PA021` (`485 km/s`, std, `Δt = -0.41 h`), `06:00 PA093` (`417 km/s`, std, `Δt = +0.60 h`) | None in local cache | **Independent supporting evidence** that multiple distinct eruptions occurred around the B05 window, immediately after a 4.5 h STEREO-A gap. |
| **B06** | `2024-05-10 00:00–23:59` | 4 families (`T15`, `T18`, `T21`, `T23`) | 5 families (`T18`, `T19`, `T26`, `T27`, `T28`) | **5 events**: `03:24 PA049` (Poor), **`07:12 HALO 953 km/s`** (`Δt = -0.70 h` vs `V0 T15`), `16:24 PA221` (Poor), `21:17 PA169` (Poor), `23:38 PA082` (std) | CACTus (4 events), SEEDS (multiple) | Strong temporal agreement for the major `07:12` Halo CME (`V0 T15` at `07:53`, `V1 T18` started earlier at `23:23` pre-gap); the 3 h STEREO-A gap at `11:53–14:53` interrupts tracking. |
| **B07** | `2010-12-21 00:00–23:59` | 4 families (`T05`, `T08`, `T09`, `T10`) | 1 merged family (`T06`, 49,601 px) | **6 events** (2 standard: `02:48 PA048 369 km/s`, `11:00 PA057 322 km/s`; 4 Poor/Very Poor: `02:36`, `03:12`, `20:36`, `23:36`) | None in local cache | **Crucial finding**: the previously designated "low-activity control" day is **not CME-free** in LASCO CDAW. Both `V0 T08` (`03:24`, `Δt=-0.61 h` vs `PA048`) and `V0 T09` (`11:54`, `Δt=-0.91 h` vs `PA057`) align closely with standard LASCO events, while `V1 T06` merges them into one continuous 80-pair family. |

---

## 4. Proposed Phase L3 Design (Not Yet Implemented)

Based on L0–L2 evidence, Phase L3 should:

1. **Acquire official LASCO C2/C3 image-level observation indexes** (separate from event catalogs) to distinguish true non-detections from observation outages.
2. **Represent spacecraft separation geometry** (`STEREO-A` vs `SOHO` Stonyhurst longitude difference) per epoch so any temporal-offset model accounts for viewing geometry rather than a single global tolerance.
3. **Evaluate many-to-many interval overlap** (e.g., bipartite/interval graph) rather than forced 1-to-1 nearest-neighbor matching, because B05 (multiple eruptions) and B07 (V1 merging) show genuine 1-to-many and many-to-one relationships.
4. **Report stratification by LASCO quality flag** (`STANDARD`/`HALO` vs `POOR`/`VERY_POOR`/`ONLY_C2`) and by `STEREO-A` gap overlap (`gap_free` vs `gap_affected`).
5. **Avoid ground-truth language**: report temporal agreement rates, offset distributions (`Δt = t_LASCO - t_STEREO`), and ambiguity counts rather than precision/recall/F1 against LASCO alone.

---

## 5. Phase L3 — Event-Level Validation Using CME-Seg-LASCO

### 5.1 Reference Dataset Audit (`external_catalogs/cme_seg_lasco/`)

- **Official source**: `https://zenodo.org/records/22869577` (`event_stats.csv`, metadata only — no segmentation masks or ZIP archives downloaded).
- **MD5 checksum verified**: `364815eceaeead6c3d39faee31ccd2ab` (exact match).
- **Raw rows**: **12,740** frame-level records, 9 columns (`Event`, `Frames`, `Central_PA`, `MPA`, `Width`, `Category`, `QUALITY_INDEX`, `Observation_Time`, `Mask_File`), **0 missing values**, **0 duplicate `(Event, Observation_Time)` or `(Event, Mask_File)` rows**.
- **Aggregated unique events**: **1,501** (`2002-01-04T04:30:05Z` to `2023-08-31T04:12:05Z`), **0 per-event metadata inconsistencies**, **0 `Frames` vs actual row count mismatches** (`Frames` equals exact annotated C2 mask count per event).
- Note: `Central_PA` contains `'Halo'` for Full Halo CMEs; normalized to `central_pa_deg=NaN`, `is_halo=True`, `is_full_halo=True`.
- **Category distribution (`n=1,501`)**: `Limb CME` 1,007 | `Partial Halo CME` 314 | `Full Halo CME` 91 | `Narrow CME` 89.
- **Quality index (`n=1,501`)**: `3 (Typical)` 945 | `4 (Good)` 393 | `5 (Excellent)` 163.
- **CDAW v2 cross-reference**: Across 18 downloaded overlapping months (`2009_12`, `2010_{06..08,10,12}`, `2011_{01..04,06..12}`, `2012_07`), **95/95 (100.0%)** CME-Seg-LASCO events matched CDAW v2 `first_appearance_utc` **to the exact second** (`93` unique exact matches + `2` exact-time multi-CDAW pairs resolved by CPA; `0` unmatched; `1,406` in non-downloaded months marked `CDAW_MONTH_NOT_DOWNLOADED`). `2010_09` and `2011_05` could not be downloaded due to server connection resets.

### 5.2 Common Evaluation Coverage & Inventory

- **Local verified STEREO-A pipeline coverage**: **33 coverage windows** (`310` pipeline event rows total):
  - `ret_v01b_a5b_catalog_comparison/v01/a5b_baseline/runs/`: 25 multi-day runs in 2010–2011 (Global Z-score `N0`).
  - `ret_v02_july2012_heldout_validation/v01/B0_A5b/run_month/`: full July 2012 month (Global Z-score `N0`).
  - `stereo_cor2_normalization`: 4 paired `N0` vs `N1` runs (`colleague_20091216_verify`, `colleague_20091216_17_verify`, `colleague_20101212_verify`, `cor2_20101221`).
  - Annual-scale `N1` (Global Median/MAD) outputs do **not** exist yet; therefore we complete the full available `N0` evaluation plus the exact paired `N0` vs `N1` comparison on existing common coverage.
- **Eligible CME-Seg-LASCO reference denominators**:
  - `ZSCORE_ALL_ELIGIBLE`: **`n = 36`** eligible reference events (`278` distinct `N0` pipeline events).
  - `PAIRED_N0_N1`: **`n = 3`** eligible reference events (`20` `N0` events vs `32` `N1` events).
  - Excluded: `1,465` events outside local processed STEREO-A coverage (never counted as missed detections).

### 5.3 Matching Sensitivity & Ambiguity (`N0` Global Z-score, `n = 36`)

Signed temporal offset defined as `Δt = t_STEREO − t_LASCO`.

| Window | Onset Inclusive | Onset Conservative 1-to-1 | Interval Inclusive | 1-to-1 | 1-to-many | many-to-1 | many-to-many | Median Δt (min) | Median \|Δt\| (min) | IQR (min) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `±30m` | 7/36 (19.4%) | 7/36 (19.4%) | 24/36 (66.7%) | 5 | 2 | 0 | 0 | +0.30 | 1.43 | 3.88 |
| `±1h` | 17/36 (47.2%) | 17/36 (47.2%) | 24/36 (66.7%) | 12 | 3 | 0 | 1 | +0.30 | 31.03 | 61.34 |
| `±2h` | 21/36 (58.3%) | 21/36 (58.3%) | 26/36 (72.2%) | 12 | 7 | 0 | 1 | +0.30 | 36.32 | 72.04 |
| `±3h` | 23/36 (63.9%) | 23/36 (63.9%) | 30/36 (83.3%) | 11 | 6 | 0 | 3 | +0.30 | 42.27 | 80.99 |
| `±6h` | **32/36 (88.9%)** | **32/36 (88.9%)** | 32/36 (88.9%) | 7 | 13 | 0 | 6 | +3.31 | 59.69 | 120.00 |
| `±12h` | **33/36 (91.7%)** | **33/36 (91.7%)** | 33/36 (91.7%) | 1 | 10 | 0 | 9 | +0.32 | 59.70 | 126.00 |
| `±24h` | 36/36 (100.0%) | 35/36 (97.2%) | 36/36 (100.0%) | 1 | 6 | 1 | 9 | +6.30 | 66.33 | 177.00 |

### 5.4 Paired `N0` vs `N1` Comparison (Common Coverage, `n = 3`)

- At `±30m` onset: `both=1`, `N0 only=0`, `N1 only=1`, `neither=1` (`N1` matches 2/3 vs `N0` 1/3, with `32` vs `20` pipeline events).
- At `±1h` onset: `both=2`, `neither=1`.
- At `±2h` through `±24h` onset (and **all** interval windows `±30m–±24h`): `both=3/3` (100%).
- **Scientific caveat**: `n = 3` is far too small to generalize `N1` vs `N0`. **Next compute requirement**: run `global_median_mad` on the same 25 runs in `ret_v01b` (2010–2011) and `july2012_full_month` (bringing paired coverage to `n = 36` eligible events, and enabling direct `N0` vs `N1` comparison on ambiguity/merging counts).

### 5.5 Subgroup Analysis (`N0` Global Z-score, Onset `±6h`, `n = 36`)

- **By Category**: `Full Halo CME` **4/4 (100.0%)** | `Limb CME` **22/24 (91.7%)** | `Narrow CME` 1/1 (100.0%) | `Partial Halo CME` **5/7 (71.4%)**.
- **By Quality Index**: `3 (Typical)` **19/23 (82.6%)** | `4 (Good)` **11/11 (100.0%)** | `5 (Excellent)` **2/2 (100.0%)**.
- **By Angular Width (deg)**: `<=30` 1/1 | `31–60` 3/3 | `61–120` 19/21 (90.5%) | `121–240` 5/7 (71.4%) | `>240` 4/4.
- **By Year**: `2009` 1/1 | `2010` 8/9 (88.9%) | `2011` 4/6 (66.7%) | `2012` **19/20 (95.0%)**.

### 5.6 External STEREO-A Catalog Comparison (Full 2011, `n = 67` CME-Seg-LASCO events)

| Catalog (2011) | Events | `±1h` | `±3h` | `±6h` | `±12h` | Ambiguous groups (`±6h`) | Median Δt (`±6h`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **SEEDS** | 1,632 | 36/67 (53.7%) | 64/67 (95.5%) | **65/67 (97.0%)** | 66/67 (98.5%) | 47 | +35.9 min |
| **CACTus** | 1,017 | 35/67 (52.2%) | 52/67 (77.6%) | **59/67 (88.1%)** | 61/67 (91.0%) | 40 | +17.9 min |
| **MVCC** | 194 | 15/67 (22.4%) | 29/67 (43.3%) | **36/67 (53.7%)** | 37/67 (55.2%) | 9 | +41.9 min |

### 5.7 B01–B07 Presence in CME-Seg-LASCO

- **B02** (`2009-12-16 02:54–06:54`): **IN** (`CMESEG_20091216_043003`, Full Halo, `3 (Typical)`, 360°).
- **B05** (`2010-12-12 04:39–10:00`): **IN — TWO events** (`CMESEG_20101212_050006`, Limb, `4 (Good)`, 70°; `CMESEG_20101212_060007`, Limb, `4 (Good)`, 78°), providing strong human-refined confirmation of multiple eruptions in B05.
- **B01, B03, B04**: Nearby `CMESEG_20091216_043003` only (`±24h`), none inside their own windows.
- **B06** (`2024-05-10`): Outside the 2002–2023 dataset.
- **B07** (`2010-12-21`): No CME-Seg-LASCO event within `±24h` (despite 6 CDAW v2 events on that date).

### 5.8 Reproducibility Commands

```bash
cd ~/stereo_cor2_lasco
source ~/stereo_cor2_demo_light/.venv/bin/activate
PYTHONPATH=. python scripts/build_cme_seg_lasco_catalog.py
PYTHONPATH=. python scripts/run_l3_validation.py
PYTHONPATH=. pytest -q tests/test_lasco_cdaw_parser.py tests/test_l3_cme_seg_matching.py
```

Outputs under `results/l3_human_refined_event_validation_001/` include all 13 required CSV/JSON tables and 8 figures (`fig1`–`fig8`).

---

## 6. Phase L4 — Full-Archive (2007–2023) CME-Seg-LASCO Event Validation

### 6.1 E12 Archive Audit & Normalization Verification

Source archive (read-only): `~/stereo_cor2_archive/server_backup/stereo_cor2_e12/`

- **20 annual `identity` runs (2007–2026)**: **20/20 `COMPLETED`**, identical source revision `a705fb81c9d9fc73cd912a41e2986162417bdfa1`, identical detection config (`global_zscore` default, `score_mode: abs`, `gaussian_sigma: 1.0`), identical recovery (`identity`), all 20 `01_rd_manifest.csv` files present.
- **20 annual `r1` runs (2007–2026)**: separate **recovery ablation** (`signed_dynamic_pa_a5b_ownership_optimized`) branching from `06_recovery` — **not** `global_median_mad` normalization.
- **Archived source verification** (`cme_pipeline/stages/detection/frozen_detection.py`): lines 140–152 explicitly compute masked Gaussian smoothing (`sigma=1.0`) followed by `z_global = (smoothed - mean) / std` (`global_zscore`, `N0`).
- **2007–2023 evaluation events** (from `evaluation_event_catalog.csv`, warmup excluded, boundary duplicates removed):
  - `Identity`: **`20,658`** unique events (`20,662` raw eval rows; 4 boundary duplicates removed)
  - `R1`: **`20,698`** unique events (`20,702` raw eval rows; 4 boundary duplicates removed; `+40` events, `+0.19%`)
- **2015 conjunction gap**: `e12_2015_identity_002` contains only `2,937` RD pairs with a maximum gap of **`2,869.83 h` (~119.6 days)**.

### 6.2 Eligibility Denominator (Coverage-Aware)

Using actual 2007–2023 `01_rd_manifest.csv` timestamps (`>=12` pairs inside `±6h` AND nearest RD `<=2.0h`):

- Total CME-Seg-LASCO reference events: **`1,501`**
- `EXCLUDED_OUTSIDE_2007_2023`: **`505`** (2002–2006)
- `EXCLUDED_MAJOR_GAP`: **`276`** (primarily the 2014–2015 STEREO-A superior conjunction)
- **`ELIGIBLE_ADEQUATE` (primary denominator)**: **`720`** events

### 6.3 Observed vs Chance Agreement (`Identity` `N0`, `n = 720`, `n_perm = 100`)

Chance agreement computed via reproducible **year-stratified circular time shifts** (`seed=42`, shift in `[+24h, year_duration-24h]`), preserving exact annual event counts and intra-year CME storm clustering. `Δt = t_STEREO − t_LASCO`.

| Window | Obs. Inclusive (95% Wilson CI) | Obs. Cons. 1-to-1 | Chance Mean (5–95%) | **Excess (Obs − Chance)** | 1:1 / 1:N / N:1 / N:M | Median Δt / \|Δt\| (min) |
|---|---:|---:|---:|---:|---:|---:|
| `±30m` | 183/720 **25.4%** (22.4–28.7%) | 25.4% | 14.0% (12.5–16.0%) | **+11.4%p** | 157 / 24 / 0 / 1 | +6.3 / 12.3 |
| `±1h` | 343/720 **47.6%** (44.0–51.3%) | 47.5% | 26.7% (24.3–29.3%) | **+20.9%p** | 287 / 48 / 1 / 3 | +6.3 / 29.8 |
| **`±2h`** | 517/720 **71.8%** (68.4–75.0%) | 71.1% | 46.7% (42.9–49.6%) | **+25.1%p (peak)** | 354 / 134 / 4 / 10 | +12.0 / 42.2 |
| `±3h` | 579/720 **80.4%** (77.4–83.2%) | 79.0% | 60.1% (56.5–62.9%) | **+20.3%p** | 310 / 213 / 6 / 20 | +11.7 / 48.2 |
| `±6h` | 664/720 **92.2%** (90.0–94.0%) | 91.5% | 79.7% (75.7–82.7%) | **+12.5%p** | 177 / 338 / 3 / 63 | +6.3 / 59.7 |
| `±12h` | 705/720 **97.9%** (96.6–98.7%) | 97.8% | 90.8% (87.9–93.5%) | **+7.1%p** | 42 / 396 / 1 / 110 | +6.3 / 65.8 |
| `±24h` | 718/720 **99.7%** (99.0–99.9%) | 99.7% | 95.5% (93.5–97.2%) | **+4.3%p** | 5 / 298 / 0 / 142 | +6.3 / 66.3 |

Every observed onset window exceeds the 95th percentile of the null distribution. Peak excess over chance occurs at **`±2h` (+25.1%p)**, whereas widening to `±12h–±24h` increases raw agreement mostly via chance crowding and `1:N`/`N:M` ambiguity.

### 6.4 Identity vs R1 Recovery Ablation (Identical `n = 720` Denominator)

- `±6h` / `±12h` / `±24h`: **`0` differences** (`664`, `705`, `718` matched by both).
- `±30m`: `both=180`, `Identity only=3`, `R1 only=1`.
- `±1h`: `both=342`, `Identity only=1`, `R1 only=3`.
- `±2h`: `both=515`, `Identity only=2`, `R1 only=2`.
- `±3h`: `both=578`, `Identity only=1`, `R1 only=0`.
- Confirms R1 is a minimal recovery ablation distinct from normalization (`global_zscore` vs `global_median_mad`).

### 6.5 Subgroups (`Identity`, Onset `±6h`, `n = 720`)

- **Category**: `Full Halo` **96.4%** (53/55) | `Partial Halo` **96.0%** (167/174) | `Limb` **90.6%** (423/467) | `Narrow` **87.5%** (21/24).
- **Quality Index**: `5 (Excellent)` **94.7%** (72/76) | `3 (Typical)` **92.3%** (407/441) | `4 (Good)` **91.1%** (185/203).
- **Solar Activity Period**: `2007–2009 Min` **73.5%** (36/49) | `2010–2014 Rise/Max` **93.3%** (346/371) | `2015–2019 Decl/Min` **94.3%** (100/106) | `2020–2023 SC25 Rise` **93.8%** (182/194).
- **Halo vs Non-Halo**: `Halo` **96.1%** (220/229) vs `Non-Halo` **90.4%** (444/491).
- **Unmatched at `±6h`**: **`56/720`** (7.8%) saved in `unmatched_reference_events_id_6h.csv`.

### 6.6 Full-Year 2011 Common-Denominator Comparison (`n = 59` eligible events)

| Catalog (2011) | Events | `±3h` Obs (Chance, **Excess**) | `±6h` Obs (Chance, **Excess**) | Ambiguous (`±6h`) | Median Δt (`±6h`) |
|---|---:|---:|---:|---:|---:|
| **E12 Identity** | 1,362 | 79.7% (61.0%, **+18.7%p**) | 94.9% (83.3%, **+11.7%p**) | 32 | +12.3 m |
| **E12 R1** | 1,366 | 79.7% (61.1%, **+18.6%p**) | 94.9% (83.3%, **+11.7%p**) | 32 | +12.3 m |
| **SEEDS** | 1,632 | 94.9% (61.7%, **+33.2%p**) | 96.6% (77.0%, **+19.6%p**) | 41 | +35.9 m |
| **CACTus** | 1,017 | 78.0% (45.8%, **+32.2%p**) | 88.1% (69.2%, **+18.9%p**) | 35 | +17.9 m |
| **MVCC** | 194 | 44.1% (12.8%, **+31.3%p**) | 54.2% (23.4%, **+30.9%p**) | 9 | +35.9 m |

> **Key Scientific Insight**: Raw agreement at `±6h` puts `E12 Identity` (94.9%) ahead of `CACTus` (88.1%), **but** chance-controlled **excess agreement** reveals `MVCC` (+30.9%p), `SEEDS` (+19.6%p), and `CACTus` (+18.9%p) exceed `E12 Identity` (+11.7%p) at `±6h` because `E12` emits more events per year and has higher chance crowding. Temporal agreement must therefore **always** be reported alongside chance controls.

### 6.7 Reproducibility

```bash
cd ~/stereo_cor2_lasco
source ~/stereo_cor2_demo_light/.venv/bin/activate
PYTHONPATH=. python scripts/run_l4_full_archive_validation.py --n-perm 100
PYTHONPATH=. pytest -q tests/test_lasco_cdaw_parser.py tests/test_l3_cme_seg_matching.py tests/test_l4_validation.py
```

Outputs under `results/l4_full_archive_validation_001/` include `annual_run_audit.csv`, `annual_rd_coverage_2007_2023.csv`, `reference_event_eligibility.csv`, `matching_sensitivity_with_chance.csv`, `identity_vs_r1_paired.csv`, `subgroup_summary.csv`, `unmatched_reference_events_id_6h.csv`, `external_catalog_comparison_2011.csv`, `conservative_assignment_identity_6h.csv`, and `figures/fig1`–`fig6`.

---

## 7. Phase L5 — Temporal Validation Methodology and Chance Agreement Robustness

### 7.1 Exact L4 Reproduction & Excluded-Event Audit

- **L4 reproduced exactly (`matches_l4_baseline_exact = true`)**:
  - Total reference events: `1,501` | Within `2007–2023`: `996` | Eligible: **`720`** | Excluded: **`276`**
  - Deduplicated evaluation events: `Identity = 20,658`, `R1 = 20,698`
  - Observed agreement (`Identity`): **`±2h = 71.81%`**, **`±6h = 92.22%`**
- **Breakdown of the 276 excluded reference events**:
  - `2015_SUPERIOR_CONJUNCTION_GAP`: **`118`** (42.8%)
  - `LOW_CADENCE_OR_PARTIAL_COVERAGE`: **`101`** (36.6%)
  - `ZERO_RD_IN_PM6H`: **`42`** (15.2%)
  - `MAJOR_ARCHIVE_OR_INSTRUMENT_GAP_GT24H`: **`15`** (5.4%)
- **Exact assignment note**: L4 used exact Hungarian assignment for connected components with `|cr|×|cp| ≤ 10,000` and greedy fallback only above that threshold.

### 7.2 Coverage Eligibility Sensitivity (`min_n_pm6h` ∈ {6,9,12,15,18} × `max_nearest_h` ∈ {0.5,1,2,3} × one/two-sided)

Across the entire sensitivity grid (`n_eligible = 644–787`):
- `A_obs (±2h)` remains stable in **`68.6%–72.1%`** (baseline `71.8%`).
- `A_excess (±2h, C0)` remains stable in **`+22.3%p` to `+25.8%p`** (baseline `+25.7%p` at 100 perms).
- `A_obs (±6h)` remains stable in **`92.2%–92.6%`** (baseline `92.2%`).
- Requiring observations on both sides at baseline (`min_n=12, max_nearest=2h`) removes only 4 events (`720 → 716`).

### 7.3 Alternative Null Models & Bias Quantification (`n_perm = 1,000`, `seed = 42`)

Equation for chance-adjusted agreement (never clipped; `NaN` when `A_chance ≥ 1`; **not** Cohen's kappa or accuracy):

```text
A_excess   = A_obs − A_chance
A_adjusted = (A_obs − A_chance) / (1 − A_chance)
```

| Null Model | `±1h` Chance / **Excess** / Adj | **`±2h` Chance / Excess / Adj** | `±3h` Chance / **Excess** / Adj | `±6h` Chance / **Excess** / Adj |
|---|---:|---:|---:|---:|
| **C0** (Annual circular shift, L4) | 26.6% / **+21.1%p** / 28.7% | 46.6% / **+25.3%p** / 47.3% | 60.0% / **+20.4%p** / 51.0% | 79.5% / **+12.7%p** / 62.1% |
| **C1** (Coverage-aware uniform) | 30.6% / **+17.1%p** / 24.6% | 53.0% / **+18.8%p** / 40.0% | 67.6% / **+12.9%p** / 39.6% | 86.6% / **+5.7%p** / 42.1% |
| **C2** (Local displacement 7–14d) | 30.4% / **+17.3%p** / 24.8% | 52.9% / **+18.9%p** / 40.2% | 67.3% / **+13.1%p** / 40.1% | — |
| **C3** (Quarterly block shift) | 30.5% / **+17.1%p** / 24.6% | 53.0% / **+18.8%p** / 40.0% | 67.5% / **+12.9%p** / 39.8% | — |

- **Key Bias Finding**: `C0` shifted pipeline events *into* observation gaps, lowering chance agreement by **~6.4–7.1%p** and **inflating excess agreement** by the same amount compared to all three coverage-aware null models (`C1`, `C2`, `C3`), which agree with each other within **0.2%p**.
- **Robust Core Finding**: Even after correcting this bias, **`±2h` remains the peak of excess agreement (`+18.8%p` to `+18.9%p`, `A_adjusted ≈ 40.0%`)** across every coverage-aware null model.
- **Monte Carlo Convergence (`±2h`, `n_perm = 1,000`)**: `MC_SE = 0.00057–0.00069` (<0.07%p) across all four null models.
- **Rejection/fallback diagnostics**: `C2` rejected `101,832` (`7–14d`) candidate displacements hitting gaps; `C3` used `1,551` same-year eligible pool fallbacks when quarterly blocks overlapped outages.

### 7.4 Subgroup-Specific Chance Agreement (`±6h`, `C1` null)

- **Category**: `Full Halo` (`n=55`): obs `96.4%`, chance `90.3%`, **excess `+6.1%p`, adj `62.7%`** | `Partial Halo` (`n=174`): obs `96.0%`, adj **`59.3%`** | `Narrow` (`n=24`): obs `87.5%`, chance `74.3%`, **excess `+13.2%p`, adj `51.3%`** | `Limb` (`n=467`): obs `90.6%`, adj **`34.8%`**.
- **Quality Index**: `3 (Typical)` (`n=441`): adj **`47.3%`** | `5 (Excellent)` (`n=76`): adj **`37.9%`** (higher raw agreement `94.7%` is partly offset by higher chance `91.5%` in solar-max periods) | `4 (Good)` (`n=203`): adj **`29.0%`**.

### 7.5 2011 External Catalogs Under Alternative Nulls (`±6h`, `n = 59`)

| Catalog | Events | `A_obs` | `C0` Chance / Adj (Excess) | `C1` Chance / Adj (Excess) |
|---|---:|---:|---:|---:|
| **SEEDS** | 1,632 | 96.6% | 76.8% / **85.4%** (+19.8%p) | 77.8% / **84.8%** (+18.8%p) |
| **E12 Identity** | 1,362 | 94.9% | 83.4% / **69.5%** (+11.6%p) | 86.9% / **61.2%** (+8.0%p) |
| **CACTus** | 1,017 | 88.1% | 67.4% / **63.6%** (+20.7%p) | 69.5% / **61.1%** (+18.6%p) |
| **MVCC** | 194 | 54.2% | 22.6% / **40.9%** (+31.6%p) | 23.6% / **40.1%** (+30.6%p) |

Under coverage-aware `C1`, `E12 Identity` (`61.2%`) and `CACTus` (`61.1%`) converge in chance-adjusted agreement while `CACTus` (+18.6%p) and `SEEDS` (+18.8%p) retain higher raw excess than `E12 Identity` (+8.0%p) due to lower chance crowding.

### 7.6 Audit of the 56 Unmatched Reference Events (`±6h`, `Identity`)

- `NEARBY_EVENT_6_TO_12H_TIMING_OFFSET`: **`41`** (73.2%)
- `NEARBY_EVENT_12_TO_24H`: **`13`** (23.2%)
- `NO_PIPELINE_EVENT_WITHIN_24H_VIEWING_OR_WEAK_SIGNAL`: **`2`** (3.6%)

### 7.7 Reproducibility & Runtime

```bash
cd ~/stereo_cor2_lasco
source ~/stereo_cor2_demo_light/.venv/bin/activate
PYTHONPATH=. python scripts/run_l5_robustness.py --n-perm 1000 --n-boot 1000
PYTHONPATH=. pytest -q tests/test_lasco_cdaw_parser.py tests/test_l3_cme_seg_matching.py tests/test_l4_validation.py tests/test_l5_robustness.py
```

Total runtime: **42.8 s** (11/11 unit tests passing in `1.39s`). All 13 CSV/JSON tables and 8 figures saved under `results/l5_methodology_robustness_001/`.

---

## 8. Phase L6 — Multi-Year External Catalog Comparison (Verified Local Common Coverage)

### 8.1 External Catalog Inventory & Coverage Limits

Verified local `STEREO-A COR2` external catalogs (no `STEREO-B` or `LASCO` mixed in):

| Catalog | Local Events | Verified Periods | Missing in 2007–2023 |
|---|---:|---|---|
| **CACTus** (`ROB_CACTus_COR2A`) | 1,095 | `2009-12-14..18`, `2010-12`, `2011` full | `2007–2009` (excl Dec 14–18), `2010` (excl Dec), `2012–2023` |
| **SEEDS** (`GMU_SEEDS_COR2A`) | 1,716 | `2009-12-14..18`, `2010-12`, `2011` full | same |
| **MVCC** (`MVCC_CORSET_A`) | 210 | `2009-12-14..18`, `2010-12`, `2011` full | same |

- **Spacecraft geometry limitation**: `observation_geometry.csv` contains `rsun_arcsec`, `target_arcsec_per_pixel`, `rsun_px`, and `source_sha256`, **not** STEREO-A/SOHO heliocentric longitude separation angle. Separation angles were therefore **not** inferred from CPA differences.
- **Exact assignment audit**: **`0` approximate/fallback components across all 35 `(method, window)` pairs** (100% exact Hungarian maximum-cardinality minimum-total-absolute-offset assignment).

### 8.2 All-Catalog Common Cohort (`Cohort C`, `n = 62`, `401` Observed Days)

Using **shared `C1` coverage-aware null realizations (`n_perm = 1,000`, `seed = 42`)** identical across all five methods:

| Method | Events (per obs day) | `±2h` Obs / Cons 1:1 / C1 Chance / **Excess** / Adj | `±6h` Obs / Cons 1:1 / C1 Chance / **Excess** / Adj | Median Δt (`±2h`) |
|---|---:|---:|---:|---:|
| **E12 Identity** | 1,435 (3.58) | 69.4% / 67.7% / 50.3% / **+19.1%p** / 38.4% | 95.2% / 93.6% / 86.1% / **+9.1%p** / 65.3% | +12.3 m |
| **E12 R1** | 1,439 (3.59) | 69.4% / 67.7% / 50.3% / **+19.0%p** / 38.3% | 95.2% / 93.6% / 86.1% / **+9.1%p** / 65.3% | +12.3 m |
| **CACTus** | 1,095 (2.73) | 74.2% / 74.2% / 34.1% / **+40.1%p** / 60.9% | 88.7% / 88.7% / 68.8% / **+19.9%p** / 63.8% | +20.9 m |
| **SEEDS** | 1,716 (4.28) | 85.5% / 82.3% / 50.1% / **+35.4%p** / 70.9% | 96.8% / 96.8% / 76.8% / **+20.0%p** / 86.1% | +29.9 m |
| **MVCC** | 210 (0.52) | 43.6% / 38.7% / 9.0% / **+34.6%p** / 38.0% | 56.5% / 51.6% / 24.1% / **+32.3%p** / 42.6% | +35.9 m |

### 8.3 Paired Differences (`E12 Identity − External`, 95% Month-Bootstrap CI, `n_boot = 1,000`)

- **vs `E12 R1`**: `±2h` `Δobs = 0.0%p` (`both=43, neither=19`); `±6h` `Δobs = 0.0%p` (`both=59, neither=3`).
- **vs `CACTus`**: `±2h` `Δobs = -4.8%p [-22.6, +11.9]`, `Δadj = -22.5%p [-54.5, +6.0]`; `±6h` `Δobs = +6.5%p [-6.3, +17.4]`, `Δadj = +1.5%p [-57.7, +50.6]`.
- **vs `SEEDS`**: `±2h` `Δobs = -16.1%p [-27.1, -3.0]`, `Δadj = -32.5%p [-54.7, -6.2]`; `±6h` `Δobs = -1.6%p [-9.4, +4.2]`, `Δadj = -20.8%p [-71.7, +14.9]`.
- **vs `MVCC`**: `±2h` `Δobs = +25.8%p [+6.5, +47.5]`, `Δadj = +0.4%p [-30.9, +33.2]`; `±6h` `Δobs = +38.7%p [+21.2, +52.8]`, `Δadj = +22.7%p [-27.4, +62.2]`.

### 8.4 Phase L7 Disagreement Case Candidates (`±2h`, `Cohort C`, `n = 62`)

- `MIXED_PARTIAL`: **22**
- `ALL_CATALOGS_MATCHED`: **19**
- `EXT_ONLY_MISSED_BY_E12`: **15**
- `NONE_MATCHED`: **4**
- `ONLY_E12`: **2**

Saved to `results/l6_external_catalog_full_overlap_001/l7_disagreement_case_candidates.csv`.

### 8.5 Key Scientific Insight & Reproducibility

- **`SEEDS` has higher event density (`4.28/day`) than `E12 Identity` (`3.58/day`), yet lower `C1` chance agreement at `±6h` (`76.8%` vs `86.1%`)** because `SEEDS` events cluster more tightly in storm bursts whereas `E12 Identity` spreads more uniformly across quiet days.
- At `±24h`, `CACTus` `A_adjusted` drops to `-100%` (unclipped) due to denominator saturation (`1 - A_chance → 0`), reinforcing that wide windows (`±24h`) are unsuitable for ranking.
- Reproducibility:

```bash
cd ~/stereo_cor2_lasco
source ~/stereo_cor2_demo_light/.venv/bin/activate
PYTHONPATH=. python scripts/run_l6_external_catalog_comparison.py --n-perm 1000 --n-boot 1000
PYTHONPATH=. pytest -q tests/test_lasco_cdaw_parser.py tests/test_l3_cme_seg_matching.py tests/test_l4_validation.py tests/test_l5_robustness.py tests/test_l6_external_catalog.py
```

Total runtime: **5.6 s** (13/13 unit tests passing in `1.20s`).

---

## 9. Phase L6b — Extended External Catalog Comparison (DMLab Full Archives)

### 9.1 Archive Audit & Cohort Expansion

Source (read-only): `~/stereo_cor2_archive/server_backup/cor2_evaluation/e12/references/external_catalogs/common_catalog_001/` (`common_events_primary.csv`: **`114,966`** deduplicated primary CME records; `daily_availability.csv`: **`7,272`** daily status rows across `2007-01-01` to `2026-11-28`; Flow/secondary excluded).

| Cohort | Verified Observed Days | Eligible CME-Seg-LASCO Events | Expansion vs L6 (`n=62, 401d`) |
|---|---:|---:|---:|
| **L6 Cohort C** (baseline) | 401 | 62 | 1.00× |
| **L6b Cohort C** (All 5: E12 Id/R1, CACTus, SEEDS, MVCC) | **2,699** | **416** | **6.71×** |
| **L6b Cohort B** (E12 Id/R1, CACTus, SEEDS) | **5,599** | **715** | **11.53×** (99.3% of all 720 E12 eligible) |

- **Exact assignment audit**: **`0` non-exact fallback components out of `63` `(cohort, method, window)` pairs** (100% exact Hungarian assignment).

### 9.2 Expanded All-Catalog Common Cohort C (`n = 416`, `2,699` Observed Days, Shared `C1` Null)

| Method | Events (per day) | `±2h` Obs / Cons 1:1 / C1 Chance / **Excess** / Adj | `±6h` Obs / Cons 1:1 / C1 Chance / **Excess** / Adj |
|---|---:|---:|---:|
| **MVCC** (human-curated) | 4,229 (1.57) | 82.5% / 82.2% / 30.5% / **+52.0%p** / **74.8%** | 97.4% / 97.1% / 65.1% / **+32.3%p** / **92.4%** |
| **CACTus** (automated) | 5,642 (2.09) | 74.8% / 74.0% / 34.1% / **+40.7%p** / **61.7%** | 90.6% / 90.1% / 66.4% / **+24.2%p** / **72.1%** |
| **SEEDS** (automated) | 8,496 (3.15) | 79.6% / 78.9% / 50.4% / **+29.1%p** / **58.8%** | 91.6% / 91.6% / 73.8% / **+17.8%p** / **68.0%** |
| **E12 Identity** (automated) | 8,159 (3.02) | 72.4% / 71.4% / 50.4% / **+22.0%p** / **44.3%** | 90.9% / 90.4% / 83.8% / **+7.1%p** / **43.7%** |
| **E12 R1** (recovery abl.) | 8,173 (3.03) | 72.1% / 71.2% / 50.4% / **+21.7%p** / **43.8%** | 90.9% / 90.4% / 83.8% / **+7.1%p** / **43.7%** |

*Crucial correction vs L6*: Across the full verified `2,699`-day overlap, `MVCC` jumps from `56.5%` (L6 2011 subset) to **`97.4%` at `±6h` (`A_adjusted = 92.4%`)**, outperforming every automated pipeline (expected for a human-curated catalog).

### 9.3 Multi-Year Automated Cohort B (`n = 715`, `5,599` Observed Days, Shared `C1` Null)

| Method | Events (per day) | `±2h` Obs / C1 Chance / **Excess** / Adj | `±6h` Obs / C1 Chance / **Excess** / Adj |
|---|---:|---:|---:|
| **E12 Identity** | 20,258 (3.62) | 72.0% / 53.0% / **+19.1%p** / 40.6% | 92.2% / 86.5% / **+5.6%p** / 41.9% |
| **E12 R1** | 20,297 (3.63) | 72.0% / 53.0% / **+19.1%p** / 40.5% | 92.2% / 86.6% / **+5.6%p** / 41.8% |
| **CACTus** | 9,972 (1.78) | 72.0% / 30.1% / **+41.9%p** / **60.0%** | 89.0% / 60.1% / **+28.9%p** / **72.3%** |
| **SEEDS** | 33,568 (6.00) | 83.2% / 58.8% / **+24.4%p** / **59.2%** | 94.4% / 80.2% / **+14.2%p** / **71.7%** |

### 9.4 Quantitative Proof of Temporal Clustering Hypothesis (`Cohort B`, `5,599` Days)

| Method | Daily Mean | Daily Max | **VMR (Var/Mean)** | **Zero-Event Days** | **Events on ≥10/day** | **IET ≤ 2h (burst)** |
|---|---:|---:|---:|---:|---:|---:|
| **SEEDS** | 6.00 | 171 | **11.35** | 18.2% | **53.0%** | **55.8%** |
| **CACTus** | 1.78 | 25 | **2.81** | **40.2%** | 5.0% | 32.6% |
| **E12 Identity** | 3.62 | 14 | **1.48** | **9.1%** | 3.6% | 23.5% |
| **MVCC** *(Cohort C)* | 1.57 | 9 | **1.40** | 26.6% | 0.0% | 13.8% |

**Conclusion**: The L6 hypothesis is quantitatively confirmed. `SEEDS` produces hyper-clustered storm bursts (`VMR = 11.35`, `55.8%` of inter-event times `≤ 2h`), while `E12 Identity` spreads detections nearly uniformly across quiet and active days (`VMR = 1.48`, only `9.1%` zero-event days). That uniform background occupancy drives `E12`'s elevated `C1` chance agreement (`86.5%` at `±6h`) even though `SEEDS` has `1.66×` more events/day.

### 9.5 Updated L7 Disagreement Case Candidates (`Cohort C`, `n = 416`, `±2h`)

- `ALL_CATALOGS_MATCHED`: **201** | `EXT_ONLY_MISSED_BY_E12`: **98** | `MIXED_PARTIAL`: **84** | `NONE_MATCHED`: **17** | `ONLY_E12`: **16** (`l7_disagreement_case_candidates.csv`).

### 9.6 Reproducibility

```bash
cd ~/stereo_cor2_lasco
source ~/stereo_cor2_demo_light/.venv/bin/activate
PYTHONPATH=. python scripts/run_l6b_extended_comparison.py --n-perm 1000 --n-boot 1000
PYTHONPATH=. pytest -q tests/test_lasco_cdaw_parser.py tests/test_l3_cme_seg_matching.py tests/test_l4_validation.py tests/test_l5_robustness.py tests/test_l6_external_catalog.py tests/test_l6b_extended.py
```

Total runtime: **21.4 s** (14/14 unit tests passing in `1.22s`). Results under `results/l6b_extended_external_catalog_comparison_001/`.

---

## 10. Phase L7 — Qualitative CME Event Investigation & Quiet-Period Detection Audit

### 10.1 Preliminary Verification & Scope

- `daily_availability.csv` status (`PARSED`) reflects successful catalog acquisition, **not** independent spacecraft uptime logs; `e12_rd_pairs` reflects actual processed STEREO-A COR2 RD pairs.
- `common_events_primary.csv` contains **only** `event_type == 'CME'` (0 Flow rows).
- **Human visual review status**: `PENDING_HUMAN_VISUAL_REVIEW` (`human_visual_review_completed = false`). No local annual RD arrays were downloaded; exact selective retrieval entries are recorded in `selective_rd_retrieval_manifest.csv` and blinded review fields in `case_review_sheet.csv` (external catalog agreement intentionally hidden).

### 10.2 L7-A — Reference-Centered Timing Recovery (`EXT_ONLY_MISSED_BY_E12`, `n = 98` at `±2h`)

Of the **98** Cohort C reference events matched by external catalogs but missed by `E12_IDENTITY` within `±2h`:
- `±3h`: **`29/98`** (29.6%)
- `±6h`: **`67/98`** (68.4%)
- `±12h`: **`89/98`** (90.8%)
- `±24h`: **`97/98`** (99.0%)
- `>24h`: only **`1/98`** (1.0%)

This confirms that the vast majority of `±2h` E12 misses represent **cross-spacecraft onset timing disagreements**, not complete absence of nearby detections.

### 10.3 L7-B — Pipeline-Centered External Support (`8,160` E12 Identity Events in Cohort C)

| Support Pattern | `±2h` Events (%) | `±6h` Events (%) |
|---|---:|---:|
| `E12_ONLY_0_EXT` | **2,739** (33.6%) | **1,266** (15.5%) |
| `ONE_EXTERNAL` | 2,116 (25.9%) | 1,288 (15.8%) |
| `TWO_EXTERNAL` | 1,470 (18.0%) | 1,477 (18.1%) |
| `ALL_3_EXTERNAL` | 1,835 (22.5%) | **4,129** (50.6%) |

### 10.4 L7-C — Quiet-Period Detection Audit (Key Physical Finding!)

Comparing `E12_IDENTITY` events across externally quiet (`0` CACTus/SEEDS/MVCC events) vs active days in Cohort C (`2,699` observed days):

| External Activity Regime | Days | E12 Events | Duration (min) | Pixels | **Width (deg)** | **Max Front (R☉)** | **Median Speed (km/s)** | **Speed Fit R²** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Externally Quiet (`0 ext`)** | 476 | **636** | **120** | **1,001** | **99.2°** | **5.63** | **3.9** | **0.151** |
| Low (`1–2 ext`) | 480 | 889 | 120 | 1,035 | 86.5° | 6.51 | 17.0 | 0.245 |
| Moderate (`3–4 ext`) | 323 | 811 | 150 | 1,271 | 75.3° | 7.55 | 54.0 | 0.317 |
| **High (`≥5 ext`)** | 1,420 | **5,824** | **180** | **1,818** | **64.8°** | **8.89** | **88.7** | **0.446** |

> **Diagnostic Interpretation**: On externally quiet days, `E12_IDENTITY` events are systematically **shorter, smaller, *wider* (`99.2°` vs `64.8°`), reach lower heights (`5.63` vs `8.89 R☉`), are virtually stationary (`3.9` vs `88.7 km/s`), and show `3×` weaker radial-motion linearity (`R² = 0.151` vs `0.446`)**. This is consistent with diffuse background, streamer, or low-coherence noise-like detections entering the catalog upstream of Recovery — directly explaining the L6b finding of quasi-uniform daily counts (`VMR = 1.48`, only `9.1%` zero-event days) and elevated `C1` chance agreement (`86.5%` at `±6h`).

### 10.5 L7-D & L7-E — Stratified Case Sample, Fragmentation Candidates & Reproducibility

- **Stratified case sample (`seed = 42`)**: **`60` unique cases** (`EXTERNALLY_QUIET_0`: 15, `EXT_ONLY_MISSED_BY_E12`: 12, `ONLY_E12`: 8, `MIXED_PARTIAL`: 8, `NONE_MATCHED`: 6, `ALL_CATALOGS_MATCHED`: 6, `HIGH_ACTIVITY_GE5`: 5).
- **1:N fragmentation candidates (`±2h`)**: **`88` reference events** with `>1` E12 candidate within `±2h`.
- **Reproducibility**:

```bash
cd ~/stereo_cor2_lasco
source ~/stereo_cor2_demo_light/.venv/bin/activate
PYTHONPATH=. python scripts/run_l7_investigation.py --seed 42
PYTHONPATH=. pytest -q tests/test_lasco_cdaw_parser.py tests/test_l3_cme_seg_matching.py tests/test_l4_validation.py tests/test_l5_robustness.py tests/test_l6_external_catalog.py tests/test_l6b_extended.py tests/test_l7_investigation.py
```

Total runtime: **2.3 s** (16/16 unit tests passing in `1.47s`). All tables, rubric, blinded review sheet, and 4 figures saved under `results/l7_qualitative_event_investigation_001/`.

---

## 11. Phase L7-F — Independent LASCO-Driven Representative CME Case Selection (`S1–S10`)

### 11.1 Selection Design & Strict Blinding

All candidate dates were selected **strictly from `CME-Seg-LASCO` + `CDAW v2` + `E12` RD coverage manifests** (`seed = 42`) and frozen to `lasco_case_selection_frozen.csv` **before** loading any `E12`, `CACTus`, `SEEDS`, or `MVCC` detection outputs.

- Total 2007–2023 inventory: **`996`** events (`720` E12 RD-eligible)
- Frozen selected sample: **`50` independent cases** across `S1, S3, S5, S6, S7, S8, S9, S10`
- Visual verification status: **`PENDING_IMAGE_INSPECTION`** (no visual evidence invented)

### 11.2 Pool Sizes & Post-Freeze `E12 Identity` `±6h` Cross-Check

| Category | Available Pool | Frozen Sample | Post-Freeze `E12 Identity` (`±6h`) | Note |
|---|---:|---:|---:|---|
| **`S1_SIMPLE_ISOLATED`** | 87 | 8 | **8/8** | Limb, QI 4–5, 0 nearby ±6h |
| **`S2_FAST_GE1000`** | 0 | 0 | — | Needs additional CDAW v2 monthly speed files for 2012–2023 |
| **`S3_SLOW_LE300`** | 13 | 6 | **6/6** | Verified CDAW `v ≤ 300 km/s` |
| **`S4_FAINT_EXPLICIT_REMARK`** | 0 | 0 | — | No explicit `faint/weak/diffuse` remark in downloaded 18 CDAW months; **not** inferred from speed/width/QI |
| **`S5_FULL_HALO`** | 55 | 6 | **6/6** | `width = 360°` |
| **`S6_PARTIAL_HALO`** | 174 | 6 | **6/6** | CME-Seg-LASCO Partial Halo |
| **`S7_NARROW_LE30`** | 28 | 6 | **4/6** | `width ≤ 30°` (harder narrow events) |
| **`S8_MULTIPLE_WITHIN_2H`** | 72 | 6 | **5/6** | `≥1` neighboring LASCO event within ±2h |
| **`S9_COMPLEX_CANDIDATE`** | 23 | 6 | **6/6** | Overlapping wide (`≥120°`) candidate |
| **`S10_QUIET_PERIOD`** | 405 days | 6 | **3/6** | `RD ≥ 40/day`, 0 external/LASCO events (**not** confirmed CME-free) |

### 11.3 Reproducibility

```bash
cd ~/stereo_cor2_lasco
source ~/stereo_cor2_demo_light/.venv/bin/activate
PYTHONPATH=. python scripts/run_l7f_lasco_case_selection.py --seed 42
PYTHONPATH=. pytest -q tests/test_lasco_cdaw_parser.py tests/test_l3_cme_seg_matching.py tests/test_l4_validation.py tests/test_l5_robustness.py tests/test_l6_external_catalog.py tests/test_l6b_extended.py tests/test_l7_investigation.py tests/test_l7f_selection.py
```

Total runtime: **1.6 s** (17/17 unit tests passing in `1.56s`). All 8 required CSV/JSON outputs saved under `results/l7_qualitative_event_investigation_001/`.

---

## 12. Phase L7-F2 — Complete 2007–2023 CDAW v2 Archive & Representative Suite v2

### 12.1 Complete CDAW v2 Acquisition & Exact Cross-Match

- **Completeness**: **`204 / 204` months (100.0%)** covering `2007-01` through `2023-12` downloaded and parsed (**`23,434` CDAW v2 events**).
- **Exact `CME-Seg-LASCO` cross-match**: **`996 / 996` (100.0%)** exact-to-the-second (`987` unique `EXACT_MATCH` + `9` `EXACT_TIME_MULTI_CPA_RESOLVED`, **`0` unmatched**).

### 12.2 S2 (Fast CME) & S4 (Faint CME) Completion

- **`S2_FAST_GE1000` (`v ≥ 1,000 km/s`)**: **`17` eligible** CME-Seg-LASCO events recovered; **`6` selected** (top-2 fastest + 4 stratified random, `seed=42`) and appended to `lasco_case_selection_frozen_v2.csv`.
- **`S4_FAINT_EXPLICIT_REMARK`**: Across all **`23,434`** CDAW v2 events (2007–2023), only **`2`** carry explicit `faint/weak/diffuse` remarks, and **`0`** appear in `CME-Seg-LASCO`. Faintness was **not** inferred from low speed, width, or quality index.

### 12.3 Revalidation of Original 50 Frozen Cases (All 50 IDs Preserved)

- `RETAINED_VERIFIED`: **`38 / 50`**
- `FLAGGED_NOT_ISOLATED_IN_FULL_CDAW`: **`7 / 8`** `S1` cases had neighboring CDAW events within `±6h` (previously missed by partial 18-month CDAW subset).
- `FLAGGED_HAS_CDAW_EVENTS`: **`5 / 6`** `S10` quiet days actually contained CDAW events.
- **Total frozen v2 suite**: **`56` cases** (`lasco_case_selection_frozen_v2.csv`).

### 12.4 Reproducibility

```bash
cd ~/stereo_cor2_lasco
source ~/stereo_cor2_demo_light/.venv/bin/activate
PYTHONPATH=. python scripts/run_l7f2_complete_cdaw.py --seed 42
PYTHONPATH=. pytest -q tests/test_lasco_cdaw_parser.py tests/test_l3_cme_seg_matching.py tests/test_l4_validation.py tests/test_l5_robustness.py tests/test_l6_external_catalog.py tests/test_l6b_extended.py tests/test_l7_investigation.py tests/test_l7f_selection.py tests/test_l7f2_complete.py
```

Total runtime: **2.3 s** (18/18 unit tests passing in `1.47s`).

## 13. Phase L7-F3 — Finalized Representative Case Suite (v3) & Unified Extraction Manifest

Continuing from `3ef6c45`, the complete 204/204 CDAW v2 archive (23,434 events) and 996/996 `CME-Seg-LASCO` cross-match were used to finalize the `v3` benchmark suite while preserving all 56 prior `v2` IDs verbatim.

- **Script**: `scripts/run_l7f3_finalize_cases.py`
- **Artifacts** (`results/l7_qualitative_event_investigation_001/`):
  - `lasco_case_selection_frozen_v3.csv` (**68 cases**: 56 original `v2` preserved + 7 `S1` replacements + 5 `S10` replacements)
  - `lasco_case_selection_revision_log_v3.csv`
  - `lasco_case_observation_windows_v3.csv`
  - `lasco_faint_visual_screening_candidates.csv` (**18 candidates**, all marked `PENDING_FAINTNESS_VERIFICATION`)
  - `fast_cme_pool_audit.csv`
  - `unified_case_extraction_manifest.csv` (**135 deduplicated UTC windows** from 151 input entries)
  - `case_extraction_storage_estimate.json`

### Key L7-F3 Findings
- **S1 Simple / Isolated replacements**: 7 verified replacements (`LF_057_S1R`–`LF_063_S1R`, 0 CDAW neighbors within ±6h, E12 eligible, Good/Excellent quality) bring verified isolated `S1` cases to **8** (including `LF_007_S1`).
- **S10 Quiet-period replacements**: 5 verified catalog-quiet replacements (`LF_064_S10R`–`LF_068_S10R`, `RD>=40/day`, `0` CDAW/CACTus/SEEDS/MVCC) from an eligible pool of **51** days bring verified catalog-quiet `S10` days to **6** (including `LF_050_S1`). These are catalog-quiet controls, not confirmed CME-free periods.
- **Fast CME pool audit**: Across `CME-Seg-LASCO` 2007–2023 (`n=996`), **0** missing/invalid speeds, **26** events `>=1,000 km/s` (`17` E12 coverage-eligible, `9` excluded). Across full CDAW v2 (`n=23,434`), **359** events are `>=1,000 km/s` (`1.53%`), `61` `>=1,500 km/s`, `16` `>=2,000 km/s`, and `10` missing speeds. All 6 prior `S2` cases (`LF_051_S2`–`LF_056_S2`) are preserved.
- **Faint visual screening pool**: **18** candidates (`2` explicit CDAW remarks + `1` historical `2009-12-15` B01 benchmark + `15` stratified QI3 events), all `PENDING_FAINTNESS_VERIFICATION`.
- **Unified extraction & storage estimate**: 151 entries merge into **135** non-overlapping UTC windows covering **3,578** RD frames (~**894.5 MiB** preprocessed `256×256` float32; raw FITS ~**1.86–7.43 GiB** including 1 preceding frame/window). **16** annual `family_pixel_masks.npz` files (**38.33 MiB**) are already local.

## 14. Phase L7-G — Kinematic Measurement Audit & Independent Speed Recomputation

- **Script**: `scripts/run_l7g_kinematic_audit.py`
- **Artifacts**: `kinematic_implementation_audit.md`, `kinematic_speed_recomputation.csv`, `kinematic_consistency_summary.json`, `quiet_active_kinematic_robustness.csv`, and 3 figures (`fig_l7g_*.png`).

### Key L7-G Findings
- **Audited source**: `cme_pipeline/stages/segmentation/cme_catalog.py`, `continuous_catalog.py`, `utils/geometry.py`, `standard_catalog_parent.py`. Uses `solar_radius_km=695700.0`, `rsun_px` from FITS `RSUN / 117.6 arcsec/px` (`8.4251–8.5303 px` across 2007–2023), `front_rsun = max((r/rsun_px)[mask])`, and signed OLS `np.polyfit(seconds, heights_km, 1)` for `>=3` unique timestamps.
- **Exact numerical consistency (`n=20,662` events; `17,509` with valid speed)**:
  - Median `|recomputed - archived|` speed: **`4.62e-14 km/s`** (max **`2.10e-12 km/s`**)
  - Median `|recomputed - archived|` R²: **`1.11e-16`** (max **`1.19e-13`**)
  - Synthetic trajectory checks (zero motion, constant 500 km/s, irregular cadence 350 km/s, missing observation 350 km/s): all exact to `<1e-8 km/s`.
- **Phase L7 label-mismatch bug identified**: `cme_catalog.py` emits only `EXPLORATORY` (`5,470`), `LOW_CONFIDENCE` (`12,039`), and `INSUFFICIENT_FRAMES` (`3,153`). No `HIGH_CONFIDENCE` label exists, which caused `frac_high_conf_speed=0.0` in L7.
- **Quiet vs Active robustness (Cohort C, independently recomputed)**:
  - `EXTERNALLY_QUIET_0` (`n=636`, `500` w/ speed, median year `2008`): signed median **`3.9 km/s`** (`IQR: -24.6 to 56.0`), positive-only median **`44.7 km/s`**, `neg=44.6%`, `|v|<25=40.2%`, `EXPLORATORY` (`v>0, R²>=0.5`) **`12.7%`**, net displacement median **`0.00 R☉`**, duration **`120 min`**, `R²=0.151`.
  - `HIGH_ACTIVITY_GE5` (`n=5,824`, `5,504` w/ speed, median year `2012`): signed median **`88.7 km/s`** (`IQR: 3.6 to 209.2`), positive-only median **`140.1 km/s`**, `neg=23.7%`, `|v|<25=13.2%`, `EXPLORATORY` **`39.8%`**, net displacement median **`1.46 R☉`**, duration **`180 min`**, `R²=0.446`.
- **Caveat**: Exact regression agreement confirms no numerical bug, but `max(front_rsun)` is sensitive to outer mask-boundary jitter and transient detached pixels; negative/near-zero speeds must not be used alone to prove non-CME identity. Note also solar-cycle confounding (`median year 2008` for quiet vs `2012` for high-activity).

## 15. Phase L7-H — Selective RD Frame Extraction & Pilot Case Visualization

Continuing from `0d443f7`, a read-only, memory-mapped server-side extraction pipeline and blinded local visualization suite were implemented and verified on a 5-case pilot.

- **Scripts**:
  - `scripts/build_l7h_extraction_plan.py` (explicit `01_rd_manifest.csv` row-index mapping & review queue)
  - `scripts/server_extract_rd_frames.py` (standalone memory-mapped DMLab extractor, read-only, SHA256)
  - `scripts/render_l7h_cases.py` (sparse family mask reconstruction, RD-only / Segmentation / GIF / Kinematic review)
- **Critical manifest audit finding**: `array_index` (0-based `.npy` row index) differs from `pair_index` in **3,699** frame rows across the requested cases; explicit manifest timestamp/row-index mapping is mandatory.
- **Primary review queue**: **135** cases (excluding **12** superseded `v2` flagged `S1`/`S10` cases while preserving their metadata). **60** cross-midnight windows, **0** cross-year windows.
- **Full-queue extraction estimate**: **3,142** unique frames across 16 years (~**450–500 MiB** compressed NPZ estimated from pilot ratio `18.78 MiB / 130 frames = 0.144 MiB/frame`).
- **5-case Pilot verification (`status: COMPLETED`, SHA256 verified)**:
  - `LF_007_S1` (verified isolated, `2021-05-25`, 24 frames)
  - `LF_029_S7` (narrow CME, `2011-05-29`, 24 frames)
  - `LF_051_S2` (fast CME, `2012-01-19`, 24 frames)
  - `LF_065_S10R` (catalog-quiet day, `2008-08-20`, 48 frames)
  - `HIST_20101212_B05` (historical multiple-CME, `2010-12-12`, 10 frames)
  - Extracted via DMLab `/home/dyoo12/micromamba/envs/cor2/bin/python` in **4.45 s** → **130 frames, 18.78 MiB** compressed lossless NPZ.
  - All sparse family mask shapes and orientations verified (`0` alignment mismatches).
  - Human review sheet (`review/human_review_sheet.csv`) leaves all judgment fields blank (`PENDING_HUMAN_REVIEW`).

## 16. Phase L7-H2 — Full 135-Case Extraction, Visualization & Blinded HTML Review UI

Continuing from `81f33be`, the complete primary visual review queue was selectively extracted from DMLab, verified, rendered, and packaged into a standalone local HTML review interface.

- **Extraction (`server_extract_rd_frames.py` via DMLab `/home/dyoo12/micromamba/envs/cor2/bin/python`)**:
  - **16/16** annual runs (`2007–2018`, `2020–2023`), **3,142** unique RD frames, **451.93 MiB** compressed lossless NPZ in **109.59 s**.
  - SHA256 verification: **16/16 OK (`checksums_all_ok: true`)**.
- **Integrity & Alignment Audit (`scripts/audit_l7h2_extraction.py`)**:
  - `timestamp_mismatches = 0`, `pair_index_mismatches = 0` across all 3,142 frames.
  - `n_family_alignments_audited = 431`, `n_alignment_shape_mismatches = 0`.
  - Rendered **135 / 135** cases (`0` missing) in **441.17 s**.
- **Storage Breakdown (`1,012.25 MiB` total)**:
  - Extracted NPZs: **451.92 MiB**
  - RD-only contact sheets: **152.09 MiB**
  - Segmentation contact sheets: **147.96 MiB**
  - GIF animations: **241.45 MiB**
  - Kinematic plots: **18.09 MiB**
  - Metadata & HTML UI: **0.73 MiB**
- **Blinded HTML Review Interface (`scripts/build_l7h2_review_html.py`)**:
  - Output: `results/l7_case_visualization_001/review/index.html` (`101,153 bytes`, standalone `file://`).
  - Organizes all 135 cases into **10 prioritized review groups**, hides external catalog / pipeline context behind a reveal toggle, supports RD-only / Segmentation / GIF / Kinematics tabs, blank localStorage-backed human review fields, and **CSV/JSON export**.
  - `human_visual_review_completed: false`.

## 17. Phase L8 — Meeting-Requested LASCO Validation Completion

Continuing from `2c36c25`, the remaining meeting-requested analyses were completed under `results/l8_meeting_validation_completion_001/`:

- **Scripts**: `scripts/run_l8_meeting_validation.py`, `scripts/fetch_cdaw_c2_downtime.py`
- **L8-A (LASCO C2 Downtime & Outage Audit — Partial)**:
  - Official CDAW C2 downtime logs (`https://cdaw.gsfc.nasa.gov/CME_list/UNIVERSAL/downtime/c2dt_YYYYMM.txt`, outages `>=3h`) verified reachable.
  - **23 / 204 months** downloaded and parsed before stopping at 300s due to CDAW connection resets (`resumable` fetcher ready for remaining 181 months). Unfetched months remain explicitly marked `NOT_YET_FETCHED_CDAW_THROTTLED`; no coverage fabricated.
- **L8-B (CDAW Speed-Based Subgroup Analysis, C1 `n_perm=1,000`, block bootstrap 95% CIs)**:
  - `E12_720` (`±2h`, `E12 Identity`, fine bins):
    - `SLOW_LT300` (`n=142`): obs **`69.7%`**, C1 chance **`47.8%`**, excess **`+21.9%p`**, `|offset|=1.305h`
    - `MOD_LOW_300_500` (`n=287`): obs **`67.3%`**, C1 chance **`53.1%`**, excess **`+14.2%p`**, `|offset|=1.204h`
    - `MOD_HIGH_500_750` (`n=228`): obs **`75.9%`**, C1 chance **`55.0%`**, excess **`+20.9%p`**, `|offset|=0.895h`
    - `FAST_750_1000` (`n=46`): obs **`80.4%`**, C1 chance **`57.4%`**, excess **`+23.1%p`**, `|offset|=0.652h`
    - `VERY_FAST_GE1000` (`n=17`): obs **`88.2%`**, C1 chance **`57.3%`**, excess **`+30.9%p`**, chance-adj **`72.4%`**, `|offset|=0.604h` (`±6h`: **100.0%**)
  - Faster CMEs exhibit higher observed/excess temporal agreement and monotonically smaller timing offsets (`1.31h -> 0.60h`).
- **L8-C (E12-Only Qualitative Cross-Check)**: **16** `ONLY_E12` ref events + `HIST_20091215_B01` audited against full 204/204 CDAW v2 (`±2h/±6h/±12h/±24h`); `HIST_20091215_B01` has nearest CDAW event at `-15.5h` (`0` within `±12h`).
- **L8-D (Multiple-CME Evidence & Compact Adaptive Normalization Benchmark)**:
  - **13** multiple/complex candidates (`S8`, `S9`, `HIST_20101212_B05`) audited for CDAW multiplicity vs active E12 family masks; official CDAW monthly movie URLs staged (`simultaneous_lasco_visibility = PENDING_HUMAN_VISUAL_VERIFICATION`).
  - **28-case** balanced benchmark staged in `adaptive_normalization_benchmark.csv` (4 each from `S1`, `S2`, `S3`, `S7`, `S8`, `S9`, `S10`). No new normalization experiments launched.

## 18. Phase L8-Final — Coverage Hardening, Population B Independent Cross-Check & AN Benchmark v2

Continuing from `8bacb73`, the final pre-normalization LASCO audit artifacts were produced:

- **Scripts**: hardened `scripts/fetch_cdaw_c2_downtime.py` (HTML-error validation, exponential backoff, conservative pacing) and `scripts/run_l8_final.py`.
- **Population A vs B correction (`pipeline_centered_lasco_crosscheck.csv`)**:
  - **Population A** (`ONLY_E12`, `n=16`): exact CDAW correspondence is expected by reference-catalog construction and MUST NOT be cited as independent validation.
  - **Population B** (`2,739` E12 detections with `0` external STEREO catalog support within `±2h`): **`1,306 / 2,739` (`47.7%`)** have a CDAW v2 event within `±2h`, and **`2,292 / 2,739` (`83.7%`)** within `±6h` (temporal support only; physical identity requires visual confirmation and chance-baseline context).
- **Speed subgroup reporting nuance**: Fine-bin `±2h` observed agreement is **not** strictly monotonic across all 5 groups (`SLOW_LT300 = 69.7%` vs `MOD_LOW_300_500 = 67.3%`), although `>=500 km/s` increases monotonically (`75.9% -> 80.4% -> 88.2%`).
- **Coverage-restricted sensitivity (`coverage_restricted_agreement_summary.csv`, `lasco_final_coverage_audit.json`)**: C2 downtime files only log reported gaps `>=3 hours`; absence of a reported gap does not prove continuous C2/C3 coverage.
- **Visual review queues (`multiple_cme_visual_review_queue.csv`, `faint_cme_visual_review_queue.csv`, `lasco_visual_retrieval_inventory.csv`)**: **13** multiple/complex cases + **18** faintness candidates ready with local COR2 visualizations and staged official CDAW movie URLs (no bulk LASCO downloads; human judgments remain blank).
- **Adaptive Normalization Benchmark v2 (`adaptive_normalization_benchmark_v2.csv`)**: Preserves frozen `v1` (**28 cases**) and adds **6** faint screening candidates + **4** historical regression benchmarks (`B02–B05`; `B01` included via `FAINT_HIST_B01`) → **38 cases total**. No new normalization experiments started.

## 19. LASCO Validation Closeout

- **Script**: `scripts/run_lasco_closeout.py`
- **Final CDAW C2 Downtime Coverage**: **`204 / 204` months (100.0%) verified**, `0` HTTP 404s, `0` negative/invalid intervals, `18` cross-month intervals, **`472` reported C2 gaps `>=3 hours`**, **`5,880.72` total downtime hours**.
  - Coverage-restricted sensitivity (`E12_720`):
    - `ALL_E12_720` (`n=720`): `±2h = 71.81%`, `±6h = 92.22%`
    - `C2DT_VERIFIED_NO_GAP_PM6H` (`n=696`): `±2h = 71.98%`, `±6h = 92.53%`
    - `C2DT_VERIFIED_OVERLAPS_GAP_PM6H` (`n=24`): `±2h = 66.67%`, `±6h = 83.33%`
    - `C2DT_UNKNOWN_MONTHS` (`n=0`).
  - Limitation preserved: `c2dt_YYYYMM.txt` logs reported gaps `>=3 hours` only; absence of a gap does not guarantee continuous C2/C3 coverage.
- **Population B Pipeline-Centered C1 Chance Agreement (`n=2,739` unsupported E12 events, `n_perm=1,000`)**:
  - `POP_B_ALL_2739`: `±2h` obs `47.68%` vs C1 chance `51.29%` (excess **`-3.61%p`**); `±6h` obs `83.68%` vs `83.82%` (**`-0.14%p`**); `±12h` obs `94.82%` vs `94.48%` (**`+0.34%p`**); `±24h` obs `98.54%` vs `98.25%` (**`+0.29%p`**).
  - `POP_B_C2_VERIFIED_NO_GAP_PM6H` (`n=2,489`): `±2h` obs `50.46%` vs `51.82%` (**`-1.36%p`**); `±6h` obs `86.86%` vs `84.24%` (**`+2.62%p`**, chance-adj **`+16.65%`**); `±12h` obs `97.47%` vs `94.66%` (**`+2.80%p`**, chance-adj **`+52.56%`**); `±24h` obs `99.84%` vs `98.30%` (**`+1.54%p`**, chance-adj **`+90.53%`**).
  - **Key scientific takeaway**: Raw `47.7% / 83.7%` temporal proximity to CDAW among externally unsupported E12 events must **NOT** be cited as independent validation without the C1 chance baseline.
- **Adaptive Normalization Benchmark v2 Frozen Handoff (`adaptive_normalization_handoff_manifest.csv`, `adaptive_normalization_handoff_audit.json`)**:
  - **38 frozen cases** (`all_baseline_family_masks_local: true`), baseline E12 source revision `a705fb81c9d9fc73cd912a41e2986162417bdfa1`.
  - Explicitly audited: `visualization_only_rd_sufficient_for_rerun = false` — future normalization reruns require full upstream RD history with causal `T24` warmup (`>=24h` preceding frames).
- **Pending items**: Human visual inspection of the 135 COR2 cases, 13 multiple/complex LASCO candidates, and 18 faintness screening candidates remains `PENDING_HUMAN_REVIEW`. No production algorithms modified; no new normalization experiments started.
