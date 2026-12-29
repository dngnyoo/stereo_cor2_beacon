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
