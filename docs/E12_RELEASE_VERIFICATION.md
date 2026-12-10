# E12 release verification

Date: 2026-12-06

Tested integration code: 8a99a8c10c4322a73c6b14f942f9727f6b32970a.
Evidence: operator-provided terminal logs from MELONHOUSE WSL, using a separate clone and Python 3.12 virtual environment.

## Independent installation

The release candidate was cloned into stereo_cor2_release_verify, separate from the existing stereo_cor2_final worktree. Runtime dependencies were installed in a new virtual environment. The missing pytest development dependency was addressed by requirements-dev.txt. Compilation, CLI help and both canonical execution plans completed successfully.

## Regression

Final full pytest execution: 379 passed, 7 skipped, 148 warnings, 12 subtests passed in 342.15 seconds. No failures or setup errors.

Six historical array/replay tests require external reference artifacts and explicit opt-in via COR2_RUN_HISTORICAL=1. One R1 benchmark test also requires historical artifacts. These seven tests were not executed successfully in this independent environment; skips are not passes. The remaining tests preserve independent numerical and structural checks. Association and Gates tests now calculate their own baseline rather than requiring an existing run cache.

The warnings concern all-NaN slices and empty-slice means. They remain visible; their scientific implications were not independently audited during this release test.

## End-to-end execution

Evaluation: 2010-12-12 UTC, with two warmup days beginning 2010-12-10. Automatic Science/Beacon acquisition and canonical E12 processing were exercised.

| Quantity | Identity | Optimized R1 |
| --- | ---: | ---: |
| Tracks (shared upstream) | 22 | 22 |
| Tracking decisions | 84 | 84 |
| Contested allocations | 20 | 20 |
| Admitted families | 11 | 11 |
| Admitted tracks | 11 | 11 |
| Cumulative segmented pixels | 22,715 | 51,175 |

R1 was executed by explicitly reusing the Identity Gates parent, followed by separate Segmentation and Catalog runs. External validation was executed using the Identity Catalog parent.

## Exact reproducibility against existing integration runs

| Check | Result |
| --- | --- |
| Completed stage artifact verification | 12/12 |
| NPY arrays | 16/16 |
| NPZ files | 6/6 |
| Catalog CSV tables | 12/12 |
| RD manifest | 97 pairs, exact table equality after path normalization |
| Referenced raw FITS SHA-256 | 107/107 |
| External reference availability | 12/12 date/catalog combinations AVAILABLE / PREPARED |

NPY comparison checked shape, dtype and exact array values, treating corresponding NaNs as equal. NPZ comparison checked all member keys, shapes, dtypes and values. These checks do not claim binary equality of the entire serialized NPY/NPZ files. Catalog and RD manifest comparisons preserved all columns, normalizing only start_file and end_file to repository-relative paths; referenced FITS content was checked by SHA-256. Duplicate serialized mask outputs are included in the file counts.

The 16 NPY comparisons covered RD, valid masks, raw and QC detection, track ownership and tracking inputs, Identity and R1 recovery and segmentation, and R1 recovery ownership.

## External catalogs and visualization

SEEDS, CACTus and MVCC each reported AVAILABLE / PREPARED for 2010-12-10 through 2010-12-13. The MVCC evaluation-day parse reported five events, one evaluable event, 22 morphology frames and 1,552 leading-edge points. Availability is not proof of agreement or event-level coverage.

Automatic rendering reported COMPLETED for all 12 executed stage instances:

- Identity: 39 figures.
- R1 Recovery: 7 figures.
- R1 Segmentation: 7 figures.
- R1 Catalog: 1 figure.
- Validation: 24 figures.

Total: 78 figures. All 12 completed scientific stage instances passed artifact integrity verification after rendering.

## Scope and remaining limitations

The tested CLI workflow is suitable for canonical release integration based on this bounded verification. This is not a certification of every date, a new independent full-period annual run, or physical CME ground truth. Validation metric tables were not compared for exact equality between clones. Historical reference tests remain separately required for historical bitwise claims. Figure aesthetics, annual rendering scalability, direct Python orchestration paths and relocation of absolute-path provenance were not exhaustively validated. The actual calibration SHA-256 and pip check output were not included in the supplied terminal excerpts and should be recorded separately.

No scientific algorithms were changed to obtain the regression pass. Test infrastructure changes address explicit historical artifact dependencies, independent test setup and updated input policy.

## Reproduce the general regression

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q -rs --tb=short
```

For execution examples see [Quick Start](../QUICK_START.md). Historical tests require the original reference files, not replacement outputs generated from the candidate code.

The main branch and historical branch cleanup are separate release operations; this report records verification before those operations.

## Addendum: mask observation linkage and aligned segmentation plots

Tested code revision: `b98bca922fcbfd7071f8b41dec7ff59e0d79998f`. Operator-provided WSL logs dated 2026-12-06 show 383 passed, 7 skipped, 148 warnings, 12 subtests passed in 522.88 seconds, with no failures or errors. The four added tests cover synthetic linkage (three tests) and three-panel pixel alignment (one test). The skip and warning counts are unchanged.

Both existing-run exports and new automatic Stage 07 exports were exercised on Identity and R1. Each linked 97 frames and 107 original FITS observations. Identity: 62 active family-frame rows and 22,715 union pixels; R1: 67 rows and 51,175 pixels. Union and per-family masks matched earlier outputs exactly. All registered new segmentation artifacts, linkage export hashes, and referenced FITS hashes passed verification. The saved target WCS yielded zero-based solar center (126.618032207, 127.50265795697987). Both automatic diagnostic runs reported seven figures. The synthetic overlay regression verifies integer-centered rendering and panel alignment; visual inspection of actual PNGs and annual-scale linkage performance remain outside the verified scope.

See [mask observation linkage](E12_MASK_LINKAGE.md). This addendum supersedes the original regression count for the updated candidate; the earlier end-to-end evidence remains tied to its original code revision.

## Stage-layout refactor replay

Refactored science revision: `9f1f0dd`. Official baseline:
`56cfb63` (`v1.0.0-e12`). The 12 saved release stage manifests and their
registered artifact hashes passed integrity verification before replay.

The independent replays used the same 2010-12-12 evaluation interval,
two warmup days, cached Science and Beacon observations, the COR2-A
calibration, and the same external references. Both revisions ran Identity
from FITS through Validation and reused their own Gates result for
optimized R1 Recovery through Catalog.

| Scientific quantity | Official tag | Refactored |
| --- | ---: | ---: |
| RD pairs | 97 | 97 |
| Tracks | 22 | 22 |
| Admitted families | 11 | 11 |
| Identity cumulative segmentation pixels | 22,715 | 22,715 |
| Optimized R1 cumulative segmentation pixels | 51,175 | 51,175 |

The comparison checked exact shapes, dtypes and values for RD, valid
pixels, raw and QC detection outputs, tracking inputs and ownership,
recovered support, and dense and sparse segmentation masks. Scientific
CSV comparisons checked complete tables, including tracking states,
association, gate decisions, event and kinematic catalogs, and 13
external validation tables. Normalization was limited to equivalent
filesystem paths. R1 timing-profile values and lifecycle timestamps
describe execution. Run paths and their dependent hashes reflect the
different stage layouts. Registered hashes were checked within each run.
Identity and R1 observation linkage each matched 97 frames and 107 FITS
observations, with the referenced FITS hashes verified.

The local 2024-05-10 control used the tracked d7 data with zero warmup
days because this archive contains one observation day. Both revisions
matched on 42 RD pairs and the comparable Preprocessing, Detection, and
Tracking artifacts. Both had zero tracks and failed at Association with
`KeyError: 'state'` because the empty tracking state table lacks that
column. This control supplies no evidence for stages 04–09.

Regression at the refactored revision reported 389 passed, 3 historical
skips, 10 warnings, and 12 subtests passed. The replay did not rerun the
annual evaluation. The recorded numerical results cover the audited
2010 replay and the completed stages of the 2024 control.

The F12 follow-up fixed the zero-track error and replayed the 2024 control
through Validation. The input still has zero eligible evaluation pairs.
See the [final audit](E12_FINAL_REPOSITORY_AUDIT.md) for results.
