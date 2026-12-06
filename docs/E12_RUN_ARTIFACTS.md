# E12 run artifacts and reuse

This guide describes the canonical period runner. The stage contracts are defined in [standard_stages.py](../cme_pipeline/core/standard_stages.py); the authoritative paths for an actual execution are its stage metadata files.

## Layout

A fresh run through catalog or validation uses a top-level full_run_summary.json and child runs under stage_runs/:

| Child directory | Completed stages |
| --- | --- |
| 01_02_preprocessing_detection | preprocessing, detection |
| 03_05_tracking_association_gates | tracking, association, gates |
| 06_recovery | recovery |
| 07_segmentation | segmentation |
| 08_catalog | catalog |
| 09_validation | validation, when requested |

Runs stopped at an early stage and explicit-parent executions can instead store stage folders directly in their run root. Each child or standalone run has config_snapshot.json and run_manifest.json. The numbered stage directory contains metadata.json, whose outputs mapping records relative paths and SHA-256 hashes. Do not infer completeness from the existence of a directory.

## Stage contracts

| Stage | Required inputs | Required registered outputs |
| --- | --- | --- |
| 01 preprocessing | fits_sources | rd, valid_mask, manifest, geometry, source_provenance |
| 02 detection | rd, valid_mask, manifest, geometry | patch_activation, component_labels, frame_qc, detection_scores |
| 03 tracking | patch_activation, component_labels, frame_qc, geometry | track_states, track_ownership, tracking_provenance |
| 04 association | track_states, track_ownership | family_membership, association_decisions |
| 05 gates | family_membership, track_states, track_ownership, geometry | gate_decisions, admitted_family_ids, qualified_pair_ranges |
| 06 recovery | admitted_family_ids, track_ownership, rd | recovered_patch_masks, recovery_metrics |
| 07 segmentation | recovered_patch_masks, rd, valid_mask | pixel_masks, segmentation_metrics |
| 08 catalog | pixel_masks, manifest, geometry | events, height_time, kinematics |
| 09 validation | events, kinematics, external_catalogs | catalog_matches, evaluation_metrics |

These are minimum logical contracts, not exhaustive file inventories. E12 registers additional artifacts for geometry, family masks, QC, and external comparison.

## Important scientific files

Use the metadata output keys to locate actual files. Examples of filenames produced by canonical implementations:

| Stage | Files |
| --- | --- |
| Preprocessing | north_up_RD_DNs_per_second.npy, north_up_pair_valid_masks.npy, 01_rd_manifest.csv, target_wcs_header.txt |
| Tracking | track_ownership_masks.npy, live_tracking_states.csv, live_observation_manifest.csv, normalized_candidate_scores.csv |
| Association | 02_full_day_e1_track_states.csv, 03_full_day_parent_child_edges.csv |
| Gates | 04_full_day_family_summary.csv, admitted_families.json, qualified_pairs.csv |
| Recovery | recovered_patch_masks_pipeline_b_full_day.npy, family_recovered_patch_masks.npz, recovery_summary.json |
| Segmentation | final_pixel_segmentation_union.npy, family_pixel_masks.npz, segmentation_summary.json |
| Catalog | cme_event_catalog.csv, cme_frame_measurements.csv, cme_kinematics.csv, observation_geometry.csv, evaluation_event_catalog.csv, evaluation_frame_measurements.csv |
| Validation | global_frame_scores.csv, period_frame_summary.csv, daily_frame_summary.csv, monthly_frame_summary.csv, global_profile_scores.csv, event_time_pa_summary.csv, reference_availability.csv, summary.json |

Historical filenames such as e1_track_states or full_day may survive in canonical adapters; they do not identify the active scientific algorithm or imply a single-day run. Read metadata implementation and parameters instead.

RD and pixel masks use the 256 x 256 north-up grid; patch masks and ownership use a 64 x 64 grid. Their leading dimension represents saved RD frames. Pair identifiers and UTC end times in the manifest establish alignment; an array index is not necessarily the pair identifier. Use evaluation-specific catalog outputs when restricting analysis to the requested period. Warmup and QC exclusions must be respected.

Family masks preserve separate memberships and can overlap. Union masks count occupied pixels or patches once. The period workflow uses versioned sparse NPZ family masks. Use the supported loader rather than treating every NPZ key as a dense mask:

```python
from pathlib import Path
from cme_pipeline.core.run_layout import verify_stage
from cme_pipeline.core.sparse_masks import load_family_masks

root = Path("runs/cor2_demo/stage_runs/07_segmentation")
meta = verify_stage(root, "segmentation")
masks = load_family_masks(root / meta["outputs"]["family_pixel_masks"]["path"])
for key, mask in masks.items():
    print(key, mask.shape, mask.dtype)
    frame = mask[0]  # one frame, not an expanded full-period stack
```

The loader supports legacy dense masks and the versioned sparse representation. It loads nonempty stored frames into memory; it is not a lazy on-disk frame reader.

## Mask observation linkage

New Stage 07 executions register five additional artifacts under `data/observation_linkage/`: the frame and family manifests, serialized primary FITS headers, target WCS, and linkage metadata. Existing completed runs can generate these as a separate read-only export with `export-mask-linkage`. See [Mask observation linkage](E12_MASK_LINKAGE.md) for the schema and modeling example. Referenced source paths are relative to the linkage directory; preserve the source data and upstream runs.

## Explicit parent reuse

The canonical period CLI accepts these parent/target combinations:

| Completed parent stage | Allowed next target |
| --- | --- |
| detection | tracking, association, gates |
| gates | recovery |
| recovery | segmentation |
| segmentation | catalog |
| catalog | validation |

Use a child run path, not the top-level full-run directory, as --input-run. The parent must have the required latest completed stage. The runner checks saved artifacts and relevant configuration compatibility. Preserve the evaluation period and upstream scientific settings. Reusing a parent is not a mechanism for retroactively changing its parameters.

For example, after a default run through catalog:

```bash
python -m cme_pipeline run-standard \
  --config configs/recovery_r1.yaml \
  --input-run runs/cor2_demo/stage_runs/03_05_tracking_association_gates \
  --until recovery --run-name cor2_r1_recovery
```

This creates a separate Recovery run without redoing upstream stages. Continue through segmentation and catalog using successive explicit parents, as shown in [Quick Start](../QUICK_START.md). There is no generic automatic resume in run-standard.

## Inspect and verify outputs

```python
from pathlib import Path
from cme_pipeline.core.run_layout import verify_stage

root = Path("runs/cor2_demo/stage_runs/08_catalog")
meta = verify_stage(root, "catalog")
print(meta["implementation"])
for key, item in meta["outputs"].items():
    print(key, root / item["path"], item["sha256"])
```

verify_stage checks registered artifact paths and contents against their stored hashes. This is integrity checking, not independent scientific validation or proof that every unregistered file is intact. The run manifest records completion and input_provenance; explicit parent paths are absolute. Keep parent runs and source data accessible. Do not move or delete a parent without accounting for all dependent runs.

## Visualization

The unified visualize command accepts a full-run root or an explicit-parent run. It can find completed ancestor stages and render selected products to a fresh output directory. Automatic visualization via run-standard applies only to newly completed stages. Visualization manifests and render reports are separate from registered scientific products in the standard CLI.

## Extending the framework

New research algorithms should implement the relevant stage contract, declare their parameters and method identity, preserve frame and geometry alignment, and register outputs with hashes. Compare against saved canonical parents where scientifically appropriate. Add regression tests for the new method and unchanged canonical behavior. The contract alone does not make a new method executable; runner integration is required.

See [configuration guide](E12_CONFIGURATION.md) for canonical parameters and [Quick Start](../QUICK_START.md) for execution examples.
