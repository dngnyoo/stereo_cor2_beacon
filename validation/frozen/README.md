# Frozen 2010-12-12 reference assets

These are historical reference inputs, not outputs of the canonical E12 pipeline and not the external-catalog source for routine Stage 09 validation. Keep their bytes and relative paths unchanged.

## Shared regression and replay inputs (7 tracked files)

Under `20101212/experiments/01_d7_baseline_segmentation/results/`:

- `00_manifest/01_rd_manifest.csv`: historical 60-pair manifest, also used by the explicit frozen-reference-pair option in data preparation.
- `00_manifest/target_wcs_header.txt`: reference WCS.
- `science_arrays/north_up_RD_DNs.npy`: frozen RD array (DN, not the modern DN/s product).
- `science_arrays/north_up_pair_valid_masks.npy`: valid-pixel masks.
- `tables/03_detector_thresholds.csv`: historical detector thresholds.

Under `20101212/experiments/11_d7_patch_first_tracking_feasibility/results/`:

- `science_arrays/patch_activation_grid4.npy`
- `science_arrays/patch_component_labels.npy`

These seven files support `tests/frozen_detection_fixture.py`. They are deliberately retained outside the test directory because replay and data preparation also consume the reference manifest.

## Historical comparison assets (5 tracked files)

- `20101212/catalogs/cactus/2010-12-12_CACTus_COR2A_events.csv`
- `20101212/experiments/04_d7_external_catalog_validation/results/01_catalog_audit/dec12_frame_timeline.csv`
- `20101212/experiments/04_d7_external_catalog_validation/results/04_event_scores/mvcc_frame_scores.csv`
- `20101212/experiments/04_d7_external_catalog_validation/results/04_event_scores/seeds_frame_scores.csv`
- `20101212/experiments/11_d7_patch_first_tracking_feasibility/results/tables/03_patch_e1_track_states.csv`

These small reference tables are retained for historical comparisons, not canonical E12 algorithm selection.

## Optional historical tests

The original recovery research benchmark and the historical 32-pair downstream segmentation reference arrays are not included in the tracked assets above. The corresponding tests may skip when their external research inputs are unavailable. To opt in to the historical segmentation replay, supply the original reference arrays at the path expected by `tests/test_segmentation_reproducibility.py` and set `COR2_RUN_HISTORICAL=1` or `COR2_FROZEN_REPLAY_RUN` as documented by that test.

Do not substitute modern E12 outputs for historical reference arrays. A normal regression-suite pass does not establish bitwise equivalence for these skipped historical checks.

## Retired replay utilities

The standalone C0/E1 utilities `build_frozen_replay.py`, `validate_20101212_c0.py`, `recompute_e1_tracking.py`, and `compare_frozen_e1_numeric.py` are preserved in Git history at `58c0cec`. This revision contains the utilities, but is not a complete runnable C0/E1 pipeline; generating the historical downstream replay requires a compatible older implementation and original external inputs. Existing replay outputs can still be checked using the optional tests above. The frozen RD comparison utility remains available.
