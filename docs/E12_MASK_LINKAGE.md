# Segmentation mask observation linkage

The canonical Stage 07 automatically writes five additional artifacts in
`07_segmentation/data/observation_linkage/`, regardless of visualization mode.
The scientific NPY and NPZ arrays remain unchanged. For a full run, this
directory is under the segmentation child run; use its metadata.json outputs
mapping to find the actual files.

## Files and indexing

| File | Purpose |
| --- | --- |
| mask_frame_manifest.csv | One row per stored RD/mask frame, including empty, warmup and QC-excluded frames |
| family_frame_manifest.csv | One row per nonempty family/frame membership, with actual logical NPZ mask key |
| observation_headers.jsonl | One record per source FITS path, SHA-256 observation ID, selected header fields and complete serialized primary header |
| mask_wcs_header.txt | Exact saved common north-up target WCS |
| linkage_metadata.json | Schema, coordinate convention, source paths and hashes, exported file hashes |

All relative paths are interpreted from the linkage directory, not the working
directory. Keep referenced parent runs and raw archives accessible. The export
is not a self-contained copy of the science arrays. Moving only the linkage
directory breaks relative references.

The frame manifest retains the original RD pair identifier, pair_index,
start_time, end_time, delta_t_min, date_str, unit and start/end FITS paths.
mask_index and rd_index are zero-based positions, not pair identifiers.
Arrays use [frame, y, x]. observation_status, usable_detection and
warmup_or_eval preserve Detection availability/evaluation distinctions.
Do not infer observational coverage from an empty mask. Family masks can
overlap; active_pixels counts each family's own support independently.

The end observation is the mask reference time, not a claim that every
difference pixel is emitted by a structure at that instant. The RD is a
difference of two calibrated, reprojected observations. Both original
headers remain available. The common target WCS describes the mask grid,
not a time-varying spacecraft ephemeris. Do not apply the raw FITS pixel WCS
directly to the north-up mask, or treat a projected mask as a 3D reconstruction.
Header fields are preserved as supplied; missing optional spacecraft fields
are not synthesized. The complete serialized primary header retains
COMMENT and HISTORY cards. SHA-256 identifies the source file content at
export time, not an independently authenticated archive checksum.

## Read a frame for modeling

```python
from pathlib import Path
import json
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from cme_pipeline.core.sparse_masks import load_family_masks

link = Path("runs/cor2_demo/stage_runs/07_segmentation/07_segmentation/data/observation_linkage")
frames = pd.read_csv(link / "mask_frame_manifest.csv")
members = pd.read_csv(link / "family_frame_manifest.csv")
headers = {h["observation_id"]: h for h in (
    json.loads(line) for line in (link / "observation_headers.jsonl").read_text().splitlines()
)}
# Select a nonempty family/frame in the requested evaluation interval.
selected = members.merge(frames, on=["mask_index", "pair_index", "end_time"])
selected = selected.loc[selected.warmup_or_eval.eq("EVALUATION") &
                        selected.usable_detection.astype(str).str.lower().eq("true")]
if selected.empty:
    raise ValueError("No active evaluation family frames")
row = selected.iloc[0]
i = int(row.mask_index)
j = int(row.rd_index)
rd = np.load(link / row.rd_array_path, mmap_mode="r")[j]
valid = np.load(link / row.rd_valid_mask_path, mmap_mode="r")[j]
union = np.load(link / row.union_mask_path, mmap_mode="r")[i]
family = load_family_masks(link / row.family_mask_path)[row.mask_key][i]
start_header = fits.Header.fromstring(headers[row.start_observation_id]["header_text"], sep="\n")
end_header = fits.Header.fromstring(headers[row.end_observation_id]["header_text"], sep="\n")
wcs = WCS(fits.Header.fromstring((link / row.target_wcs_path).read_text(), sep="\n"))
y, x = np.nonzero(family)
lon, lat = wcs.pixel_to_world_values(x, y)  # WCS output units, inspect wcs.world_axis_units
print(row.end_time, end_header.get("DSUN_OBS"), wcs.world_axis_units)
```

Use the original observer coordinates and observation time with the target
angular coordinates when constructing lines of sight. Apply an appropriate
physical model separately. The supplied header geometry is not independent
validation of spacecraft pointing accuracy.

## Existing runs

```bash
python -m cme_pipeline export-mask-linkage \
    --run-root runs/cor2_demo \
    --output-dir runs/cor2_demo_linkage
```

The command also accepts a completed standalone segmentation or a descendant
with explicit parent provenance. It verifies registered source stage artifacts
and refuses existing output directories. It does not change the original
stage metadata or recalculate science. Raw FITS must still be accessible;
missing files and timestamp mismatches fail the export.

## Visualization

Stage 07 renders three aligned panels: original saved RD, family masks on a
black background, and semitransparent family masks over the RD. All use
zero-based pixel centers, origin lower, and image bounds -0.5 to 255.5.
Overlapping families remain separate in the arrays; colors in plots are
illustrative, and magenta dashed contours mark overlaps. RD display uses
the existing -600 to +600 DN/s range. Diagnostic mode selects representative
evaluation frames; all mode renders every evaluation frame, not warmup.

```bash
python -m cme_pipeline visualize --run-root runs/cor2_demo \
    --stages segmentation --mode all \
    --output-dir runs/cor2_demo_segmentation_figures
```

## Verification scope

On 2010-12-12 (two warmup days), both saved-run exports and new Stage 07
automatic exports completed. Each linked 97 RD frames and 107 original
observations. Identity: 62 active family-frame rows, 22,715 union pixels.
R1: 67 rows, 51,175 union pixels. Union and independent family masks matched
the previous verified results exactly; linked artifacts and source FITS
hashes passed. Both new diagnostic render runs reported seven figures.
All three synthetic linkage tests and the synthetic three-panel alignment test passed. The updated full suite reported 383 passed, 7 skipped, 148 warnings and 12 subtests passed. Annual-scale export performance and visual inspection of representative PNGs are not yet certified.

## Per-family temporal products

New Stage 07 runs automatically register products in `07_segmentation/data/temporal_union/`.
Each NPZ contains ordinary 2D arrays keyed by `mask_<family_id>`, readable with
`numpy.load(..., allow_pickle=False)`. Only evaluation frames with usable detection
contribute. Families without active eligible pixels are omitted.

- `family_temporal_union_masks.npz`: Boolean observed spatial union.
- `family_temporal_first_arrival_maps.npz`: int32 earliest contributing mask index.
- `family_temporal_last_arrival_maps.npz`: int32 latest contributing mask index.
- `family_temporal_occupancy_maps.npz`: uint32 count of contributing observations.
- `family_temporal_union_manifest.csv`: family keys, active frame counts, time bounds and union area.

Arrival indices are zero-based indices into the original mask/RD arrays and
`observation_linkage/mask_frame_manifest.csv`; -1 indicates never observed.
Occupancy is a count, not duration. These products share the north-up grid and
`observation_linkage/mask_wcs_header.txt`. They are projected observed support,
not an interpolated trajectory or a single-time CME shape. Gaps are not filled.
Independent family overlap is preserved. The segmentation visualization command
also renders a four-panel PNG for each contributing family in `temporal_union/`.
Older completed runs without these products remain readable.
