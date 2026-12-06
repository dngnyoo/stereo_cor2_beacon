"""Export mask-to-RD-to-FITS linkage without modifying scientific arrays."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from astropy.io import fits

from cme_pipeline.core.run_layout import verify_stage, _hash_file
from cme_pipeline.core.stage_lineage import resolve_stage_run
from cme_pipeline.core.sparse_masks import active_items, load_family_masks
from cme_pipeline.cadence_selection import parse_timestamp


HEADER_KEYS = (
    "DATE-OBS", "DATE-AVG", "DATE-END", "OBSRVTRY", "INSTRUME", "DETECTOR",
    "HGLN_OBS", "HGLT_OBS", "CRLN_OBS", "CRLT_OBS", "DSUN_OBS", "RSUN",
    "HCIX_OBS", "HCIY_OBS", "HCIZ_OBS", "HAEX_OBS", "HAEY_OBS", "HAEZ_OBS",
    "HEEX_OBS", "HEEY_OBS", "HEEZ_OBS", "HEQX_OBS", "HEQY_OBS", "HEQZ_OBS",
    "SC_ROLL", "SC_PITCH", "SC_YAW", "EPHEMFIL", "ATT_FILE",
)


def write_linkage(parent, destination, union_path, family_path, *, tracking_manifest=None):
    """Use verified upstream artifacts and saved masks; publish a new directory only.

    Paths in the export are relative to its directory, including external source
    files. Preserve directory relationships when relocating the export.
    """
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    pre = resolve_stage_run(parent, "preprocessing")
    pm = verify_stage(pre, "preprocessing")
    track = resolve_stage_run(parent, "tracking")
    tm = verify_stage(track, "tracking")

    def artifact(root, meta, key):
        return root / meta["outputs"][key]["path"]

    rd_path = artifact(pre, pm, "rd")
    valid_path = artifact(pre, pm, "valid_mask")
    manifest_path = artifact(pre, pm, "manifest")
    wcs_path = artifact(pre, pm, "geometry")
    provenance_path = artifact(pre, pm, "source_provenance")
    provenance = json.loads(provenance_path.read_text())
    manifest = pd.read_csv(manifest_path)
    if tracking_manifest is None:
        # Historical runs did not register the observation CSV as an output.
        # Recover authoritative status from the verified Detection QC table.
        det = resolve_stage_run(parent, "detection")
        dm = verify_stage(det, "detection")
        qc = pd.read_csv(artifact(det, dm, "frame_qc"))
        for key in ("pair_index", "end_time"):
            if not np.array_equal(manifest[key].astype(str), qc[key].astype(str)):
                raise ValueError("RD/QC alignment mismatch: " + key)
        tracking_manifest = manifest.copy()
        tracking_manifest["f_idx"] = np.arange(len(manifest))
        tracking_manifest["observation_status"] = qc["status"]
        tracking_manifest["usable_detection"] = qc["usable_detection"]
        tracking_manifest["warmup_or_eval"] = np.where(
            qc["in_requested_date"].astype(str).str.lower().eq("true"),
            "EVALUATION", "WARMUP")
    track_df = tracking_manifest.reset_index(drop=True)
    n = len(manifest)
    if not n or manifest.pair_index.duplicated().any():
        raise ValueError("Empty or duplicate RD pair manifest")
    for key in ("pair_index", "start_time", "end_time", "start_file", "end_file"):
        if not np.array_equal(manifest[key].astype(str), track_df[key].astype(str)):
            raise ValueError("RD/tracking manifest mismatch: " + key)
    if not np.array_equal(track_df["f_idx"], np.arange(n)):
        raise ValueError("Tracking frame index mismatch")
    rd = np.load(rd_path, mmap_mode="r", allow_pickle=False)
    valid = np.load(valid_path, mmap_mode="r", allow_pickle=False)
    union = np.load(union_path, mmap_mode="r", allow_pickle=False)
    if rd.shape != valid.shape or rd.shape != union.shape or rd.shape != (n,256,256):
        raise ValueError("RD/valid/mask shape mismatch")
    if union.dtype != np.bool_ or valid.dtype != np.bool_:
        raise ValueError("Expected Boolean masks")
    families = load_family_masks(family_path)
    rel = lambda p: os.path.relpath(Path(p).absolute(), destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".linkage-") as tmp:
        out = Path(tmp) / "linkage"
        out.mkdir()
        observations = {}
        with (out / "observation_headers.jsonl").open("w", encoding="utf-8") as headers:
            def observation(value, timestamp):
                path = Path(value).absolute()
                if path not in observations:
                    header = fits.getheader(path, ext=0)
                    sha = _hash_file(path)
                    record = {
                        "observation_id": sha,
                        "fits_path": rel(path),
                        "fits_sha256": sha,
                        "source": next((x for x in reversed(path.parts) if x in ("science", "beacon")), "unknown"),
                        "header_text": header.tostring(sep="\n", endcard=True, padding=False),
                        "header_fields": {key: header[key] for key in HEADER_KEYS if key in header},
                    }
                    headers.write(json.dumps(record, default=str, allow_nan=False) + "\n")
                    observations[path] = (sha, parse_timestamp(str(header["DATE-OBS"])))
                sha, actual = observations[path]
                if abs((actual - parse_timestamp(str(timestamp))).total_seconds()) > 1:
                    raise ValueError("FITS timestamp mismatch: " + str(path))
                return sha

            frames = manifest.copy()
            frames.insert(0, "mask_index", np.arange(n))
            frames.insert(1, "rd_index", np.arange(n))
            for side in ("start", "end"):
                frames[side + "_observation_id"] = [
                    observation(p, t) for p, t in zip(manifest[side+"_file"], manifest[side+"_time"])]
                frames[side+"_file"] = manifest[side+"_file"].map(rel)
            for key in ("observation_status", "usable_detection", "warmup_or_eval"):
                frames[key] = track_df[key]
            frames["segmented_pixels"] = [int(frame.sum()) for frame in union]
            frames["rd_array_path"] = rel(rd_path)
            frames["rd_valid_mask_path"] = rel(valid_path)
            frames["union_mask_path"] = rel(union_path)
            frames["family_mask_path"] = rel(family_path)
            frames["target_wcs_path"] = "mask_wcs_header.txt"
            frames["calibration_method"] = provenance.get("calibration_method", "unknown")
            frames.to_csv(out / "mask_frame_manifest.csv", index=False)

        with (out / "family_frame_manifest.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["family_id", "mask_key", "mask_index", "pair_index", "end_time", "active_pixels"])
            for key, stack in sorted(families.items()):
                if not key.startswith("mask_") or stack.shape != union.shape or stack.dtype != np.bool_:
                    raise ValueError("Invalid family mask: " + key)
                for i, frame in active_items(stack):
                    if np.any(frame & ~union[i]):
                        raise ValueError("Family mask outside union")
                    writer.writerow([key.removeprefix("mask_"), key, i,
                                     manifest.iloc[i]["pair_index"], manifest.iloc[i]["end_time"], int(frame.sum())])
        (out / "mask_wcs_header.txt").write_bytes(wcs_path.read_bytes())
        paths = {"rd": rd_path, "valid_mask": valid_path, "rd_manifest": manifest_path,
                 "preprocessing_metadata": provenance_path, "target_wcs": wcs_path,
                 "union_mask": union_path, "family_masks": family_path}
        metadata = {
            "schema_version": 1, "path_base": "linkage_directory",
            "array_order": ["frame", "y", "x"], "array_index_base": 0,
            "fits_pixel_index_base": 1, "shape": list(union.shape),
            "observer_policy": "Use original start/end headers; end observation is mask reference time. Common target WCS is spatial only.",
            "rd_policy": "Saved north-up running difference, not a single observation image.",
            "family_loader": "cme_pipeline.core.sparse_masks.load_family_masks",
            "source_artifacts": {k: {"path": rel(p), "sha256": _hash_file(Path(p))} for k,p in paths.items()},
            "observation_count": len(observations),
            "frame_count": n,
        }
        metadata["exports"] = {p.name: _hash_file(p) for p in out.iterdir()}
        (out / "linkage_metadata.json").write_text(json.dumps(metadata, indent=2)+"\n")
        if destination.exists():
            raise FileExistsError(destination)
        out.rename(destination)
    return {p.stem: p for p in sorted(destination.iterdir())}


def export_saved_linkage(root, destination):
    root = Path(root).resolve()
    summary = root / "full_run_summary.json"
    if summary.is_file():
        steps = json.loads(summary.read_text())["steps"]
        root = Path(next(row["run"] for row in steps
                         if row["stage"] == "segmentation" and row["status"] == "COMPLETED"))
    root = resolve_stage_run(root, "segmentation")
    meta = verify_stage(root, "segmentation")
    return write_linkage(root, destination,
                         root / meta["outputs"]["pixel_masks"]["path"],
                         root / meta["outputs"]["family_pixel_masks"]["path"])
