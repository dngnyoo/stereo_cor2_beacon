#!/usr/bin/env python3
"""Standalone server-side selective RD frame extractor (memory-mapped, read-only).

Deploy to DMLab and run against a JSON request manifest containing per-year
array_indices (0-based row indices into each annual 01_rd_manifest.csv).

Never modifies original server arrays and never loads full annual arrays into RAM.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np


CANDIDATE_REL_DIRS = [
    "stage_runs/01_02_preprocessing_detection/01_preprocessing/data/acquisition/preprocessed",
    "stage_runs/01_02_preprocessing_detection/01_preprocessing/data/preprocessed",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_preprocessed_dir(run_dir: Path) -> Path:
    for rel in CANDIDATE_REL_DIRS:
        p = run_dir / rel
        if (p / "north_up_RD_DNs_per_second.npy").is_file():
            return p
    raise FileNotFoundError(f"Could not find north_up_RD_DNs_per_second.npy under {run_dir}")


def extract_year(
    e12_root: Path,
    year: int,
    requested_indices: list[int],
    requested_pair_indices: list[int],
    requested_timestamps: list[str],
    out_dir: Path,
) -> dict:
    run_dir = e12_root / "runs" / f"e12_{year}_identity_002"
    pre_dir = find_preprocessed_dir(run_dir)
    rd_path = pre_dir / "north_up_RD_DNs_per_second.npy"
    mask_path = pre_dir / "north_up_pair_valid_masks.npy"
    meta_path = pre_dir / "preprocessing_metadata.json"
    wcs_path = pre_dir / "target_wcs_header.txt"

    if not mask_path.is_file():
        raise FileNotFoundError(f"Missing valid mask array: {mask_path}")

    # Deduplicate and sort while keeping consistent ordering
    seen = {}
    for ai, pi, ts in zip(requested_indices, requested_pair_indices, requested_timestamps):
        ai_int = int(ai)
        if ai_int not in seen:
            seen[ai_int] = (int(pi), str(ts))
    sorted_ai = sorted(seen.keys())
    sorted_pi = [seen[i][0] for i in sorted_ai]
    sorted_ts = [seen[i][1] for i in sorted_ai]

    # Open strictly read-only memory maps
    rd_mm = np.load(rd_path, mmap_mode="r")
    mk_mm = np.load(mask_path, mmap_mode="r")

    orig_rd_shape = list(rd_mm.shape)
    orig_rd_dtype = str(rd_mm.dtype)
    orig_mk_shape = list(mk_mm.shape)
    orig_mk_dtype = str(mk_mm.dtype)

    if rd_mm.ndim != 3 or mk_mm.ndim != 3 or rd_mm.shape != mk_mm.shape:
        raise ValueError(f"Shape mismatch for {year}: rd={rd_mm.shape}, mask={mk_mm.shape}")

    n_total = rd_mm.shape[0]
    for ai in sorted_ai:
        if ai < 0 or ai >= n_total:
            raise IndexError(f"Year {year}: array_index {ai} out of bounds [0, {n_total})")

    # Selective extraction (copies ONLY requested slices)
    idx_arr = np.array(sorted_ai, dtype=np.int64)
    rd_sub = np.asarray(rd_mm[idx_arr], dtype=np.float32)
    mk_sub = np.asarray(mk_mm[idx_arr], dtype=bool)

    pre_meta = meta_path.read_text(encoding="utf-8") if meta_path.is_file() else ""
    wcs_hdr = wcs_path.read_text(encoding="utf-8") if wcs_path.is_file() else ""

    out_dir.mkdir(parents=True, exist_ok=True)
    out_npz = out_dir / f"e12_{year}_selected_rd.npz"
    np.savez_compressed(
        out_npz,
        year=np.array(year, dtype=np.int64),
        array_indices=idx_arr,
        pair_indices=np.array(sorted_pi, dtype=np.int64),
        end_times=np.array(sorted_ts, dtype=str),
        rd_frames=rd_sub,
        valid_masks=mk_sub,
        orig_rd_shape=np.array(orig_rd_shape, dtype=np.int64),
        orig_rd_dtype=np.array(orig_rd_dtype, dtype=str),
        orig_mask_shape=np.array(orig_mk_shape, dtype=np.int64),
        orig_mask_dtype=np.array(orig_mk_dtype, dtype=str),
        source_rd_path=np.array(str(rd_path), dtype=str),
        source_mask_path=np.array(str(mask_path), dtype=str),
        preprocessing_metadata_json=np.array(pre_meta, dtype=str),
        target_wcs_header_txt=np.array(wcs_hdr, dtype=str),
    )

    digest = sha256_file(out_npz)
    size_bytes = out_npz.stat().st_size
    return {
        "year": year,
        "output_file": out_npz.name,
        "sha256": digest,
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 ** 2), 3),
        "n_frames_extracted": len(sorted_ai),
        "orig_rd_shape": orig_rd_shape,
        "orig_rd_dtype": orig_rd_dtype,
        "extracted_rd_shape": list(rd_sub.shape),
        "extracted_rd_dtype": str(rd_sub.dtype),
        "orig_mask_shape": orig_mk_shape,
        "orig_mask_dtype": orig_mk_dtype,
        "extracted_mask_shape": list(mk_sub.shape),
        "extracted_mask_dtype": str(mk_sub.dtype),
        "source_rd_path": str(rd_path),
        "source_mask_path": str(mask_path),
    }


def main():
    t0 = time.time()
    p = argparse.ArgumentParser()
    p.add_argument("--request-json", type=Path, required=True)
    p.add_argument("--e12-root", type=Path, default=Path("/home/dyoo12/stereo_cor2_e12"))
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()

    req = json.loads(args.request_json.read_text(encoding="utf-8"))
    years_map = req["years"]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    sha_lines = []
    for y_str in sorted(years_map.keys()):
        spec = years_map[y_str]
        rec = extract_year(
            e12_root=args.e12_root,
            year=int(y_str),
            requested_indices=spec["array_indices"],
            requested_pair_indices=spec["pair_indices"],
            requested_timestamps=spec["end_times"],
            out_dir=args.out_dir,
        )
        results.append(rec)
        sha_lines.append(f"{rec['sha256']}  {rec['output_file']}")
        print(f"[OK] {rec['year']}: {rec['n_frames_extracted']} frames -> {rec['output_file']} ({rec['size_mb']:.2f} MiB)")

    (args.out_dir / "extraction_checksums.sha256").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    meta = {
        "request_tag": req.get("tag", "unknown"),
        "e12_root": str(args.e12_root),
        "n_years": len(results),
        "total_frames_extracted": sum(r["n_frames_extracted"] for r in results),
        "total_compressed_mb": round(sum(r["size_mb"] for r in results), 3),
        "elapsed_sec": round(time.time() - t0, 2),
        "years": results,
    }
    (args.out_dir / "server_extraction_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[DONE] {meta['total_frames_extracted']} frames, {meta['total_compressed_mb']:.2f} MiB in {meta['elapsed_sec']}s")


if __name__ == "__main__":
    main()
