"""D4 hierarchical detection with causal T24, outer-annulus P95 and global activation QC."""
from __future__ import annotations

from cme_pipeline.core.algorithm_names import execution_method

from collections import deque
from datetime import timedelta
from pathlib import Path
import csv
import json
import warnings

import numpy as np
from scipy.ndimage import gaussian_filter, label

from cme_pipeline.stages.preprocessing.cadence_selection import parse_timestamp

SCALES = (16, 8, 4)
SHAPES = {16: (16, 16), 8: (32, 32), 4: (64, 64)}
CONNECTIVITY_8 = np.ones((3, 3), dtype=bool)


def _scores(z: np.ndarray, valid: np.ndarray, size: int, *, score_mode: str = "abs"):
    n = 256 // size
    if z.shape != (256, 256) or valid.shape != z.shape:
        raise ValueError("Detection input must have 256x256 RD and valid masks")
    if score_mode not in {"abs", "positive"}:
        raise ValueError("score_mode must be abs or positive")
    activity = np.abs(z) if score_mode == "abs" else np.maximum(z, 0.)
    blocks = np.where(valid, activity, np.nan).reshape(
        n, size, n, size).transpose(0, 2, 1, 3).reshape(n, n, size * size)
    fractions = valid.reshape(n, size, n, size).mean(axis=(1, 3))
    accepted = (fractions >= .5) & (np.isfinite(blocks).sum(axis=2) > 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        p95 = np.nanpercentile(blocks, 95., axis=2)
    return p95, accepted & np.isfinite(p95)


def _smooth_and_z(
    rd: np.ndarray,
    valid: np.ndarray,
    *,
    denoiser: str,
    normalization_method: str = "global_zscore",
    normalization_params: dict | None = None,
):
    if denoiser == "gaussian":
        numerator = gaussian_filter(np.where(valid, rd, 0.), 1., mode="constant", cval=0.)
        denominator = gaussian_filter(valid.astype(float), 1., mode="constant", cval=0.)
        smoothed = np.full(rd.shape, np.nan, dtype=np.float64)
        usable = valid & (denominator > 0)
        smoothed[usable] = numerator[usable] / denominator[usable]
    elif denoiser == "median":
        # Legacy median implementation used nanmedian 3x3 windows.
        from numpy.lib.stride_tricks import sliding_window_view
        source = np.where(valid, rd, np.nan)
        padded = np.pad(source, 1, mode="constant", constant_values=np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            smoothed = np.nanmedian(sliding_window_view(padded, (3, 3)), axis=(-2, -1))
        smoothed[~valid] = np.nan
        usable = valid & np.isfinite(smoothed)
    else:
        raise ValueError("denoiser must be gaussian or median")
    if normalization_method == "global_zscore":
        values = smoothed[usable & np.isfinite(smoothed)]
        if not len(values) or not np.isfinite(values).all() or float(np.std(values)) <= 0:
            return None, smoothed, float("nan"), float("nan")
        mean, std = float(values.mean()), float(values.std())
        z = np.full(rd.shape, np.nan)
        z[usable] = (smoothed[usable] - mean) / std
        return z, smoothed, mean, std
    from cme_pipeline.stages.detection.normalization import normalize_smoothed
    z, center, scale, _, _ = normalize_smoothed(
        smoothed, usable, method=normalization_method, params=normalization_params
    )
    return z, smoothed, center, scale


def _threshold(values: np.ndarray, mad_multiplier: float = 3.0) -> float:
    if not np.isfinite(mad_multiplier) or mad_multiplier < 0:
        raise ValueError("mad_multiplier must be finite and nonnegative")
    if len(values) == 0:
        return float("nan")
    m = float(np.median(values))
    mad = float(np.median(np.abs(values - m)))
    return m + mad_multiplier * 1.4826 * mad


def _outer_background_p95(
    scores: np.ndarray, accepted: np.ndarray, *,
    inner_radius_px: float = 88.0,
    outer_radius_px: float = 116.0,
    min_patches: int = 3,
) -> tuple[float, int]:
    """P95 of all valid outer annulus P04 activity scores, without tail trimming."""
    if scores.shape != (64, 64) or accepted.shape != scores.shape:
        raise ValueError("Outer floor requires 64x64 P04 scores and validity")
    if not (0 <= inner_radius_px < outer_radius_px <= 128):
        raise ValueError("Invalid outer-background radial bounds")
    y, x = np.indices(scores.shape, dtype=float)
    r = np.hypot((x + .5) * 4 - 128., (y + .5) * 4 - 128.)
    ring = accepted & np.isfinite(scores) & (r >= inner_radius_px) & (r <= outer_radius_px)
    values = scores[ring]
    if len(values) < min_patches:
        return float("nan"), int(len(values))
    return float(np.percentile(values, 95)), int(len(values))


def _pure_hierarchy(flat: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    p16 = flat[16].copy()
    p08 = flat[8] & np.repeat(np.repeat(p16, 2, axis=0), 2, axis=1)
    p04 = flat[4] & np.repeat(np.repeat(p08, 2, axis=0), 2, axis=1)
    return {16: p16, 8: p08, 4: p04}


def run_detection(preprocessed_dir: str | Path, *, method: str = "detection",
                  denoiser: str = "gaussian", requested_date: str | None = None,
                  qc_max_active_fraction: float = .70,
                  min_floor_patches: int = 3,
                  t24_mad_multiplier: float = 3.0,
                  floor_mode: str = "outer_p95",
                  outer_floor_k: float = 0.0,
                  outer_floor_inner_px: float = 88.0,
                  outer_floor_outer_px: float = 116.0,
                  absolute_p04_floor: float | None = None,
                  score_mode: str = "abs",
                  output_dir: str | Path | None = None,
                  evaluation_start_date: str | None = None,
                  normalization_method: str = "global_zscore",
                  normalization_params: dict | None = None) -> Path:
    """Compute D4 on saved RD. Only strictly earlier frames enter T24."""
    if score_mode not in {"abs", "positive"}:
        raise ValueError("score_mode must be abs or positive")
    from cme_pipeline.stages.detection.normalization import NORMALIZATION_METHODS, BOUNDED_CDF_METHODS
    if normalization_method not in NORMALIZATION_METHODS:
        raise ValueError(f"Unsupported normalization_method: {normalization_method!r}")
    method = execution_method("detection", method)
    if method != "d4":
        raise ValueError("Only the detection method is supported")
    if absolute_p04_floor is None or not np.isfinite(absolute_p04_floor) or absolute_p04_floor < 0:
        raise ValueError("Detection requires finite nonnegative absolute_p04_floor")
    if floor_mode != "outer_p95":
        raise ValueError("Detection requires floor_mode=outer_p95")
    if not 0 < qc_max_active_fraction <= 1:
        raise ValueError("QC active fraction must be within (0, 1]")
    if min_floor_patches < 1:
        raise ValueError("min_floor_patches must be positive")
    if not np.isfinite(t24_mad_multiplier) or t24_mad_multiplier < 0:
        raise ValueError("t24_mad_multiplier must be finite and nonnegative")
    if not np.isfinite(outer_floor_k) or outer_floor_k < 0:
        raise ValueError("outer_floor_k must be finite and nonnegative")
    if not (0 <= outer_floor_inner_px < outer_floor_outer_px <= 128):
        raise ValueError("Invalid outer floor annulus")
    folder = Path(preprocessed_dir).resolve()
    metadata = json.loads((folder / "preprocessing_metadata.json").read_text())
    if metadata.get("unit") != "DN/s" or metadata.get("msb_applied") is not False:
        raise ValueError("Expected validated No-MSB DN/s preprocessing")
    with (folder / "01_rd_manifest.csv").open(newline="") as handle:
        manifest = list(csv.DictReader(handle))
    rd = np.load(folder / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
    valid = np.load(folder / "north_up_pair_valid_masks.npy", mmap_mode="r")
    if rd.shape != valid.shape or rd.ndim != 3 or rd.shape[1:] != (256, 256):
        raise ValueError("Incorrect RD or validity shape")
    if len(manifest) != len(rd):
        raise ValueError("RD manifest and image count mismatch")
    if requested_date is None:
        requested_date = str(metadata.get("requested_date", manifest[-1]["date_str"]))
    if evaluation_start_date is not None:
        from cme_pipeline.stages.preprocessing.data_preparation import validate_date
        evaluation_start_date = validate_date(evaluation_start_date)
        if evaluation_start_date > validate_date(requested_date):
            raise ValueError("Evaluation start exceeds end")
    out = Path(output_dir).resolve() if output_dir is not None else (
        folder.parent / f"detection_{method}_{denoiser}")
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite detector results: {out}")

    histories = {size: deque() for size in SCALES}
    rows, states, labels_list = [], [], []
    first_time = parse_timestamp(manifest[0]["end_time"])
    last_time = None
    for idx, item in enumerate(manifest):
        current = parse_timestamp(item["end_time"])
        if last_time is not None and current <= last_time:
            raise ValueError("RD manifest must be strictly chronological")
        last_time = current
        usable = np.asarray(valid[idx], dtype=bool)
        image = np.asarray(rd[idx], dtype=np.float64)
        has_data = bool(np.any(usable) and np.isfinite(image[usable]).all())
        z = None
        if has_data:
            z, _, mean, std = _smooth_and_z(
                image, usable, denoiser=denoiser,
                normalization_method=normalization_method,
                normalization_params=normalization_params,
            )
            has_data = z is not None
        else:
            mean = std = float("nan")
        scores = {}
        accepted = {}
        for size in SCALES:
            if has_data:
                scores[size], accepted[size] = _scores(z, usable, size, score_mode=score_mode)
            else:
                scores[size] = np.full(SHAPES[size], np.nan)
                accepted[size] = np.zeros(SHAPES[size], dtype=bool)

        thresholds = {}
        has_history = True
        lower = current - timedelta(hours=24)
        for size in SCALES:
            hist = histories[size]
            while hist and hist[0][0] < lower:
                hist.popleft()
            pooled = np.concatenate([values for _, values in hist]) if hist else np.array([])
            thresholds[size] = _threshold(pooled, mad_multiplier=t24_mad_multiplier)
            has_history &= bool(len(pooled) > 0 and np.isfinite(thresholds[size]))

        # Status reflects observation validity; history is updated afterwards.
        if not has_data or not np.any(accepted[4]):
            status = "MISSING_DATA"
        elif (current - first_time).total_seconds() < 24 * 3600:
            status = "WARMUP"
        elif not has_history:
            status = "NO_HISTORY"
        else:
            status = "VALID"

        flat = {
            size: accepted[size] & (scores[size] > thresholds[size])
            if status == "VALID" else np.zeros(SHAPES[size], bool)
            for size in SCALES
        }
        pre = _pure_hierarchy(flat)
        denom = int(accepted[4].sum())
        active_fraction_pre = float((pre[4] & accepted[4]).sum() / denom) if denom else float("nan")
        floor = effective = float("nan")
        floor_bound = False
        floor_sample_count = 0
        if status == "VALID":
            if active_fraction_pre >= qc_max_active_fraction:
                status = "GLOBAL_ACTIVATION"
            else:
                effective = float(thresholds[4])
                floor, floor_sample_count = _outer_background_p95(
                    scores[4], accepted[4],
                    inner_radius_px=outer_floor_inner_px,
                    outer_radius_px=outer_floor_outer_px,
                    min_patches=min_floor_patches,
                )
                if np.isfinite(floor):
                    effective = max(effective, floor)
                    floor_bound = bool(floor > thresholds[4])
                effective = max(effective, float(absolute_p04_floor))
                pre[4] = accepted[4] & (scores[4] > effective) & np.repeat(
                    np.repeat(pre[8], 2, axis=0), 2, axis=1
                )
        if status == "VALID":
            state = pre[4].astype(np.int8)
            components, _ = label(state.astype(bool), structure=CONNECTIVITY_8)
            components = components.astype(np.int32)
        else:
            state = np.full((64, 64), -1, dtype=np.int8)
            components = np.full((64, 64), -1, dtype=np.int32)
        states.append(state)
        labels_list.append(components)
        rows.append({
            "pair_index": item["pair_index"], "end_time": item["end_time"],
            "analysis_date": requested_date,
            "in_requested_date": (evaluation_start_date <= current.strftime("%Y%m%d") <= requested_date
                                  if evaluation_start_date is not None
                                  else current.strftime("%Y%m%d") == requested_date),
            "status": status, "usable_detection": status == "VALID",
            "denoiser": denoiser, "detector": method, "score_mode": score_mode,
            "active_fraction_pre": active_fraction_pre,
            "t24_mad_multiplier": t24_mad_multiplier,
            "T24_p16": thresholds[16], "T24_p08": thresholds[8],
            "T24_p04": thresholds[4], "floor_p04": floor,
            "effective_threshold_p04": effective, "floor_bound_p04": floor_bound,
            "floor_mode_p04": floor_mode,
            "outer_floor_k_p04": 0.0,
            "floor_sample_count_p04": floor_sample_count,
            "frame_z_mean": mean, "frame_z_std": std,
            "n_active_p04": int(state.sum()) if status == "VALID" else "",
        })
        # Causal raw score history: never use adjusted floor/QC masks.
        if has_data:
            for size in SCALES:
                values = scores[size][accepted[size]]
                if len(values):
                    histories[size].append((current, values.copy()))
    out.mkdir(parents=False)
    np.save(out / "patch_state_p04.npy", np.stack(states))
    np.save(out / "patch_component_labels.npy", np.stack(labels_list))
    with (out / "frame_detection_summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "detection_metadata.json").write_text(json.dumps({
        "detector": "detection", "denoiser": denoiser,
        "score_mode": score_mode,
        "t24_mad_multiplier": t24_mad_multiplier,
        "requested_date": requested_date,
        **({"evaluation_start_date": evaluation_start_date,
            "evaluation_end_date": requested_date} if evaluation_start_date is not None else {}),
        "input_dir": str(folder),
        "frames": len(rows),
        "valid_requested_frames": sum(r["status"] == "VALID" and r["in_requested_date"] for r in rows),
        "warmup_frames": sum(r["status"] == "WARMUP" for r in rows),
        "qc_max_active_fraction": qc_max_active_fraction,
        "floor_mode": floor_mode,
        "outer_floor_k": None,
        "outer_floor_inner_px": outer_floor_inner_px,
        "outer_floor_outer_px": outer_floor_outer_px,
        "absolute_p04_floor": float(absolute_p04_floor),
        "history_rule": "strictly earlier observations within trailing 24h",
        "status": "DETECTION_READY_TRACKING_NOT_RUN",
        **({
            "normalization_method": normalization_method,
            "normalization_params": dict(normalization_params or {}),
            "normalization_score_scale": (
                "bounded_signed_cdf" if normalization_method in BOUNDED_CDF_METHODS else "unbounded_z"
            ),
        } if normalization_method != "global_zscore" else {}),
    }, indent=2), encoding="utf-8")
    return out
