"""Selectable normalization methods for STEREO-A COR2 detection experiments.

Default production behavior remains ``global_zscore`` (N0).
All non-N0 methods are experimental research candidates that operate on the
masked-Gaussian-smoothed physical RD (DN/s) and preserve an explicit separation
between physical RD, detection activity, tracking confidence, and signed
segmentation signal.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

NORMALIZATION_METHODS = (
    "global_zscore",
    "global_median_mad",
    "clipped_global_zscore",
    "masked_signed_clahe",
    "global_masked_signed_cdf",
    "robust_masked_signed_clahe",
)

BOUNDED_CDF_METHODS = frozenset({
    "masked_signed_clahe",
    "global_masked_signed_cdf",
    "robust_masked_signed_clahe",
})


@dataclass(frozen=True)
class NormalizationBundle:
    """Explicitly separated signals produced for downstream stage safety.

    Attributes
    ----------
    method:
        Canonical normalization method name.
    physical_rd:
        Raw signed running-difference image (DN/s).
    smoothed_rd:
        Valid-mask-normalized Gaussian-smoothed physical RD (DN/s).
    detection_activity:
        Normalized array used for P16/P08/P04 detection scoring.
    tracking_confidence:
        Score array guaranteed to share the scale of ``detection_activity``
        (safe to compare with ``effective_threshold_p04``).
    segmentation_signal:
        Signed physical-zero-referenced signal preserved independently so that
        bounded or unsigned detection transforms never silently alter the
        segmentation ``> 0`` criterion.
    score_scale:
        ``"unbounded_z"`` for Z-like methods or ``"bounded_signed_cdf"`` for
        zero-anchored CDF methods in ``[-1, 1]``.
    center:
        Location statistic used by the method (mean, median, or 0.0).
    scale:
        Scale statistic used by the method (std, MAD scale, or histogram half-range).
    params:
        Parameter dictionary used for provenance tracking.
    """

    method: str
    physical_rd: np.ndarray
    smoothed_rd: np.ndarray
    detection_activity: np.ndarray | None
    tracking_confidence: np.ndarray | None
    segmentation_signal: np.ndarray | None
    score_scale: str
    center: float
    scale: float
    params: dict[str, Any] = field(default_factory=dict)


def _clip_histogram(hist: np.ndarray, limit: float) -> np.ndarray:
    """Redistribute integer histogram counts deterministically under ``cap``."""
    hist = np.asarray(hist, dtype=np.int64).copy()
    total = int(hist.sum())
    if total == 0:
        return hist
    cap = max(int(np.ceil(total / len(hist))), int(np.ceil(limit * total)))
    hist = np.minimum(hist, cap)
    excess = total - int(hist.sum())
    while excess:
        free = np.flatnonzero(hist < cap)
        if not len(free):
            raise AssertionError("histogram capacity exhausted")
        share = excess // len(free)
        if share:
            inc = np.minimum(cap - hist[free], share)
            hist[free] += inc
            excess -= int(inc.sum())
        else:
            take = free[(np.arange(excess) * len(free)) // excess]
            hist[take] += 1
            excess = 0
    return hist


def _masked_signed_clahe_with_range(
    image: np.ndarray,
    valid: np.ndarray,
    half_range: float,
    *,
    tile: int = 32,
    clip_limit: float = 0.01,
    bins: int = 256,
    min_tile_samples: int = 32,
) -> np.ndarray:
    """Zero-anchored, masked, clipped local CDF over fixed ``[-half_range, +half_range]``.

    - Invalid pixels are excluded from every histogram and remain ``NaN``.
    - Physical RD zero maps exactly to ``0.0``.
    - Positive inputs map to ``[0, 1]``; negative inputs map to ``[-1, 0]``.
    - Sparse or constant tiles fall back to the valid-pixel global CDF.
    - Tile-center bilinear interpolation keeps the mapping monotonic and smooth.
    """
    image = np.asarray(image, dtype=np.float64)
    mask = np.asarray(valid, dtype=bool) & np.isfinite(image)
    if image.ndim != 2 or mask.shape != image.shape:
        raise ValueError("expected matching 2D image and valid mask")
    h, w = image.shape
    if tile < 1 or h % tile or w % tile or bins < 4 or not (0.0 < clip_limit <= 1.0):
        raise ValueError("invalid tile, bins, or clip_limit")
    result = np.full(image.shape, np.nan, dtype=np.float64)
    values = image[mask]
    if not len(values):
        return result
    q = float(half_range)
    if not np.isfinite(q) or q <= 0.0 or np.ptp(values) <= 0.0:
        result[mask] = 0.0
        return result

    edges = np.linspace(-q, q, bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    xp = np.concatenate(([-q], centers, [q]))
    filled = np.where(mask, np.clip(image, -q, q), 0.0)

    def _cdf(samples: np.ndarray) -> np.ndarray:
        counts, _ = np.histogram(samples, bins=edges)
        clipped = _clip_histogram(counts, clip_limit)
        return np.concatenate(([0.0], (np.cumsum(clipped) - 0.5 * clipped) / clipped.sum(), [1.0]))

    fallback = _cdf(filled[mask])
    nr, nc = h // tile, w // tile
    lookup = np.empty((nr, nc, len(xp)), dtype=np.float64)
    for iy in range(nr):
        for ix in range(nc):
            sl = (slice(iy * tile, (iy + 1) * tile), slice(ix * tile, (ix + 1) * tile))
            samples = filled[sl][mask[sl]]
            lookup[iy, ix] = (
                _cdf(samples)
                if len(samples) >= min_tile_samples and np.ptp(samples) > 0.0
                else fallback
            )

    y, x = np.indices(image.shape, dtype=np.float64)
    gy = np.clip((y + 0.5) / tile - 0.5, 0.0, nr - 1)
    gx = np.clip((x + 0.5) / tile - 0.5, 0.0, nc - 1)
    iy = gy.astype(int)
    ix = gx.astype(int)
    dy, dx = gy - iy, gx - ix
    upper_y = np.minimum(iy + 1, nr - 1)
    upper_x = np.minimum(ix + 1, nc - 1)

    k = np.clip(np.searchsorted(xp, filled, side="right") - 1, 0, len(xp) - 2)
    f = (filled - xp[k]) / (xp[k + 1] - xp[k])
    k0 = int(np.searchsorted(xp, 0.0, side="right") - 1)
    f0 = -xp[k0] / (xp[k0 + 1] - xp[k0])

    def _eval(row: np.ndarray, col: np.ndarray) -> np.ndarray:
        val = (1.0 - f) * lookup[row, col, k] + f * lookup[row, col, k + 1]
        zero = (1.0 - f0) * lookup[row, col, k0] + f0 * lookup[row, col, k0 + 1]
        delta = val - zero
        return np.where(
            filled > 0.0,
            np.maximum(delta, 0.0) / np.maximum(1.0 - zero, 1e-12),
            np.where(filled < 0.0, np.minimum(delta, 0.0) / np.maximum(zero, 1e-12), 0.0),
        )

    mapped = (
        (1.0 - dy) * (1.0 - dx) * _eval(iy, ix)
        + (1.0 - dy) * dx * _eval(iy, upper_x)
        + dy * (1.0 - dx) * _eval(upper_y, ix)
        + dy * dx * _eval(upper_y, upper_x)
    )
    result[mask] = np.clip(mapped[mask], -1.0, 1.0)
    return result


def normalize_smoothed(
    smoothed: np.ndarray,
    usable: np.ndarray,
    method: str = "global_zscore",
    params: dict[str, Any] | None = None,
) -> tuple[np.ndarray | None, float, float, str, dict[str, Any]]:
    """Normalize a Gaussian-smoothed physical RD frame using ``method``.

    Returns ``(normalized_map, center, scale, score_scale, resolved_params)``.
    ``normalized_map`` is ``None`` if the frame has no usable variance/range.
    """
    if method not in NORMALIZATION_METHODS:
        raise ValueError(f"Unsupported normalization method: {method!r}")
    cfg = dict(params or {})
    mask = np.asarray(usable, dtype=bool) & np.isfinite(smoothed)
    values = np.asarray(smoothed[mask], dtype=np.float64)
    if not len(values) or not np.isfinite(values).all():
        return None, float("nan"), float("nan"), _score_scale(method), cfg

    if method == "global_zscore":
        mean = float(values.mean())
        std = float(values.std())
        if std <= 0.0:
            return None, float("nan"), float("nan"), "unbounded_z", cfg
        out = np.full(smoothed.shape, np.nan, dtype=np.float64)
        out[mask] = (values - mean) / std
        return out, mean, std, "unbounded_z", cfg

    if method == "global_median_mad":
        med = float(np.median(values))
        mad_scale = float(1.4826 * np.median(np.abs(values - med)))
        if mad_scale <= 0.0:
            return None, med, mad_scale, "unbounded_z", cfg
        out = np.full(smoothed.shape, np.nan, dtype=np.float64)
        out[mask] = (values - med) / mad_scale
        return out, med, mad_scale, "unbounded_z", cfg

    if method == "clipped_global_zscore":
        pct = float(cfg.get("percentile", 99.5))
        if not (50.0 < pct <= 100.0):
            raise ValueError("percentile must be in (50, 100]")
        q = float(np.percentile(np.abs(values), pct))
        if q <= 0.0:
            return None, float("nan"), float("nan"), "unbounded_z", {"percentile": pct}
        clipped = np.clip(values, -q, q)
        mean = float(clipped.mean())
        std = float(clipped.std())
        if std <= 0.0:
            return None, mean, std, "unbounded_z", {"percentile": pct}
        out = np.full(smoothed.shape, np.nan, dtype=np.float64)
        out[mask] = (clipped - mean) / std
        return out, mean, std, "unbounded_z", {"percentile": pct, "half_range": q}

    if method in ("masked_signed_clahe", "global_masked_signed_cdf"):
        tile = int(max(smoothed.shape) if method == "global_masked_signed_cdf" else cfg.get("tile", 32))
        clip_limit = float(cfg.get("clip_limit", 0.01))
        bins = int(cfg.get("bins", 256))
        pct = float(cfg.get("percentile", 99.5))
        min_samples = int(cfg.get("min_tile_samples", 32))
        q = float(np.percentile(np.abs(values), pct))
        if q <= 0.0 or np.ptp(values) <= 0.0:
            return None, 0.0, q, "bounded_signed_cdf", {
                "tile": tile, "clip_limit": clip_limit, "bins": bins,
                "percentile": pct, "min_tile_samples": min_samples,
            }
        out = _masked_signed_clahe_with_range(
            smoothed, mask, q,
            tile=tile, clip_limit=clip_limit, bins=bins, min_tile_samples=min_samples,
        )
        return out, 0.0, q, "bounded_signed_cdf", {
            "tile": tile, "clip_limit": clip_limit, "bins": bins,
            "percentile": pct, "min_tile_samples": min_samples, "half_range": q,
        }

    if method == "robust_masked_signed_clahe":
        # Physical-zero-centered robust histogram domain: [-k * sigma_MAD, +k * sigma_MAD].
        # Note: sigma_MAD = 1.4826 * median(|S - median(S)|) estimates dispersion robustly,
        # while the histogram itself remains anchored at physical RD zero (0.0 DN/s),
        # NOT at median(S). This preserves sign and eliminates per-frame P99.5 stretching.
        tile = int(cfg.get("tile", 32))
        clip_limit = float(cfg.get("clip_limit", 0.01))
        bins = int(cfg.get("bins", 256))
        range_mad_k = float(cfg.get("range_mad_k", 6.0))
        min_samples = int(cfg.get("min_tile_samples", 32))
        if not np.isfinite(range_mad_k) or range_mad_k <= 0.0:
            raise ValueError("range_mad_k must be finite and positive")
        med = float(np.median(values))
        mad_scale = float(1.4826 * np.median(np.abs(values - med)))
        if mad_scale <= 0.0 or np.ptp(values) <= 0.0:
            return None, 0.0, 0.0, "bounded_signed_cdf", {
                "tile": tile, "clip_limit": clip_limit, "bins": bins,
                "range_mad_k": range_mad_k, "min_tile_samples": min_samples,
            }
        half_range = float(range_mad_k * mad_scale)
        out = _masked_signed_clahe_with_range(
            smoothed, mask, half_range,
            tile=tile, clip_limit=clip_limit, bins=bins, min_tile_samples=min_samples,
        )
        return out, 0.0, half_range, "bounded_signed_cdf", {
            "tile": tile, "clip_limit": clip_limit, "bins": bins,
            "range_mad_k": range_mad_k, "min_tile_samples": min_samples,
            "mad_scale": mad_scale, "half_range": half_range,
            "frame_median_reference": med,
        }

    raise AssertionError(f"Unhandled method: {method}")


def _score_scale(method: str) -> str:
    return "bounded_signed_cdf" if method in BOUNDED_CDF_METHODS else "unbounded_z"


def build_normalization_bundle(
    physical_rd: np.ndarray,
    smoothed_rd: np.ndarray,
    usable: np.ndarray,
    method: str = "global_zscore",
    params: dict[str, Any] | None = None,
) -> NormalizationBundle:
    """Create a stage-safe bundle keeping segmentation on the baseline N0 signal."""
    det_map, center, scale, score_scale, resolved = normalize_smoothed(
        smoothed_rd, usable, method=method, params=params,
    )
    if method == "global_zscore":
        seg_map = det_map
    else:
        seg_map, _, _, _, _ = normalize_smoothed(smoothed_rd, usable, method="global_zscore")
    return NormalizationBundle(
        method=method,
        physical_rd=physical_rd,
        smoothed_rd=smoothed_rd,
        detection_activity=det_map,
        tracking_confidence=det_map,
        segmentation_signal=seg_map,
        score_scale=score_scale,
        center=center,
        scale=scale,
        params=resolved,
    )
