r"""Signed Radial Evidence Engine for Complementary CME Structure Analysis.

Extracts independent positive (E_pos = max(Z, 0)) and negative (E_neg = max(-Z, 0))
evidence maps from standardized running-difference images.

Maintains strict separation between positive and negative evidence:
- Does NOT alter or replace the positive RET-V2 tracking pipeline.
- Uses identical validity masks, Gaussian smoothing scale (sigma_s = 2.0),
  polar coordinate geometry, and radial ray integration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
from scipy.signal import find_peaks, peak_widths

from cme_pipeline.utils.geometry import circular_diff_deg
from experiments.ret_tracking.ret_evidence_engine import (
    PolarGridGeometry,
    apply_spatial_gaussian_spreading,
    sample_polar_evidence,
    accumulate_radial_evidence,
)


@dataclass
class TrackSignedDiagnostics:
    """Track-conditioned signed evidence metrics for a single observation."""
    frame_idx: int
    pair_number: int
    timestamp: str
    track_id: int
    status: str
    hits: int
    missed_count: int
    cpa_deg: float
    r_front_px: float
    r_peak_pos_px: float
    r_peak_neg_px: Optional[float]
    r_centroid_pos_px: float
    r_centroid_neg_px: Optional[float]
    delta_r_peak_px: Optional[float]  # r_pos - r_neg
    delta_r_centroid_px: Optional[float]  # r_pos_centroid - r_neg_centroid
    pos_evidence_sum: float
    neg_evidence_sum: float
    neg_to_pos_ratio: float
    pos_peak_pa_deg: float
    neg_peak_pa_deg: Optional[float]
    delta_pa_peak_deg: Optional[float]  # circular diff
    pos_width_deg: float
    neg_width_deg: Optional[float]
    angular_overlap_jaccard: float
    radial_profile_overlap: float
    neg_evidence_status: str  # 'coherent', 'weak_or_absent', 'multimodal'
    valid_polar_coverage: float
    is_outer_fov_censored: bool


def compute_signed_pixel_evidence(
    z_map: np.ndarray,
    valid_mask: np.ndarray,
    sigma_s: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Computes independent positive and negative pixel evidence maps and their spread fields.

    Returns:
        ev_pos_raw: max(Z, 0)
        ev_neg_raw: max(-Z, 0)
        ev_pos_spread: Gaussian-spread positive evidence
        ev_neg_spread: Gaussian-spread negative evidence
    """
    ev_pos_raw = np.zeros_like(z_map, dtype=np.float32)
    ev_neg_raw = np.zeros_like(z_map, dtype=np.float32)

    val_idx = np.where(valid_mask)
    if len(val_idx[0]) > 0:
        z_vals = z_map[val_idx].astype(np.float32)
        ev_pos_raw[val_idx] = np.maximum(0.0, z_vals)
        ev_neg_raw[val_idx] = np.maximum(0.0, -z_vals)

    ev_pos_spread = apply_spatial_gaussian_spreading(ev_pos_raw, valid_mask, sigma_s)
    ev_neg_spread = apply_spatial_gaussian_spreading(ev_neg_raw, valid_mask, sigma_s)

    return ev_pos_raw, ev_neg_raw, ev_pos_spread, ev_neg_spread


def sample_signed_polar_evidence(
    ev_pos_spread: np.ndarray,
    ev_neg_spread: np.ndarray,
    valid_mask: np.ndarray,
    grid: PolarGridGeometry,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transforms both positive and negative spread evidence into polar coordinates.

    Returns:
        polar_pos: (n_r, n_pa) float32
        polar_neg: (n_r, n_pa) float32
        polar_val: (n_r, n_pa) bool
    """
    polar_pos, polar_val = sample_polar_evidence(ev_pos_spread, valid_mask, grid)
    polar_neg, _ = sample_polar_evidence(ev_neg_spread, valid_mask, grid)
    return polar_pos, polar_neg, polar_val


def accumulate_signed_radial_evidence(
    polar_pos: np.ndarray,
    polar_neg: np.ndarray,
    polar_val: np.ndarray,
    grid: PolarGridGeometry,
    angular_smooth_sigma_deg: float = 2.0,
    normalize_by_length: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Computes radial accumulation and angular profiles for both signs independently.

    Returns:
        a_pos_raw, a_pos_smooth: Positive angular profile
        a_neg_raw, a_neg_smooth: Negative angular profile
        valid_length: Valid radial support length per ray (pixels)
    """
    a_pos_raw, a_pos_smooth, valid_length = accumulate_radial_evidence(
        polar_pos, polar_val, grid, angular_smooth_sigma_deg, normalize_by_length
    )
    a_neg_raw, a_neg_smooth, _ = accumulate_radial_evidence(
        polar_neg, polar_val, grid, angular_smooth_sigma_deg, normalize_by_length
    )
    return a_pos_raw, a_pos_smooth, a_neg_raw, a_neg_smooth, valid_length


def extract_track_signed_diagnostics(
    frame_idx: int,
    pair_number: int,
    timestamp: str,
    track_id: int,
    status: str,
    hits: int,
    missed_count: int,
    cpa_deg: float,
    r_front_px: float,
    pa_width_deg: float,
    polar_pos: np.ndarray,
    polar_neg: np.ndarray,
    polar_val: np.ndarray,
    a_pos_smooth: np.ndarray,
    a_neg_smooth: np.ndarray,
    grid: PolarGridGeometry,
    min_neg_peak_prominence: float = 0.5,
    r_fov_censor_limit: float = 120.0,
) -> TrackSignedDiagnostics:
    """Extracts signed evidence diagnostics conditioned on an active RET-V2 track's angular lobe."""
    half_w = pa_width_deg / 2.0
    # Determine lobe angular indices
    d_pa = circular_diff_deg(grid.pa_bins, cpa_deg)
    lobe_mask = np.abs(d_pa) <= half_w
    lobe_indices = np.where(lobe_mask)[0]

    is_censored = r_front_px >= r_fov_censor_limit

    if len(lobe_indices) == 0:
        return TrackSignedDiagnostics(
            frame_idx=frame_idx,
            pair_number=pair_number,
            timestamp=timestamp,
            track_id=track_id,
            status=status,
            hits=hits,
            missed_count=missed_count,
            cpa_deg=cpa_deg,
            r_front_px=r_front_px,
            r_peak_pos_px=0.0,
            r_peak_neg_px=None,
            r_centroid_pos_px=0.0,
            r_centroid_neg_px=None,
            delta_r_peak_px=None,
            delta_r_centroid_px=None,
            pos_evidence_sum=0.0,
            neg_evidence_sum=0.0,
            neg_to_pos_ratio=0.0,
            pos_peak_pa_deg=cpa_deg,
            neg_peak_pa_deg=None,
            delta_pa_peak_deg=None,
            pos_width_deg=pa_width_deg,
            neg_width_deg=None,
            angular_overlap_jaccard=0.0,
            radial_profile_overlap=0.0,
            neg_evidence_status="weak_or_absent",
            valid_polar_coverage=0.0,
            is_outer_fov_censored=is_censored,
        )

    # 1. Angular evidence sums
    pos_ev_sum = float(np.sum(a_pos_smooth[lobe_indices]))
    neg_ev_sum = float(np.sum(a_neg_smooth[lobe_indices]))
    neg_pos_ratio = float(neg_ev_sum / max(1e-6, pos_ev_sum))

    # 2. Angular peaks within sector
    pos_sector = a_pos_smooth[lobe_indices]
    neg_sector = a_neg_smooth[lobe_indices]

    pos_pk_rel = int(np.argmax(pos_sector))
    pos_peak_pa = float(grid.pa_bins[lobe_indices[pos_pk_rel]])

    # 3. Radial profiles inside lobe
    rad_pos = np.mean(polar_pos[:, lobe_indices], axis=1)  # (n_r,)
    rad_neg = np.mean(polar_neg[:, lobe_indices], axis=1)  # (n_r,)
    val_sub = polar_val[:, lobe_indices]
    coverage = float(np.mean(val_sub))

    # Positive radial peak and centroid
    pos_r_pk_idx = int(np.argmax(rad_pos))
    r_peak_pos = float(grid.r_bins[pos_r_pk_idx])
    sum_rad_pos = np.sum(rad_pos)
    if sum_rad_pos > 1e-6:
        r_centroid_pos = float(np.sum(grid.r_bins * rad_pos) / sum_rad_pos)
    else:
        r_centroid_pos = r_peak_pos

    # 4. Negative evidence characterization
    max_neg_val = float(np.max(rad_neg))
    sum_rad_neg = float(np.sum(rad_neg))

    # Find peaks in negative radial profile
    neg_peaks, neg_props = find_peaks(rad_neg, prominence=min_neg_peak_prominence, distance=5)

    neg_status = "coherent"
    r_peak_neg = None
    r_centroid_neg = None
    neg_peak_pa = None
    delta_pa_peak = None
    neg_width = None

    if max_neg_val < 0.25 or sum_rad_neg < 1.0 or neg_pos_ratio < 0.05:
        neg_status = "weak_or_absent"
    elif len(neg_peaks) > 2:
        neg_status = "multimodal"
        # still compute dominant peak
        neg_r_pk_idx = int(np.argmax(rad_neg))
        r_peak_neg = float(grid.r_bins[neg_r_pk_idx])
        r_centroid_neg = float(np.sum(grid.r_bins * rad_neg) / max(1e-6, sum_rad_neg))
    else:
        neg_r_pk_idx = int(np.argmax(rad_neg))
        r_peak_neg = float(grid.r_bins[neg_r_pk_idx])
        r_centroid_neg = float(np.sum(grid.r_bins * rad_neg) / max(1e-6, sum_rad_neg))

    if neg_status != "weak_or_absent":
        neg_pk_rel = int(np.argmax(neg_sector))
        neg_peak_pa = float(grid.pa_bins[lobe_indices[neg_pk_rel]])
        delta_pa_peak = float(circular_diff_deg(neg_peak_pa, pos_peak_pa))

        # Estimate negative angular width within sector
        neg_thresh = 0.5 * float(np.max(neg_sector))
        neg_supp = np.where(neg_sector >= neg_thresh)[0]
        neg_width = float(len(neg_supp) * (grid.pa_bins[1] - grid.pa_bins[0])) if len(neg_supp) else pa_width_deg

    # 5. Radial separations: positive radius minus negative radius
    delta_r_peak = (r_peak_pos - r_peak_neg) if r_peak_neg is not None else None
    delta_r_centroid = (r_centroid_pos - r_centroid_neg) if r_centroid_neg is not None else None

    # 6. Angular overlap Jaccard
    pos_active = pos_sector >= (0.2 * np.max(pos_sector) if np.max(pos_sector) > 0 else 0.1)
    neg_active = neg_sector >= (0.2 * np.max(neg_sector) if np.max(neg_sector) > 0 else 0.1)
    intersection = np.sum(pos_active & neg_active)
    union = np.sum(pos_active | neg_active)
    jaccard = float(intersection / max(1, union))

    # 7. Radial profile overlap (Bhattacharyya coefficient)
    if sum_rad_pos > 1e-6 and sum_rad_neg > 1e-6:
        p_norm = rad_pos / sum_rad_pos
        q_norm = rad_neg / sum_rad_neg
        rad_overlap = float(np.sum(np.sqrt(p_norm * q_norm)))
    else:
        rad_overlap = 0.0

    return TrackSignedDiagnostics(
        frame_idx=frame_idx,
        pair_number=pair_number,
        timestamp=timestamp,
        track_id=track_id,
        status=status,
        hits=hits,
        missed_count=missed_count,
        cpa_deg=cpa_deg,
        r_front_px=r_front_px,
        r_peak_pos_px=r_peak_pos,
        r_peak_neg_px=r_peak_neg,
        r_centroid_pos_px=r_centroid_pos,
        r_centroid_neg_px=r_centroid_neg,
        delta_r_peak_px=delta_r_peak,
        delta_r_centroid_px=delta_r_centroid,
        pos_evidence_sum=pos_ev_sum,
        neg_evidence_sum=neg_ev_sum,
        neg_to_pos_ratio=neg_pos_ratio,
        pos_peak_pa_deg=pos_peak_pa,
        neg_peak_pa_deg=neg_peak_pa,
        delta_pa_peak_deg=delta_pa_peak,
        pos_width_deg=pa_width_deg,
        neg_width_deg=neg_width,
        angular_overlap_jaccard=jaccard,
        radial_profile_overlap=rad_overlap,
        neg_evidence_status=neg_status,
        valid_polar_coverage=coverage,
        is_outer_fov_censored=is_censored,
    )
