r"""Signed RET-S2: Position-Angle-wise Radial Evidence Correspondence Engine.

Provides fine-grained PA-by-PA spatial correspondence between positive and negative
running-difference evidence within active RET-V2 track lobes:

1. S1 Reference: Full-lobe radial profile aggregation.
2. S2-A: PA-wise radial peak correspondence (dominant peaks, prominence, delta_r_peak).
3. S2-B: PA-wise radial centroid correspondence (evidence-weighted centroids, delta_r_centroid).
4. S2-C: Directional radial cross-correlation (non-circular, overlap-normalized, optimal lag delta*).
5. Radial support variations: R0 (Full), R1 (Front-relative, multiple widths), R2 (Previous obs).
6. Observation-level and Track-level metric aggregations (Q_radial, contiguous intervals).

Sign Convention:
    Correlation C(theta, delta) = corr(P_pos(r, theta), P_neg(r - delta, theta))
    A positive optimal lag delta* > 0 indicates that the negative profile must shift OUTWARD
    to align with the positive profile (i.e. positive profile is outward of negative profile).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
from scipy.signal import find_peaks

from cme_pipeline.utils.geometry import circular_diff_deg
from experiments.ret_tracking.ret_evidence_engine import PolarGridGeometry


@dataclass
class PABinCorrespondence:
    """Detailed spatial correspondence metrics for a single angular bin (PA)."""
    pa_deg: float
    is_valid_mask: bool
    is_pos_eligible: bool
    is_neg_eligible: bool
    is_jointly_eligible: bool
    ineligibility_reason: str  # 'ok', 'masked', 'pos_weak', 'neg_weak', 'both_weak'

    # S2-A: Peak metrics
    r_peak_pos_px: Optional[float]
    r_peak_neg_px: Optional[float]
    delta_r_peak_px: Optional[float]  # r_pos - r_neg
    pos_peak_height: Optional[float]
    pos_peak_prominence: Optional[float]
    pos_n_peaks: int
    neg_peak_height: Optional[float]
    neg_peak_prominence: Optional[float]
    neg_n_peaks: int
    peak_ordering: str  # 'outward' (delta > eps), 'aligned' (|delta| <= eps), 'inward' (delta < -eps), 'ineligible'

    # S2-B: Centroid metrics
    r_centroid_pos_px: Optional[float]
    r_centroid_neg_px: Optional[float]
    delta_r_centroid_px: Optional[float]
    centroid_ordering: str  # 'outward', 'aligned', 'inward', 'ineligible'

    # S2-C: Cross-correlation metrics
    optimal_lag_px: Optional[float]  # delta*
    max_correlation: Optional[float]  # C_max
    zero_lag_correlation: Optional[float]  # C(0)
    correlation_gain: Optional[float]  # C_max - C(0)
    overlap_fraction: Optional[float]
    is_boundary_optimum: bool
    is_correlation_ambiguous: bool
    lag_ordering: str  # 'outward' (lag > eps), 'aligned' (|lag| <= eps), 'inward' (lag < -eps), 'ineligible'


@dataclass
class S2ObservationMetrics:
    """Aggregated S2 metrics for a single active RET-V2 track observation."""
    frame_idx: int
    pair_number: int
    timestamp: str
    track_id: int
    status: str
    hits: int
    missed_count: int
    cpa_deg: float
    r_front_px: float
    pa_width_deg: float
    pa_start_deg: float
    pa_end_deg: float
    support_mode: str  # 'R0', 'R1_narrow', 'R1_medium', 'R1_wide', 'R2'

    # S1 Baseline metrics (full-lobe aggregation)
    s1_r_peak_pos_px: float
    s1_r_peak_neg_px: Optional[float]
    s1_delta_r_peak_px: Optional[float]
    s1_r_centroid_pos_px: float
    s1_r_centroid_neg_px: Optional[float]
    s1_delta_r_centroid_px: Optional[float]
    s1_neg_pos_ratio: float
    s1_radial_overlap: float

    # Bin counts and eligibility
    n_lobe_bins: int
    n_pos_eligible_bins: int
    n_neg_eligible_bins: int
    n_jointly_eligible_bins: int
    joint_eligibility_fraction: float

    # S2-A: Peak-based metrics
    median_delta_r_peak_px: Optional[float]
    mean_delta_r_peak_px: Optional[float]
    std_delta_r_peak_px: Optional[float]
    q_radial_peak: Optional[float]  # Outward fraction among jointly eligible
    q_radial_peak_tol2: Optional[float]  # With 2px tolerance
    q_radial_peak_tol5: Optional[float]  # With 5px tolerance

    # S2-B: Centroid-based metrics
    median_delta_r_centroid_px: Optional[float]
    mean_delta_r_centroid_px: Optional[float]
    std_delta_r_centroid_px: Optional[float]
    q_radial_centroid: Optional[float]
    q_radial_centroid_tol2: Optional[float]
    q_radial_centroid_tol5: Optional[float]

    # S2-C: Cross-correlation metrics
    median_optimal_lag_px: Optional[float]
    mean_optimal_lag_px: Optional[float]
    std_optimal_lag_px: Optional[float]
    q_radial_lag: Optional[float]
    q_radial_lag_tol2: Optional[float]
    q_radial_lag_tol5: Optional[float]
    median_max_correlation: Optional[float]
    mean_max_correlation: Optional[float]
    median_zero_lag_correlation: Optional[float]
    mean_correlation_gain: Optional[float]
    fraction_boundary_optimum: Optional[float]
    fraction_ambiguous_correlation: Optional[float]

    # Angular continuity & coherence
    longest_contiguous_outward_bins: int
    longest_contiguous_outward_deg: float
    contiguous_outward_coverage_fraction: float

    # FOV & Quality flags
    is_outer_fov_censored: bool
    is_inner_boundary_proximate: bool

    # Per-PA correspondence details
    pa_details: List[PABinCorrespondence] = field(default_factory=list, repr=False)


def compute_directional_cross_correlation(
    p_pos: np.ndarray,
    p_neg: np.ndarray,
    r_bins: np.ndarray,
    lag_range_px: int = 40,
    min_overlap_bins: int = 25,
) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float], Optional[float], bool, bool]:
    """Computes directional normalized cross-correlation between positive and shifted negative radial profiles.

    Sign Convention:
        corr(delta) = Correlation( P_pos(r), P_neg(r - delta) )
        delta > 0 indicates negative profile is shifted outward to align with positive profile.

    Returns:
        optimal_lag: delta* yielding maximum correlation
        max_corr: C(delta*)
        zero_lag_corr: C(0)
        corr_gain: C(delta*) - C(0)
        overlap_frac: fraction of valid overlap at optimal lag
        is_boundary: True if optimal lag reached the search limit
        is_ambiguous: True if a secondary competing correlation peak is >= 90% of max_corr
    """
    n_r = len(r_bins)
    dr = float(r_bins[1] - r_bins[0]) if n_r > 1 else 1.0

    # Max lag in grid index steps, bounded by n_r and min_overlap
    max_lag_idx = int(round(lag_range_px / dr))
    max_lag_idx = max(0, min(max_lag_idx, n_r - min_overlap_bins))
    if max_lag_idx == 0 and n_r < min_overlap_bins:
        return None, None, None, None, None, False, False

    lags = np.arange(-max_lag_idx, max_lag_idx + 1)

    correlations: Dict[int, float] = {}
    overlaps: Dict[int, float] = {}

    for lag in lags:
        if lag >= 0:
            if lag >= n_r:
                continue
            pos_sub = p_pos[lag:]
            neg_sub = p_neg[:n_r - lag]
        else:
            abs_lag = abs(lag)
            if abs_lag >= n_r:
                continue
            pos_sub = p_pos[:n_r - abs_lag]
            neg_sub = p_neg[abs_lag:]

        n_ov = len(pos_sub)
        if len(pos_sub) != len(neg_sub) or n_ov < min_overlap_bins:
            continue

        std_p = np.std(pos_sub)
        std_n = np.std(neg_sub)
        if std_p < 1e-4 or std_n < 1e-4:
            # Flat or constant profile: undefined correlation
            correlations[lag] = 0.0
            overlaps[lag] = float(n_ov / n_r)
            continue

        # Pearson correlation over overlap window
        mean_p = np.mean(pos_sub)
        mean_n = np.mean(neg_sub)
        cov = np.mean((pos_sub - mean_p) * (neg_sub - mean_n))
        corr = float(cov / (std_p * std_n))
        correlations[lag] = float(np.clip(corr, -1.0, 1.0))
        overlaps[lag] = float(n_ov / n_r)

    if not correlations:
        return None, None, None, None, None, False, False

    sorted_lags = sorted(correlations.keys())
    corr_vals = np.array([correlations[l] for l in sorted_lags])

    # Zero lag correlation
    zero_lag_corr = correlations.get(0, 0.0)

    best_idx = int(np.argmax(corr_vals))
    best_lag_idx = sorted_lags[best_idx]
    optimal_lag_px = float(best_lag_idx * dr)
    max_corr = float(corr_vals[best_idx])
    corr_gain = float(max_corr - zero_lag_corr)
    overlap_frac = overlaps.get(best_lag_idx, 0.0)

    is_boundary = abs(best_lag_idx) >= (max_lag_idx - 1)

    # Ambiguity check: find other local maxima
    peaks, props = find_peaks(corr_vals, prominence=0.05, distance=3)
    is_ambiguous = False
    if len(peaks) > 1:
        peak_vals = corr_vals[peaks]
        sorted_pks = np.sort(peak_vals)[::-1]
        if len(sorted_pks) >= 2 and sorted_pks[1] >= (0.90 * sorted_pks[0]) and sorted_pks[1] > 0.3:
            is_ambiguous = True

    return optimal_lag_px, max_corr, zero_lag_corr, corr_gain, overlap_frac, is_boundary, is_ambiguous


def extract_pa_radial_profiles(
    polar_pos: np.ndarray,
    polar_neg: np.ndarray,
    polar_val: np.ndarray,
    grid: PolarGridGeometry,
    r_front_px: float,
    support_mode: str = "R0",
    r_window_param: Tuple[float, float] = (-45.0, 15.0),
    r_prev_obs_front: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extracts radial profiles for all PAs under the specified radial support mode.

    Returns:
        p_pos_sub: (n_sub_r, n_pa)
        p_neg_sub: (n_sub_r, n_pa)
        val_sub: (n_sub_r, n_pa)
        r_bins_sub: (n_sub_r,)
    """
    n_r, n_pa = polar_pos.shape

    if support_mode == "R0":
        return polar_pos, polar_neg, polar_val, grid.r_bins

    elif support_mode.startswith("R1"):
        # Front-relative support: [r_front + w_min, r_front + w_max]
        w_min, w_max = r_window_param
        r_start = max(grid.r_min_px, r_front_px + w_min)
        r_end = min(grid.r_max_px, r_front_px + w_max)

        r_mask = (grid.r_bins >= r_start) & (grid.r_bins <= r_end)
        idx_r = np.where(r_mask)[0]
        if len(idx_r) < 10:  # fallback to R0 if window is too truncated
            return polar_pos, polar_neg, polar_val, grid.r_bins
        return polar_pos[idx_r, :], polar_neg[idx_r, :], polar_val[idx_r, :], grid.r_bins[idx_r]

    elif support_mode == "R2":
        # Previous observation support: between r_prev and r_front + 15
        if r_prev_obs_front is not None and not np.isnan(r_prev_obs_front):
            r_start = max(grid.r_min_px, min(r_prev_obs_front, r_front_px) - 15.0)
            r_end = min(grid.r_max_px, max(r_prev_obs_front, r_front_px) + 20.0)
            r_mask = (grid.r_bins >= r_start) & (grid.r_bins <= r_end)
            idx_r = np.where(r_mask)[0]
            if len(idx_r) >= 10:
                return polar_pos[idx_r, :], polar_neg[idx_r, :], polar_val[idx_r, :], grid.r_bins[idx_r]
        # Fallback to R0 if R2 unavailable
        return polar_pos, polar_neg, polar_val, grid.r_bins

    else:
        raise ValueError(f"Unknown support mode: {support_mode}")


def compute_pa_bin_correspondence(
    pa_deg: float,
    p_pos: np.ndarray,
    p_neg: np.ndarray,
    p_val: np.ndarray,
    r_bins: np.ndarray,
    min_evidence_threshold: float = 0.20,
    min_prominence: float = 0.10,
    lag_range_px: int = 40,
    min_overlap_bins: int = 25,
    tolerance_eps: float = 0.0,
) -> PABinCorrespondence:
    """Computes S2-A, S2-B, and S2-C metrics for an individual position angle ray."""
    n_r = len(r_bins)
    valid_cov = float(np.mean(p_val)) if n_r > 0 else 0.0
    is_valid_mask = valid_cov >= 0.70

    if not is_valid_mask:
        return PABinCorrespondence(
            pa_deg=pa_deg,
            is_valid_mask=False,
            is_pos_eligible=False,
            is_neg_eligible=False,
            is_jointly_eligible=False,
            ineligibility_reason="masked",
            r_peak_pos_px=None,
            r_peak_neg_px=None,
            delta_r_peak_px=None,
            pos_peak_height=None,
            pos_peak_prominence=None,
            pos_n_peaks=0,
            neg_peak_height=None,
            neg_peak_prominence=None,
            neg_n_peaks=0,
            peak_ordering="ineligible",
            r_centroid_pos_px=None,
            r_centroid_neg_px=None,
            delta_r_centroid_px=None,
            centroid_ordering="ineligible",
            optimal_lag_px=None,
            max_correlation=None,
            zero_lag_correlation=None,
            correlation_gain=None,
            overlap_fraction=None,
            is_boundary_optimum=False,
            is_correlation_ambiguous=False,
            lag_ordering="ineligible",
        )

    # Find peaks in positive and negative profiles
    pos_pks, pos_props = find_peaks(p_pos, prominence=min_prominence, distance=3)
    neg_pks, neg_props = find_peaks(p_neg, prominence=min_prominence, distance=3)

    pos_max_val = float(np.max(p_pos)) if n_r > 0 else 0.0
    neg_max_val = float(np.max(p_neg)) if n_r > 0 else 0.0

    pos_eligible = (len(pos_pks) > 0) and (pos_max_val >= min_evidence_threshold)
    neg_eligible = (len(neg_pks) > 0) and (neg_max_val >= min_evidence_threshold)
    jointly_eligible = pos_eligible and neg_eligible

    reason = "ok"
    if not pos_eligible and not neg_eligible:
        reason = "both_weak"
    elif not pos_eligible:
        reason = "pos_weak"
    elif not neg_eligible:
        reason = "neg_weak"

    # S2-A: Dominant Peak Extraction
    r_pk_pos: Optional[float] = None
    r_pk_neg: Optional[float] = None
    delta_r_pk: Optional[float] = None
    pk_pos_h: Optional[float] = None
    pk_pos_prom: Optional[float] = None
    pk_neg_h: Optional[float] = None
    pk_neg_prom: Optional[float] = None
    peak_ord = "ineligible"

    if pos_eligible:
        best_p_idx = int(np.argmax(p_pos[pos_pks]))
        dom_p_idx = pos_pks[best_p_idx]
        r_pk_pos = float(r_bins[dom_p_idx])
        pk_pos_h = float(p_pos[dom_p_idx])
        pk_pos_prom = float(pos_props["prominences"][best_p_idx])

    if neg_eligible:
        best_n_idx = int(np.argmax(p_neg[neg_pks]))
        dom_n_idx = neg_pks[best_n_idx]
        r_pk_neg = float(r_bins[dom_n_idx])
        pk_neg_h = float(p_neg[dom_n_idx])
        pk_neg_prom = float(neg_props["prominences"][best_n_idx])

    if jointly_eligible and r_pk_pos is not None and r_pk_neg is not None:
        delta_r_pk = float(r_pk_pos - r_pk_neg)
        if delta_r_pk > tolerance_eps:
            peak_ord = "outward"
        elif abs(delta_r_pk) <= tolerance_eps:
            peak_ord = "aligned"
        else:
            peak_ord = "inward"

    # S2-B: Radial Centroids
    sum_pos = float(np.sum(p_pos))
    sum_neg = float(np.sum(p_neg))
    r_cent_pos: Optional[float] = None
    r_cent_neg: Optional[float] = None
    delta_r_cent: Optional[float] = None
    cent_ord = "ineligible"

    if sum_pos > 0.5:
        r_cent_pos = float(np.sum(r_bins * p_pos) / sum_pos)
    if sum_neg > 0.5:
        r_cent_neg = float(np.sum(r_bins * p_neg) / sum_neg)

    if jointly_eligible and r_cent_pos is not None and r_cent_neg is not None:
        delta_r_cent = float(r_cent_pos - r_cent_neg)
        if delta_r_cent > tolerance_eps:
            cent_ord = "outward"
        elif abs(delta_r_cent) <= tolerance_eps:
            cent_ord = "aligned"
        else:
            cent_ord = "inward"

    # S2-C: Directional Cross-correlation
    opt_lag, max_c, z_lag_c, c_gain, ov_frac, is_bnd, is_amb = compute_directional_cross_correlation(
        p_pos, p_neg, r_bins, lag_range_px=lag_range_px, min_overlap_bins=min_overlap_bins
    )

    lag_ord = "ineligible"
    if jointly_eligible and opt_lag is not None:
        if opt_lag > tolerance_eps:
            lag_ord = "outward"
        elif abs(opt_lag) <= tolerance_eps:
            lag_ord = "aligned"
        else:
            lag_ord = "inward"

    return PABinCorrespondence(
        pa_deg=pa_deg,
        is_valid_mask=is_valid_mask,
        is_pos_eligible=pos_eligible,
        is_neg_eligible=neg_eligible,
        is_jointly_eligible=jointly_eligible,
        ineligibility_reason=reason,
        r_peak_pos_px=r_pk_pos,
        r_peak_neg_px=r_pk_neg,
        delta_r_peak_px=delta_r_pk,
        pos_peak_height=pk_pos_h,
        pos_peak_prominence=pk_pos_prom,
        pos_n_peaks=len(pos_pks),
        neg_peak_height=pk_neg_h,
        neg_peak_prominence=pk_neg_prom,
        neg_n_peaks=len(neg_pks),
        peak_ordering=peak_ord,
        r_centroid_pos_px=r_cent_pos,
        r_centroid_neg_px=r_cent_neg,
        delta_r_centroid_px=delta_r_cent,
        centroid_ordering=cent_ord,
        optimal_lag_px=opt_lag,
        max_correlation=max_c,
        zero_lag_correlation=z_lag_c,
        correlation_gain=c_gain,
        overlap_fraction=ov_frac,
        is_boundary_optimum=is_bnd,
        is_correlation_ambiguous=is_amb,
        lag_ordering=lag_ord,
    )


def compute_s2_observation_metrics(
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
    grid: PolarGridGeometry,
    support_mode: str = "R0",
    r_window_param: Tuple[float, float] = (-45.0, 15.0),
    r_prev_obs_front: Optional[float] = None,
    lag_range_px: int = 40,
    min_overlap_bins: int = 25,
) -> S2ObservationMetrics:
    """Extracts both full-lobe S1 baseline and fine-grained S2 PA-wise correspondence metrics."""
    half_w = pa_width_deg / 2.0
    d_pa = circular_diff_deg(grid.pa_bins, cpa_deg)
    lobe_mask = np.abs(d_pa) <= half_w
    lobe_indices = np.where(lobe_mask)[0]

    n_lobe = len(lobe_indices)
    pa_start = float((cpa_deg - half_w) % 360.0)
    pa_end = float((cpa_deg + half_w) % 360.0)

    # 1. Full Lobe S1 Baseline Metrics
    if n_lobe > 0:
        s1_rad_p = np.mean(polar_pos[:, lobe_indices], axis=1)
        s1_rad_n = np.mean(polar_neg[:, lobe_indices], axis=1)

        s1_pk_p_idx = int(np.argmax(s1_rad_p))
        s1_r_pk_p = float(grid.r_bins[s1_pk_p_idx])
        s1_sum_p = float(np.sum(s1_rad_p))
        s1_cent_p = float(np.sum(grid.r_bins * s1_rad_p) / max(1e-6, s1_sum_p))

        s1_sum_n = float(np.sum(s1_rad_n))
        s1_ratio = float(s1_sum_n / max(1e-6, s1_sum_p))

        if np.max(s1_rad_n) >= 0.20 and s1_sum_n >= 0.5:
            s1_pk_n_idx = int(np.argmax(s1_rad_n))
            s1_r_pk_n = float(grid.r_bins[s1_pk_n_idx])
            s1_cent_n = float(np.sum(grid.r_bins * s1_rad_n) / max(1e-6, s1_sum_n))
            s1_delta_pk = float(s1_r_pk_p - s1_r_pk_n)
            s1_delta_cent = float(s1_cent_p - s1_cent_n)
        else:
            s1_r_pk_n = None
            s1_cent_n = None
            s1_delta_pk = None
            s1_delta_cent = None

        # Bhattacharyya overlap
        if s1_sum_p > 1e-5 and s1_sum_n > 1e-5:
            p_n = s1_rad_p / s1_sum_p
            q_n = s1_rad_n / s1_sum_n
            s1_bhatt = float(np.sum(np.sqrt(p_n * q_n)))
        else:
            s1_bhatt = 0.0
    else:
        s1_r_pk_p = 0.0
        s1_r_pk_n = None
        s1_delta_pk = None
        s1_cent_p = 0.0
        s1_cent_n = None
        s1_delta_cent = None
        s1_ratio = 0.0
        s1_bhatt = 0.0

    # 2. Extract Radial Support Slice for S2
    p_pos_s, p_neg_s, p_val_s, r_bins_s = extract_pa_radial_profiles(
        polar_pos, polar_neg, polar_val, grid, r_front_px,
        support_mode=support_mode, r_window_param=r_window_param, r_prev_obs_front=r_prev_obs_front
    )
    effective_min_overlap = min(min_overlap_bins, max(8, len(r_bins_s) // 2))

    # 3. Compute PA-wise Correspondence for each PA bin in lobe
    pa_details: List[PABinCorrespondence] = []
    for idx_pa in lobe_indices:
        pa_val = float(grid.pa_bins[idx_pa])
        col_pos = p_pos_s[:, idx_pa]
        col_neg = p_neg_s[:, idx_pa]
        col_val = p_val_s[:, idx_pa]

        det = compute_pa_bin_correspondence(
            pa_deg=pa_val,
            p_pos=col_pos,
            p_neg=col_neg,
            p_val=col_val,
            r_bins=r_bins_s,
            min_evidence_threshold=0.20,
            min_prominence=0.10,
            lag_range_px=lag_range_px,
            min_overlap_bins=effective_min_overlap,
            tolerance_eps=0.0,
        )
        pa_details.append(det)

    # 4. Aggregations across eligible bins
    n_pos_el = sum(1 for d in pa_details if d.is_pos_eligible)
    n_neg_el = sum(1 for d in pa_details if d.is_neg_eligible)
    joint_dets = [d for d in pa_details if d.is_jointly_eligible]
    n_joint = len(joint_dets)
    f_joint = float(n_joint / max(1, n_lobe))

    # S2-A: Peaks
    delta_pks = [d.delta_r_peak_px for d in joint_dets if d.delta_r_peak_px is not None]
    med_dpk = float(np.median(delta_pks)) if delta_pks else None
    mean_dpk = float(np.mean(delta_pks)) if delta_pks else None
    std_dpk = float(np.std(delta_pks)) if delta_pks else None
    q_pk = float(sum(1 for x in delta_pks if x > 0.0) / n_joint) if n_joint > 0 else None
    q_pk_tol2 = float(sum(1 for x in delta_pks if x > 2.0) / n_joint) if n_joint > 0 else None
    q_pk_tol5 = float(sum(1 for x in delta_pks if x > 5.0) / n_joint) if n_joint > 0 else None

    # S2-B: Centroids
    delta_cents = [d.delta_r_centroid_px for d in joint_dets if d.delta_r_centroid_px is not None]
    med_dcent = float(np.median(delta_cents)) if delta_cents else None
    mean_dcent = float(np.mean(delta_cents)) if delta_cents else None
    std_dcent = float(np.std(delta_cents)) if delta_cents else None
    q_cent = float(sum(1 for x in delta_cents if x > 0.0) / n_joint) if n_joint > 0 else None
    q_cent_tol2 = float(sum(1 for x in delta_cents if x > 2.0) / n_joint) if n_joint > 0 else None
    q_cent_tol5 = float(sum(1 for x in delta_cents if x > 5.0) / n_joint) if n_joint > 0 else None

    # S2-C: Cross-correlations
    lags = [d.optimal_lag_px for d in joint_dets if d.optimal_lag_px is not None]
    med_lag = float(np.median(lags)) if lags else None
    mean_lag = float(np.mean(lags)) if lags else None
    std_lag = float(np.std(lags)) if lags else None
    q_lag = float(sum(1 for x in lags if x > 0.0) / n_joint) if n_joint > 0 else None
    q_lag_tol2 = float(sum(1 for x in lags if x > 2.0) / n_joint) if n_joint > 0 else None
    q_lag_tol5 = float(sum(1 for x in lags if x > 5.0) / n_joint) if n_joint > 0 else None

    max_corrs = [d.max_correlation for d in joint_dets if d.max_correlation is not None]
    med_max_c = float(np.median(max_corrs)) if max_corrs else None
    mean_max_c = float(np.mean(max_corrs)) if max_corrs else None

    z_corrs = [d.zero_lag_correlation for d in joint_dets if d.zero_lag_correlation is not None]
    med_z_c = float(np.median(z_corrs)) if z_corrs else None

    gains = [d.correlation_gain for d in joint_dets if d.correlation_gain is not None]
    mean_gain = float(np.mean(gains)) if gains else None

    f_bnd = float(sum(1 for d in joint_dets if d.is_boundary_optimum) / n_joint) if n_joint > 0 else None
    f_amb = float(sum(1 for d in joint_dets if d.is_correlation_ambiguous) / n_joint) if n_joint > 0 else None

    # 5. Angular Continuity of Outward-Consistent Bins
    # Find longest contiguous run of outward-consistent bins in pa_details
    longest_run = 0
    current_run = 0
    d_theta = float(grid.pa_bins[1] - grid.pa_bins[0]) if len(grid.pa_bins) > 1 else 1.0

    for d in pa_details:
        if d.is_jointly_eligible and (d.optimal_lag_px is not None and d.optimal_lag_px > 0.0):
            current_run += 1
            if current_run > longest_run:
                longest_run = current_run
        else:
            current_run = 0

    longest_deg = float(longest_run * d_theta)
    cont_frac = float(longest_run / max(1, n_lobe))

    # FOV flags
    is_outer_censored = bool(r_front_px >= 118.0)
    is_inner_proximate = bool(r_front_px <= 32.0)

    return S2ObservationMetrics(
        frame_idx=frame_idx,
        pair_number=pair_number,
        timestamp=timestamp,
        track_id=track_id,
        status=status,
        hits=hits,
        missed_count=missed_count,
        cpa_deg=cpa_deg,
        r_front_px=r_front_px,
        pa_width_deg=pa_width_deg,
        pa_start_deg=pa_start,
        pa_end_deg=pa_end,
        support_mode=support_mode,
        s1_r_peak_pos_px=s1_r_pk_p,
        s1_r_peak_neg_px=s1_r_pk_n,
        s1_delta_r_peak_px=s1_delta_pk,
        s1_r_centroid_pos_px=s1_cent_p,
        s1_r_centroid_neg_px=s1_cent_n,
        s1_delta_r_centroid_px=s1_delta_cent,
        s1_neg_pos_ratio=s1_ratio,
        s1_radial_overlap=s1_bhatt,
        n_lobe_bins=n_lobe,
        n_pos_eligible_bins=n_pos_el,
        n_neg_eligible_bins=n_neg_el,
        n_jointly_eligible_bins=n_joint,
        joint_eligibility_fraction=f_joint,
        median_delta_r_peak_px=med_dpk,
        mean_delta_r_peak_px=mean_dpk,
        std_delta_r_peak_px=std_dpk,
        q_radial_peak=q_pk,
        q_radial_peak_tol2=q_pk_tol2,
        q_radial_peak_tol5=q_pk_tol5,
        median_delta_r_centroid_px=med_dcent,
        mean_delta_r_centroid_px=mean_dcent,
        std_delta_r_centroid_px=std_dcent,
        q_radial_centroid=q_cent,
        q_radial_centroid_tol2=q_cent_tol2,
        q_radial_centroid_tol5=q_cent_tol5,
        median_optimal_lag_px=med_lag,
        mean_optimal_lag_px=mean_lag,
        std_optimal_lag_px=std_lag,
        q_radial_lag=q_lag,
        q_radial_lag_tol2=q_lag_tol2,
        q_radial_lag_tol5=q_lag_tol5,
        median_max_correlation=med_max_c,
        mean_max_correlation=mean_max_c,
        median_zero_lag_correlation=med_z_c,
        mean_correlation_gain=mean_gain,
        fraction_boundary_optimum=f_bnd,
        fraction_ambiguous_correlation=f_amb,
        longest_contiguous_outward_bins=longest_run,
        longest_contiguous_outward_deg=longest_deg,
        contiguous_outward_coverage_fraction=cont_frac,
        is_outer_fov_censored=is_outer_censored,
        is_inner_boundary_proximate=is_inner_proximate,
        pa_details=pa_details,
    )
