r"""Signed RET-S3: Radial Cross-Correlation Lag Reliability and Sensitivity Analysis Engine.

Provides mathematically verified, non-circular directional radial cross-correlation
between positive and negative running-difference evidence across multiple radial support windows:

Windows:
    - W0: Full radial support [22.0, 122.5] px
    - W10, W20, W25, W30, W40: Symmetric front-relative [r_front - W, r_front + W] px
    - R1_narrow, R1_medium, R1_wide: Asymmetric front-relative windows
    - R2: Dynamic previous-to-current observation window

Sign Convention:
    Correlation C(theta, delta) = corr( P_pos(r, theta), P_neg(r - delta, theta) )
    A positive optimal lag delta* > 0 indicates that the negative profile must shift OUTWARD
    to align with the positive profile (i.e. positive evidence lies outward of negative evidence).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import find_peaks

from cme_pipeline.utils.geometry import circular_diff_deg
from experiments.ret_tracking.ret_evidence_engine import PolarGridGeometry


SUPPORT_WINDOW_DEFS: Dict[str, Dict[str, Any]] = {
    "W0": {"type": "full", "desc": "Full radial support [22.0, 122.5] px"},
    "W10": {"type": "symmetric", "half_width": 10.0, "desc": "Symmetric front +/- 10 px"},
    "W20": {"type": "symmetric", "half_width": 20.0, "desc": "Symmetric front +/- 20 px"},
    "W25": {"type": "symmetric", "half_width": 25.0, "desc": "Symmetric front +/- 25 px"},
    "W30": {"type": "symmetric", "half_width": 30.0, "desc": "Symmetric front +/- 30 px"},
    "W40": {"type": "symmetric", "half_width": 40.0, "desc": "Symmetric front +/- 40 px"},
    "R1_narrow": {"type": "asymmetric", "w_min": -30.0, "w_max": 10.0, "desc": "Asymmetric [-30, +10] px"},
    "R1_medium": {"type": "asymmetric", "w_min": -45.0, "w_max": 15.0, "desc": "Asymmetric [-45, +15] px"},
    "R1_wide": {"type": "asymmetric", "w_min": -60.0, "w_max": 10.0, "desc": "Asymmetric [-60, +10] px"},
    "R2": {"type": "previous_obs", "desc": "Dynamic previous-to-current front window"},
}


@dataclass
class PABinLagMetrics:
    """Fine-grained spatial correspondence and cross-correlation metrics for a single PA ray."""
    pa_deg: float
    is_valid_mask: bool
    is_pos_eligible: bool
    is_neg_eligible: bool
    is_jointly_eligible: bool
    ineligibility_reason: str  # 'ok', 'masked', 'pos_weak', 'neg_weak', 'both_weak'

    # Peak metrics
    r_peak_pos_px: Optional[float]
    r_peak_neg_px: Optional[float]
    delta_r_peak_px: Optional[float]  # r_pos - r_neg
    pos_peak_height: Optional[float]
    neg_peak_height: Optional[float]
    peak_ordering: str  # 'outward', 'aligned', 'inward', 'ineligible'

    # Centroid metrics
    r_centroid_pos_px: Optional[float]
    r_centroid_neg_px: Optional[float]
    delta_r_centroid_px: Optional[float]  # r_pos - r_neg
    centroid_ordering: str  # 'outward', 'aligned', 'inward', 'ineligible'

    # Cross-correlation metrics
    optimal_lag_px: Optional[float]  # delta*
    max_correlation: Optional[float]  # C_max
    zero_lag_correlation: Optional[float]  # C(0)
    correlation_gain: Optional[float]  # C_max - C(0)
    overlap_fraction: Optional[float]
    n_overlap_samples: int
    is_boundary_optimum: bool
    is_ambiguous: bool
    alt_lag_px: Optional[float]
    lag_ordering: str  # 'outward' (lag > eps), 'aligned' (|lag| <= eps), 'inward' (lag < -eps), 'ineligible'


@dataclass
class S3ObservationLagMetrics:
    """Aggregated RET-S3 metrics for a single observation under a specific radial support window."""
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
    support_mode: str
    r_window_min: float
    r_window_max: float
    n_window_bins: int

    # Bin counts and eligibility
    n_lobe_bins: int
    n_pos_eligible_bins: int
    n_neg_eligible_bins: int
    n_jointly_eligible_bins: int
    joint_eligibility_fraction: float

    # Lag distributions among jointly eligible bins
    median_optimal_lag_px: Optional[float]
    mean_optimal_lag_px: Optional[float]
    std_optimal_lag_px: Optional[float]
    p25_optimal_lag_px: Optional[float]
    p75_optimal_lag_px: Optional[float]
    iqr_optimal_lag_px: Optional[float]

    # Outward/Inward fractions (zero-lag physical boundary)
    q_lag_outward: Optional[float]  # delta* > 0
    q_lag_inward: Optional[float]   # delta* < 0
    q_lag_aligned: Optional[float]  # delta* == 0
    q_lag_outward_tol2: Optional[float]  # delta* > 2.0 px
    q_lag_outward_tol5: Optional[float]  # delta* > 5.0 px

    # Correlation qualities
    median_max_correlation: Optional[float]
    mean_max_correlation: Optional[float]
    median_zero_lag_correlation: Optional[float]
    mean_correlation_gain: Optional[float]
    fraction_boundary_optimum: Optional[float]
    fraction_ambiguous_correlation: Optional[float]

    # Peak & Centroid comparisons
    median_delta_r_peak_px: Optional[float]
    q_peak_outward: Optional[float]
    median_delta_r_centroid_px: Optional[float]
    q_centroid_outward: Optional[float]
    mean_abs_diff_lag_peak_px: Optional[float]
    mean_abs_diff_lag_centroid_px: Optional[float]

    # Spatial continuity & coherence
    longest_contiguous_outward_bins: int
    longest_contiguous_outward_deg: float
    contiguous_outward_coverage_fraction: float
    spatial_lag_std_px: Optional[float]  # std of lag within contiguous outward segment
    mean_neighbor_lag_diff_px: Optional[float]  # mean |lag(i) - lag(i-1)| across adjacent jointly eligible PAs

    # FOV & Quality flags
    is_outer_fov_censored: bool
    is_inner_boundary_proximate: bool

    # Per-PA correspondence details
    pa_details: List[PABinLagMetrics] = field(default_factory=list, repr=False)


@dataclass
class S3TrackLagMetrics:
    """Aggregated temporal and spatial metrics for an entire track under a specific support window."""
    track_id: int
    support_mode: str
    n_observations: int
    first_pair: int
    last_pair: int
    duration_hours: float
    family_id: Optional[str]
    is_strict_admitted: bool
    is_standard_admitted: bool

    overall_median_lag_px: Optional[float]
    overall_mean_lag_px: Optional[float]
    temporal_std_median_lag_px: Optional[float]

    mean_q_lag_outward: Optional[float]
    median_q_lag_outward: Optional[float]
    fraction_obs_positive_lag: Optional[float]  # fraction of obs with median lag > 0
    fraction_obs_q_ge_50: Optional[float]       # fraction of obs with Q_lag >= 0.50

    mean_max_correlation: Optional[float]
    mean_correlation_gain: Optional[float]

    mean_contiguous_coverage_fraction: Optional[float]
    mean_neighbor_lag_diff_px: Optional[float]
    corr_lag_vs_dr_displacement: Optional[float]


def extract_s3_radial_profiles(
    polar_pos: np.ndarray,
    polar_neg: np.ndarray,
    polar_val: np.ndarray,
    grid: PolarGridGeometry,
    r_front_px: float,
    support_mode: str = "W0",
    r_prev_obs_front: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Tuple[float, float]]:
    """Extracts radial profiles under the designated radial support window.

    Ensures radial boundaries are strictly clipped within valid sensor limits [20.0, 122.5] px.
    Returns:
        p_pos_sub: (n_sub_r, n_pa)
        p_neg_sub: (n_sub_r, n_pa)
        val_sub: (n_sub_r, n_pa)
        r_bins_sub: (n_sub_r,)
        (r_start, r_end): actual window range in pixels
    """
    n_r, n_pa = polar_pos.shape
    r_min = float(grid.r_min_px)
    r_max = float(grid.r_max_px)

    if support_mode == "W0":
        return polar_pos, polar_neg, polar_val, grid.r_bins, (r_min, r_max)

    elif support_mode in ("W10", "W20", "W25", "W30", "W40"):
        half_w = float(SUPPORT_WINDOW_DEFS[support_mode]["half_width"])
        r_start = max(r_min, r_front_px - half_w)
        r_end = min(r_max, r_front_px + half_w)

    elif support_mode in ("R1_narrow", "R1_medium", "R1_wide"):
        w_min = float(SUPPORT_WINDOW_DEFS[support_mode]["w_min"])
        w_max = float(SUPPORT_WINDOW_DEFS[support_mode]["w_max"])
        r_start = max(r_min, r_front_px + w_min)
        r_end = min(r_max, r_front_px + w_max)

    elif support_mode == "R2":
        if r_prev_obs_front is not None and not np.isnan(r_prev_obs_front):
            r_start = max(r_min, min(r_prev_obs_front, r_front_px) - 15.0)
            r_end = min(r_max, max(r_prev_obs_front, r_front_px) + 20.0)
        else:
            # Fallback to W25 if previous observation is unavailable
            r_start = max(r_min, r_front_px - 25.0)
            r_end = min(r_max, r_front_px + 25.0)
    else:
        raise ValueError(f"Unknown support mode: {support_mode}")

    r_mask = (grid.r_bins >= r_start) & (grid.r_bins <= r_end)
    idx_r = np.where(r_mask)[0]

    # If window is severely truncated near borders, keep at least 6 bins
    if len(idx_r) < 6:
        # Fallback to full support to prevent crashing
        return polar_pos, polar_neg, polar_val, grid.r_bins, (r_min, r_max)

    return polar_pos[idx_r, :], polar_neg[idx_r, :], polar_val[idx_r, :], grid.r_bins[idx_r], (float(grid.r_bins[idx_r[0]]), float(grid.r_bins[idx_r[-1]]))


def compute_directional_cross_correlation_s3(
    p_pos: np.ndarray,
    p_neg: np.ndarray,
    r_bins: np.ndarray,
    lag_range_px: Optional[float] = None,
    min_overlap_bins: Optional[int] = None,
    prominence_ambiguity: float = 0.05,
) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float], Optional[float], int, bool, bool, Optional[float]]:
    """Computes directional normalized cross-correlation between positive and shifted negative radial profiles.

    Mathematical Definition:
        C(delta) = Correlation( P_pos(r), P_neg(r - delta) )

    Sign Convention:
        When delta > 0, neg_sub = p_neg[:n_r - delta] aligns with pos_sub = p_pos[delta:].
        This means the inner portion of the negative evidence corresponds to the outer portion
        of the positive evidence. Therefore, delta* > 0 strictly denotes that POSITIVE evidence
        lies OUTWARD of NEGATIVE evidence.

    Returns:
        optimal_lag_px: delta* yielding global maximum correlation
        max_correlation: C(delta*)
        zero_lag_correlation: C(0)
        correlation_gain: C(delta*) - C(0)
        overlap_fraction: overlap bins / total radial bins
        n_overlap_samples: integer count of overlapping bins at optimal lag
        is_boundary_optimum: True if optimal lag reached the search limit
        is_ambiguous: True if a secondary competing peak is >= 90% of max_corr and >= 0.30
        alt_lag_px: lag of the secondary competing peak if ambiguous, else None
    """
    n_r = len(r_bins)
    if n_r < 4:
        return None, None, None, None, None, 0, False, False, None

    dr = float(r_bins[1] - r_bins[0]) if n_r > 1 else 1.0

    # Dynamic minimum overlap bins: at least 4 bins, at most 25, default ~40% of window
    if min_overlap_bins is None:
        min_ov = min(25, max(4, int(round(0.40 * n_r))))
    else:
        min_ov = max(3, min(min_overlap_bins, n_r - 1))

    # Dynamic search lag range
    span_px = float(r_bins[-1] - r_bins[0])
    if lag_range_px is None:
        max_search_px = min(40.0, max(5.0, 0.70 * span_px))
    else:
        max_search_px = float(lag_range_px)

    max_lag_idx = int(round(max_search_px / dr))
    max_lag_idx = max(1, min(max_lag_idx, n_r - min_ov))

    lags = np.arange(-max_lag_idx, max_lag_idx + 1)
    correlations: Dict[int, float] = {}
    overlaps: Dict[int, int] = {}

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
        if len(pos_sub) != len(neg_sub) or n_ov < min_ov:
            continue

        std_p = float(np.std(pos_sub))
        std_n = float(np.std(neg_sub))
        if std_p < 1e-4 or std_n < 1e-4:
            # Constant or flat profile: zero covariance
            correlations[int(lag)] = 0.0
            overlaps[int(lag)] = n_ov
            continue

        mean_p = float(np.mean(pos_sub))
        mean_n = float(np.mean(neg_sub))
        cov = float(np.mean((pos_sub - mean_p) * (neg_sub - mean_n)))
        corr = cov / (std_p * std_n)
        correlations[int(lag)] = float(np.clip(corr, -1.0, 1.0))
        overlaps[int(lag)] = n_ov

    if not correlations:
        return None, None, None, None, None, 0, False, False, None

    sorted_lags = sorted(correlations.keys())
    corr_vals = np.array([correlations[l] for l in sorted_lags], dtype=np.float64)

    zero_lag_corr = correlations.get(0, 0.0)

    best_idx = int(np.argmax(corr_vals))
    best_lag_idx = sorted_lags[best_idx]
    optimal_lag_px = float(best_lag_idx * dr)
    max_corr = float(corr_vals[best_idx])
    corr_gain = float(max_corr - zero_lag_corr)
    n_overlap = overlaps.get(best_lag_idx, 0)
    overlap_frac = float(n_overlap / n_r) if n_r > 0 else 0.0

    # Boundary optimum check: optimum at or near search boundary
    is_boundary = abs(best_lag_idx) >= (max_lag_idx - 1)

    # Ambiguity check: detect local maxima in the correlation function
    peaks, props = find_peaks(corr_vals, prominence=prominence_ambiguity, distance=3)
    is_ambiguous = False
    alt_lag_px = None

    if len(peaks) > 1:
        peak_vals = corr_vals[peaks]
        sorted_peak_indices = np.argsort(peak_vals)[::-1]
        top1_val = peak_vals[sorted_peak_indices[0]]
        top2_val = peak_vals[sorted_peak_indices[1]]
        top2_peak_idx = peaks[sorted_peak_indices[1]]
        alt_lag_idx = sorted_lags[top2_peak_idx]

        if top2_val >= (0.90 * top1_val) and top2_val >= 0.30:
            is_ambiguous = True
            alt_lag_px = float(alt_lag_idx * dr)

    return optimal_lag_px, max_corr, zero_lag_corr, corr_gain, overlap_frac, n_overlap, is_boundary, is_ambiguous, alt_lag_px


def compute_pa_bin_correspondence_s3(
    pa_deg: float,
    p_pos: np.ndarray,
    p_neg: np.ndarray,
    p_val: np.ndarray,
    r_bins: np.ndarray,
    min_evidence_threshold: float = 0.20,
    min_prominence: float = 0.10,
    lag_range_px: Optional[float] = None,
    min_overlap_bins: Optional[int] = None,
    tolerance_eps: float = 0.0,
) -> PABinLagMetrics:
    """Computes Peak, Centroid, and Cross-Correlation metrics for an individual PA ray."""
    n_r = len(r_bins)
    valid_cov = float(np.mean(p_val)) if n_r > 0 else 0.0
    is_valid_mask = valid_cov >= 0.65

    if not is_valid_mask:
        return PABinLagMetrics(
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
            neg_peak_height=None,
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
            n_overlap_samples=0,
            is_boundary_optimum=False,
            is_ambiguous=False,
            alt_lag_px=None,
            lag_ordering="ineligible",
        )

    # Detect peaks in radial profiles
    pos_pks, pos_props = find_peaks(p_pos, prominence=min_prominence, distance=3)
    neg_pks, neg_props = find_peaks(p_neg, prominence=min_prominence, distance=3)

    is_pos_eligible = False
    r_peak_pos: Optional[float] = None
    pos_peak_h: Optional[float] = None

    if len(pos_pks) > 0:
        proms = pos_props.get("prominences", np.ones(len(pos_pks)))
        best_p_idx = int(np.argmax(proms))
        pk_r_idx = pos_pks[best_p_idx]
        pos_peak_h = float(p_pos[pk_r_idx])
        if pos_peak_h >= min_evidence_threshold:
            is_pos_eligible = True
            r_peak_pos = float(r_bins[pk_r_idx])
    elif float(np.max(p_pos)) >= min_evidence_threshold:
        is_pos_eligible = True
        r_peak_pos = float(r_bins[np.argmax(p_pos)])
        pos_peak_h = float(np.max(p_pos))

    is_neg_eligible = False
    r_peak_neg: Optional[float] = None
    neg_peak_h: Optional[float] = None

    if len(neg_pks) > 0:
        proms = neg_props.get("prominences", np.ones(len(neg_pks)))
        best_n_idx = int(np.argmax(proms))
        pk_r_idx = neg_pks[best_n_idx]
        neg_peak_h = float(p_neg[pk_r_idx])
        if neg_peak_h >= min_evidence_threshold:
            is_neg_eligible = True
            r_peak_neg = float(r_bins[pk_r_idx])
    elif float(np.max(p_neg)) >= min_evidence_threshold:
        is_neg_eligible = True
        r_peak_neg = float(r_bins[np.argmax(p_neg)])
        neg_peak_h = float(np.max(p_neg))

    is_jointly_eligible = is_pos_eligible and is_neg_eligible

    inelig_reason = "ok"
    if not is_pos_eligible and not is_neg_eligible:
        inelig_reason = "both_weak"
    elif not is_pos_eligible:
        inelig_reason = "pos_weak"
    elif not is_neg_eligible:
        inelig_reason = "neg_weak"

    # S2/S3-A: Peak difference
    delta_r_pk: Optional[float] = None
    pk_order = "ineligible"
    if is_jointly_eligible and r_peak_pos is not None and r_peak_neg is not None:
        delta_r_pk = float(r_peak_pos - r_peak_neg)
        if delta_r_pk > tolerance_eps:
            pk_order = "outward"
        elif delta_r_pk < -tolerance_eps:
            pk_order = "inward"
        else:
            pk_order = "aligned"

    # S2/S3-B: Centroid difference
    sum_pos = float(np.sum(p_pos))
    sum_neg = float(np.sum(p_neg))
    r_cent_pos: Optional[float] = float(np.sum(r_bins * p_pos) / sum_pos) if sum_pos > 1e-4 else None
    r_cent_neg: Optional[float] = float(np.sum(r_bins * p_neg) / sum_neg) if sum_neg > 1e-4 else None

    delta_r_cent: Optional[float] = None
    cent_order = "ineligible"
    if is_jointly_eligible and r_cent_pos is not None and r_cent_neg is not None:
        delta_r_cent = float(r_cent_pos - r_cent_neg)
        if delta_r_cent > tolerance_eps:
            cent_order = "outward"
        elif delta_r_cent < -tolerance_eps:
            cent_order = "inward"
        else:
            cent_order = "aligned"

    # S3-C: Directional cross-correlation
    opt_lag, max_c, z_lag_c, c_gain, ov_frac, n_ov, is_bnd, is_amb, alt_lag = compute_directional_cross_correlation_s3(
        p_pos=p_pos,
        p_neg=p_neg,
        r_bins=r_bins,
        lag_range_px=lag_range_px,
        min_overlap_bins=min_overlap_bins,
    )

    lag_order = "ineligible"
    if is_jointly_eligible and opt_lag is not None:
        if opt_lag > tolerance_eps:
            lag_order = "outward"
        elif opt_lag < -tolerance_eps:
            lag_order = "inward"
        else:
            lag_order = "aligned"

    return PABinLagMetrics(
        pa_deg=pa_deg,
        is_valid_mask=is_valid_mask,
        is_pos_eligible=is_pos_eligible,
        is_neg_eligible=is_neg_eligible,
        is_jointly_eligible=is_jointly_eligible,
        ineligibility_reason=inelig_reason,
        r_peak_pos_px=r_peak_pos,
        r_peak_neg_px=r_peak_neg,
        delta_r_peak_px=delta_r_pk,
        pos_peak_height=pos_peak_h,
        neg_peak_height=neg_peak_h,
        peak_ordering=pk_order,
        r_centroid_pos_px=r_cent_pos,
        r_centroid_neg_px=r_cent_neg,
        delta_r_centroid_px=delta_r_cent,
        centroid_ordering=cent_order,
        optimal_lag_px=opt_lag,
        max_correlation=max_c,
        zero_lag_correlation=z_lag_c,
        correlation_gain=c_gain,
        overlap_fraction=ov_frac,
        n_overlap_samples=n_ov,
        is_boundary_optimum=is_bnd,
        is_ambiguous=is_amb,
        alt_lag_px=alt_lag,
        lag_ordering=lag_order,
    )


def compute_s3_observation_metrics(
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
    support_mode: str = "W0",
    r_prev_obs_front: Optional[float] = None,
    lag_range_px: Optional[float] = None,
    min_overlap_bins: Optional[int] = None,
) -> S3ObservationLagMetrics:
    """Extracts radial profiles under support_mode and computes comprehensive S3 metrics for an observation."""
    # Extract profiles according to support mode
    p_pos_sub, p_neg_sub, val_sub, r_bins_sub, (r_win_min, r_win_max) = extract_s3_radial_profiles(
        polar_pos=polar_pos,
        polar_neg=polar_neg,
        polar_val=polar_val,
        grid=grid,
        r_front_px=r_front_px,
        support_mode=support_mode,
        r_prev_obs_front=r_prev_obs_front,
    )

    n_sub_r = len(r_bins_sub)

    # Determine angular lobe index range
    half_w = float(pa_width_deg / 2.0)
    pa_start_deg = (cpa_deg - half_w) % 360.0
    pa_end_deg = (cpa_deg + half_w) % 360.0

    # Collect indices of PAs within the track's angular lobe
    lobe_pa_indices: List[int] = []
    for pa_idx in range(grid.n_pa_bins):
        pa_val = float(grid.pa_bins[pa_idx])
        diff = circular_diff_deg(pa_val, cpa_deg)
        if abs(diff) <= (half_w + 1e-4):
            lobe_pa_indices.append(pa_idx)

    # Sort lobe PAs along the lobe from start to end
    lobe_pa_indices = sorted(lobe_pa_indices, key=lambda idx: circular_diff_deg(float(grid.pa_bins[idx]), cpa_deg))

    pa_details: List[PABinLagMetrics] = []
    for pa_idx in lobe_pa_indices:
        pa_val = float(grid.pa_bins[pa_idx])
        p_pos = p_pos_sub[:, pa_idx]
        p_neg = p_neg_sub[:, pa_idx]
        p_val = val_sub[:, pa_idx]

        corr_metric = compute_pa_bin_correspondence_s3(
            pa_deg=pa_val,
            p_pos=p_pos,
            p_neg=p_neg,
            p_val=p_val,
            r_bins=r_bins_sub,
            lag_range_px=lag_range_px,
            min_overlap_bins=min_overlap_bins,
        )
        pa_details.append(corr_metric)

    n_lobe = len(pa_details)
    pos_el = [d for d in pa_details if d.is_pos_eligible]
    neg_el = [d for d in pa_details if d.is_neg_eligible]
    joint_el = [d for d in pa_details if d.is_jointly_eligible]

    n_pos = len(pos_el)
    n_neg = len(neg_el)
    n_joint = len(joint_el)
    joint_frac = float(n_joint / n_lobe) if n_lobe > 0 else 0.0

    # Cross-correlation lag metrics
    valid_lags = [d.optimal_lag_px for d in joint_el if d.optimal_lag_px is not None]
    max_corrs = [d.max_correlation for d in joint_el if d.max_correlation is not None]
    zero_corrs = [d.zero_lag_correlation for d in joint_el if d.zero_lag_correlation is not None]
    corr_gains = [d.correlation_gain for d in joint_el if d.correlation_gain is not None]

    med_lag = float(np.median(valid_lags)) if len(valid_lags) > 0 else None
    mean_lag = float(np.mean(valid_lags)) if len(valid_lags) > 0 else None
    std_lag = float(np.std(valid_lags)) if len(valid_lags) > 1 else (0.0 if len(valid_lags) == 1 else None)
    p25_lag = float(np.percentile(valid_lags, 25)) if len(valid_lags) > 0 else None
    p75_lag = float(np.percentile(valid_lags, 75)) if len(valid_lags) > 0 else None
    iqr_lag = float(p75_lag - p25_lag) if (p25_lag is not None and p75_lag is not None) else None

    # Zero-lag boundary metrics: Outward / Inward / Aligned
    if len(valid_lags) > 0:
        q_lag = float(sum(1 for l in valid_lags if l > 0.0) / len(valid_lags))
        q_inward = float(sum(1 for l in valid_lags if l < 0.0) / len(valid_lags))
        q_aligned = float(sum(1 for l in valid_lags if abs(l) <= 1e-4) / len(valid_lags))
        q_tol2 = float(sum(1 for l in valid_lags if l > 2.0) / len(valid_lags))
        q_tol5 = float(sum(1 for l in valid_lags if l > 5.0) / len(valid_lags))
    else:
        q_lag = None
        q_inward = None
        q_aligned = None
        q_tol2 = None
        q_tol5 = None

    med_max_c = float(np.median(max_corrs)) if len(max_corrs) > 0 else None
    mean_max_c = float(np.mean(max_corrs)) if len(max_corrs) > 0 else None
    med_zero_c = float(np.median(zero_corrs)) if len(zero_corrs) > 0 else None
    mean_gain = float(np.mean(corr_gains)) if len(corr_gains) > 0 else None

    frac_bnd = float(sum(1 for d in joint_el if d.is_boundary_optimum) / n_joint) if n_joint > 0 else None
    frac_amb = float(sum(1 for d in joint_el if d.is_ambiguous) / n_joint) if n_joint > 0 else None

    # Peak & Centroid comparisons
    pk_diffs = [d.delta_r_peak_px for d in joint_el if d.delta_r_peak_px is not None]
    cent_diffs = [d.delta_r_centroid_px for d in joint_el if d.delta_r_centroid_px is not None]

    med_pk = float(np.median(pk_diffs)) if len(pk_diffs) > 0 else None
    q_pk = float(sum(1 for d in pk_diffs if d > 0.0) / len(pk_diffs)) if len(pk_diffs) > 0 else None

    med_cent = float(np.median(cent_diffs)) if len(cent_diffs) > 0 else None
    q_cent = float(sum(1 for d in cent_diffs if d > 0.0) / len(cent_diffs)) if len(cent_diffs) > 0 else None

    # Discrepancy between lag and peak/centroid
    diff_lag_pk = [abs(d.optimal_lag_px - d.delta_r_peak_px) for d in joint_el if d.optimal_lag_px is not None and d.delta_r_peak_px is not None]
    diff_lag_ct = [abs(d.optimal_lag_px - d.delta_r_centroid_px) for d in joint_el if d.optimal_lag_px is not None and d.delta_r_centroid_px is not None]
    mean_diff_lag_pk = float(np.mean(diff_lag_pk)) if len(diff_lag_pk) > 0 else None
    mean_diff_lag_ct = float(np.mean(diff_lag_ct)) if len(diff_lag_ct) > 0 else None

    # Spatial continuity: longest contiguous positive-lag run across the lobe
    curr_run = 0
    max_run = 0
    contiguous_lags: List[float] = []
    current_run_lags: List[float] = []

    for d in pa_details:
        if d.is_jointly_eligible and d.optimal_lag_px is not None and d.optimal_lag_px > 0.0:
            curr_run += 1
            current_run_lags.append(d.optimal_lag_px)
            if curr_run > max_run:
                max_run = curr_run
                contiguous_lags = list(current_run_lags)
        else:
            curr_run = 0
            current_run_lags = []

    d_pa = 360.0 / float(grid.n_pa_bins)
    longest_contig_deg = float(max_run * d_pa)
    contig_cov_frac = float(longest_contig_deg / pa_width_deg) if pa_width_deg > 0 else 0.0
    spatial_lag_std = float(np.std(contiguous_lags)) if len(contiguous_lags) > 1 else (0.0 if len(contiguous_lags) == 1 else None)

    # Neighbor smoothness across adjacent jointly eligible PAs
    neighbor_diffs: List[float] = []
    for i in range(1, len(joint_el)):
        if joint_el[i].optimal_lag_px is not None and joint_el[i - 1].optimal_lag_px is not None:
            # Check if PAs are adjacent in the lobe
            pa_a = joint_el[i - 1].pa_deg
            pa_b = joint_el[i].pa_deg
            if abs(circular_diff_deg(pa_b, pa_a)) <= (d_pa * 1.5):
                neighbor_diffs.append(abs(joint_el[i].optimal_lag_px - joint_el[i - 1].optimal_lag_px))

    mean_neighbor_diff = float(np.mean(neighbor_diffs)) if len(neighbor_diffs) > 0 else None

    # Boundary and quality flags
    is_outer_censored = r_front_px >= (grid.r_max_px - 4.5)
    is_inner_proximate = r_front_px <= (grid.r_min_px + 10.0)

    return S3ObservationLagMetrics(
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
        pa_start_deg=pa_start_deg,
        pa_end_deg=pa_end_deg,
        support_mode=support_mode,
        r_window_min=r_win_min,
        r_window_max=r_win_max,
        n_window_bins=n_sub_r,
        n_lobe_bins=n_lobe,
        n_pos_eligible_bins=n_pos,
        n_neg_eligible_bins=n_neg,
        n_jointly_eligible_bins=n_joint,
        joint_eligibility_fraction=joint_frac,
        median_optimal_lag_px=med_lag,
        mean_optimal_lag_px=mean_lag,
        std_optimal_lag_px=std_lag,
        p25_optimal_lag_px=p25_lag,
        p75_optimal_lag_px=p75_lag,
        iqr_optimal_lag_px=iqr_lag,
        q_lag_outward=q_lag,
        q_lag_inward=q_inward,
        q_lag_aligned=q_aligned,
        q_lag_outward_tol2=q_tol2,
        q_lag_outward_tol5=q_tol5,
        median_max_correlation=med_max_c,
        mean_max_correlation=mean_max_c,
        median_zero_lag_correlation=med_zero_c,
        mean_correlation_gain=mean_gain,
        fraction_boundary_optimum=frac_bnd,
        fraction_ambiguous_correlation=frac_amb,
        median_delta_r_peak_px=med_pk,
        q_peak_outward=q_pk,
        median_delta_r_centroid_px=med_cent,
        q_centroid_outward=q_cent,
        mean_abs_diff_lag_peak_px=mean_diff_lag_pk,
        mean_abs_diff_lag_centroid_px=mean_diff_lag_ct,
        longest_contiguous_outward_bins=max_run,
        longest_contiguous_outward_deg=longest_contig_deg,
        contiguous_outward_coverage_fraction=contig_cov_frac,
        spatial_lag_std_px=spatial_lag_std,
        mean_neighbor_lag_diff_px=mean_neighbor_diff,
        is_outer_fov_censored=is_outer_censored,
        is_inner_boundary_proximate=is_inner_proximate,
        pa_details=pa_details,
    )


def compute_s3_track_metrics(
    track_id: int,
    obs_list: List[S3ObservationLagMetrics],
    family_id: Optional[str] = None,
    is_strict_admitted: bool = False,
    is_standard_admitted: bool = False,
) -> S3TrackLagMetrics:
    """Aggregates observation-level metrics into track-level persistence and stability metrics."""
    if not obs_list:
        raise ValueError(f"Empty observation list for track {track_id}")

    obs_sorted = sorted(obs_list, key=lambda o: o.frame_idx)
    support_mode = obs_sorted[0].support_mode

    n_obs = len(obs_sorted)
    first_p = obs_sorted[0].pair_number
    last_p = obs_sorted[-1].pair_number

    # Calculate duration in hours if timestamps parse
    duration_hrs = 0.0
    try:
        from datetime import datetime
        t0 = datetime.fromisoformat(obs_sorted[0].timestamp)
        t1 = datetime.fromisoformat(obs_sorted[-1].timestamp)
        duration_hrs = max(0.0, (t1 - t0).total_seconds() / 3600.0)
    except Exception:
        duration_hrs = float(last_p - first_p) * 0.5  # estimate

    med_lags = [o.median_optimal_lag_px for o in obs_sorted if o.median_optimal_lag_px is not None]
    overall_med_lag = float(np.median(med_lags)) if len(med_lags) > 0 else None
    overall_mean_lag = float(np.mean(med_lags)) if len(med_lags) > 0 else None
    temp_std_lag = float(np.std(med_lags)) if len(med_lags) > 1 else (0.0 if len(med_lags) == 1 else None)

    q_lags = [o.q_lag_outward for o in obs_sorted if o.q_lag_outward is not None]
    mean_q_lag = float(np.mean(q_lags)) if len(q_lags) > 0 else None
    median_q_lag = float(np.median(q_lags)) if len(q_lags) > 0 else None

    frac_pos_obs = float(sum(1 for l in med_lags if l > 0.0) / len(med_lags)) if len(med_lags) > 0 else None
    frac_q_ge_50 = float(sum(1 for q in q_lags if q >= 0.50) / len(q_lags)) if len(q_lags) > 0 else None

    max_corrs = [o.mean_max_correlation for o in obs_sorted if o.mean_max_correlation is not None]
    mean_max_c = float(np.mean(max_corrs)) if len(max_corrs) > 0 else None

    gains = [o.mean_correlation_gain for o in obs_sorted if o.mean_correlation_gain is not None]
    mean_gain = float(np.mean(gains)) if len(gains) > 0 else None

    cov_fracs = [o.contiguous_outward_coverage_fraction for o in obs_sorted]
    mean_cov = float(np.mean(cov_fracs)) if len(cov_fracs) > 0 else None

    neighbor_diffs = [o.mean_neighbor_lag_diff_px for o in obs_sorted if o.mean_neighbor_lag_diff_px is not None]
    mean_neigh = float(np.mean(neighbor_diffs)) if len(neighbor_diffs) > 0 else None

    # Correlation between front displacement and median lag
    corr_lag_dr = None
    if len(obs_sorted) >= 3:
        r_fronts = np.array([o.r_front_px for o in obs_sorted], dtype=np.float64)
        dr_disp = np.diff(r_fronts)
        step_lags = np.array([obs_sorted[i].median_optimal_lag_px for i in range(1, len(obs_sorted))], dtype=np.float64)
        valid_mask = (~np.isnan(step_lags)) & (~np.isnan(dr_disp))
        if np.sum(valid_mask) >= 3:
            s_dr = np.std(dr_disp[valid_mask])
            s_lg = np.std(step_lags[valid_mask])
            if s_dr > 1e-4 and s_lg > 1e-4:
                r_matrix = np.corrcoef(dr_disp[valid_mask], step_lags[valid_mask])
                corr_lag_dr = float(r_matrix[0, 1])

    return S3TrackLagMetrics(
        track_id=track_id,
        support_mode=support_mode,
        n_observations=n_obs,
        first_pair=first_p,
        last_pair=last_p,
        duration_hours=duration_hrs,
        family_id=family_id,
        is_strict_admitted=is_strict_admitted,
        is_standard_admitted=is_standard_admitted,
        overall_median_lag_px=overall_med_lag,
        overall_mean_lag_px=overall_mean_lag,
        temporal_std_median_lag_px=temp_std_lag,
        mean_q_lag_outward=mean_q_lag,
        median_q_lag_outward=median_q_lag,
        fraction_obs_positive_lag=frac_pos_obs,
        fraction_obs_q_ge_50=frac_q_ge_50,
        mean_max_correlation=mean_max_c,
        mean_correlation_gain=mean_gain,
        mean_contiguous_coverage_fraction=mean_cov,
        mean_neighbor_lag_diff_px=mean_neigh,
        corr_lag_vs_dr_displacement=corr_lag_dr,
    )
