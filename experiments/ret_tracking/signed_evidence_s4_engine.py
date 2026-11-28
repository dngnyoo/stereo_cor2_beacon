r"""Signed RET-S4: Directional Dominance and Motion–Lag Agreement Engine.

Implements:
1. Directional Dominance Analysis:
   - Evaluates positive lags (delta > 0) vs negative lags (delta < 0) vs zero lag (delta = 0).
   - Computes:
       C_out = max_{delta > 0} C(delta)
       C_in = max_{delta < 0} C(delta)
       C_zero = C(0)
       C_max = max_{delta} C(delta)
       D = C_out - C_in
       D_zero = C_out - C_zero
       D_competitive = C_out - max(C_in, C_zero)
   - Equal-lag range and equal-overlap constraints ensure no bias towards either direction.

2. Motion–Lag Agreement Analysis:
   - Retrieves true image pair delta_t_RD from manifest.
   - Calculates expected displacement:
       Delta_r_expected = v_r * delta_t_RD
   - Compares with observed signed lag:
       Delta_r_observed = delta*
   - Computes causal (smoothed, instant) and non-causal (central difference) velocity models.
   - Evaluates signed residuals, absolute residuals, bias, dispersion, and directional agreement.

3. Multi-level Aggregation:
   - Equal-observation weighting (primary) vs pooled PA-bin weighting (secondary).
   - Spatial continuity of directional dominance across the angular lobe.
   - Temporal persistence over track lifetimes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import find_peaks

from cme_pipeline.utils.geometry import circular_diff_deg
from experiments.ret_tracking.ret_evidence_engine import PolarGridGeometry
from experiments.ret_tracking.signed_evidence_s3_engine import (
    SUPPORT_WINDOW_DEFS,
    extract_s3_radial_profiles,
)


@dataclass
class PADirectionalDominance:
    """PA-level directional dominance metrics computed from radial cross-correlation."""
    pa_deg: float
    is_valid_mask: bool
    is_pos_eligible: bool
    is_neg_eligible: bool
    is_jointly_eligible: bool
    ineligibility_reason: str

    # Optimal cross-correlation values
    c_max: Optional[float]
    c_out: Optional[float]
    c_in: Optional[float]
    c_zero: Optional[float]
    delta_star_px: Optional[float]
    delta_out_px: Optional[float]
    delta_in_px: Optional[float]

    # Overlap samples at directional optima
    n_ov_max: int
    n_ov_out: int
    n_ov_in: int
    n_ov_zero: int

    # Directional dominance contrasts
    d_contrast: Optional[float]          # C_out - C_in
    d_zero: Optional[float]              # C_out - C_zero
    d_competitive: Optional[float]       # C_out - max(C_in, C_zero)

    # Classifications
    dominance_class: str                 # 'outward_dominant', 'inward_dominant', 'zero_dominant', 'ambiguous', 'ineligible'


@dataclass
class S4ObservationMetrics:
    """Comprehensive RET-S4 metrics for a single observation."""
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
    support_mode: str
    r_window_min: float
    r_window_max: float
    n_window_bins: int

    # Eligibility & Bin Counts
    n_lobe_bins: int
    n_jointly_eligible_bins: int
    joint_eligibility_fraction: float

    # S3 Lag Metrics
    median_optimal_lag_px: Optional[float]
    q_lag_outward: Optional[float]

    # S4 Directional Dominance (Observation-Level Primary Aggregation)
    mean_d_contrast: Optional[float]
    median_d_contrast: Optional[float]
    std_d_contrast: Optional[float]
    mean_d_zero: Optional[float]
    median_d_zero: Optional[float]
    mean_d_competitive: Optional[float]
    median_d_competitive: Optional[float]
    q_d_positive: Optional[float]        # Fraction of eligible PAs with D > 0
    q_d_competitive_positive: Optional[float] # Fraction with D_comp > 0
    q_d_zero_positive: Optional[float]   # Fraction with D_zero > 0

    # Directional Continuity across lobe
    longest_contiguous_d_comp_bins: int
    longest_contiguous_d_comp_deg: float
    contiguous_d_comp_coverage_fraction: float

    # S4 Motion–Lag Agreement
    dt_rd_hours: float
    v_smoothed_px_hr: float
    v_instant_px_hr: Optional[float]
    v_central_px_hr: Optional[float]

    # Expected displacements (v * dt_rd)
    exp_shift_smoothed_px: float
    exp_shift_instant_px: Optional[float]
    exp_shift_central_px: Optional[float]

    # Motion–Lag Residuals (observed lag delta* - expected displacement)
    res_signed_smoothed_px: Optional[float]
    res_abs_smoothed_px: Optional[float]
    res_signed_instant_px: Optional[float]
    res_abs_instant_px: Optional[float]
    res_signed_central_px: Optional[float]
    res_abs_central_px: Optional[float]

    # Directional Agreement flags
    dir_agree_smoothed: Optional[bool]
    dir_agree_instant: Optional[bool]
    dir_agree_central: Optional[bool]

    # Proximity / Tolerance flags
    motion_agree_tol3_smoothed: Optional[bool]
    motion_agree_tol5_smoothed: Optional[bool]

    # PA details
    pa_details: List[PADirectionalDominance] = field(default_factory=list, repr=False)


@dataclass
class S4TrackMetrics:
    """Track-level temporal and spatial metrics under RET-S4."""
    track_id: int
    support_mode: str
    n_observations: int
    first_pair: int
    last_pair: int
    duration_hours: float
    family_id: Optional[str]
    cohort: str
    is_strict_admitted: bool
    is_standard_admitted: bool

    # Directional Dominance (Equal-Observation Weighting)
    mean_d_contrast: Optional[float]
    median_d_contrast: Optional[float]
    mean_d_competitive: Optional[float]
    median_d_competitive: Optional[float]
    mean_q_d_positive: Optional[float]
    mean_q_d_comp_positive: Optional[float]
    fraction_obs_d_comp_positive: Optional[float] # Fraction of obs where median D_comp > 0

    # Directional Dominance (Pooled PA-Bin Weighting)
    pooled_pa_mean_d_contrast: Optional[float]
    pooled_pa_median_d_contrast: Optional[float]
    pooled_pa_mean_d_competitive: Optional[float]
    pooled_pa_median_d_competitive: Optional[float]
    pooled_pa_q_d_positive: Optional[float]
    pooled_pa_q_d_comp_positive: Optional[float]

    # Spatial Continuity
    mean_d_comp_contiguous_coverage: Optional[float]

    # Motion–Lag Agreement (Smoothed Causal Velocity)
    mean_signed_residual_smoothed_px: Optional[float]
    mean_abs_residual_smoothed_px: Optional[float]
    std_residual_smoothed_px: Optional[float]
    fraction_dir_agree_smoothed: Optional[float]
    fraction_tol3_agree_smoothed: Optional[float]
    fraction_tol5_agree_smoothed: Optional[float]
    corr_observed_vs_expected_smoothed: Optional[float]

    # Motion–Lag Agreement (Instant Causal Velocity)
    mean_signed_residual_instant_px: Optional[float]
    mean_abs_residual_instant_px: Optional[float]
    fraction_dir_agree_instant: Optional[float]

    # Motion–Lag Agreement (Central Offline Velocity)
    mean_signed_residual_central_px: Optional[float]
    mean_abs_residual_central_px: Optional[float]
    fraction_dir_agree_central: Optional[float]


def compute_directional_dominance_pa(
    p_pos: np.ndarray,
    p_neg: np.ndarray,
    r_bins: np.ndarray,
    pa_deg: float,
    p_val: np.ndarray,
    min_evidence_threshold: float = 0.20,
    min_prominence: float = 0.10,
    lag_range_px: Optional[float] = None,
    min_overlap_bins: Optional[int] = None,
) -> PADirectionalDominance:
    """Computes directional cross-correlation and dominance metrics for a single PA ray."""
    n_r = len(r_bins)
    valid_cov = float(np.mean(p_val)) if n_r > 0 else 0.0
    is_valid_mask = valid_cov >= 0.65

    if not is_valid_mask or n_r < 4:
        return PADirectionalDominance(
            pa_deg=pa_deg,
            is_valid_mask=False,
            is_pos_eligible=False,
            is_neg_eligible=False,
            is_jointly_eligible=False,
            ineligibility_reason="masked",
            c_max=None,
            c_out=None,
            c_in=None,
            c_zero=None,
            delta_star_px=None,
            delta_out_px=None,
            delta_in_px=None,
            n_ov_max=0,
            n_ov_out=0,
            n_ov_in=0,
            n_ov_zero=0,
            d_contrast=None,
            d_zero=None,
            d_competitive=None,
            dominance_class="ineligible",
        )

    # Detect peaks for evidence eligibility
    pos_pks, _ = find_peaks(p_pos, prominence=min_prominence, distance=3)
    neg_pks, _ = find_peaks(p_neg, prominence=min_prominence, distance=3)

    is_pos_eligible = (len(pos_pks) > 0 and float(np.max(p_pos[pos_pks])) >= min_evidence_threshold) or (float(np.max(p_pos)) >= min_evidence_threshold)
    is_neg_eligible = (len(neg_pks) > 0 and float(np.max(p_neg[neg_pks])) >= min_evidence_threshold) or (float(np.max(p_neg)) >= min_evidence_threshold)
    is_jointly_eligible = is_pos_eligible and is_neg_eligible

    inelig_reason = "ok"
    if not is_pos_eligible and not is_neg_eligible:
        inelig_reason = "both_weak"
    elif not is_pos_eligible:
        inelig_reason = "pos_weak"
    elif not is_neg_eligible:
        inelig_reason = "neg_weak"

    if not is_jointly_eligible:
        return PADirectionalDominance(
            pa_deg=pa_deg,
            is_valid_mask=True,
            is_pos_eligible=is_pos_eligible,
            is_neg_eligible=is_neg_eligible,
            is_jointly_eligible=False,
            ineligibility_reason=inelig_reason,
            c_max=None,
            c_out=None,
            c_in=None,
            c_zero=None,
            delta_star_px=None,
            delta_out_px=None,
            delta_in_px=None,
            n_ov_max=0,
            n_ov_out=0,
            n_ov_in=0,
            n_ov_zero=0,
            d_contrast=None,
            d_zero=None,
            d_competitive=None,
            dominance_class="ineligible",
        )

    dr = float(r_bins[1] - r_bins[0]) if n_r > 1 else 1.0

    if min_overlap_bins is None:
        min_ov = min(25, max(4, int(round(0.40 * n_r))))
    else:
        min_ov = max(3, min(min_overlap_bins, n_r - 1))

    span_px = float(r_bins[-1] - r_bins[0])
    if lag_range_px is None:
        max_search_px = min(40.0, max(5.0, 0.70 * span_px))
    else:
        max_search_px = float(lag_range_px)

    max_lag_idx = int(round(max_search_px / dr))
    max_lag_idx = max(1, min(max_lag_idx, n_r - min_ov))

    # Evaluate symmetrical lags: -max_lag_idx .. +max_lag_idx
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
        return PADirectionalDominance(
            pa_deg=pa_deg,
            is_valid_mask=True,
            is_pos_eligible=True,
            is_neg_eligible=True,
            is_jointly_eligible=True,
            ineligibility_reason="no_valid_overlap",
            c_max=None,
            c_out=None,
            c_in=None,
            c_zero=None,
            delta_star_px=None,
            delta_out_px=None,
            delta_in_px=None,
            n_ov_max=0,
            n_ov_out=0,
            n_ov_in=0,
            n_ov_zero=0,
            d_contrast=None,
            d_zero=None,
            d_competitive=None,
            dominance_class="ineligible",
        )

    # 1. Global optimum across all lags
    all_lags = list(correlations.keys())
    all_corrs = [correlations[l] for l in all_lags]
    best_idx = int(np.argmax(all_corrs))
    best_lag = all_lags[best_idx]
    c_max = float(all_corrs[best_idx])
    delta_star = float(best_lag * dr)
    n_ov_max = overlaps.get(best_lag, 0)

    # 2. Positive lags (outward motion, delta > 0)
    pos_lags = [l for l in all_lags if l > 0]
    if pos_lags:
        pos_corrs = [correlations[l] for l in pos_lags]
        best_pos_idx = int(np.argmax(pos_corrs))
        best_pos_lag = pos_lags[best_pos_idx]
        c_out = float(pos_corrs[best_pos_idx])
        delta_out = float(best_pos_lag * dr)
        n_ov_out = overlaps.get(best_pos_lag, 0)
    else:
        c_out = None
        delta_out = None
        n_ov_out = 0

    # 3. Negative lags (inward motion, delta < 0)
    neg_lags = [l for l in all_lags if l < 0]
    if neg_lags:
        neg_corrs = [correlations[l] for l in neg_lags]
        best_neg_idx = int(np.argmax(neg_corrs))
        best_neg_lag = neg_lags[best_neg_idx]
        c_in = float(neg_corrs[best_neg_idx])
        delta_in = float(best_neg_lag * dr)
        n_ov_in = overlaps.get(best_neg_lag, 0)
    else:
        c_in = None
        delta_in = None
        n_ov_in = 0

    # 4. Zero lag (delta = 0)
    if 0 in correlations:
        c_zero = float(correlations[0])
        n_ov_zero = overlaps.get(0, 0)
    else:
        c_zero = None
        n_ov_zero = 0

    # Compute Contrasts
    d_contrast: Optional[float] = None
    if c_out is not None and c_in is not None:
        d_contrast = float(c_out - c_in)

    d_zero: Optional[float] = None
    if c_out is not None and c_zero is not None:
        d_zero = float(c_out - c_zero)

    d_competitive: Optional[float] = None
    if c_out is not None and c_in is not None and c_zero is not None:
        comp_max = max(c_in, c_zero)
        d_competitive = float(c_out - comp_max)
    elif c_out is not None and c_in is not None:
        d_competitive = float(c_out - c_in)

    # Classification
    dom_class = "ambiguous"
    if d_competitive is not None:
        if d_competitive > 0.02:
            dom_class = "outward_dominant"
        elif c_zero is not None and c_out is not None and c_in is not None and c_zero >= c_out and c_zero >= c_in:
            dom_class = "zero_dominant"
        elif c_in is not None and c_out is not None and c_in > (c_out + 0.02):
            dom_class = "inward_dominant"
        else:
            dom_class = "ambiguous"

    return PADirectionalDominance(
        pa_deg=pa_deg,
        is_valid_mask=True,
        is_pos_eligible=True,
        is_neg_eligible=True,
        is_jointly_eligible=True,
        ineligibility_reason="ok",
        c_max=c_max,
        c_out=c_out,
        c_in=c_in,
        c_zero=c_zero,
        delta_star_px=delta_star,
        delta_out_px=delta_out,
        delta_in_px=delta_in,
        n_ov_max=n_ov_max,
        n_ov_out=n_ov_out,
        n_ov_in=n_ov_in,
        n_ov_zero=n_ov_zero,
        d_contrast=d_contrast,
        d_zero=d_zero,
        d_competitive=d_competitive,
        dominance_class=dom_class,
    )


def compute_s4_observation_metrics(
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
    dt_rd_hours: float,
    v_smoothed_px_hr: float,
    v_instant_px_hr: Optional[float] = None,
    v_central_px_hr: Optional[float] = None,
    support_mode: str = "W0",
    r_prev_obs_front: Optional[float] = None,
    lag_range_px: Optional[float] = None,
    min_overlap_bins: Optional[int] = None,
) -> S4ObservationMetrics:
    """Extracts profiles and computes Directional Dominance and Motion–Lag Agreement for an observation."""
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
    half_w = float(pa_width_deg / 2.0)

    lobe_pa_indices: List[int] = []
    for pa_idx in range(grid.n_pa_bins):
        pa_val = float(grid.pa_bins[pa_idx])
        diff = circular_diff_deg(pa_val, cpa_deg)
        if abs(diff) <= (half_w + 1e-4):
            lobe_pa_indices.append(pa_idx)

    lobe_pa_indices = sorted(lobe_pa_indices, key=lambda idx: circular_diff_deg(float(grid.pa_bins[idx]), cpa_deg))

    pa_details: List[PADirectionalDominance] = []
    for pa_idx in lobe_pa_indices:
        pa_val = float(grid.pa_bins[pa_idx])
        p_pos = p_pos_sub[:, pa_idx]
        p_neg = p_neg_sub[:, pa_idx]
        p_val = val_sub[:, pa_idx]

        pa_dom = compute_directional_dominance_pa(
            p_pos=p_pos,
            p_neg=p_neg,
            r_bins=r_bins_sub,
            pa_deg=pa_val,
            p_val=p_val,
            lag_range_px=lag_range_px,
            min_overlap_bins=min_overlap_bins,
        )
        pa_details.append(pa_dom)

    n_lobe = len(pa_details)
    joint_el = [d for d in pa_details if d.is_jointly_eligible and d.c_max is not None]
    n_joint = len(joint_el)
    joint_frac = float(n_joint / n_lobe) if n_lobe > 0 else 0.0

    # Optimal Lag summary
    valid_lags = [d.delta_star_px for d in joint_el if d.delta_star_px is not None]
    med_lag = float(np.median(valid_lags)) if len(valid_lags) > 0 else None
    q_lag = float(sum(1 for l in valid_lags if l > 0.0) / len(valid_lags)) if len(valid_lags) > 0 else None

    # Directional Dominance Aggregation
    d_contrasts = [d.d_contrast for d in joint_el if d.d_contrast is not None]
    d_zeros = [d.d_zero for d in joint_el if d.d_zero is not None]
    d_comps = [d.d_competitive for d in joint_el if d.d_competitive is not None]

    mean_d = float(np.mean(d_contrasts)) if len(d_contrasts) > 0 else None
    med_d = float(np.median(d_contrasts)) if len(d_contrasts) > 0 else None
    std_d = float(np.std(d_contrasts)) if len(d_contrasts) > 1 else (0.0 if len(d_contrasts) == 1 else None)

    mean_d_z = float(np.mean(d_zeros)) if len(d_zeros) > 0 else None
    med_d_z = float(np.median(d_zeros)) if len(d_zeros) > 0 else None

    mean_d_c = float(np.mean(d_comps)) if len(d_comps) > 0 else None
    med_d_c = float(np.median(d_comps)) if len(d_comps) > 0 else None

    q_d_pos = float(sum(1 for d in d_contrasts if d > 0.0) / len(d_contrasts)) if len(d_contrasts) > 0 else None
    q_d_c_pos = float(sum(1 for d in d_comps if d > 0.0) / len(d_comps)) if len(d_comps) > 0 else None
    q_d_z_pos = float(sum(1 for d in d_zeros if d > 0.0) / len(d_zeros)) if len(d_zeros) > 0 else None

    # Spatial continuity of D_competitive > 0 along the lobe
    curr_run = 0
    max_run = 0
    for d in pa_details:
        if d.is_jointly_eligible and d.d_competitive is not None and d.d_competitive > 0.0:
            curr_run += 1
            if curr_run > max_run:
                max_run = curr_run
        else:
            curr_run = 0

    d_pa = 360.0 / float(grid.n_pa_bins)
    longest_contig_deg = float(max_run * d_pa)
    contig_cov_frac = float(longest_contig_deg / pa_width_deg) if pa_width_deg > 0 else 0.0

    # Motion–Lag Agreement Calculations
    exp_shift_smoothed = float(v_smoothed_px_hr * dt_rd_hours)
    exp_shift_instant = float(v_instant_px_hr * dt_rd_hours) if v_instant_px_hr is not None else None
    exp_shift_central = float(v_central_px_hr * dt_rd_hours) if v_central_px_hr is not None else None

    res_signed_smoothed = None
    res_abs_smoothed = None
    dir_agree_smoothed = None
    motion_agree_tol3_smoothed = None
    motion_agree_tol5_smoothed = None

    if med_lag is not None:
        res_signed_smoothed = float(med_lag - exp_shift_smoothed)
        res_abs_smoothed = float(abs(res_signed_smoothed))
        dir_agree_smoothed = (med_lag > 0 and exp_shift_smoothed > 0) or (med_lag < 0 and exp_shift_smoothed < 0) or (abs(med_lag) <= 1e-3 and abs(exp_shift_smoothed) <= 1e-3)
        motion_agree_tol3_smoothed = res_abs_smoothed <= 3.0
        motion_agree_tol5_smoothed = res_abs_smoothed <= 5.0

    res_signed_instant = None
    res_abs_instant = None
    dir_agree_instant = None
    if med_lag is not None and exp_shift_instant is not None:
        res_signed_instant = float(med_lag - exp_shift_instant)
        res_abs_instant = float(abs(res_signed_instant))
        dir_agree_instant = (med_lag > 0 and exp_shift_instant > 0) or (med_lag < 0 and exp_shift_instant < 0) or (abs(med_lag) <= 1e-3 and abs(exp_shift_instant) <= 1e-3)

    res_signed_central = None
    res_abs_central = None
    dir_agree_central = None
    if med_lag is not None and exp_shift_central is not None:
        res_signed_central = float(med_lag - exp_shift_central)
        res_abs_central = float(abs(res_signed_central))
        dir_agree_central = (med_lag > 0 and exp_shift_central > 0) or (med_lag < 0 and exp_shift_central < 0) or (abs(med_lag) <= 1e-3 and abs(exp_shift_central) <= 1e-3)

    return S4ObservationMetrics(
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
        support_mode=support_mode,
        r_window_min=r_win_min,
        r_window_max=r_win_max,
        n_window_bins=n_sub_r,
        n_lobe_bins=n_lobe,
        n_jointly_eligible_bins=n_joint,
        joint_eligibility_fraction=joint_frac,
        median_optimal_lag_px=med_lag,
        q_lag_outward=q_lag,
        mean_d_contrast=mean_d,
        median_d_contrast=med_d,
        std_d_contrast=std_d,
        mean_d_zero=mean_d_z,
        median_d_zero=med_d_z,
        mean_d_competitive=mean_d_c,
        median_d_competitive=med_d_c,
        q_d_positive=q_d_pos,
        q_d_competitive_positive=q_d_c_pos,
        q_d_zero_positive=q_d_z_pos,
        longest_contiguous_d_comp_bins=max_run,
        longest_contiguous_d_comp_deg=longest_contig_deg,
        contiguous_d_comp_coverage_fraction=contig_cov_frac,
        dt_rd_hours=dt_rd_hours,
        v_smoothed_px_hr=v_smoothed_px_hr,
        v_instant_px_hr=v_instant_px_hr,
        v_central_px_hr=v_central_px_hr,
        exp_shift_smoothed_px=exp_shift_smoothed,
        exp_shift_instant_px=exp_shift_instant,
        exp_shift_central_px=exp_shift_central,
        res_signed_smoothed_px=res_signed_smoothed,
        res_abs_smoothed_px=res_abs_smoothed,
        res_signed_instant_px=res_signed_instant,
        res_abs_instant_px=res_abs_instant,
        res_signed_central_px=res_signed_central,
        res_abs_central_px=res_abs_central,
        dir_agree_smoothed=dir_agree_smoothed,
        dir_agree_instant=dir_agree_instant,
        dir_agree_central=dir_agree_central,
        motion_agree_tol3_smoothed=motion_agree_tol3_smoothed,
        motion_agree_tol5_smoothed=motion_agree_tol5_smoothed,
        pa_details=pa_details,
    )


def compute_s4_track_metrics(
    track_id: int,
    obs_list: List[S4ObservationMetrics],
    family_id: Optional[str] = None,
    cohort: str = "Unconfirmed",
    is_strict_admitted: bool = False,
    is_standard_admitted: bool = False,
) -> S4TrackMetrics:
    """Aggregates observation-level metrics into track-level summaries."""
    if not obs_list:
        raise ValueError(f"Empty observation list for track {track_id}")

    obs_sorted = sorted(obs_list, key=lambda o: o.frame_idx)
    support_mode = obs_sorted[0].support_mode

    n_obs = len(obs_sorted)
    first_p = obs_sorted[0].pair_number
    last_p = obs_sorted[-1].pair_number

    duration_hrs = 0.0
    try:
        t0 = datetime.fromisoformat(obs_sorted[0].timestamp)
        t1 = datetime.fromisoformat(obs_sorted[-1].timestamp)
        duration_hrs = max(0.0, (t1 - t0).total_seconds() / 3600.0)
    except Exception:
        duration_hrs = float(last_p - first_p) * 0.5

    # 1. Equal-Observation Weighting (Primary)
    d_contrasts_obs = [o.median_d_contrast for o in obs_sorted if o.median_d_contrast is not None]
    mean_d_obs = float(np.mean(d_contrasts_obs)) if d_contrasts_obs else None
    med_d_obs = float(np.median(d_contrasts_obs)) if d_contrasts_obs else None

    d_comps_obs = [o.median_d_competitive for o in obs_sorted if o.median_d_competitive is not None]
    mean_d_comp_obs = float(np.mean(d_comps_obs)) if d_comps_obs else None
    med_d_comp_obs = float(np.median(d_comps_obs)) if d_comps_obs else None

    q_d_pos_obs = [o.q_d_positive for o in obs_sorted if o.q_d_positive is not None]
    mean_q_d_pos_obs = float(np.mean(q_d_pos_obs)) if q_d_pos_obs else None

    q_d_comp_obs = [o.q_d_competitive_positive for o in obs_sorted if o.q_d_competitive_positive is not None]
    mean_q_d_comp_obs = float(np.mean(q_d_comp_obs)) if q_d_comp_obs else None

    frac_obs_d_comp_pos = float(sum(1 for d in d_comps_obs if d > 0.0) / len(d_comps_obs)) if d_comps_obs else None

    # Spatial continuity
    cov_fracs = [o.contiguous_d_comp_coverage_fraction for o in obs_sorted]
    mean_cov = float(np.mean(cov_fracs)) if cov_fracs else None

    # 2. Pooled PA-Bin Weighting (Secondary)
    all_pa_d_contrasts: List[float] = []
    all_pa_d_comps: List[float] = []
    for o in obs_sorted:
        for p in o.pa_details:
            if p.is_jointly_eligible:
                if p.d_contrast is not None:
                    all_pa_d_contrasts.append(p.d_contrast)
                if p.d_competitive is not None:
                    all_pa_d_comps.append(p.d_competitive)

    pooled_mean_d = float(np.mean(all_pa_d_contrasts)) if all_pa_d_contrasts else None
    pooled_med_d = float(np.median(all_pa_d_contrasts)) if all_pa_d_contrasts else None
    pooled_q_d_pos = float(sum(1 for d in all_pa_d_contrasts if d > 0.0) / len(all_pa_d_contrasts)) if all_pa_d_contrasts else None

    pooled_mean_d_comp = float(np.mean(all_pa_d_comps)) if all_pa_d_comps else None
    pooled_med_d_comp = float(np.median(all_pa_d_comps)) if all_pa_d_comps else None
    pooled_q_d_comp_pos = float(sum(1 for d in all_pa_d_comps if d > 0.0) / len(all_pa_d_comps)) if all_pa_d_comps else None

    # 3. Motion–Lag Agreement Aggregations
    # Smoothed
    signed_res_sm = [o.res_signed_smoothed_px for o in obs_sorted if o.res_signed_smoothed_px is not None]
    abs_res_sm = [o.res_abs_smoothed_px for o in obs_sorted if o.res_abs_smoothed_px is not None]
    mean_signed_res_sm = float(np.mean(signed_res_sm)) if signed_res_sm else None
    mean_abs_res_sm = float(np.mean(abs_res_sm)) if abs_res_sm else None
    std_res_sm = float(np.std(signed_res_sm)) if len(signed_res_sm) > 1 else (0.0 if len(signed_res_sm) == 1 else None)

    dir_agree_sm = [o.dir_agree_smoothed for o in obs_sorted if o.dir_agree_smoothed is not None]
    frac_dir_agree_sm = float(sum(1 for b in dir_agree_sm if b) / len(dir_agree_sm)) if dir_agree_sm else None

    tol3_sm = [o.motion_agree_tol3_smoothed for o in obs_sorted if o.motion_agree_tol3_smoothed is not None]
    frac_tol3_sm = float(sum(1 for b in tol3_sm if b) / len(tol3_sm)) if tol3_sm else None

    tol5_sm = [o.motion_agree_tol5_smoothed for o in obs_sorted if o.motion_agree_tol5_smoothed is not None]
    frac_tol5_sm = float(sum(1 for b in tol5_sm if b) / len(tol5_sm)) if tol5_sm else None

    corr_obs_exp = None
    if len(obs_sorted) >= 3:
        obs_lags = np.array([o.median_optimal_lag_px for o in obs_sorted], dtype=np.float64)
        exp_shifts = np.array([o.exp_shift_smoothed_px for o in obs_sorted], dtype=np.float64)
        valid_m = (~np.isnan(obs_lags)) & (~np.isnan(exp_shifts))
        if np.sum(valid_m) >= 3:
            s_obs = float(np.std(obs_lags[valid_m]))
            s_exp = float(np.std(exp_shifts[valid_m]))
            if s_obs > 1e-4 and s_exp > 1e-4:
                r_mat = np.corrcoef(obs_lags[valid_m], exp_shifts[valid_m])
                corr_obs_exp = float(r_mat[0, 1])

    # Instant
    signed_res_inst = [o.res_signed_instant_px for o in obs_sorted if o.res_signed_instant_px is not None]
    abs_res_inst = [o.res_abs_instant_px for o in obs_sorted if o.res_abs_instant_px is not None]
    mean_signed_res_inst = float(np.mean(signed_res_inst)) if signed_res_inst else None
    mean_abs_res_inst = float(np.mean(abs_res_inst)) if abs_res_inst else None
    dir_agree_inst = [o.dir_agree_instant for o in obs_sorted if o.dir_agree_instant is not None]
    frac_dir_agree_inst = float(sum(1 for b in dir_agree_inst if b) / len(dir_agree_inst)) if dir_agree_inst else None

    # Central
    signed_res_cent = [o.res_signed_central_px for o in obs_sorted if o.res_signed_central_px is not None]
    abs_res_cent = [o.res_abs_central_px for o in obs_sorted if o.res_abs_central_px is not None]
    mean_signed_res_cent = float(np.mean(signed_res_cent)) if signed_res_cent else None
    mean_abs_res_cent = float(np.mean(abs_res_cent)) if abs_res_cent else None
    dir_agree_cent = [o.dir_agree_central for o in obs_sorted if o.dir_agree_central is not None]
    frac_dir_agree_cent = float(sum(1 for b in dir_agree_cent if b) / len(dir_agree_cent)) if dir_agree_cent else None

    return S4TrackMetrics(
        track_id=track_id,
        support_mode=support_mode,
        n_observations=n_obs,
        first_pair=first_p,
        last_pair=last_p,
        duration_hours=duration_hrs,
        family_id=family_id,
        cohort=cohort,
        is_strict_admitted=is_strict_admitted,
        is_standard_admitted=is_standard_admitted,
        mean_d_contrast=mean_d_obs,
        median_d_contrast=med_d_obs,
        mean_d_competitive=mean_d_comp_obs,
        median_d_competitive=med_d_comp_obs,
        mean_q_d_positive=mean_q_d_pos_obs,
        mean_q_d_comp_positive=mean_q_d_comp_obs,
        fraction_obs_d_comp_positive=frac_obs_d_comp_pos,
        pooled_pa_mean_d_contrast=pooled_mean_d,
        pooled_pa_median_d_contrast=pooled_med_d,
        pooled_pa_mean_d_competitive=pooled_mean_d_comp,
        pooled_pa_median_d_competitive=pooled_med_d_comp,
        pooled_pa_q_d_positive=pooled_q_d_pos,
        pooled_pa_q_d_comp_positive=pooled_q_d_comp_pos,
        mean_d_comp_contiguous_coverage=mean_cov,
        mean_signed_residual_smoothed_px=mean_signed_res_sm,
        mean_abs_residual_smoothed_px=mean_abs_res_sm,
        std_residual_smoothed_px=std_res_sm,
        fraction_dir_agree_smoothed=frac_dir_agree_sm,
        fraction_tol3_agree_smoothed=frac_tol3_sm,
        fraction_tol5_agree_smoothed=frac_tol5_sm,
        corr_observed_vs_expected_smoothed=corr_obs_exp,
        mean_signed_residual_instant_px=mean_signed_res_inst,
        mean_abs_residual_instant_px=mean_abs_res_inst,
        fraction_dir_agree_instant=frac_dir_agree_inst,
        mean_signed_residual_central_px=mean_signed_res_cent,
        mean_abs_residual_central_px=mean_abs_res_cent,
        fraction_dir_agree_central=frac_dir_agree_cent,
    )
