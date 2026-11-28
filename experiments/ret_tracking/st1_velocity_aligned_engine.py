#!/usr/bin/env python3
"""RET-ST1: Velocity-Aligned Spatiotemporal Evidence Integration Engine.

Implements Radon-inspired velocity-aligned evidence integration directly on
uncollapsed ST0 polar evidence maps H_theta(t, r) = E(t, r, theta).

Key Design Principles:
1. Physical units throughout: elapsed UTC time (seconds) and physical radial
   velocity (km/s converted via dataset-specific R_sun in pixels).
2. Strict finite temporal support: never crosses large cadence gaps or treats
   out-of-FOV / masked samples as zero evidence in N_valid.
3. Compares three scoring formulations on identical trajectories:
   - ST1-A: S_A = sum(E_i)
   - ST1-B: S_B = sum(E_i) / N_valid
   - ST1-C: S_C = sum(E_i) / sqrt(N_valid)
4. Preserves multiple coexisting radial trajectories per PA without imposing
   RET-V2 birth radius limits or final CME qualification thresholds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import maximum_filter

R_SUN_KM: float = 695700.0


def kms_to_px_per_sec(v_kms: float | np.ndarray, rsun_px: float) -> float | np.ndarray:
    """Converts radial velocity from km/s to pixels/second."""
    return v_kms * (float(rsun_px) / R_SUN_KM)


def px_per_sec_to_kms(v_px_s: float | np.ndarray, rsun_px: float) -> float | np.ndarray:
    """Converts radial velocity from pixels/second to km/s."""
    return v_px_s * (R_SUN_KM / float(rsun_px))


def split_contiguous_segments(
    timestamps_unix: np.ndarray,
    max_gap_min: float = 75.0,
) -> List[Tuple[int, int]]:
    """Splits observation sequence into contiguous segments at cadence gaps > max_gap_min.

    Returns:
        List of (start_idx, end_idx_exclusive) tuples.
    """
    n = len(timestamps_unix)
    if n == 0:
        return []
    segments: List[Tuple[int, int]] = []
    seg_start = 0
    for i in range(1, n):
        dt_min = (timestamps_unix[i] - timestamps_unix[i - 1]) / 60.0
        if dt_min > max_gap_min:
            segments.append((seg_start, i))
            seg_start = i
    segments.append((seg_start, n))
    return segments


@dataclass
class TrajectorySampleResult:
    """Observation-level samples along a single candidate trajectory r(t) = r_ref + v*(t - t_ref)."""
    v_kms: float
    r_ref_px: float
    t_ref_unix: float
    frame_indices: np.ndarray
    timestamps_unix: np.ndarray
    r_traj_px: np.ndarray
    ev_samples: np.ndarray
    valid_mask: np.ndarray
    in_fov_mask: np.ndarray
    n_valid: int
    n_in_fov: int
    n_window: int
    fov_censored_inner: bool
    fov_censored_outer: bool
    score_a: float
    score_b: float
    score_c: float


def evaluate_single_trajectory(
    h_map: np.ndarray,
    val_map: np.ndarray,
    r_bins_px: np.ndarray,
    timestamps_unix: np.ndarray,
    frame_indices: np.ndarray,
    t_ref_unix: float,
    r_ref_px: float,
    v_kms: float,
    rsun_px: float,
) -> TrajectorySampleResult:
    """Evaluates continuous evidence and validity along r(t_i) = r_ref + v*(t_i - t_ref)."""
    v_px_s = float(kms_to_px_per_sec(v_kms, rsun_px))
    dt_sec = timestamps_unix - float(t_ref_unix)
    r_traj = float(r_ref_px) + v_px_s * dt_sec

    r_min = float(r_bins_px[0])
    r_max = float(r_bins_px[-1])
    in_fov = (r_traj >= r_min) & (r_traj <= r_max)
    fov_inner = bool(np.any(r_traj < r_min))
    fov_outer = bool(np.any(r_traj > r_max))

    n_win = len(frame_indices)
    ev_samples = np.full(n_win, np.nan, dtype=np.float32)
    valid_mask = np.zeros(n_win, dtype=bool)

    for k, f_idx in enumerate(frame_indices):
        if not in_fov[k]:
            continue
        rk = float(r_traj[k])
        val_interp = float(np.interp(rk, r_bins_px, val_map[f_idx].astype(np.float32)))
        if val_interp >= 0.5:
            ev_interp = float(np.interp(rk, r_bins_px, h_map[f_idx]))
            ev_samples[k] = ev_interp
            valid_mask[k] = True

    n_valid = int(np.sum(valid_mask))
    if n_valid > 0:
        s_a = float(np.sum(ev_samples[valid_mask]))
        s_b = s_a / float(n_valid)
        s_c = s_a / float(np.sqrt(n_valid))
    else:
        s_a = 0.0
        s_b = 0.0
        s_c = 0.0

    return TrajectorySampleResult(
        v_kms=float(v_kms),
        r_ref_px=float(r_ref_px),
        t_ref_unix=float(t_ref_unix),
        frame_indices=np.asarray(frame_indices, dtype=np.int32),
        timestamps_unix=np.asarray(timestamps_unix, dtype=np.float64),
        r_traj_px=r_traj.astype(np.float32),
        ev_samples=ev_samples,
        valid_mask=valid_mask,
        in_fov_mask=in_fov,
        n_valid=n_valid,
        n_in_fov=int(np.sum(in_fov)),
        n_window=n_win,
        fov_censored_inner=fov_inner,
        fov_censored_outer=fov_outer,
        score_a=s_a,
        score_b=s_b,
        score_c=s_c,
    )


def compute_velocity_rref_score_maps(
    h_map: np.ndarray,
    val_map: np.ndarray,
    r_bins_px: np.ndarray,
    timestamps_unix: np.ndarray,
    window_indices: np.ndarray,
    t_ref_unix: float,
    v_grid_kms: np.ndarray,
    r_ref_grid_px: np.ndarray,
    rsun_px: float,
) -> Dict[str, np.ndarray]:
    """Vectorized computation of ST1-A, ST1-B, ST1-C score maps over (v, r_ref).

    Args:
        h_map: (n_times, n_r) evidence array for a fixed PA.
        val_map: (n_times, n_r) boolean validity array for a fixed PA.
        r_bins_px: (n_r,) uniformly spaced radial bin coordinates.
        timestamps_unix: (n_times,) UTC unix timestamps in seconds.
        window_indices: (M,) frame indices belonging to the current finite temporal window.
        t_ref_unix: Reference UTC timestamp for r_ref.
        v_grid_kms: (V,) candidate velocities in km/s.
        r_ref_grid_px: (R_ref,) candidate reference radii in px.
        rsun_px: Solar radius in pixels.

    Returns:
        Dict with keys 'score_a', 'score_b', 'score_c', 'n_valid', each of shape (V, R_ref).
    """
    n_r = len(r_bins_px)
    r0 = float(r_bins_px[0])
    r1 = float(r_bins_px[-1])
    dr = (r1 - r0) / float(n_r - 1)

    h_win = h_map[window_indices].astype(np.float32)  # (M, n_r)
    v_win = val_map[window_indices].astype(np.float32)  # (M, n_r)
    dt_sec = (timestamps_unix[window_indices] - float(t_ref_unix)).astype(np.float64)  # (M,)

    v_px_s = kms_to_px_per_sec(v_grid_kms.astype(np.float64), rsun_px)  # (V,)

    # Trajectory coordinates: shape (V, R_ref, M)
    r_traj = (
        r_ref_grid_px[None, :, None].astype(np.float64)
        + v_px_s[:, None, None] * dt_sec[None, None, :]
    )

    in_fov = (r_traj >= r0) & (r_traj <= r1)
    idx_f = (r_traj - r0) / dr
    i0 = np.clip(np.floor(idx_f).astype(np.int32), 0, n_r - 2)
    w = np.clip((idx_f - i0).astype(np.float32), 0.0, 1.0)

    m_idx = np.arange(len(window_indices), dtype=np.int32)[None, None, :]

    ev_interp = (1.0 - w) * h_win[m_idx, i0] + w * h_win[m_idx, i0 + 1]
    val_interp = ((1.0 - w) * v_win[m_idx, i0] + w * v_win[m_idx, i0 + 1]) >= 0.5

    valid = in_fov & val_interp
    ev_valid = np.where(valid, ev_interp, 0.0)

    sum_e = np.sum(ev_valid, axis=2, dtype=np.float64)
    n_valid = np.sum(valid, axis=2, dtype=np.int32)

    score_a = sum_e.astype(np.float32)
    score_b = np.where(n_valid > 0, sum_e / np.maximum(n_valid, 1), 0.0).astype(np.float32)
    score_c = np.where(n_valid > 0, sum_e / np.sqrt(np.maximum(n_valid, 1)), 0.0).astype(np.float32)

    return {
        "score_a": score_a,
        "score_b": score_b,
        "score_c": score_c,
        "n_valid": n_valid,
    }


def compute_velocity_aligned_map(
    h_map: np.ndarray,
    val_map: np.ndarray,
    r_bins_px: np.ndarray,
    timestamps_unix: np.ndarray,
    t_ref_unix: float,
    v_kms: float,
    rsun_px: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Computes the radially aligned evidence map E(t_i, r_aligned) for a candidate velocity.

    Evaluates r(t_i) = r_aligned + v * (t_i - t_ref) for every r_aligned in r_bins_px.
    An outward ridge moving at velocity v_kms aligns into a horizontal band at r_aligned = r_ref.
    """
    v_px_s = float(kms_to_px_per_sec(v_kms, rsun_px))
    n_t, n_r = h_map.shape
    aligned_ev = np.full((n_t, n_r), np.nan, dtype=np.float32)
    aligned_val = np.zeros((n_t, n_r), dtype=bool)

    r0 = float(r_bins_px[0])
    r1 = float(r_bins_px[-1])

    for i in range(n_t):
        dt = float(timestamps_unix[i] - t_ref_unix)
        r_src = r_bins_px + v_px_s * dt
        in_fov = (r_src >= r0) & (r_src <= r1)
        if not np.any(in_fov):
            continue
        val_i = np.interp(r_src[in_fov], r_bins_px, val_map[i].astype(np.float32)) >= 0.5
        ev_i = np.interp(r_src[in_fov], r_bins_px, h_map[i])
        idx_in = np.where(in_fov)[0]
        aligned_val[i, idx_in] = val_i
        aligned_ev[i, idx_in[val_i]] = ev_i[val_i]

    return aligned_ev, aligned_val


@dataclass
class LocalTemporalSupport:
    """Extracted contiguous temporal support metrics along a candidate trajectory."""
    active_n_obs: int
    active_start_idx: Optional[int]
    active_end_idx: Optional[int]
    active_start_unix: Optional[float]
    active_end_unix: Optional[float]
    active_duration_hr: float
    continuity_fraction: float
    peak_sample_ev: float
    mean_active_ev: float


def extract_local_temporal_support(
    ev_samples: np.ndarray,
    valid_mask: np.ndarray,
    timestamps_unix: np.ndarray,
    support_floor: float = 0.5,
) -> LocalTemporalSupport:
    """Extracts the longest contiguous active run of evidence >= support_floor along valid samples.

    Distinguishes true continuous ridges from 1-2 frame bright intersections.
    Allows single-frame interior dips if both adjacent valid frames exceed support_floor.
    """
    valid_idx = np.where(valid_mask)[0]
    if len(valid_idx) == 0:
        return LocalTemporalSupport(0, None, None, None, None, 0.0, 0.0, 0.0, 0.0)

    ev_v = ev_samples[valid_idx]
    above = ev_v >= support_floor

    # Bridge 1-frame interior dip
    if len(above) >= 3:
        bridged = above.copy()
        for k in range(1, len(above) - 1):
            if not above[k] and above[k - 1] and above[k + 1]:
                bridged[k] = True
        above = bridged

    best_len = 0
    best_span = (0, 0)
    cur_start = None
    for k, flag in enumerate(above):
        if flag and cur_start is None:
            cur_start = k
        elif not flag and cur_start is not None:
            if (k - cur_start) > best_len:
                best_len = k - cur_start
                best_span = (cur_start, k)
            cur_start = None
    if cur_start is not None and (len(above) - cur_start) > best_len:
        best_len = len(above) - cur_start
        best_span = (cur_start, len(above))

    if best_len == 0:
        return LocalTemporalSupport(
            active_n_obs=0,
            active_start_idx=None,
            active_end_idx=None,
            active_start_unix=None,
            active_end_unix=None,
            active_duration_hr=0.0,
            continuity_fraction=0.0,
            peak_sample_ev=float(np.max(ev_v)),
            mean_active_ev=0.0,
        )

    s_k, e_k = best_span
    orig_start = int(valid_idx[s_k])
    orig_end = int(valid_idx[e_k - 1])
    t_s = float(timestamps_unix[orig_start])
    t_e = float(timestamps_unix[orig_end])
    dur_hr = (t_e - t_s) / 3600.0
    cont_frac = float(best_len) / float(len(valid_idx))
    mean_act = float(np.mean(ev_v[s_k:e_k]))

    return LocalTemporalSupport(
        active_n_obs=best_len,
        active_start_idx=orig_start,
        active_end_idx=orig_end,
        active_start_unix=t_s,
        active_end_unix=t_e,
        active_duration_hr=dur_hr,
        continuity_fraction=cont_frac,
        peak_sample_ev=float(np.max(ev_v)),
        mean_active_ev=mean_act,
    )


def extract_parameter_space_peaks(
    score_map: np.ndarray,
    n_valid_map: np.ndarray,
    v_grid_kms: np.ndarray,
    r_ref_grid_px: np.ndarray,
    min_n_valid: int = 3,
    neighborhood_v_bins: int = 3,
    neighborhood_r_bins: int = 3,
    nms_v_sep_kms: float = 80.0,
    nms_r_sep_px: float = 10.0,
    top_k: int = 12,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Extracts 2D local maxima in (v, r_ref) parameter space.

    Preserves both raw unsuppressed local maxima and NMS-filtered distinct ridge hypotheses.
    Does not apply a final CME acceptance threshold.
    """
    masked_score = np.where(n_valid_map >= min_n_valid, score_map, -1.0)
    local_max = maximum_filter(
        masked_score, size=(neighborhood_v_bins, neighborhood_r_bins), mode="constant", cval=-1.0
    )
    is_peak = (masked_score == local_max) & (masked_score > 1e-6) & (n_valid_map >= min_n_valid)

    v_idxs, r_idxs = np.where(is_peak)
    raw_peaks: List[Dict[str, Any]] = []
    for vi, ri in zip(v_idxs, r_idxs):
        raw_peaks.append({
            "v_idx": int(vi),
            "r_idx": int(ri),
            "v_kms": float(v_grid_kms[vi]),
            "r_ref_px": float(r_ref_grid_px[ri]),
            "score": float(score_map[vi, ri]),
            "n_valid": int(n_valid_map[vi, ri]),
        })

    raw_peaks.sort(key=lambda d: d["score"], reverse=True)

    # Greedy NMS preserving distinct trajectories (multiple per PA allowed)
    nms_peaks: List[Dict[str, Any]] = []
    for cand in raw_peaks:
        suppressed = False
        for kept in nms_peaks:
            if (
                abs(cand["v_kms"] - kept["v_kms"]) < nms_v_sep_kms
                and abs(cand["r_ref_px"] - kept["r_ref_px"]) < nms_r_sep_px
            ):
                suppressed = True
                break
        if not suppressed:
            nms_peaks.append(cand)
            if len(nms_peaks) >= top_k:
                break

    return raw_peaks, nms_peaks
