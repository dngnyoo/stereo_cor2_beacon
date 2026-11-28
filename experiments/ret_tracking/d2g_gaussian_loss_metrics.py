#!/usr/bin/env python3
"""RET-D2-G: Common-Domain Loss Metrics, Decomposition & Residual Diagnostics."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from experiments.ret_tracking.d2_continuous_localization import circular_pa_diff_deg


def build_common_domain_mask(
    pa_peaks: List[float],
    r_peaks: List[float],
    r_bins_px: np.ndarray,
    valid_mask_pa_r: np.ndarray,
    margin_pa_deg: float = 25.0,
    margin_r_px: float = 16.0,
) -> np.ndarray:
    """Builds a common (360, n_r) boolean evaluation mask Omega containing all peaks,
    their intervening valley, and surrounding valid background, excluding invalid pixels.

    Handles circular PA wraparound around 0/360 deg.
    """
    n_pa, n_r = valid_mask_pa_r.shape
    pa_all = np.arange(n_pa, dtype=np.float64)

    # Circular span covering all pa_peaks around their circular mean
    rad = np.radians(pa_peaks)
    cpa_ref = float(np.degrees(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))) % 360.0)
    d_peaks = [float(circular_pa_diff_deg(p, cpa_ref)) for p in pa_peaks]
    d_lo = min(d_peaks) - float(margin_pa_deg)
    d_hi = max(d_peaks) + float(margin_pa_deg)
    d_grid = circular_pa_diff_deg(pa_all, cpa_ref)
    if (d_hi - d_lo) >= 360.0:
        pa_in = np.ones(n_pa, dtype=bool)
    else:
        pa_in = (d_grid >= d_lo) & (d_grid <= d_hi)

    r_lo = max(float(r_bins_px[0]), min(r_peaks) - float(margin_r_px))
    r_hi = min(float(r_bins_px[-1]), max(r_peaks) + float(margin_r_px))
    r_in = (r_bins_px >= r_lo) & (r_bins_px <= r_hi)

    omega = pa_in[:, None] & r_in[None, :] & valid_mask_pa_r.astype(bool)
    return omega


def compute_reconstruction_losses(
    observed: np.ndarray,
    predicted: np.ndarray,
    omega_mask: np.ndarray,
) -> Dict[str, float]:
    """Computes squared reconstruction loss decomposed into L_under + L_over and L_norm."""
    obs = observed[omega_mask].astype(np.float64)
    pred = predicted[omega_mask].astype(np.float64)
    if len(obs) == 0:
        return {
            "l_total": np.nan, "l_under": np.nan, "l_over": np.nan,
            "l_norm": np.nan, "energy": 0.0, "n_pixels": 0,
        }
    res = obs - pred
    l_under = float(np.sum(np.maximum(res, 0.0) ** 2))
    l_over = float(np.sum(np.maximum(-res, 0.0) ** 2))
    l_total = l_under + l_over
    energy = float(np.sum(obs ** 2))
    l_norm = (l_total / energy) if energy > 1e-12 else (0.0 if l_total <= 1e-12 else np.inf)
    return {
        "l_total": l_total,
        "l_under": l_under,
        "l_over": l_over,
        "l_norm": l_norm,
        "energy": energy,
        "n_pixels": int(len(obs)),
    }


def compute_loss_a_independent(
    observed: np.ndarray,
    indiv_models: List[np.ndarray],
    merged_model: np.ndarray,
    omega_mask: np.ndarray,
) -> Dict[str, Any]:
    """Loss A: Independent whole-region Gaussian loss comparison.

    L_ind = mean_k L_k, delta_L_ind = L_ind - L_merged.
    Also reports min, max, sum of individual losses.
    """
    indiv_losses = [compute_reconstruction_losses(observed, m, omega_mask) for m in indiv_models]
    l_vals = [d["l_total"] for d in indiv_losses]
    l_ind = float(np.mean(l_vals))
    l_min = float(np.min(l_vals))
    l_max = float(np.max(l_vals))
    l_sum = float(np.sum(l_vals))

    merged_loss = compute_reconstruction_losses(observed, merged_model, omega_mask)
    delta_l_ind = l_ind - merged_loss["l_total"]
    return {
        "indiv_losses": indiv_losses,
        "l_ind": l_ind,
        "l_min": l_min,
        "l_max": l_max,
        "l_sum": l_sum,
        "l_merged": merged_loss["l_total"],
        "l_merged_under": merged_loss["l_under"],
        "l_merged_over": merged_loss["l_over"],
        "l_merged_norm": merged_loss["l_norm"],
        "delta_l_ind": delta_l_ind,
        "delta_l_norm": (delta_l_ind / merged_loss["energy"]) if merged_loss["energy"] > 1e-12 else 0.0,
    }


def compute_residual_maps(
    observed: np.ndarray,
    predicted: np.ndarray,
    omega_mask: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Returns signed, positive, negative, and squared residual maps masked outside Omega."""
    res = np.where(omega_mask, observed - predicted, np.nan).astype(np.float32)
    return {
        "signed": res,
        "positive": np.where(omega_mask, np.maximum(observed - predicted, 0.0), np.nan).astype(np.float32),
        "negative": np.where(omega_mask, np.maximum(predicted - observed, 0.0), np.nan).astype(np.float32),
        "squared": np.where(omega_mask, (observed - predicted) ** 2, np.nan).astype(np.float32),
    }
