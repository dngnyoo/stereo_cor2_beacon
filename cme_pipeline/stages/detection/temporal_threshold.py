"""Optional causal temporal threshold methods for detection experiments.

Default production behavior remains ``median_mad``:
    T24 = median(history) + k * 1.4826 * MAD(history)

Experimental ``percentile`` option:
    T24 = quantile(history, q)

Does NOT modify production detection.py defaults or silently substitute zero thresholds.
"""
from __future__ import annotations

import numpy as np

THRESHOLD_METHODS = ("median_mad", "percentile")


def compute_temporal_threshold(
    history_values: np.ndarray,
    *,
    method: str = "median_mad",
    mad_multiplier: float = 3.0,
    quantile_q: float = 0.95,
) -> float:
    """Compute causal T24 threshold from pooled finite historical scores.

    Returns ``nan`` if there are no finite historical samples.
    """
    if method not in THRESHOLD_METHODS:
        raise ValueError(f"Unsupported threshold_method: {method!r}")
    vals = np.asarray(history_values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return float("nan")

    if method == "median_mad":
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        return med + float(mad_multiplier) * 1.4826 * mad

    if not (0.0 < quantile_q < 1.0):
        raise ValueError(f"quantile_q must be in (0, 1), got {quantile_q}")
    return float(np.quantile(vals, quantile_q))
