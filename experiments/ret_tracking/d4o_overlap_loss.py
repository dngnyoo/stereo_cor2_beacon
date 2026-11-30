"""Fixed-overlap losses for two additive-SSE reference components."""

import numpy as np


def overlap_stats(a, b, valid):
    a, b = a[valid], b[valid]
    mass = np.minimum(a, b).sum()
    denominators = (np.maximum(a, b).sum(), a.sum(), b.sum())
    jaccard, fa, fb = (mass / x if x > 0 else np.nan for x in denominators)
    return dict(overlap_mass=mass, overlap_iou=jaccard, fraction_a=fa, fraction_b=fb)


def compare_losses(p, a, b, merged, valid, weight, weight_reference_mass):
    """Use machine epsilon relative to unit-scale evaluation sums for support."""
    y, x, z, m, w = (arr[valid].astype(float) for arr in (p, a, b, merged, weight))
    ra, rb, rm = y-x, y-z, y-m
    independent = ra**2 + rb**2
    additive = (y-x-z)**2
    independent_abs = (np.abs(ra)+np.abs(rb))/2
    power = np.dot(y, y)
    weighted_power = w @ (y**2)
    weighted_mass = w @ y
    overlap = w.sum()
    eps = np.finfo(float).eps
    max_signal = max(np.max(arr, initial=0.) for arr in (y, x, z, m))
    supported_weight = overlap > eps * weight_reference_mass
    specs = [
        ("L0", additive.sum(), power, (rm**2).sum(), False, 2),
        ("L1", independent.sum(), power, (rm**2).sum(), False, 2),
        ("L2", w@independent, weighted_power, w@(rm**2), True, 2),
        ("L3", w@independent/2, weighted_power, w@(rm**2), True, 2),
        ("L4", w@additive, weighted_power, w@(rm**2), True, 2),
        ("L5", w@independent_abs, weighted_mass, w@np.abs(rm), True, 1),
    ]
    results = []
    for name, separate, denominator, combined, weighted, exponent in specs:
        measure = overlap if weighted else len(y)
        supported = (not weighted or supported_weight) and denominator > eps*measure*max_signal**exponent
        delta = separate-combined
        tolerance = eps*max(denominator, separate, combined)
        preference = ("unsupported" if not supported else
                      "tie" if abs(delta)<=tolerance else "merge" if delta>0 else "separate")
        results.append(dict(loss=name,separate=separate,merged=combined,delta=delta,denominator=denominator,
                            normalized_separate=separate/denominator if supported else np.nan,
                            normalized_merged=combined/denominator if supported else np.nan,
                            normalized_delta=delta/denominator if supported else np.nan,
                            separate_per_overlap=separate/overlap if weighted and supported else np.nan,
                            merged_per_overlap=combined/overlap if weighted and supported else np.nan,
                            independent_mean_separate=separate/2 if name=="L1" else np.nan,
                            supported=supported,preference=preference))
    return results
