"""Common-domain H2 layouts, evidence-derived candidates and patch diagnostics."""

from dataclasses import replace

import numpy as np

from experiments.ret_tracking.d2_continuous_localization import circular_pa_boundaries, circular_pa_stats
from experiments.ret_tracking.d2g_gaussian_loss_metrics import build_common_domain_mask
from experiments.ret_tracking.d2h_curved_gaussian import fit_gaussians, gaussian
from experiments.ret_tracking.d2i_absolute_evidence_ownership import allocate
from experiments.ret_tracking.d2i_patch_assignment import assign, patch_scores
from experiments.ret_tracking.st1_velocity_aligned_engine import kms_to_px_per_sec


MARGINS = ((10, 8), (25, 16), (45, 28))
BASE = (25, 16)


def aggregate_components(models, n_reference):
    """All reference components enter patch competition once as their additive sum."""
    if n_reference == 0:
        return models
    return np.concatenate([models[:n_reference].sum(axis=0, keepdims=True), models[n_reference:]])


def reference_layout(reference, trailing, variant):
    if variant == "J0":
        return [[i] for i in reference]
    if variant == "J2":
        return [list(reference)]
    return [g for g in ([i for i in reference if i not in trailing],
                        [i for i in reference if i in trailing]) if g]


def fit_domains(seeds, reference, valid, radius):
    def mask(indices, margin):
        pa, r = zip(*(seeds[i] for i in indices))
        return build_common_domain_mask(pa, r, radius, valid, *margin)
    broad = mask(reference, MARGINS[-1])
    neighbors = {i: mask([i], BASE) for i in range(len(seeds)) if i not in reference}
    # Keep the same competitor list for every fit and margin.
    selected = [i for i, m in neighbors.items() if np.any(broad & m)]
    domains = {}
    for margin in MARGINS:
        domain = mask(reference, margin)
        for i in selected:
            domain |= neighbors[i]
        domains[margin] = domain
    return selected, domains


def fit_layout(obs, domain, radius, seeds, layout):
    fit = fit_gaussians(obs, domain, radius, [[seeds[i] for i in group] for group in layout],
                        order=2, objective="add", anchor_padding=np.array([8., 4.]))
    pa = np.arange(obs.shape[0])[:, None]
    maps = np.stack([gaussian(pa, radius[None, :], p) for p in fit.params])
    return fit, maps


def spectrum(evidence, obs, q, region=None):
    weight = np.divide(evidence, obs, out=np.zeros_like(evidence), where=obs > 0)
    if region is not None:
        weight *= region
    return np.einsum("ij,ijv->v", weight, q)


def velocity_mode(values, velocity):
    return float(velocity[np.argmax(values)]) if np.any(values > 0) else np.nan


def evidence_candidate(template, evidence, obs, q, radius, velocity, proj, current):
    """D2 attributes of the whole event, using observed allocated evidence."""
    total = evidence.sum()
    if total <= 0:
        return None
    pa, ri = np.unravel_index(evidence.argmax(), evidence.shape)
    pdist = evidence.sum(axis=1)
    rdist = evidence.sum(axis=0)
    cpa, concentration = circular_pa_stats(np.arange(len(pdist)), pdist)
    low, high, width = circular_pa_boundaries(pdist, cpa)
    vdist = spectrum(evidence, obs, q)
    mode = velocity_mode(vdist, velocity)
    return replace(template, peak_pa=float(pa), peak_r_px=float(radius[ri]),
                   peak_v_kms=float(proj["p_d_v"][pa, ri]),
                   cpa_deg=cpa, circular_r=concentration, pa_start_deg=low, pa_end_deg=high, width_deg=width,
                   rep_r_px=float(rdist @ radius / total), rep_v_kms=mode,
                   v_weighted_kms=float(vdist @ velocity / vdist.sum()),
                   peak_score=float(evidence[pa, ri]), integrated_score=float(total),
                   support_count=int(proj["p_d_nc"][pa, ri]), n_eff=float(proj["p_d_neff"][pa, ri]),
                   cur_ev_at_peak=float(current[pa, ri]), pa_dist=pdist, r_dist=rdist, v_dist=vdist,
                   resp_pa_r=evidence)


def patch_ownership(obs, models, valid, sampler, support, detected, ids, normalized):
    assigned, residual = allocate(obs, models, valid, normalized=normalized)
    np.testing.assert_allclose(assigned.sum(axis=0) + residual, obs, atol=1e-12)
    if not normalized:
        assert np.all(assigned <= models + 1e-12)
    rows, cols = np.where(detected)
    sampled = sampler.sample(np.concatenate([assigned, residual[None]]))
    means, count = patch_scores(sampled, support, rows, cols)
    owners, statuses, *_ = assign(means[:-1], means[-1], count, ids, not normalized)
    grid = np.zeros_like(detected, dtype=np.int32)
    grid[rows, cols] = owners
    return grid, assigned, residual, int(np.count_nonzero(statuses == "tie"))


def polar_patch_addresses(radius, sx, sy):
    theta = np.radians(np.arange(360))[:, None]
    x = sx - radius[None, :]*np.sin(theta)
    y = sy + radius[None, :]*np.cos(theta)
    # Cartesian pixel-center coordinates: P04 boundaries are 4*i-.5.
    return np.clip(((y+.5)//4).astype(int), 0, 63), np.clip(((x+.5)//4).astype(int), 0, 63)


def advect_patch_overlap(previous, current, sampler, sx, sy, speed, elapsed, rsun_px):
    """Inverse radial advection on RD pixel centers, constant PA and projected speed."""
    if not np.isfinite(speed) or elapsed <= 0:
        return np.nan
    delta = float(kms_to_px_per_sec(speed, rsun_px)) * elapsed
    radius = sampler.radius - delta
    theta = np.radians(sampler.pa)
    x = ((sx-radius*np.sin(theta)+.5)//4).astype(int)
    y = ((sy+radius*np.cos(theta)+.5)//4).astype(int)
    valid = sampler.in_fov & (radius >= sampler.radius[sampler.in_fov].min())
    valid &= (x >= 0) & (x < 64) & (y >= 0) & (y < 64)
    shifted = np.zeros_like(valid)
    shifted[valid] = previous[y[valid], x[valid]]
    now = current.repeat(4, axis=0).repeat(4, axis=1) & sampler.in_fov
    union = (shifted | now).sum()
    return (shifted & now).sum() / union if union else np.nan
