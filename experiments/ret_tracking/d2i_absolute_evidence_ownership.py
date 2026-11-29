"""Conservative evidence allocation and D2-H joint fits for existing D2 seeds."""

import numpy as np

from experiments.ret_tracking.d2g_gaussian_loss_metrics import build_common_domain_mask
from experiments.ret_tracking.d2h_curved_gaussian import fit_gaussians, gaussian


def allocate(observed, models, valid, *, normalized=False):
    """Allocate finite valid evidence, returning component maps and residual."""
    observed = np.where(valid, observed, 0).astype(float)
    models = np.where(valid, models, 0).astype(float)
    total = models.sum(axis=0)
    # Match the existing D2 denominator floor in the normalized control.
    supported = total > (1e-12 if normalized else 0)
    share = np.divide(models, total, out=np.zeros_like(models), where=supported)
    explained = np.where(supported, observed if normalized else np.minimum(observed, total), 0)
    assigned = share * explained
    return assigned, observed - explained


def fit_components(observed, valid, radius, candidates):
    """Jointly fit connected sets of overlapping 25°/16 px seed ROIs."""
    seeds = [(c.peak_pa, c.peak_r_px) for c in candidates]
    rois = [build_common_domain_mask([pa], [r], radius, valid) for pa, r in seeds]
    params = np.zeros((len(seeds), 7))
    maps = np.zeros((len(seeds), *observed.shape))
    union = np.zeros_like(valid)
    diagnostics = []
    pending = set(range(len(seeds)))
    pa = np.arange(observed.shape[0])[:, None]
    while pending:
        first = min(pending)
        group = [first]
        pending.remove(first)
        domain = rois[first].copy()
        while neighbors := [i for i in sorted(pending) if np.any(rois[i] & domain)]:
            for i in neighbors:
                domain |= rois[i]
            pending.difference_update(neighbors)
            group.extend(neighbors)
        union |= domain
        fit = fit_gaussians(observed, domain, radius, [[seeds[i]] for i in group],
                            order=2, objective="add", anchor_padding=np.array([8., 4.]))
        params[group] = fit.params
        maps[group] = [gaussian(pa, radius[None, :], p) for p in fit.params]
        diagnostics.append(dict(indices=group, valid_cells=int(domain.sum()),
                                evaluations=fit.evaluations, converged=fit.converged,
                                at_bound=fit.at_bound, fit_seconds=fit.seconds))
    return maps, union, params, diagnostics
