"""Independent PA/r geometry experiment. Coordinates are degrees and RD pixels."""

from dataclasses import dataclass
from itertools import product
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares

from experiments.ret_tracking.d2_continuous_localization import circular_pa_diff_deg


def centerline(pa, params):
    x = circular_pa_diff_deg(pa, params[1])
    b, c = (*params[5:], 0.0, 0.0)[:2]
    return params[2] + b * x + c * x**2


def gaussian(pa, radius, params):
    x = circular_pa_diff_deg(pa, params[1])
    z = (radius - centerline(pa, params)) / params[4]
    return params[0] * np.exp(-0.5 * ((x / params[3])**2 + z**2))


def _value_jacobian(pa, radius, params):
    amp, mu, r0, st, sr = params[:5]
    b, c = (*params[5:], 0.0, 0.0)[:2]
    x = circular_pa_diff_deg(pa, mu)
    x2 = x**2
    dr = radius - r0 - b * x - c * x2
    z = dr / sr**2
    unit = np.exp(-0.5 * (x2 / st**2 + dr * z))
    value = amp * unit
    derivatives = [x / st**2 - z * (b + 2 * c * x), z, x2 / st**3, dr * z / sr]
    if len(params) >= 6:
        derivatives.append(z * x)
    if len(params) == 7:
        derivatives.append(z * x2)
    return value, np.column_stack([unit, *(value * term for term in derivatives)])


@dataclass
class Fit:
    params: np.ndarray
    prediction: np.ndarray
    seconds: float
    converged: bool
    evaluations: int
    starts: int
    at_bound: bool


def fit_gaussians(obs, domain, radius, groups, order, objective="add", nested=None,
                  anchor_padding=None, start_strategy="product"):
    """Fit every component simultaneously; each group contains one or more (PA,r) seeds.

    A supplied anchor padding limits centers to the group's seed rectangle plus
    the same padding in each coordinate. Otherwise centers use the common domain bounds.
    """
    if order not in (0, 1, 2) or objective not in ("add", "max"):
        raise ValueError("Invalid Gaussian order or reconstruction objective")
    t0 = perf_counter()
    n_params = 5 + order
    pa, ridx = np.where(domain)
    y = obs[domain].astype(float)
    r = radius[ridx]
    if y.size == 0 or not np.isfinite(y).all() or np.any(y < 0):
        raise ValueError("Fit domain must contain finite nonnegative evidence")
    seeds = np.asarray([seed for group in groups for seed in group])
    ref = np.degrees(np.angle(np.exp(1j * np.radians(seeds[:, 0])).mean()))
    pa = circular_pa_diff_deg(pa, ref)
    floor = np.array([pa.min(), r.min()], dtype=float)
    ceiling = np.array([pa.max(), r.max()], dtype=float)
    ceiling = np.maximum(ceiling, floor + 1e-8)
    upper_amp = max(2 * y.max(), 1e-12)
    lower, upper, options = [], [], []
    for group in groups:
        centers = np.asarray(group, dtype=float).copy()
        centers[:, 0] = circular_pa_diff_deg(centers[:, 0], ref)
        local_lo, local_hi = floor, ceiling
        if anchor_padding is not None:
            local_lo = np.minimum(np.maximum(floor, centers.min(axis=0) - anchor_padding), ceiling - 1e-8)
            local_hi = np.maximum(np.minimum(ceiling, centers.max(axis=0) + anchor_padding), local_lo + 1e-8)
        lower.extend([0, *local_lo, 1.5, 1.0, -2.0, -0.04][:n_params])
        upper.extend([upper_amp, *local_hi, 120., 60., 2.0, 0.04][:n_params])
        choices = np.unique(np.vstack([centers.mean(axis=0), centers]), axis=0)
        options.append([[y.max(), *p, 22., 14., 0., 0.][:n_params] for p in choices])
    lo, hi = np.asarray(lower), np.asarray(upper)
    k = len(groups)

    def evaluate(flat, derivative=False):
        blocks = flat.reshape(k, n_params)
        if derivative:
            results = [_value_jacobian(pa, r, block) for block in blocks]
            values = np.stack([result[0] for result in results])
            jacobians = [result[1] for result in results]
            if objective == "max":
                active = values.argmax(axis=0)
                jacobians = [jac * (active == i)[:, None] for i, jac in enumerate(jacobians)]
            return np.concatenate(jacobians, axis=1)
        values = np.stack([gaussian(pa, r, block) for block in blocks])
        return (values.sum(axis=0) if objective == "add" else values.max(axis=0)) - y

    starts = list(product(*options))
    if start_strategy == "single":
        starts = starts[:1]
    if nested is not None:
        params = np.pad(nested.params, ((0, 0), (0, 1)))
        params[:, 1] = circular_pa_diff_deg(params[:, 1], ref)
        starts.append(params)
    best = None
    nfev = 0
    # The all-zero field admits an exact, non-identifiable solution.
    if y.max() == 0:
        params = np.clip(np.ravel(starts[0]), lo, hi).reshape(k, n_params)
        params[:, 1] = (params[:, 1] + ref) % 360
        return Fit(params, np.zeros_like(obs), perf_counter() - t0, True, 0, 0, True)
    for start in starts:
        result = least_squares(evaluate, np.clip(np.ravel(start), lo, hi),
                               jac=lambda p: evaluate(p, derivative=True),
                               bounds=(lo, hi), x_scale="jac", max_nfev=250,
                               ftol=1e-8, xtol=1e-8, gtol=1e-8)
        nfev += result.nfev
        if best is None or result.cost < best.cost:
            best = result
    params = best.x.reshape(k, n_params).copy()
    params[:, 1] = (params[:, 1] + ref) % 360
    full_pa = np.arange(obs.shape[0])[:, None]
    maps = np.stack([gaussian(full_pa, radius[None, :], p) for p in params])
    prediction = maps.sum(axis=0) if objective == "add" else maps.max(axis=0)
    return Fit(params, prediction, perf_counter() - t0, bool(best.success),
               nfev, len(starts), bool(np.any(best.active_mask)))


def fit_series(obs, domain, radius, groups, **kwargs):
    fits = {}
    for order in range(3):
        previous = fits.get(f"H{order - 1}")
        fits[f"H{order}"] = fit_gaussians(obs, domain, radius, groups, order, nested=previous, **kwargs)
    return fits


def loss(obs, prediction, domain, weights=None):
    y = obs[domain]
    residual = y - prediction[domain]
    w = 1.0 if weights is None else weights[domain]
    power = float(np.sum(w * y**2))
    under = float(np.sum(w * np.maximum(residual, 0)**2))
    over = float(np.sum(w * np.minimum(residual, 0)**2))
    missing = float(np.sum(w * np.maximum(residual, 0)))
    mass = float(np.sum(w * y))
    return dict(sse=under + over, norm=(under + over) / power if power else np.nan,
                under=under, over=over, under_norm=under / power if power else np.nan,
                over_norm=over / power if power else np.nan,
                recovered_mass_fraction=1 - missing / mass if mass else np.nan,
                observed_power=power, observed_mass=mass, pixels=int(domain.sum()))


def peak_regions(obs, radius, peaks):
    """Nearest peak within a fixed 10° × 5 px ellipse; all patches are disjoint."""
    pa = np.arange(obs.shape[0])[:, None]
    distances = np.stack([(circular_pa_diff_deg(pa, p) / 10)**2 + ((radius - r) / 5)**2
                          for p, r in peaks])
    nearest = distances.argmin(axis=0)
    return [(nearest == i) & (d <= 1) for i, d in enumerate(distances)]
