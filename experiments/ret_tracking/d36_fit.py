"""Greedy residual fitting with frozen components and native circular masks."""
import numpy as np
from scipy.optimize import minimize

from experiments.ret_tracking.d26_angular import OPTIMIZER_OPTIONS, WIDTH, TOL, profiles
from experiments.ret_tracking.d29_gaussian import audit

ALPHAS = (.01, .005, .003, .001, 0.)
METHODS = dict(E1=("none", .01), E2=("sigma", .01),
               **{f"E{i}": ("background", a) for i, a in enumerate(ALPHAS, 3)})


def distance(pa, center):
    return (pa - center + 180) % 360 - 180


def support(p, b, pa, rule, cap=False, fallback=False):
    x = abs(distance(pa, p[0]))
    if rule == "none":
        return np.zeros(len(pa), dtype=bool)
    if rule == "sigma":
        return x <= p[1]
    result = profiles(np.asarray([p]), pa)[0] > b
    if cap:
        result &= x <= 2 * p[1]
    if fallback and not result.any():
        result = x <= p[1]
    return result


def seeds(residual, available):
    r = np.where(available, residual, -np.inf)
    left = np.roll(r, 1)
    right = np.roll(r, -1)
    peaks = np.flatnonzero((r > 0) & (r >= left) & (r >= right) & (r > left))
    if not len(peaks) and r.max() > 0:
        peaks = np.array([r.argmax()])
    return sorted(peaks, key=lambda i: (-r[i], i))


def center_bounds(pa, available, i):
    if available.all():
        return (None, None)
    n = len(pa)
    left = right = 0
    while available[(i-left-1) % n]:
        left += 1
    while available[(i+right+1) % n]:
        right += 1
    step = 360 / n
    return pa[i] - left * step, pa[i] + right * step


def sequential(obs, pa, rule, alpha, cut=100, *, policy="B0", cap=False,
               fallback=False, reject_empty=False, reciprocal=False, disjoint=False,
               first=False, reverse_first=False, trace=False):
    valid = np.isfinite(obs)
    scale = float(np.max(obs[valid], initial=0)) or 1.
    y = np.where(valid, obs / scale, 0.)
    energy = float(y @ y) or 1.
    p = np.empty((0, 3))
    masks = []
    b = float(y[valid].mean()) if valid.any() else 0.
    current = float(np.sum((y[valid] - b)**2)/energy)
    logs = []
    history = []
    masses = []
    stop = "K8"
    for k in range(8):
        available = valid & ~np.any(masks, axis=0) if masks else valid.copy()
        base = y - profiles(p, pa).sum(axis=0)
        residual = base - b
        starts = seeds(residual, available)
        if trace:
            history.append(dict(k=k, background=b*scale, available=available.tolist(),
                                residual=(residual*scale).tolist(), parameters=(p*[1,1,scale]).tolist()))
        if not starts:
            stop = "positive_residual_exhausted" if available.any() else "domain_exhausted"
            break
        if reverse_first and k == 0:
            starts.reverse()
        best = None
        for rank, i in enumerate(starts):
            reprofile = k == 0 or policy != "B0"

            def objective(z, full=False):
                x = distance(pa, z[0])
                unit = np.exp(-.5 * (x/z[1])**2)
                e = base - z[2]*unit
                bg = max(0., float(e[valid].mean())) if reprofile else b
                e -= bg
                mask = valid if full else available
                if full:
                    return float(e[mask] @ e[mask]/energy), bg
                jac = np.array([z[2]*unit*x/z[1]**2, z[2]*unit*x*x/z[1]**3, unit])
                if reprofile and bg > 0:
                    jac -= jac[:,valid].mean(axis=1, keepdims=True)
                return float(e[mask] @ e[mask]/energy), -2*(jac[:,mask] @ e[mask])/energy

            init = np.array([pa[i], 22., residual[i]])
            result = minimize(objective, init, jac=True, method="L-BFGS-B",
                              bounds=[center_bounds(pa, available, i), WIDTH, (0., None)],
                              options=OPTIMIZER_OPTIONS)
            z = result.x.copy() if result.fun < objective(init)[0] else init
            z[0] %= 360
            r, bg = objective(z, full=True)
            new = np.vstack((p, z))
            native = new * [1, 1, scale]
            mass = audit(native, bg*scale, obs, pa)[3]
            zone = support(z, bg, pa, rule, cap, fallback)
            nearest = np.argmin(abs(distance(pa, z[0])))
            centers = [np.argmin(abs(distance(pa, q[0]))) for q in p]
            reason = ""
            if not available[nearest]:
                reason = "excluded_center"
            elif (mass < cut).any() or z[2] <= 0:
                reason = "mass"
            elif reject_empty and not zone.any():
                reason = "empty_support"
            elif reciprocal and zone[centers].any():
                reason = "reciprocal_center"
            elif disjoint and any((zone & m).any() for m in masks):
                reason = "support_overlap"
            elif current - r <= alpha + TOL:
                reason = "objective"
            row = dict(k=k+1, rank=rank, seed=int(i), center=float(z[0]),
                       sigma=float(z[1]), amplitude=float(z[2]*scale), background=bg*scale,
                       r=r, gain=current-r, masked=float(objective(z)[0]), mass=mass.tolist(),
                       bins=int(zone.sum()), optimizer=int(result.status), rejection=reason)
            if trace:
                logs.append(row)
            if not reason and (best is None or r < best[0]-TOL):
                best = (r, bg, new, mass, zone, row)
                if first:
                    break
        if best is None:
            stop = "no_admissible_improvement"
            break
        current, b, p, masses, zone, winner = best
        winner["selected"] = True
        masks.append(zone)
        if policy == "B1/M1":
            masks = [support(q,b,pa,rule,cap,fallback) for q in p]
    return dict(k=len(p), p=(p*[1,1,scale]).tolist(), b=b*scale, r=current,
                j=current+alpha*len(p), mass=list(masses), stop=stop, history=history,
                attempts=logs, masks=[m.tolist() for m in masks] if trace else [])
