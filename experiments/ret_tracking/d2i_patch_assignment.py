"""Sample evidence on original RD pixel centers and arbitrate original patches."""

import numpy as np

from cme_pipeline.utils.geometry import circular_mean_deg, minimal_circular_enclosing_arc


class PatchSampling:
    """Circular bilinear PA/r interpolation with a shared valid RD footprint."""
    def __init__(self, shape, sx, sy, radius):
        y, x = np.indices(shape, dtype=float)
        self.pa = np.degrees(np.arctan2(sx - x, y - sy)) % 360
        self.radius = np.hypot(x - sx, y - sy)
        ri = np.interp(self.radius, radius, np.arange(len(radius)))
        p0 = self.pa.astype(int) % 360
        r0 = ri.astype(int)
        dp, dr = self.pa % 1, ri - r0
        r1 = np.minimum(r0 + 1, len(radius) - 1)
        self.pa_indices = np.stack([p0, (p0 + 1) % 360, p0, (p0 + 1) % 360])
        self.r_indices = np.stack([r0, r0, r1, r1])
        self.weights = np.stack([(1-dp)*(1-dr), dp*(1-dr), (1-dp)*dr, dp*dr])
        self.in_fov = (self.radius >= radius[0]) & (self.radius <= radius[-1])

    def support(self, valid_polar, valid_rd):
        valid_corners = valid_polar[self.pa_indices, self.r_indices]
        return self.in_fov & valid_rd & np.all(valid_corners | (self.weights == 0), axis=0)

    def sample(self, maps):
        return np.sum(maps[..., self.pa_indices, self.r_indices] * self.weights, axis=-3)


def patch_scores(cartesian, support, rows, cols):
    """Return footprint means and counts for detected row/column addresses."""
    dy, dx = np.indices((4, 4))
    y = 4 * rows[:, None] + dy.ravel()
    x = 4 * cols[:, None] + dx.ravel()
    valid = support[y, x]
    count = valid.sum(axis=1)
    sums = np.where(valid, cartesian[..., y, x], 0).sum(axis=-1)
    return np.divide(sums, count, out=np.zeros_like(sums), where=count > 0), count


def assign(scores, residual, count, track_ids, residual_aware):
    """Exact positive ties abstain. IDs >0 are observed tracks, 0 is unassigned."""
    competitor = residual if residual_aware else np.zeros_like(residual)
    stacked = np.vstack([scores, competitor, np.zeros_like(residual)])
    best = stacked.max(axis=0)
    runner = np.partition(stacked, -2, axis=0)[-2]
    index = stacked.argmax(axis=0)
    tied = (best > 0) & (best == runner) & (count > 0)
    accepted = (count > 0) & (index < len(track_ids)) & (best > runner)
    owner = np.zeros(len(count), dtype=np.int32)
    owner[accepted] = track_ids[index[accepted]]
    status = np.full(len(count), "zero_evidence", dtype=object)
    status[count == 0] = "invalid_support"
    status[(count > 0) & (index == len(track_ids)) & (best > runner)] = "residual"
    status[tied] = "tie"
    status[accepted] = "assigned"
    return owner, status, best, runner


def footprint_geometry(owner, support, sampler, tid):
    pixels = (np.repeat(np.repeat(owner, 4, axis=0), 4, axis=1) == tid) & support
    pa = sampler.pa[pixels]
    r = sampler.radius[pixels]
    if not len(pa):
        return dict(cpa_deg=np.nan, pa_start_deg=np.nan, pa_end_deg=np.nan,
                    width_deg=np.nan, leading_r_px=np.nan)
    arc = minimal_circular_enclosing_arc(pa)
    return dict(cpa_deg=circular_mean_deg(pa), pa_start_deg=arc["arc_start"],
                pa_end_deg=arc["arc_end"], width_deg=arc["arc_span"],
                leading_r_px=float(r.max()))
