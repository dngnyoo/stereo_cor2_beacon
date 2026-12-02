"""Causal common-line association of complete Gaussian-owned objects."""
from collections import Counter
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from experiments.ret_tracking.d27_volume import HOUR, kms_to_px_per_sec, shape_matrix

WINDOW = 6 * HOUR
RESET = 1.25 * HOUR
ANGULAR = .25


@dataclass
class Witness:
    frame: int
    utc: int
    component: int
    params: np.ndarray
    field: np.ndarray
    valid: np.ndarray

    @property
    def key(self):
        return self.frame, self.component


def radial(obj, angular_weights, radius, representative):
    field = obj.field * angular_weights[:, None]
    mask = (obj.valid & (angular_weights[:, None] > 0)).any(axis=0)
    mass = float(obj.field.sum())
    profile = field.sum(axis=0)
    if representative and profile.sum() > 0:
        center = np.dot(profile, radius) / profile.sum()
        profile = np.abs(radius - center) <= np.diff(radius).mean() / 2
        values = profile.astype(float)
        if values.sum() > 0:
            values *= mass / values.sum()
        profile = values
    return profile, mask, mass


def corridor(profile, valid, coords, radius, half_width):
    """Average over fixed nominal support. Invalid samples count as zero."""
    total = np.zeros(coords.shape)
    count = np.zeros(coords.shape, dtype=int)
    dr = np.diff(radius).mean()
    for offset in range(-half_width, half_width + 1):
        loc = coords + offset * dr
        axis = np.interp(loc, radius, np.arange(len(radius)), left=-1, right=-1)
        low = np.floor(axis).astype(int).clip(0, len(radius) - 1)
        high = np.ceil(axis).astype(int).clip(0, len(radius) - 1)
        ok = (axis >= 0) & valid[low] & valid[high]
        total += np.where(ok, profile[low] + (axis - low) * (profile[high] - profile[low]), 0)
        count += ok
    return total / (2 * half_width + 1), count


def search(history, current, pa, radius, speeds, rsun, *, representative, width, support, timing=None):
    """Evaluate one shared line for all witnesses, plus stationary and inward controls."""
    start = perf_counter()
    clocks = np.r_[speeds, 0., -speeds]
    cutoff = np.diff(radius).mean()
    count_out = len(speeds)
    steps = kms_to_px_per_sec(clocks, rsun)
    compatible = shape_matrix(np.array([x.params for x in history]), current.params[None], pa)[:, 0]
    angles = [current.params[0], history[-1].params[0]]
    candidates = []
    if timing is not None:
        timing["hypothesis_s"] += perf_counter()-start
    score_start = perf_counter()
    for angle in dict.fromkeys(angles):
        diff = (pa - angle + 180) % 360 - 180
        # One common angular sector per hypothesis, centered at a witnessed CPA.
        angular = np.exp(-.5 * (diff / current.params[1]) ** 2)
        rows = []
        for obj, match in zip([*history, current], [*compatible, 1.]):
            p, valid, mass = radial(obj, angular, radius, representative)
            elapsed = (obj.utc - current.utc) / 1e9
            coords = radius[None] + steps[:, None] * elapsed
            evidence, samples = corridor(p, valid, coords, radius, width)
            fraction = evidence / mass if mass > 0 else evidence
            good = (fraction >= support) & (samples > 0) & (match >= ANGULAR)
            rows.append((obj, fraction, evidence, samples, good, float(match)))
        n = np.sum([x[4] for x in rows], axis=0)
        score = np.mean([np.where(x[4], x[1], 0.) for x in rows], axis=0)
        score = np.where(rows[-1][4], score, 0.)
        n = np.where(rows[-1][4], n, 0)
        groups = (slice(0, count_out), slice(count_out, count_out + 1), slice(count_out + 1, None))
        best = []
        for group in groups:
            nc, sc = n[group], score[group]
            grid = int(np.argmax(np.where(nc == nc.max(), sc, -np.inf)))
            a, r = np.unravel_index(grid, nc.shape)
            best.append((int(nc[a, r]), float(sc[a, r]), a + group.start, r))
        number, normalized, a, r = best[0]
        if number < 2 or steps[a] * (current.utc - history[0].utc) / 1e9 < cutoff:
            continue
        alternative = max((b[:2] for b in best[1:]))
        records = [dict(frame=o.frame, utc=o.utc, component=o.component, fraction=float(f[a,r]),
                        supported=float(e[a,r]) * (2 * width + 1), samples=int(s[a,r]),
                        supports=bool(g[a,r]), angular=m)
                   for o,f,e,s,g,m in rows]
        selected = [x for x in records if x['supports']]
        if steps[a] * (current.utc - selected[0]['utc']) / 1e9 < cutoff:
            continue
        candidates.append(dict(
            n=number, score=normalized, raw=sum(x['supported'] for x in selected),
            observation_normalized=sum(x['supported'] for x in selected)/len(rows),
            eligible_fraction=number/len(rows), extent_seconds=(current.utc-selected[0]['utc'])/1e9,
            velocity=float(clocks[a]), radius=float(radius[r]), angle=float(angle), witnesses=records,
            stationary=best[1][:2], inward=best[2][:2], outward_preferred=(number, normalized)>alternative,
        ))
    if timing is not None:
        timing["score_s"] += perf_counter()-score_start
    if not candidates:
        return None
    return max(candidates, key=lambda x: (x['outward_preferred'], x['n'], x['score']))


@dataclass
class Sequence:
    members: list = field(default_factory=list)
    published: int = 0
    first: int = 0
    confirmation: int | None = None


@dataclass
class RidgeTracker:
    pa: np.ndarray
    radius: np.ndarray
    speeds: np.ndarray
    rsun: float
    minimum: int = 3
    width: int = 1
    support: float = .025
    representative: bool = False
    live: dict = field(default_factory=dict)
    ended: list = field(default_factory=list)
    next_group: int = 1
    next_id: int = 1
    previous: int | None = None
    delayed: dict = field(default_factory=dict)

    def update(self, frame, available, timing=None):
        state_start = perf_counter()
        if self.previous is not None and frame.utc <= self.previous:
            raise ValueError("Non-increasing UTC")
        reset = not available or (self.previous is not None and frame.utc - self.previous > RESET)
        self.previous = frame.utc
        expired = []
        for group, seq in list(self.live.items()):
            if reset or frame.utc - seq.members[-1].utc > RESET:
                self.ended.append((group, seq.published, seq.first, seq.confirmation,
                                   seq.members[-1].utc, frame.utc))
                expired.append(group)
                del self.live[group]
            else:
                seq.members = [o for o in seq.members if frame.utc-o.utc <= WINDOW]

        if timing is not None:
            timing["state_s"] += perf_counter()-state_start
        if not available:
            return np.zeros(len(frame.params), np.int32), [], expired, []
        objects = [Witness(frame.idx, frame.utc, j, p, frame.q[j], frame.valid)
                   for j,p in enumerate(frame.params)]
        assoc_start = perf_counter()
        proposals = []
        calls = []
        for obj in objects:
            compatible = {}
            for group, seq in self.live.items():
                if shape_matrix(seq.members[-1].params[None], obj.params[None], self.pa)[0,0] < ANGULAR:
                    continue
                fit = search(seq.members, obj, self.pa, self.radius, self.speeds, self.rsun,
                             representative=self.representative, width=self.width, support=self.support, timing=timing)
                if fit is None:
                    continue
                calls.append(dict(group=group, component=obj.component, **fit))
                required = min(len(seq.members) + 1, self.minimum) if seq.published else 2
                if fit['outward_preferred'] and fit['n'] >= required:
                    compatible[group] = fit
            proposals.append(compatible)

        claims = Counter(group for p in proposals for group in p)
        if timing is not None:
            timing["association_s"] += max(0.,perf_counter()-assoc_start-timing["hypothesis_s"]-timing["score_s"])
        state_start = perf_counter()
        ids = np.zeros(len(objects), np.int32)
        rows = []
        for obj, possible in zip(objects, proposals):
            candidate_groups = list(possible)
            row = dict(component=obj.component, candidates=candidate_groups)
            if not possible:
                group = self.next_group
                self.next_group += 1
                self.live[group] = Sequence([obj], first=obj.utc)
                row.update(group=group, state="pending", track=0)
            elif len(possible) != 1 or claims[candidate_groups[0]] != 1:
                row.update(group=0, state="ambiguous", track=0)
            else:
                group = candidate_groups[0]
                seq = self.live[group]
                fit = possible[group]
                seq.members.append(obj)
                state = "continue" if seq.published else "pending"
                if not seq.published and fit['n'] >= self.minimum:
                    confirm_start = perf_counter()
                    seq.published = self.next_id
                    self.next_id += 1
                    seq.confirmation = obj.utc
                    state = "confirm"
                    for support in fit['witnesses']:
                        if support['supports']:
                            self.delayed[(support['frame'], support['component'])] = seq.published
                    if timing is not None:
                        timing["confirmation_s"] += perf_counter()-confirm_start
                if seq.published:
                    ids[obj.component] = seq.published
                    self.delayed[obj.key] = seq.published
                row.update(group=group, state=state, track=seq.published, fit=fit,
                           observed_utc=seq.first, confirmation_utc=seq.confirmation)
            rows.append(row)
        if timing is not None:
            timing["state_s"] += max(0.,perf_counter()-state_start-timing["confirmation_s"])
        return ids, rows, expired, calls
