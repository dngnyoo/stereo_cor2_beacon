"""Thresholded connectivity on the original positive RET lattice."""
import numpy as np
from numba import njit

from experiments.ret_tracking.direct_fuzzy import box, root

LEVELS = (.3, .5, .8)
SPATIAL = ((0, 1), (1, -1), (1, 0), (1, 1))


def eligible(p, valid, segments):
    valid = valid & np.isfinite(p) & (segments >= 0)[:, None, None]
    return valid, valid & (p > 0)


def spatial_edges(frame, active):
    for da, dr in SPATIAL:
        if dr == -1:
            source, target = slice(1, None), slice(None, -1)
        elif dr == 1:
            source, target = slice(None, -1), slice(1, None)
        else:
            source = target = slice(None)
        neighbor = np.roll(active[:, target], -da, axis=0)
        a, b = np.nonzero(active[:, source] & neighbor)
        b += source.start or 0
        c, d = (a + da) % len(frame), b + dr
        left, right = frame[a, b], frame[c, d]
        yield (a, b, c, d, np.minimum(left, right) / np.maximum(left, right))


def temporal_edges(a, b, valid_a, valid_b, steps):
    """Yield one physical shift at a time, without source or target pruning."""
    a = np.where(valid_a, a, 0)
    b = np.where(valid_b, b, 0)
    for dp in (0, -1, 1):
        rolled = np.roll(b, -dp, axis=0)
        observed = np.roll(valid_b, -dp, axis=0)
        for dr in range(min(steps, a.shape[1] - 1) + 1):
            stop = a.shape[1] - dr
            target = np.zeros_like(a)
            target[:, :stop] = rolled[:, dr:]
            common = np.zeros_like(valid_a)
            common[:, :stop] = valid_a[:, :stop] & observed[:, dr:]
            pair = common & (a > 0) & (target > 0)
            candidates = int(pair.sum())
            if not candidates:
                continue
            sums = box(np.stack((np.where(common, np.minimum(a, target), 0),
                                 np.where(common, np.maximum(a, target), 0),
                                 pair.astype(a.dtype))), 5)
            pa, r = np.nonzero(pair & (sums[2] >= 2) & (sums[1] > 0))
            weights = sums[0, pa, r] / sums[1, pa, r]
            yield candidates, (pa, r, (pa + dp) % len(a), r + dr, weights)


@njit(cache=True)
def connect(parent, size, identity, left, right, weights, level, first_current):
    merges = []
    edges = 0
    for index in range(len(left)):
        if weights[index] < level:
            continue
        edges += 1
        a, b = root(parent, left[index]), root(parent, right[index])
        if a == b:
            continue
        survivor, absorbed = min(identity[a], identity[b]), max(identity[a], identity[b])
        if absorbed < first_current:
            merges.append((survivor + 1, absorbed + 1))
        if size[a] < size[b]:
            a, b = b, a
        parent[b] = a
        size[a] += size[b]
        identity[a] = survivor
    return edges, merges


@njit(cache=True)
def labels(parent, identity, vertices):
    return np.array([identity[root(parent, i)] + 1 for i in vertices], dtype=np.int32)


def solve(p, valid, active, segments, steps, levels=LEVELS):
    index = np.full(p.shape, -1, np.int32)
    n = int(active.sum())
    index[active] = np.arange(n, dtype=np.int32)
    forests = [(np.arange(n, dtype=np.int32), np.ones(n, np.int32), np.arange(n, dtype=np.int32))
               for _ in levels]
    published = np.zeros((len(levels), *p.shape), np.int32)
    merges = [[] for _ in levels]
    counts = []
    first = 0
    for t, frame in enumerate(p):
        spatial = temporal = measured = 0
        retained = np.zeros((len(levels), 2), np.int64)

        def apply(batch, source, kind):
            a, b, c, d, w = batch
            for k, level in enumerate(levels):
                total, events = connect(*forests[k], index[source, a, b], index[t, c, d],
                                        w, w.dtype.type(level), first)
                retained[k, kind] += total
                merges[k].extend((t, survivor, absorbed, kind) for survivor, absorbed in events)

        for batch in spatial_edges(frame, active[t]):
            spatial += len(batch[-1])
            apply(batch, t, 0)
        if t and segments[t] == segments[t - 1] >= 0:
            for candidates, batch in temporal_edges(p[t - 1], frame, valid[t - 1], valid[t], steps[t]):
                temporal += candidates
                measured += len(batch[-1])
                apply(batch, t - 1, 1)
        vertices = index[t][active[t]]
        for k, (parent, _, identity) in enumerate(forests):
            published[k, t][active[t]] = labels(parent, identity, vertices)
        first += len(vertices)
        counts.append(dict(frame=t, spatial_candidates=spatial, temporal_candidates=temporal,
                           temporal_measured=measured, retained_edges=retained.tolist()))

    final = np.zeros_like(published)
    for k, (parent, _, identity) in enumerate(forests):
        final[k][active] = labels(parent, identity, np.arange(n, dtype=np.int32))
    return final, published, merges, counts
