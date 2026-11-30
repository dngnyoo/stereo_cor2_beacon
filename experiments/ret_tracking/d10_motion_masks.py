"""Binary radial evidence support from observed outward paths."""
import numpy as np

MODES = ("M1", "M2A1", "M2A2", "M2A4", "M2B", "M3A1", "M3B")


def confirmation(bins):
    """First observed prefix with three observations and >1 bin displacement."""
    eligible = np.flatnonzero(np.asarray(bins)[2:] - bins[0] > 1) if len(bins) >= 3 else []
    return int(eligible[0] + 2) if len(eligible) else None


def basin(y, valid, peak):
    """Descend on each side; stop at rise, zero, or contiguous valid edge."""
    bounds, reasons = [], []
    for direction in (-1, 1):
        j = peak
        while True:
            k = j + direction
            if not 0 <= k < len(y):
                reason = "grid_edge"
                break
            if not valid[k]:
                reason = "valid_edge"
                break
            if y[k] <= 0:
                reason = "zero"
                break
            if y[k] > y[j]:
                reason = "minimum"
                break
            j = k
        bounds.append(j)
        reasons.append(reason)
    # A basin spanning the complete positive valid run has no isolating valley.
    ambiguous = all(reason.endswith("edge") for reason in reasons)
    return (peak, peak, *reasons, True) if ambiguous else (*bounds, *reasons, False)


def masks(evidence, valid, paths, patch, patch_available):
    """paths contains (id, PA, ordered frames, ordered bins)."""
    out = np.zeros((2, len(MODES), *evidence.shape), dtype=bool)
    basin_cache = {}
    delays = []
    for path_id, pa, frames, bins in paths:
        first = confirmation(bins)
        if first is None:
            continue
        delays.append((path_id, pa, frames[0], frames[first], first))
        for k, (i, b) in enumerate(zip(frames, bins)):
            key = (int(i), int(pa), int(b))
            y, good = evidence[i, pa], valid[i, pa]
            if key not in basin_cache:
                basin_cache[key] = basin(y, good, b)
            lo, hi, *_ = basin_cache[key]
            targets = out[:2 if k >= first else 1, :, i, pa]
            targets[:, 0, b] = True
            for mode, width in enumerate((1, 2, 4), 1):
                left, right = b, b
                while left > max(0, b-width) and good[left-1] and y[left-1] > 0:
                    left -= 1
                while right < min(len(y)-1, b+width) and good[right+1] and y[right+1] > 0:
                    right += 1
                targets[:, mode, left:right+1] = True
            targets[:, 4, lo:hi+1] = True
    current = patch & patch_available[:, None, None]
    out[:, 5] = out[:, 1] & current
    out[:, 6] = out[:, 4] & current
    assert not np.any(out & ~(valid & (evidence > 0)))
    return out, delays, basin_cache


def regions(mask, radius):
    count = mask.sum(axis=-1)
    n = mask.shape[-1]
    lo = mask.argmax(axis=-1)
    hi = n - 1 - mask[..., ::-1].argmax(axis=-1)
    span = np.where(count, hi-lo+1, 0)
    intervals = mask[..., 0].astype(int) + (mask[..., 1:] & ~mask[..., :-1]).sum(axis=-1)
    return dict(bins=count, inner=np.where(count, radius[lo], np.nan),
                outer=np.where(count, radius[hi], np.nan),
                thickness=np.where(count, radius[hi]-radius[lo], np.nan),
                intervals=intervals, gap_bins=span-count,
                occupied=np.divide(count, span, where=span>0, out=np.full(count.shape, np.nan)))
