import numpy as np

from experiments.ret_tracking.d10_motion_masks import basin, confirmation, masks, regions


def test_union_and_causality_preserve_disconnected_runs():
    y = np.zeros((4, 1, 20))
    frames = np.arange(4)
    paths = []
    for start in (2, 11):
        bins = start + frames
        y[frames, 0, bins] = 4
        y[frames, 0, bins+1] = 2
        paths.append((start, 0, frames, bins))
    valid = np.ones_like(y, bool)
    out, delay, _ = masks(y, valid, paths + paths, valid, np.array([0, 1, 1, 1], bool))
    assert (out[0, 1]*y).sum() == 48
    assert not out[1, :, :2].any()
    assert not out[0, 5, 0].any()
    assert np.all(regions(out[0, 1], np.arange(20.))["intervals"] == 2)
    assert delay[0][-1] == 2


def test_plateau_minima_invalid_and_unbounded_basin():
    y = np.array([5, 2, 2, 6, 6, 1, 4], float)
    assert basin(y, np.ones(7,bool), 3) == (1, 5, "minimum", "minimum", False)
    assert basin(y, np.array([0, 0, 1, 1, 1, 1, 0], bool), 3)[-1]
    assert confirmation([3, 3, 4, 5]) == 3
    assert confirmation([3, 3, 4]) is None
