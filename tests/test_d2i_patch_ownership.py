import numpy as np
import pytest

from experiments.ret_tracking.d2h_curved_gaussian import gaussian
from experiments.ret_tracking.d2i_absolute_evidence_ownership import allocate
from experiments.ret_tracking.d2i_patch_assignment import PatchSampling, assign, patch_scores


@pytest.mark.parametrize("case,p,g,valid,expected_a,expected_b,status_b", [
    ("supported", 5, [4], True, 11, 11, "assigned"),
    ("distant_tail", 3, [1e-20], True, 11, 0, "residual"),
    ("overlap", 5, [5, 3], True, 11, 11, "assigned"),
    ("weak_independent", .4, [.001, .39], True, 22, 22, "assigned"),
    ("residual_dominant", 10, [2, 3], True, 22, 0, "residual"),
    ("candidate_tie", 6, [3, 3], True, 0, 0, "tie"),
    ("residual_tie", 4, [2], True, 11, 0, "tie"),
    ("zero_observed", 0, [3], True, 0, 0, "zero_evidence"),
    ("zero_gaussian", 3, [0], True, 0, 0, "residual"),
    ("no_candidates", 3, [], True, 0, 0, "residual"),
    ("invalid", 3, [4], False, 0, 0, "invalid_support"),
])
def test_one_original_patch(case, p, g, valid, expected_a, expected_b, status_b):
    observed = np.full((4, 4), p, dtype=float)
    models = np.broadcast_to(np.asarray(g)[:, None, None], (len(g), 4, 4))
    mask = np.full((4, 4), valid)
    values, residual = allocate(observed, models, mask)
    assert np.all(values >= 0)
    assert np.all(values <= models)
    assert np.all(values.sum(axis=0) <= np.where(mask, observed, 0))
    np.testing.assert_allclose(values.sum(axis=0) + residual, np.where(mask, observed, 0))
    fields, count = patch_scores(np.concatenate([values, residual[None]]), mask,
                                 np.array([0]), np.array([0]))
    ids = np.array([11, 22])[:len(g)]
    owner_a, *_ = assign(fields[:-1], fields[-1], count, ids, False)
    owner_b, status, *_ = assign(fields[:-1], fields[-1], count, ids, True)
    assert owner_a.tolist() == [expected_a]
    assert owner_b.tolist() == [expected_b]
    assert status.tolist() == [status_b]


def test_circular_bilinear_sampling_and_shared_validity():
    radius = np.arange(1., 10.)
    s = PatchSampling((8, 8), 3.95, 0., radius)
    valid = np.ones((360, len(radius)), dtype=bool)
    rd = np.ones((8, 8), dtype=bool)
    g = gaussian(np.arange(360)[:, None], radius[None], [5, 359, 6, 5, 2, .15, -.01])
    observed = g + .2
    allocated, residual = allocate(observed, g[None], valid)
    projected = s.sample(np.concatenate([allocated, residual[None]]))
    np.testing.assert_allclose(projected.sum(axis=0), s.sample(observed))
    assert s.pa[7, 4] > 359
    assert s.sample(g)[7, 4] > 4
    assert s.support(valid, rd)[7, 4]
    valid[0] = False
    assert not s.support(valid, rd)[7, 4]
    rd[7, 3] = False
    assert not s.support(valid, rd)[7, 3]


def test_normalized_control_absorbs_distant_evidence():
    p = np.array([[1., 1.]])
    g = np.array([[[1., 1e-8]]])
    valid = np.ones_like(p, dtype=bool)
    norm, _ = allocate(p, g, valid, normalized=True)
    absolute, residual = allocate(p, g, valid)
    np.testing.assert_array_equal(norm[0], p)
    assert absolute[0, 0, 1] == 1e-8 and residual[0, 1] > .99
