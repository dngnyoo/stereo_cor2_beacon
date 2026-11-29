import numpy as np
import pytest
from scipy.optimize import approx_fprime

from experiments.ret_tracking.d2g_adaptive_gaussian_engine import (
    evaluate_axis_aligned_gaussian,
    evaluate_full_cov_gaussian,
)
from experiments.ret_tracking.d2h_curved_gaussian import (
    _value_jacobian, fit_series, gaussian, loss,
)


def test_d2g_axis_and_cholesky_equivalence():
    pa = np.arange(360)[:, None]
    radius = np.linspace(22, 122, 101)[None]
    p = [8, 357, 62, 22, 4.5]
    np.testing.assert_array_equal(gaussian(pa, radius, p), evaluate_axis_aligned_gaussian(pa, radius, *p))
    for tilt in [-0.8, 0.0, 0.35]:
        d2g = evaluate_full_cov_gaussian(pa, radius, *p[:4], tilt * p[3], p[4])
        np.testing.assert_allclose(gaussian(pa, radius, [*p, tilt]), d2g, rtol=2e-13, atol=1e-14)


def test_analytic_jacobian():
    p = np.array([8, 358, 62, 22, 4.5, .35, -.01])
    pa = np.arange(345, 375) % 360
    r = np.linspace(48, 72, len(pa))
    expected = approx_fprime(p, lambda x: gaussian(pa, r, x), epsilon=1e-8)
    np.testing.assert_allclose(_value_jacobian(pa, r, p)[1], expected, rtol=1e-4, atol=1e-5)


def test_curvature_recovery_with_wraparound_and_gaps():
    pa = np.arange(360)[:, None]
    radius = np.linspace(35, 90, 56)
    p = [8, 358, 62, 16, 4.5, .35, -.012]
    obs = gaussian(pa, radius[None], p)
    domain = np.broadcast_to((pa > 322) | (pa < 35), obs.shape).copy()
    domain[0:8] = False
    obs[~domain] = np.nan
    fits = fit_series(obs, domain, radius, [[(355, 60), (6, 64)]])
    assert [f.params.size for f in fits.values()] == [5, 6, 7]
    np.testing.assert_allclose(fits["H2"].params[0], p, rtol=1e-6, atol=1e-6)
    scores = [loss(obs, f.prediction, domain)["sse"] for f in fits.values()]
    assert scores[0] > scores[1] > scores[2]


@pytest.mark.parametrize("objective", ["add", "max"])
def test_joint_fit_uses_the_requested_objective(objective):
    pa = np.arange(360)[:, None]
    radius = np.arange(32., 90.)
    p1 = [7, 93, 60, 14, 3, .3, -.01]
    p2 = [4, 108, 51, 13, 4, -.2, .01]
    a, b = (gaussian(pa, radius[None], p) for p in (p1, p2))
    obs = a + b if objective == "add" else np.maximum(a, b)
    mask = np.broadcast_to((pa > 65) & (pa < 135), obs.shape)
    fit = fit_series(obs, mask, radius, [[(92, 59)], [(109, 50)]], objective=objective,
                     anchor_padding=np.array([8, 4]))["H2"]
    assert loss(obs, fit.prediction, mask)["norm"] < 1e-12
    np.testing.assert_allclose(fit.params, [p1, p2], atol=1e-5)


def test_zero_signal_is_not_identifiable_and_under_over_match():
    obs = np.zeros((360, 5))
    radius = np.arange(5.)
    mask = np.ones_like(obs, dtype=bool)
    fit = fit_series(obs, mask, radius, [[(30, 2)]])["H2"]
    assert np.isnan(loss(obs, fit.prediction, mask)["norm"])
    obs[0, :2] = [3, 2]
    pred = obs.copy()
    pred[0, :2] = [2, 5]
    metrics = loss(obs, pred, mask)
    assert metrics["sse"] == 10
    assert metrics["under"] == 1
    assert metrics["over"] == 9
    assert metrics["recovered_mass_fraction"] == .8
