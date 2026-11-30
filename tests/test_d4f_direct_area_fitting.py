import numpy as np
from scipy.optimize import check_grad

from experiments.ret_tracking.d4f_area_optimizer import objective, optimize, value_gradient
from experiments.ret_tracking.run_d4a_area_grouping import areas


def test_exact_area_identities_and_no_universal_order():
    g = np.array([[1., 2., 3.], [3., 1., 1.], [2., .1, 1.]])
    for y, order in ((g.sum(axis=0), 1), (g.max(axis=0), -1)):
        maps, totals, losses = areas(y, g)
        f1, f3, f4 = [objective(g, y, k)[0] for k in ("F1", "F3", "F4")]
        assert np.sign(f3-f4) == order
        np.testing.assert_allclose(f3-f1, maps["additional_penalty"].sum())
        np.testing.assert_allclose(f4-f1, totals["duplicate"])
        np.testing.assert_allclose(f3, losses[4])
    y = np.array([1., 4., 5.])
    assert len({objective(g[:1], y, k)[0] for k in ("F1","F2","F3","F4")}) == 1


def test_exact_objective_gradient_away_from_kinks():
    pa = np.array([-5., -1., 2., 4., 8.])
    radius = np.array([41., 44., 46., 50., 52.])
    y = np.array([2.1, .1, 3.1, .32, 3.8])
    params = np.array([[4., -3., 47., 9., 3., .11, .004],
                       [2., 5., 52., 13., 5., -.2, -.01]]).ravel()
    for method in ("F1","F2","F3","F4"):
        def value(x):
            return value_gradient(x, pa, radius, y, method)[0]

        def gradient(x):
            return value_gradient(x, pa, radius, y, method)[1]

        assert check_grad(value, gradient, params, epsilon=1e-8) < 2e-5


def test_warm_start_guard():
    pa, radius = np.meshgrid(np.arange(15., 35.), np.arange(42., 61.))
    pa, radius = pa.ravel(), radius.ravel()
    y = np.exp(-.5*(((pa-25)/6)**2+((radius-50)/4)**2))
    warm = np.array([[.9, 25., 50., 7., 5., 0., 0.]])
    _, info = optimize(y, pa, radius, [[(25., 50.)]], warm, "F3")
    assert info["final"] < info["initial"]
