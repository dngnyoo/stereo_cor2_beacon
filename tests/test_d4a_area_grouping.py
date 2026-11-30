import numpy as np

from experiments.ret_tracking.run_d4a_area_grouping import areas, math_controls


def test_analytical_controls():
    assert all(row["passed"] for row in math_controls())


def test_spatial_penalty_and_three_component_duplicate():
    components = np.array([[3., 3., 3.], [2., 2., 2.], [1., 1., 1.]])
    maps, totals, scores = areas(np.array([1., 4., 7.]), components)
    np.testing.assert_array_equal(maps["duplicate"], [3., 3., 3.])
    np.testing.assert_array_equal(maps["additional_penalty"], [0., 2., 6.])
    assert scores[4]-scores[1] == totals["additional_penalty"] == 8.
