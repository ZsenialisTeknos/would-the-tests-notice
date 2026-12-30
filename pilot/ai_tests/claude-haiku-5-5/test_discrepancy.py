import numpy as np
import pytest
from statsmodels.tools.sequences import discrepancy


def test_single_centre_point_in_1d():
    # One point at 0.5: disc1 = 1, disc2 = 1, so c2 = 13/12 - 2 + 1 = 1/12.
    assert discrepancy(np.array([[0.5]])) == pytest.approx(1 / 12)


def test_bounds_rescaling_matches_unit_cube():
    unit = np.array([[0.1, 0.2], [0.4, 0.8], [0.7, 0.5], [0.9, 0.3]])
    bounds = np.array([[10.0, -5.0], [20.0, 5.0]])
    scaled = bounds[0] + unit * (bounds[1] - bounds[0])
    assert discrepancy(scaled, bounds=bounds) == pytest.approx(discrepancy(unit))


def test_regular_grid_beats_clustered_points():
    grid = np.array([[x, y] for x in (0.125, 0.375, 0.625, 0.875)
                     for y in (0.125, 0.375, 0.625, 0.875)])
    rng = np.random.default_rng(3)
    clustered = 0.45 + 0.1 * rng.random((16, 2))
    assert discrepancy(grid) < discrepancy(clustered)


def test_output_is_scalar_float():
    rng = np.random.default_rng(4)
    value = discrepancy(rng.random((20, 3)))
    assert np.ndim(value) == 0
    assert np.isfinite(value)


def test_accepts_list_input():
    pts = [[0.2, 0.3], [0.6, 0.9]]
    assert discrepancy(pts) == pytest.approx(discrepancy(np.array(pts)))
