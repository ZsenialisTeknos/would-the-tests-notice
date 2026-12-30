"""Tests for statsmodels.tools.sequences.discrepancy (centered discrepancy)."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import qmc
from statsmodels.tools.sequences import discrepancy


@pytest.fixture
def sample():
    return np.random.default_rng(0).random((12, 3))


@pytest.mark.parametrize("dim", [1, 2, 5])
def test_single_point_at_the_centre(dim):
    # All |x - 0.5| terms vanish, which leaves (13/12)**d - 2 + 1.
    assert_allclose(discrepancy([[0.5] * dim]), (13 / 12) ** dim - 1)


@pytest.mark.parametrize("dim", [1, 2, 5])
def test_single_point_at_a_corner(dim):
    expected = (13 / 12) ** dim - 2 * (9 / 8) ** dim + (3 / 2) ** dim
    assert_allclose(discrepancy([[0.0] * dim]), expected)
    assert_allclose(discrepancy([[1.0] * dim]), expected)


@pytest.mark.parametrize("n", [2, 4, 10])
def test_evenly_spaced_points_in_one_dimension(n):
    # The midpoints of n equal cells reach the minimum, 1 / (12 n**2).
    midpoints = (np.arange(n) + 0.5) / n
    assert_allclose(discrepancy(midpoints[:, None]), 1 / (12 * n**2))


@pytest.mark.parametrize("shape", [(5, 1), (20, 2), (15, 4)])
def test_matches_scipy_centered_discrepancy(shape):
    points = np.random.default_rng(1).random(shape)
    assert_allclose(discrepancy(points), qmc.discrepancy(points, method="CD"))


def test_bounds_scale_the_sample_to_the_unit_cube(sample):
    bounds = np.array([[-2.0, 10.0, 0.0], [4.0, 30.0, 0.5]])
    scaled = bounds[0] + sample * (bounds[1] - bounds[0])
    assert_allclose(discrepancy(scaled, bounds=bounds), discrepancy(sample))


def test_unit_bounds_change_nothing(sample):
    bounds = np.array([[0.0] * 3, [1.0] * 3])
    assert_allclose(discrepancy(sample, bounds), discrepancy(sample))


def test_invariant_to_reflection_and_reordering(sample):
    expected = discrepancy(sample)
    assert_allclose(discrepancy(1 - sample), expected)
    assert_allclose(discrepancy(sample[::-1]), expected)
    assert_allclose(discrepancy(sample[:, [2, 0, 1]]), expected)


def test_even_coverage_scores_lower_than_a_cluster():
    axis = (np.arange(4) + 0.5) / 4
    grid = np.array([(x, y) for x in axis for y in axis])
    assert discrepancy(grid) < discrepancy(grid / 4)
