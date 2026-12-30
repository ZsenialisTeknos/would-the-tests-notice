"""Tests for astropy.stats.jackknife_stats."""

import numpy as np
import pytest
from astropy.stats import jackknife_stats
from numpy.testing import assert_allclose
from scipy.stats import norm

DATA = np.array([2.0, 4.0, 4.0, 5.0, 9.0, 12.0])


def test_documented_example():
    data = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 0])
    estimate, bias, std_err, conf_interval = jackknife_stats(data, np.mean, 0.95)
    assert_allclose(estimate, 4.5)
    assert_allclose(bias, 0.0, atol=1e-12)
    assert_allclose(std_err, 0.95742710775633832)
    assert_allclose(conf_interval, [2.62347735, 6.37652265])


def test_worked_example_with_biased_statistic():
    # Leave-one-out maxima of [1, 2, 4] are 4, 4 and 2, with mean 10/3:
    #   bias = 2 * (10/3 - 4) = -4/3
    #   std_err = sqrt(2 * mean([4/9, 4/9, 16/9])) = 4/3
    estimate, bias, std_err, _ = jackknife_stats(np.array([1.0, 2.0, 4.0]), np.max)
    assert_allclose(bias, -4 / 3)
    assert_allclose(estimate, 4 + 4 / 3)
    assert_allclose(std_err, 4 / 3)


def test_mean_has_no_bias_and_the_usual_standard_error():
    estimate, bias, std_err, _ = jackknife_stats(DATA, np.mean)
    assert_allclose(estimate, DATA.mean())
    assert_allclose(bias, 0.0, atol=1e-12)
    assert_allclose(std_err, DATA.std(ddof=1) / np.sqrt(DATA.size))


def test_bias_correction_makes_the_variance_unbiased():
    # For the 1/n variance the jackknife gives exactly the 1/(n - 1) variance.
    estimate, bias, _, _ = jackknife_stats(DATA, np.var)
    assert_allclose(estimate, DATA.var(ddof=1))
    assert_allclose(bias, DATA.var() - DATA.var(ddof=1))


@pytest.mark.parametrize("level", [0.5, 0.68, 0.95, 0.99])
def test_confidence_interval_is_the_normal_interval(level):
    estimate, _, std_err, conf_interval = jackknife_stats(DATA, np.var, level)
    half_width = norm.ppf(0.5 + level / 2) * std_err
    assert_allclose(conf_interval, [estimate - half_width, estimate + half_width])


def test_default_confidence_level_is_95_percent():
    default = jackknife_stats(DATA, np.mean)[3]
    explicit = jackknife_stats(DATA, np.mean, confidence_level=0.95)[3]
    assert_allclose(default, explicit)


def test_vector_statistic_treats_each_component_separately():
    statistics = (np.mean, np.var, np.max)
    estimate, bias, std_err, conf_interval = jackknife_stats(
        DATA, lambda x: [f(x) for f in statistics], 0.9
    )
    assert conf_interval.shape == (2, 3)  # lower and upper bounds in rows

    for i, statistic in enumerate(statistics):
        expected = jackknife_stats(DATA, statistic, 0.9)
        assert_allclose(estimate[i], expected[0])
        assert_allclose(bias[i], expected[1], atol=1e-12)
        assert_allclose(std_err[i], expected[2])
        assert_allclose(conf_interval[:, i], expected[3])


@pytest.mark.parametrize("level", [-0.5, 0, 1, 1.5])
def test_confidence_level_outside_open_unit_interval_is_rejected(level):
    with pytest.raises(ValueError, match="confidence level must be in"):
        jackknife_stats(DATA, np.mean, level)


def test_empty_data_is_rejected():
    with pytest.raises(ValueError, match="at least one measurement"):
        jackknife_stats(np.array([]), np.mean)
