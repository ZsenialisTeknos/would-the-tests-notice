"""Tests for metpy.calc.tke."""

import numpy as np
import pytest
from metpy.calc import tke
from metpy.units import units
from numpy.testing import assert_allclose

# Fluctuations with zero mean and mean squares 1, 4 and 9, so e = (1 + 4 + 9) / 2 = 7.
U = np.array([1.0, -1.0, 1.0, -1.0]) * units("m/s")
V = np.array([2.0, -2.0, -2.0, 2.0]) * units("m/s")
W = np.array([-3.0, 3.0, 3.0, -3.0]) * units("m/s")


def test_known_value_and_units():
    result = tke(U, V, W)
    assert result.check("[length]**2 / [time]**2")
    assert_allclose(result.m_as("m^2/s^2"), 7.0)


@pytest.mark.parametrize(
    ("scales", "expected"), [((1, 0, 0), 0.5), ((0, 1, 0), 2.0), ((0, 0, 1), 4.5)]
)
def test_contribution_of_each_component(scales, expected):
    a, b, c = scales
    assert_allclose(tke(a * U, b * V, c * W).m_as("m^2/s^2"), expected)


def test_mean_wind_is_removed_by_default():
    result = tke(U + 10 * units("m/s"), V - 4 * units("m/s"), W + 2 * units("m/s"))
    assert_allclose(result.m_as("m^2/s^2"), 7.0)


def test_perturbation_input_is_used_as_is():
    # A mean of 2 m/s left in u adds 2**2 / 2 to the result.
    u = U + 2 * units("m/s")
    assert_allclose(tke(u, V, W, perturbation=True).m_as("m^2/s^2"), 9.0)
    assert_allclose(tke(u, V, W, perturbation=False).m_as("m^2/s^2"), 7.0)


def test_steady_wind_has_no_tke():
    steady = np.full(5, 8.0) * units("m/s")
    assert_allclose(tke(steady, steady, steady).m_as("m^2/s^2"), 0.0, atol=1e-12)


@pytest.mark.parametrize("perturbation", [False, True])
def test_time_axis(perturbation):
    rng = np.random.default_rng(42)
    u, v, w = rng.normal(loc=3.0, size=(3, 2, 6))  # 2 stations, 6 times

    center = np.mean if not perturbation else (lambda x: 0.0)
    expected = [
        0.5 * sum(np.mean((c[i] - center(c[i])) ** 2) for c in (u, v, w))
        for i in range(2)
    ]

    last = tke(u, v, w, perturbation=perturbation)
    first = tke(u.T, v.T, w.T, perturbation=perturbation, axis=0)
    assert_allclose(last, expected)
    assert_allclose(first, expected)


def test_components_may_have_different_speed_units():
    result = tke(U.to("km/hour"), V.to("cm/s"), W)
    assert_allclose(result.m_as("m^2/s^2"), 7.0)


def test_plain_arrays_give_a_plain_number():
    result = tke(U.magnitude, V.magnitude, W.magnitude)
    assert not hasattr(result, "units")
    assert_allclose(result, 7.0)
