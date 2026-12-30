import numpy as np
import pytest
from metpy.calc import tke


def test_perturbation_input_uses_mean_square_of_components():
    # With perturbation=True the inputs are used as-is.
    u = np.array([1.0, -1.0, 1.0, -1.0])
    v = np.array([2.0, -2.0, 2.0, -2.0])
    w = np.array([0.0, 0.0, 0.0, 0.0])
    result = tke(u, v, w, perturbation=True)
    # mean(u^2)=1, mean(v^2)=4, mean(w^2)=0 -> 0.5 * 5
    assert result == pytest.approx(2.5)


def test_constant_wind_has_zero_tke_when_removing_mean():
    u = np.full(10, 7.0)
    v = np.full(10, -3.0)
    w = np.full(10, 0.5)
    assert tke(u, v, w) == pytest.approx(0.0, abs=1e-12)


def test_default_removes_mean_before_computing():
    # Adding a constant offset must not change the default result.
    rng = np.random.default_rng(0)
    u = rng.normal(size=50)
    v = rng.normal(size=50)
    w = rng.normal(size=50)
    base = tke(u, v, w)
    shifted = tke(u + 10.0, v - 4.0, w + 2.0)
    assert shifted == pytest.approx(base)


def test_axis_argument_reduces_time_dimension():
    rng = np.random.default_rng(1)
    u = rng.normal(size=(3, 40))
    v = rng.normal(size=(3, 40))
    w = rng.normal(size=(3, 40))
    result = tke(u, v, w, axis=-1)
    assert np.shape(result) == (3,)
    per_row = [tke(u[i], v[i], w[i]) for i in range(3)]
    assert np.allclose(result, per_row)


def test_tke_is_non_negative():
    rng = np.random.default_rng(2)
    u, v, w = (rng.normal(size=100) for _ in range(3))
    assert tke(u, v, w) >= 0
