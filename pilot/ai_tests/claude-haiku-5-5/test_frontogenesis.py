import numpy as np
import pytest
from metpy.calc import frontogenesis
from metpy.units import units


def _grid(m=6, n=7):
    return np.zeros((m, n))


def test_uniform_temperature_gives_zero_frontogenesis():
    # No temperature gradient means no frontogenesis, whatever the wind.
    theta = np.full((6, 7), 300.0) * units.K
    u = np.linspace(0, 5, 42).reshape(6, 7) * units('m/s')
    v = np.linspace(-3, 3, 42).reshape(6, 7) * units('m/s')
    result = frontogenesis(theta, u, v, dx=10 * units.km, dy=10 * units.km)
    assert np.allclose(result.magnitude, 0.0, atol=1e-12)


def test_uniform_wind_gives_zero_frontogenesis():
    # No deformation and no divergence in a uniform wind.
    theta = np.arange(42, dtype=float).reshape(6, 7) * units.K
    u = np.full((6, 7), 4.0) * units('m/s')
    v = np.full((6, 7), -2.0) * units('m/s')
    result = frontogenesis(theta, u, v, dx=10 * units.km, dy=10 * units.km)
    assert np.allclose(result.magnitude, 0.0, atol=1e-12)


def test_output_shape_and_units():
    theta = np.arange(42, dtype=float).reshape(6, 7) * units.K
    u = np.zeros((6, 7)) * units('m/s')
    v = np.zeros((6, 7)) * units('m/s')
    result = frontogenesis(theta, u, v, dx=10 * units.km, dy=10 * units.km)
    assert result.shape == (6, 7)
    # Expected units: temperature per metre per second.
    assert result.to('K / m / s').units == units('K / m / s')


def test_frontogenesis_is_finite_for_a_front():
    # Temperature jump across x with a confluent (convergent) wind field.
    x = np.arange(7, dtype=float)
    theta = np.tile(np.where(x < 3.5, 280.0, 290.0), (6, 1)) * units.K
    u = np.tile(-0.5 * (x - 3.0), (6, 1)) * units('m/s')
    v = np.zeros((6, 7)) * units('m/s')
    result = frontogenesis(theta, u, v, dx=50 * units.km, dy=50 * units.km)
    assert np.all(np.isfinite(result.magnitude))
    assert np.any(result.magnitude != 0)
