"""Tests for metpy.calc.frontogenesis.

All fields have constant gradients, so finite differences are exact and results can be
compared with the Petterssen equation written in terms of the gradients:

    F = -(t_x**2 * u_x + t_y**2 * v_y + t_x * t_y * (v_x + u_y)) / |grad(theta)|
"""

import numpy as np
import pytest
import xarray as xr
from metpy.calc import frontogenesis
from metpy.units import units
from numpy.testing import assert_allclose

X = np.arange(5) * 1000.0
Y = np.arange(4) * 2000.0
DX = 1000 * units.m
DY = 2000 * units.m

# t_x, t_y [K/m], u_x, u_y, v_x, v_y [1/s]: deformation, divergence and rotation together
MIXED = (3e-5, -1e-5, 4e-5, 2e-5, -5e-5, -1e-5)


def linear_fields(gradients, x=X, y=Y):
    """Potential temperature and wind components with the given constant gradients."""
    t_x, t_y, u_x, u_y, v_x, v_y = gradients
    xx, yy = np.meshgrid(x, y)
    theta = (300 + t_x * xx + t_y * yy) * units.K
    u = (5 + u_x * xx + u_y * yy) * units("m/s")
    v = (-3 + v_x * xx + v_y * yy) * units("m/s")
    return theta, u, v


def petterssen(gradients):
    t_x, t_y, u_x, u_y, v_x, v_y = gradients
    numerator = t_x**2 * u_x + t_y**2 * v_y + t_x * t_y * (v_x + u_y)
    return -numerator / np.hypot(t_x, t_y)


@pytest.mark.parametrize(
    ("gradients", "expected"),
    [
        pytest.param((0, 1e-5, 2e-5, 0, 0, -2e-5), 2e-10, id="deformation-tightens"),
        pytest.param((1e-5, 0, 2e-5, 0, 0, -2e-5), -2e-10, id="deformation-weakens"),
        pytest.param((3e-5, 4e-5, -1e-5, 0, 0, -1e-5), 5e-10, id="convergence"),
        pytest.param((3e-5, 4e-5, 1e-5, 0, 0, 1e-5), -5e-10, id="divergence"),
        pytest.param((1e-5, 1e-5, 0, 2e-5, 0, 0), -np.sqrt(2) * 1e-10, id="shear"),
        pytest.param((1e-5, 1e-5, 0, -3e-5, 3e-5, 0), 0, id="rotation"),
        pytest.param((3e-5, 4e-5, 0, 0, 0, 0), 0, id="uniform-wind"),
    ],
)
def test_idealised_flows(gradients, expected):
    result = frontogenesis(*linear_fields(gradients), DX, DY)
    assert result.shape == (Y.size, X.size)
    assert_allclose(result.m_as("K/m/s"), expected, rtol=1e-6, atol=1e-18)


def test_general_flow():
    result = frontogenesis(*linear_fields(MIXED), DX, DY)
    assert_allclose(result.m_as("K/m/s"), petterssen(MIXED), rtol=1e-6)


def test_uniform_temperature_gives_zero_instead_of_nan():
    theta, u, v = linear_fields(MIXED)
    theta = np.full(theta.shape, 300.0) * units.K
    result = frontogenesis(theta, u, v, DX, DY)
    assert_allclose(result.m_as("K/m/s"), 0, atol=1e-18)


def test_irregular_grid_spacing():
    x = np.array([0.0, 500.0, 1500.0, 3500.0, 4000.0])
    y = np.array([0.0, 3000.0, 4000.0, 6000.0])
    result = frontogenesis(
        *linear_fields(MIXED, x, y), np.diff(x) * units.m, np.diff(y) * units.m
    )
    assert_allclose(result.m_as("K/m/s"), petterssen(MIXED), rtol=1e-6)


def test_x_first_dimension_order():
    theta, u, v = linear_fields(MIXED)
    result = frontogenesis(theta.T, u.T, v.T, DX, DY, x_dim=0, y_dim=1)
    assert result.shape == (X.size, Y.size)
    assert_allclose(result.m_as("K/m/s"), petterssen(MIXED), rtol=1e-6)


def test_leading_dimension_is_computed_slice_by_slice():
    other = (1e-5, 2e-5, 1e-5, 3e-5, -4e-5, 2e-5)
    stacked = [
        np.stack([a.magnitude, b.magnitude]) * a.units
        for a, b in zip(linear_fields(MIXED), linear_fields(other), strict=True)
    ]
    result = frontogenesis(*stacked, DX, DY).m_as("K/m/s")
    assert result.shape == (2, Y.size, X.size)
    assert_allclose(result[0], petterssen(MIXED), rtol=1e-6)
    assert_allclose(result[1], petterssen(other), rtol=1e-6)


def test_constant_map_scales_multiply_the_derivatives():
    theta, u, v = linear_fields(MIXED)
    ones = np.ones(theta.shape) * units.dimensionless
    result = frontogenesis(
        theta, u, v, DX, DY, parallel_scale=2 * ones, meridional_scale=0.5 * ones
    )
    scaled = np.array(MIXED) * [2, 0.5, 2, 0.5, 2, 0.5]
    assert_allclose(result.m_as("K/m/s"), petterssen(scaled), rtol=1e-6)


def test_dataarray_input_takes_spacing_from_coordinates():
    coords = {
        "y": ("y", Y, {"units": "m", "axis": "Y"}),
        "x": ("x", X, {"units": "m", "axis": "X"}),
    }
    fields = [
        xr.DataArray(field, coords=coords, dims=("y", "x"))
        for field in linear_fields(MIXED)
    ]
    result = frontogenesis(*fields)
    assert isinstance(result, xr.DataArray)
    assert result.dims == ("y", "x")
    assert_allclose(result.data.m_as("K/m/s"), petterssen(MIXED), rtol=1e-6)


@pytest.mark.parametrize("name", ["potential_temperature", "u", "v", "dx", "dy"])
def test_wrong_units_are_rejected(name):
    theta, u, v = linear_fields(MIXED)
    arguments = {"potential_temperature": theta, "u": u, "v": v, "dx": DX, "dy": DY}
    arguments[name] = arguments[name].magnitude * units.kg
    with pytest.raises(ValueError, match=f"`{name}`"):
        frontogenesis(**arguments)
