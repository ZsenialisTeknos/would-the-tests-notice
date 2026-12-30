"""Tests for pvlib.shading.masking_angle_passias."""

import warnings

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from pvlib.shading import masking_angle_passias
from scipy.integrate import quad


def average_masking_angle(surface_tilt, gcr):
    """Average Eq. 8 of Passias and Kallback over the slant height numerically."""
    beta = np.radians(surface_tilt)

    def psi(z):
        return np.arctan((1 - z) * np.sin(beta) / (1 / gcr + (z - 1) * np.cos(beta)))

    return np.degrees(quad(psi, 0, 1)[0])


@pytest.mark.parametrize("surface_tilt", [5, 20, 45, 60, 90])
@pytest.mark.parametrize("gcr", [0.1, 0.5, 0.8, 1.0])
def test_equals_numerical_average_over_slant_height(surface_tilt, gcr):
    expected = average_masking_angle(surface_tilt, gcr)
    assert_allclose(masking_angle_passias(surface_tilt, gcr), expected, rtol=1e-8)


@pytest.mark.parametrize("gcr", [0.25, 0.5, 1.0])
def test_vertical_rows(gcr):
    # At 90 degrees the average is the integral of arctan(gcr * s) for s from 0 to 1.
    expected = np.degrees(np.arctan(gcr) - np.log(1 + gcr**2) / (2 * gcr))
    assert_allclose(masking_angle_passias(90, gcr), expected)


@pytest.mark.parametrize(
    ("surface_tilt", "gcr"), [(0, 0.5), (0, 1.0), (30, 0), (0, 0)]
)
def test_flat_or_infinitely_spaced_rows_block_nothing(surface_tilt, gcr):
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the divisions by zero should stay silent
        assert masking_angle_passias(surface_tilt, gcr) == 0


def test_closer_rows_block_more():
    angles = [masking_angle_passias(30, gcr) for gcr in (0.2, 0.4, 0.6, 0.8)]
    assert np.all(np.diff(angles) > 0)


def test_array_input_keeps_missing_tilt_as_nan():
    result = masking_angle_passias(np.array([0.0, np.nan, 20.0]), 0.5)
    assert isinstance(result, np.ndarray)
    assert_allclose(result, [0.0, np.nan, average_masking_angle(20, 0.5)])


def test_series_input_keeps_index():
    index = pd.date_range("2024-06-01", periods=3, freq="h")
    result = masking_angle_passias(pd.Series([0.0, 20.0, 45.0], index=index), 0.4)
    expected = pd.Series(
        [0.0, average_masking_angle(20, 0.4), average_masking_angle(45, 0.4)],
        index=index,
    )
    pd.testing.assert_series_equal(result, expected)


def test_scalar_input_gives_scalar():
    assert np.ndim(masking_angle_passias(20, 0.5)) == 0
