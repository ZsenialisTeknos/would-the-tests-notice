"""Tests for pvlib.atmosphere.gueymard94_pw."""

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from pvlib.atmosphere import gueymard94_pw


# Worked out step by step from the equations in the docstring. At 25 C and 50 %, for
# example: H_v = 2.175389 km, e_s = 31.70482 mbar, rho_v = 11.521775 g/m^3, and
# Pw = 0.1 * H_v * rho_v = 2.506434 cm.
@pytest.mark.parametrize(
    ("temp_air", "relative_humidity", "expected"),
    [
        (-40, 100, 0.2268302),
        (-5, 70, 0.5977051),
        (15, 60, 1.6583095),
        (25, 50, 2.5064337),
        (30, 80, 5.3375589),
    ],
)
def test_reference_values(temp_air, relative_humidity, expected):
    assert_allclose(gueymard94_pw(temp_air, relative_humidity), expected, rtol=1e-6)


@pytest.mark.parametrize(("temp_air", "relative_humidity"), [(20, 0), (20, 1), (-30, 5)])
def test_dry_air_is_limited_to_one_millimetre(temp_air, relative_humidity):
    assert gueymard94_pw(temp_air, relative_humidity) == 0.1


def test_proportional_to_relative_humidity():
    humidity = np.array([20.0, 40.0, 80.0])
    result = gueymard94_pw(25.0, humidity)
    assert_allclose(result / result[0], [1, 2, 4])


def test_warmer_air_holds_more_water():
    result = gueymard94_pw(np.arange(0.0, 46.0, 5.0), 60.0)
    assert np.all(np.diff(result) > 0)


def test_array_input_is_elementwise_and_applies_the_limit_per_element():
    result = gueymard94_pw(np.array([15.0, 20.0, 25.0]), np.array([60.0, 1.0, 50.0]))
    assert_allclose(result, [1.6583095, 0.1, 2.5064337], rtol=1e-6)


def test_series_input_keeps_index():
    index = pd.date_range("2024-06-01", periods=2, freq="h")
    result = gueymard94_pw(
        pd.Series([15.0, 25.0], index=index), pd.Series([60.0, 50.0], index=index)
    )
    expected = pd.Series([1.6583095, 2.5064337], index=index)
    pd.testing.assert_series_equal(result, expected, rtol=1e-6)


def test_missing_input_stays_missing():
    # The lower limit must not turn a gap in the data into 0.1 cm.
    result = gueymard94_pw(np.array([np.nan, 20.0]), np.array([50.0, np.nan]))
    assert np.all(np.isnan(result))
