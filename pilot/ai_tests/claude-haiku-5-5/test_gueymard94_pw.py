import numpy as np
import pytest
from pvlib.atmosphere import gueymard94_pw


def test_typical_conditions_in_plausible_range():
    # 20 C and 50 % RH give a precipitable water of a few centimetres.
    pw = gueymard94_pw(20.0, 50.0)
    assert 1.0 < pw < 3.5


def test_increases_with_relative_humidity():
    dry = gueymard94_pw(25.0, 30.0)
    humid = gueymard94_pw(25.0, 90.0)
    assert humid > dry


def test_increases_with_air_temperature():
    cold = gueymard94_pw(5.0, 60.0)
    warm = gueymard94_pw(30.0, 60.0)
    assert warm > cold


def test_proportional_to_relative_humidity():
    # Vapour density is linear in RH, so doubling RH doubles PW.
    assert gueymard94_pw(15.0, 80.0) == pytest.approx(2 * gueymard94_pw(15.0, 40.0), rel=1e-12)


def test_floor_of_0_1_cm_for_very_dry_air():
    assert gueymard94_pw(-40.0, 0.0) == pytest.approx(0.1)


def test_array_input():
    temps = np.array([0.0, 10.0, 20.0])
    rh = np.array([40.0, 60.0, 80.0])
    result = gueymard94_pw(temps, rh)
    assert result.shape == (3,)
    assert np.all(np.diff(result) > 0)
