import numpy as np
import pytest
from scipy import integrate

from pvlib.shading import masking_angle_passias


def _numeric_mask_angle(tilt_deg, gcr):
    # Average of the masking angle psi(z') over z' in [0, 1], per the docstring.
    beta = np.radians(tilt_deg)
    x = 1.0 / gcr

    def psi(z):
        return np.arctan((1 - z) * np.sin(beta) / (x + (z - 1) * np.cos(beta)))

    val, _ = integrate.quad(psi, 0, 1)
    return np.degrees(val)


@pytest.mark.parametrize("tilt, gcr", [(10, 0.3), (30, 0.4), (60, 0.5), (45, 0.25)])
def test_matches_numerical_integration(tilt, gcr):
    expected = _numeric_mask_angle(tilt, gcr)
    assert masking_angle_passias(tilt, gcr) == pytest.approx(expected, rel=1e-6)


def test_zero_tilt_gives_zero_angle():
    assert masking_angle_passias(0.0, 0.4) == pytest.approx(0.0, abs=1e-10)


def test_increases_with_tilt():
    angles = [masking_angle_passias(t, 0.4) for t in (10, 30, 60)]
    assert angles[0] < angles[1] < angles[2]


def test_increases_with_ground_coverage_ratio():
    low = masking_angle_passias(30.0, 0.2)
    high = masking_angle_passias(30.0, 0.6)
    assert high > low


def test_array_input_returns_array_of_same_shape():
    tilts = np.array([10.0, 20.0, 30.0])
    result = masking_angle_passias(tilts, 0.4)
    assert np.shape(result) == (3,)
    assert np.allclose(result, [masking_angle_passias(t, 0.4) for t in tilts])
