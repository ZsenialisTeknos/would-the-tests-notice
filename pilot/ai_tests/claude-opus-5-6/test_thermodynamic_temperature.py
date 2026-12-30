"""Tests for astropy.units.thermodynamic_temperature."""

import numpy as np
import pytest
from astropy import constants as const
from astropy import units as u
from astropy.cosmology import FlatLambdaCDM, Planck15, default_cosmology
from astropy.units import thermodynamic_temperature
from numpy.testing import assert_allclose

BRIGHTNESS = u.MJy / u.sr
FREQ = 143 * u.GHz
T_CMB = 2.725 * u.K


def planck_derivative(frequency, temperature):
    """dB_nu/dT of a blackbody in MJy/sr/K, written out from the Planck law."""
    x = (const.h * frequency / (const.k_B * temperature)).to_value(u.one)
    db_dt = 2 * const.h * frequency**3 / (const.c**2 * temperature)
    return db_dt.to_value(u.MJy / u.K) * x * np.exp(x) / (np.exp(x) - 1) ** 2


def test_documented_planck_hfi_example():
    # The documented number was computed with the CODATA 2014 constants, hence the rtol.
    equiv = thermodynamic_temperature(FREQ, Planck15.Tcmb0)
    result = (1 * u.mK).to(BRIGHTNESS, equivalencies=equiv)
    assert result.unit == BRIGHTNESS
    assert_allclose(result.value, 0.37993172, rtol=1e-6)


@pytest.mark.parametrize("ghz", [30, 143, 353, 857])
def test_conversion_factor_is_planck_law_derivative(ghz):
    # A small change dT in the CMB temperature changes the brightness by dB/dT * dT.
    equiv = thermodynamic_temperature(ghz * u.GHz, T_CMB)
    expected = planck_derivative(ghz * u.GHz, T_CMB)

    to_brightness = (1 * u.K).to_value(BRIGHTNESS, equivalencies=equiv)
    to_temperature = (1 * BRIGHTNESS).to_value(u.K, equivalencies=equiv)

    assert_allclose(to_brightness, expected, rtol=1e-10)
    assert_allclose(to_temperature, 1 / expected, rtol=1e-10)


def test_round_trip_of_an_array():
    equiv = thermodynamic_temperature(FREQ, T_CMB)
    fluctuations = [-50.0, 0.0, 120.0] * u.uK
    brightness = fluctuations.to(BRIGHTNESS, equivalencies=equiv)
    result = brightness.to_value(u.uK, equivalencies=equiv)
    assert_allclose(result, fluctuations.value, atol=1e-9)


def test_low_frequency_limit_is_brightness_temperature():
    # For h nu << k T the Planck law reduces to the Rayleigh-Jeans law.
    freq = 1 * u.GHz
    thermodynamic = thermodynamic_temperature(freq, T_CMB)
    rayleigh_jeans = u.brightness_temperature(freq)
    assert_allclose(
        (1 * u.K).to_value(BRIGHTNESS, equivalencies=thermodynamic),
        (1 * u.K).to_value(BRIGHTNESS, equivalencies=rayleigh_jeans),
        rtol=1e-4,
    )


def test_wavelength_is_accepted_in_place_of_frequency():
    wavelength = FREQ.to(u.mm, equivalencies=u.spectral())
    from_wavelength = thermodynamic_temperature(wavelength, T_CMB)
    from_frequency = thermodynamic_temperature(FREQ, T_CMB)
    assert_allclose(
        (1 * u.K).to_value(BRIGHTNESS, equivalencies=from_wavelength),
        (1 * u.K).to_value(BRIGHTNESS, equivalencies=from_frequency),
    )


def test_default_temperature_comes_from_default_cosmology():
    cosmology = FlatLambdaCDM(H0=70, Om0=0.3, Tcmb0=3.0 * u.K)
    with default_cosmology.set(cosmology):
        equiv = thermodynamic_temperature(FREQ)

    assert equiv.kwargs[0]["T_cmb"] == 3.0 * u.K
    assert_allclose(
        (1 * u.K).to_value(BRIGHTNESS, equivalencies=equiv),
        planck_derivative(FREQ, 3.0 * u.K),
    )


def test_cmb_temperature_may_be_given_in_other_units():
    equiv = thermodynamic_temperature(FREQ, T_CMB.to(u.mK))
    assert_allclose(
        (1 * u.K).to_value(BRIGHTNESS, equivalencies=equiv),
        planck_derivative(FREQ, T_CMB),
    )


def test_equivalency_records_name_and_arguments():
    equiv = thermodynamic_temperature(FREQ, T_CMB)
    assert equiv.name == ["thermodynamic_temperature"]
    assert equiv.kwargs == [{"frequency": FREQ, "T_cmb": T_CMB}]


def test_non_spectral_frequency_is_rejected():
    with pytest.raises(u.UnitConversionError):
        thermodynamic_temperature(143 * u.kg, T_CMB)


def test_flux_density_without_solid_angle_is_not_converted():
    equiv = thermodynamic_temperature(FREQ, T_CMB)
    with pytest.raises(u.UnitConversionError):
        (1 * u.Jy).to(u.K, equivalencies=equiv)
