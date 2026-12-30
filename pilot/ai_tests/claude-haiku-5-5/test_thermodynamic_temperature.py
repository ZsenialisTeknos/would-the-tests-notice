import pytest
from astropy import units as u
from astropy.cosmology import Planck15, default_cosmology

from astropy.units import thermodynamic_temperature


def test_planck_hfi_143ghz_documented_value():
    # Value from the function's docstring example (Planck HFI 143 GHz).
    freq = 143 * u.GHz
    equiv = thermodynamic_temperature(freq, Planck15.Tcmb0)
    result = (1.0 * u.mK).to_value(u.MJy / u.sr, equivalencies=equiv)
    assert result == pytest.approx(0.37993172, rel=1e-6)


def test_round_trip_kelvin_to_jansky_per_sr():
    equiv = thermodynamic_temperature(100 * u.GHz, 2.7255 * u.K)
    temp = 3.0 * u.uK
    jy = temp.to_value(u.Jy / u.sr, equivalencies=equiv)
    back = (jy * u.Jy / u.sr).to_value(u.K, equivalencies=equiv)
    assert back == pytest.approx(temp.to_value(u.K), rel=1e-10)


def test_higher_frequency_gives_different_conversion():
    temp = 1.0 * u.K
    low = thermodynamic_temperature(30 * u.GHz, 2.7255 * u.K)
    high = thermodynamic_temperature(300 * u.GHz, 2.7255 * u.K)
    jy_low = temp.to_value(u.MJy / u.sr, equivalencies=low)
    jy_high = temp.to_value(u.MJy / u.sr, equivalencies=high)
    assert jy_low != pytest.approx(jy_high)
    assert jy_low > 0 and jy_high > 0


def test_none_cmb_uses_default_cosmology():
    freq = 143 * u.GHz
    equiv_default = thermodynamic_temperature(freq)
    expected_tcmb = default_cosmology.get().Tcmb0
    equiv_explicit = thermodynamic_temperature(freq, expected_tcmb)
    temp = 1.0 * u.mK
    assert temp.to_value(u.MJy / u.sr, equivalencies=equiv_default) == pytest.approx(
        temp.to_value(u.MJy / u.sr, equivalencies=equiv_explicit), rel=1e-12
    )


def test_non_spectral_frequency_is_rejected():
    with pytest.raises(u.UnitsError):
        thermodynamic_temperature(5 * u.s, 2.7255 * u.K)
