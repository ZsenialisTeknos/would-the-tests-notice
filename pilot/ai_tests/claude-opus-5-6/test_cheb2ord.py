"""Tests for scipy.signal.cheb2ord."""

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.signal import cheb2ord, cheby2, freqs_zpk, freqz_zpk


def loss_in_db(order, gstop, wn, btype, analog, frequencies):
    """Loss of the corresponding cheby2 filter at the given frequencies."""
    zpk = cheby2(order, gstop, wn, btype, analog=analog, output="zpk")
    frequencies = np.atleast_1d(frequencies)
    if analog:
        _, response = freqs_zpk(*zpk, worN=frequencies)
    else:
        _, response = freqz_zpk(*zpk, worN=np.pi * frequencies)
    return -20 * np.log10(np.abs(response))


@pytest.mark.parametrize(
    ("btype", "wp", "ws", "analog"),
    [
        ("lowpass", 0.2, 0.3, False),
        ("highpass", 0.3, 0.2, False),
        ("bandpass", [0.2, 0.5], [0.1, 0.6], False),
        ("bandstop", [0.1, 0.6], [0.2, 0.5], False),
        ("lowpass", 1.0, 2.0, True),
        ("highpass", 2.0, 1.0, True),
        ("bandpass", [2.0, 5.0], [1.0, 8.0], True),
        ("bandstop", [1.0, 8.0], [2.0, 5.0], True),
    ],
)
@pytest.mark.parametrize(("gpass", "gstop"), [(3, 40), (0.5, 60)])
def test_design_meets_specification_with_lowest_order(
    btype, wp, ws, analog, gpass, gstop
):
    order, wn = cheb2ord(wp, ws, gpass, gstop, analog=analog)
    assert isinstance(order, int)
    assert np.shape(wn) == np.shape(wp)

    # The passband limit is used up at the tightest edge; what is gained by rounding the
    # order up goes into the stopband.
    passband_loss = loss_in_db(order, gstop, wn, btype, analog, wp)
    stopband_loss = loss_in_db(order, gstop, wn, btype, analog, ws)
    assert_allclose(passband_loss.max(), gpass, rtol=1e-3)
    assert stopband_loss.min() >= gstop - 1e-6

    # One order less loses too much, even with the stopband starting right at ws.
    lower_order_loss = loss_in_db(order - 1, gstop, ws, btype, analog, wp)
    assert lower_order_loss.max() > gpass


def test_analog_closed_form():
    # order >= acosh(sqrt((10**4 - 1) / (10**0.3 - 1))) / acosh(ws / wp) = 4.02
    ratio = math.acosh(math.sqrt((10**4 - 1) / (10**0.3 - 1)))
    assert math.ceil(ratio / math.acosh(2)) == 5

    order, wn = cheb2ord(1.0, 2.0, 3, 40, analog=True)
    assert order == 5
    assert_allclose(wn, math.cosh(ratio / 5))

    order, wn = cheb2ord(2.0, 1.0, 3, 40, analog=True)
    assert order == 5
    assert_allclose(wn, 2 / math.cosh(ratio / 5))


@pytest.mark.parametrize(
    ("wp", "ws"), [(100, 150), ([100, 250], [50, 300]), ([50, 300], [100, 250])]
)
def test_sampling_frequency_sets_the_frequency_units(wp, ws):
    nyquist = 500
    order, wn = cheb2ord(wp, ws, 3, 40, fs=2 * nyquist)
    expected_order, expected_wn = cheb2ord(
        np.divide(wp, nyquist), np.divide(ws, nyquist), 3, 40
    )
    assert order == expected_order
    assert_allclose(wn, nyquist * expected_wn)


def test_stricter_specification_needs_a_higher_order():
    order, _ = cheb2ord(0.2, 0.3, 3, 40)
    assert cheb2ord(0.2, 0.3, 3, 80)[0] > order  # more stopband attenuation
    assert cheb2ord(0.2, 0.3, 0.1, 40)[0] > order  # less passband loss
    assert cheb2ord(0.2, 0.22, 3, 40)[0] > order  # narrower transition band


@pytest.mark.parametrize(
    ("gpass", "gstop", "message"),
    [
        (0, 40, "gpass should be larger than 0"),
        (-3, 40, "gpass should be larger than 0"),
        (3, 0, "gstop should be larger than 0"),
        (3, -40, "gstop should be larger than 0"),
        (40, 3, "gpass should be smaller than gstop"),
    ],
)
def test_invalid_gains_are_rejected(gpass, gstop, message):
    with pytest.raises(ValueError, match=message):
        cheb2ord(0.2, 0.3, gpass, gstop)


def test_sampling_frequency_is_rejected_for_analog_filters():
    with pytest.raises(ValueError, match="fs cannot be specified for an analog filter"):
        cheb2ord(100, 150, 3, 40, analog=True, fs=1000)


def test_sampling_frequency_must_be_a_scalar():
    with pytest.raises(ValueError, match="single scalar"):
        cheb2ord(100, 150, 3, 40, fs=np.array([1000, 2000]))
