import numpy as np
import pytest
from scipy import signal
from scipy.signal import cheb2ord


def _gain_db(b, a, freq_norm):
    # freq_norm is in half-cycles per sample (Nyquist = 1).
    _, h = signal.freqz(b, a, worN=np.pi * np.atleast_1d(freq_norm))
    return 20 * np.log10(np.abs(h))


def test_bandstop_spec_is_met_by_returned_order():
    wp, ws = [0.1, 0.6], [0.2, 0.5]
    gpass, gstop = 3, 60
    N, Wn = cheb2ord(wp, ws, gpass, gstop)
    b, a = signal.cheby2(N, gstop, Wn, btype="bandstop")
    # Passband edges lose at most gpass dB.
    assert np.all(_gain_db(b, a, wp) >= -gpass - 0.05)
    # Stopband edges are attenuated by at least gstop dB.
    assert np.all(_gain_db(b, a, ws) <= -gstop + 0.5)


def test_lowpass_spec_is_met_by_returned_order():
    N, Wn = cheb2ord(0.2, 0.3, 3, 40)
    b, a = signal.cheby2(N, 40, Wn, btype="lowpass")
    assert _gain_db(b, a, 0.2)[0] >= -3 - 0.05
    assert _gain_db(b, a, 0.3)[0] <= -40 + 0.5


def test_tighter_stopband_needs_higher_order():
    loose, _ = cheb2ord(0.2, 0.3, 3, 30)
    tight, _ = cheb2ord(0.2, 0.3, 3, 60)
    assert tight > loose


def test_returns_integer_order_and_positive_order():
    N, Wn = cheb2ord(0.2, 0.3, 1, 40)
    assert isinstance(N, (int, np.integer))
    assert N >= 1


def test_fs_argument_scales_frequencies():
    N1, Wn1 = cheb2ord(0.2, 0.3, 3, 40)
    fs = 1000.0
    N2, Wn2 = cheb2ord(0.2 * fs / 2, 0.3 * fs / 2, 3, 40, fs=fs)
    assert N1 == N2
    assert np.allclose(np.asarray(Wn2) * 2 / fs, np.asarray(Wn1))


def test_analog_filter_returns_order_and_natural_frequency():
    N, wn = cheb2ord(100.0, 200.0, 3, 40, analog=True)
    assert N >= 1
    assert np.all(np.asarray(wn) > 0)
