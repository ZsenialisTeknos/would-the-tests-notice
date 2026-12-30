"""Tests for scipy.stats.bartlett.

The samples are floats on purpose: SciPy 1.18.1 raises "cannot convert float NaN to
integer" when every sample has an integer dtype.
"""

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import bartlett

A = [1.0, 2.0, 3.0]  # n = 3, variance 1
B = [2.0, 4.0, 6.0, 8.0, 10.0]  # n = 5, variance 10
C = [0.0, 2.0, 4.0]  # n = 3, variance 4


def test_two_samples_worked_by_hand():
    # Pooled variance (2 * 1 + 4 * 10) / 6 = 7
    correction = 1 + (1 / 2 + 1 / 4 - 1 / 6) / 3
    statistic = (6 * math.log(7) - 4 * math.log(10)) / correction
    result = bartlett(A, B)
    assert_allclose(result.statistic, statistic)
    # chi-squared survival function with 1 degree of freedom
    assert_allclose(result.pvalue, math.erfc(math.sqrt(statistic / 2)))


def test_three_samples_worked_by_hand():
    # Pooled variance (2 * 1 + 4 * 10 + 2 * 4) / 8 = 6.25
    correction = 1 + (1 / 2 + 1 / 4 + 1 / 2 - 1 / 8) / 6
    statistic = (
        8 * math.log(6.25) - 4 * math.log(10) - 2 * math.log(4)
    ) / correction
    result = bartlett(A, B, C)
    assert_allclose(result.statistic, statistic)
    # chi-squared survival function with 2 degrees of freedom
    assert_allclose(result.pvalue, math.exp(-statistic / 2))


def test_documented_example():
    a = [8.88, 9.12, 9.04, 8.98, 9.00, 9.08, 9.01, 8.85, 9.06, 8.99]
    b = [8.88, 8.95, 9.29, 9.44, 9.15, 9.58, 8.36, 9.18, 8.67, 9.05]
    c = [8.95, 9.12, 8.95, 8.85, 9.03, 8.84, 9.07, 8.98, 8.86, 8.98]
    _, pvalue = bartlett(a, b, c)
    assert_allclose(pvalue, 1.1254782518834628e-05, rtol=1e-8)


def test_equal_variances():
    result = bartlett(A, [11.0, 12.0, 13.0], [-3.0, -2.0, -1.0])
    assert result.statistic >= 0
    assert_allclose(result.statistic, 0, atol=1e-12)
    assert_allclose(result.pvalue, 1)


def test_invariant_to_shift_common_scale_and_sample_order():
    expected = bartlett(A, B, C)
    shifted = bartlett(np.array(A) + 100, B, np.array(C) - 7)
    scaled = bartlett(*(5 * np.array(sample) for sample in (A, B, C)))
    reordered = bartlett(C, A, B)
    for result in (shifted, scaled, reordered):
        assert_allclose(result, expected)


def test_axis():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(3, 6))
    y = rng.normal(scale=2, size=(3, 8))
    rows = [bartlett(x[i], y[i]) for i in range(3)]
    statistics = [row.statistic for row in rows]
    pvalues = [row.pvalue for row in rows]

    by_row = bartlett(x, y, axis=1)
    assert_allclose(by_row.statistic, statistics)
    assert_allclose(by_row.pvalue, pvalues)

    by_column = bartlett(x.T, y.T)  # axis=0 is the default
    assert_allclose(by_column.statistic, statistics)
    assert_allclose(by_column.pvalue, pvalues)

    assert_allclose(bartlett(x, y, axis=None), bartlett(x.ravel(), y.ravel()))


def test_nan_policy():
    with_nan = [1.0, 2.0, np.nan, 3.0]
    assert np.all(np.isnan(bartlett(with_nan, B)))
    assert_allclose(bartlett(with_nan, B, nan_policy="omit"), bartlett(A, B))
    with pytest.raises(ValueError, match="nan"):
        bartlett(with_nan, B, nan_policy="raise")


def test_empty_sample_gives_nan_with_a_warning():
    with pytest.warns(RuntimeWarning, match="too small"):
        result = bartlett(A, [])
    assert np.all(np.isnan(result))


def test_needs_at_least_two_samples():
    with pytest.raises(ValueError, match="at least two"):
        bartlett(A)
