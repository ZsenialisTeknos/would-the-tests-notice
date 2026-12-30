import numpy as np
import pytest
from scipy.stats import bartlett


A = [8.88, 9.12, 9.04, 8.98, 9.00, 9.08, 9.01, 8.85, 9.06, 8.99]
B = [8.88, 8.95, 9.29, 9.44, 9.15, 9.58, 8.36, 9.18, 8.67, 9.05]
C = [8.95, 9.12, 8.95, 8.85, 9.03, 8.84, 9.07, 8.98, 8.86, 8.98]


def test_documented_example_statistic_and_pvalue():
    res = bartlett(A, B, C)
    assert res.pvalue == pytest.approx(1.1254782518834628e-05, rel=1e-6)
    assert res.statistic > 0


def test_statistic_matches_manual_formula_for_two_samples():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = np.array([1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0])
    n = np.array([len(x), len(y)])
    ssq = np.array([np.var(x, ddof=1), np.var(y, ddof=1)])
    k = 2
    ntot = n.sum()
    spsq = np.sum((n - 1) * ssq) / (ntot - k)
    numer = (ntot - k) * np.log(spsq) - np.sum((n - 1) * np.log(ssq))
    denom = 1 + (1 / (3 * (k - 1))) * (np.sum(1 / (n - 1)) - 1 / (ntot - k))
    res = bartlett(x, y)
    assert res.statistic == pytest.approx(numer / denom, rel=1e-10)


def test_equal_variances_give_large_pvalue():
    rng = np.random.default_rng(42)
    s1 = rng.normal(0, 1, 200)
    s2 = rng.normal(5, 1, 200)
    s3 = rng.normal(-3, 1, 200)
    res = bartlett(s1, s2, s3)
    assert res.pvalue > 0.01


def test_unequal_variances_give_small_pvalue():
    rng = np.random.default_rng(7)
    s1 = rng.normal(0, 1, 300)
    s2 = rng.normal(0, 5, 300)
    res = bartlett(s1, s2)
    assert res.pvalue < 0.001


def test_statistic_is_non_negative():
    res = bartlett([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0, 10.0])
    assert res.statistic >= 0
    assert 0 <= res.pvalue <= 1
