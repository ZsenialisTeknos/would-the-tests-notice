"""Tests for statsmodels.stats.nonparametric.rank_compare_2ordinal."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import stats
from statsmodels.stats.nonparametric import rank_compare_2indep, rank_compare_2ordinal

COUNT1 = [3, 5, 9, 8]
COUNT2 = [7, 8, 4, 1]


def observations(counts):
    """Raw ordinal data (category numbers) with the given counts."""
    return np.repeat(np.arange(len(counts)), counts)


def test_small_example_worked_by_hand():
    # Sample 1 is [1, 1, 2, 2] and sample 2 is [0, 0, 1, 2]. The share of the other
    # sample below each observation, counting ties as half, is
    #   sample 1: 5/8, 5/8, 7/8, 7/8   mean 3/4, variance 1/64
    #   sample 2: 0, 0, 1/4, 3/4       mean 1/4, variance 3/32
    res = rank_compare_2ordinal([0, 2, 2], [2, 1, 1])
    assert_allclose([res.prob1, res.prob2], [3 / 4, 1 / 4])
    assert_allclose([res.somersd1, res.somersd2], [1 / 2, -1 / 2])
    assert_allclose([res.var1, res.var2], [1 / 64, 3 / 32])
    assert_allclose(res.var_prob, (1 / 64 + 3 / 32) / 3)
    assert_allclose(res.var, 8 * res.var_prob)
    assert_allclose(res.df, 147 / 37)  # Welch-Satterthwaite
    assert (res.nobs_1, res.nobs_2, res.nobs) == (4, 4, 8)


def test_ddof_changes_the_variance_denominator():
    res = rank_compare_2ordinal(COUNT1, COUNT2, ddof=0)
    default = rank_compare_2ordinal(COUNT1, COUNT2)
    assert_allclose(res.var_prob, res.var1 / 25 + res.var2 / 20)
    assert_allclose(default.var_prob, res.var1 / 24 + res.var2 / 19)
    assert_allclose(res.prob1, default.prob1)


@pytest.mark.parametrize("use_t", [True, False])
def test_matches_rank_compare_2indep_on_raw_data(use_t):
    res = rank_compare_2ordinal(COUNT1, COUNT2, use_t=use_t)
    expected = rank_compare_2indep(
        observations(COUNT1), observations(COUNT2), use_t=use_t
    )
    # var1 and var2 are left out: the two functions scale them differently.
    for name in ("prob1", "prob2", "somersd1", "somersd2", "var", "var_prob", "nobs"):
        assert_allclose(getattr(res, name), getattr(expected, name), err_msg=name)
    assert_allclose(res.conf_int(), expected.conf_int())


@pytest.mark.parametrize(("use_t", "distribution"), [(True, "t"), (False, "normal")])
def test_matches_scipy_brunner_munzel_test(use_t, distribution):
    res = rank_compare_2ordinal(COUNT1, COUNT2, use_t=use_t).test_prob_superior()
    expected = stats.brunnermunzel(
        observations(COUNT1), observations(COUNT2), distribution=distribution
    )
    # SciPy's statistic is positive when the second sample is larger.
    assert_allclose(res.statistic, -expected.statistic)
    assert_allclose(res.pvalue, expected.pvalue)


def test_use_t_selects_the_confidence_interval_distribution():
    with_t = rank_compare_2ordinal(COUNT1, COUNT2)  # use_t=True is the default
    with_z = rank_compare_2ordinal(COUNT1, COUNT2, use_t=False)
    std_err = np.sqrt(with_t.var_prob)
    for res, quantile in (
        (with_t, stats.t.ppf(0.975, with_t.df)),
        (with_z, stats.norm.ppf(0.975)),
    ):
        half_width = quantile * std_err
        assert_allclose(
            res.conf_int(), [res.prob1 - half_width, res.prob1 + half_width]
        )


def test_same_distribution_in_both_samples():
    res = rank_compare_2ordinal([3, 5, 2], [6, 10, 4])
    assert_allclose(res.prob1, 0.5)
    assert_allclose(res.prob2, 0.5)
    assert_allclose(res.somersd1, 0, atol=1e-12)
    assert_allclose(res.test_prob_superior().pvalue, 1)


def test_swapping_the_samples_mirrors_the_result():
    res = rank_compare_2ordinal(COUNT1, COUNT2)
    swapped = rank_compare_2ordinal(COUNT2, COUNT1)
    assert res.prob1 > 0.5  # sample 1 has more observations in the high categories
    assert_allclose(swapped.prob1, res.prob2)
    assert_allclose(swapped.prob1, 1 - res.prob1)
    assert_allclose(swapped.var_prob, res.var_prob)
    assert_allclose(swapped.df, res.df)


def test_category_empty_in_both_samples_has_no_effect():
    res = rank_compare_2ordinal([3, 5, 0, 9, 8], [7, 8, 0, 4, 1])
    expected = rank_compare_2ordinal(COUNT1, COUNT2)
    assert_allclose(res.prob1, expected.prob1)
    assert_allclose(res.var_prob, expected.var_prob)
    assert_allclose(res.df, expected.df)


def test_different_number_of_categories_is_rejected():
    with pytest.raises(ValueError):
        rank_compare_2ordinal([1, 2, 3], [1, 2])
