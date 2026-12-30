import numpy as np
import pytest
from statsmodels.stats.nonparametric import rank_compare_2ordinal, rank_compare_2indep


def _expand(counts):
    # Turn category counts into raw ordinal observations 0, 1, 2, ...
    return np.repeat(np.arange(len(counts)), counts)


def test_identical_distributions_give_probability_one_half():
    res = rank_compare_2ordinal([5, 10, 5], [5, 10, 5])
    assert res.prob1 == pytest.approx(0.5)
    assert res.prob2 == pytest.approx(0.5)
    assert res.somersd1 == pytest.approx(0.0, abs=1e-12)


def test_probabilities_sum_to_one():
    res = rank_compare_2ordinal([3, 7, 2, 8], [6, 1, 9, 4])
    assert res.prob1 + res.prob2 == pytest.approx(1.0)
    assert res.somersd1 == pytest.approx(2 * res.prob1 - 1)


def test_sample1_all_higher_gives_probability_one():
    res = rank_compare_2ordinal([0, 0, 10], [10, 0, 0])
    assert res.prob1 == pytest.approx(1.0)
    assert res.somersd1 == pytest.approx(1.0)


def test_matches_general_two_independent_samples_function():
    c1 = [4, 9, 12, 3]
    c2 = [7, 5, 2, 10]
    ordinal = rank_compare_2ordinal(c1, c2)
    general = rank_compare_2indep(_expand(c1), _expand(c2))
    assert ordinal.prob1 == pytest.approx(general.prob1, rel=1e-10)
    assert ordinal.df == pytest.approx(general.df, rel=1e-8)


def test_ddof_argument_changes_degrees_of_freedom():
    c1 = [4, 9, 12, 3]
    c2 = [7, 5, 2, 10]
    res1 = rank_compare_2ordinal(c1, c2, ddof=1)
    res0 = rank_compare_2ordinal(c1, c2, ddof=0)
    assert res1.df != pytest.approx(res0.df)
    assert res1.prob1 == pytest.approx(res0.prob1)
