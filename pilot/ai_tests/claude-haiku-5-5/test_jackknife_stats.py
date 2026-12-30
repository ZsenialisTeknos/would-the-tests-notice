import numpy as np
import pytest
from scipy import stats

from astropy.stats import jackknife_stats


def test_mean_estimate_equals_sample_mean():
    data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    estimate, bias, std_err, conf = jackknife_stats(data, np.mean)
    assert estimate == pytest.approx(np.mean(data))
    assert bias == pytest.approx(0.0, abs=1e-12)


def test_std_err_of_mean_matches_classic_formula():
    data = np.array([2.0, 4.0, 7.0, 9.0, 13.0, 20.0])
    _, _, std_err, _ = jackknife_stats(data, np.mean)
    expected = np.std(data, ddof=1) / np.sqrt(len(data))
    assert std_err == pytest.approx(expected, rel=1e-10)


def test_confidence_interval_uses_normal_quantile():
    data = np.array([2.0, 4.0, 7.0, 9.0, 13.0, 20.0])
    estimate, _, std_err, conf = jackknife_stats(data, np.mean, confidence_level=0.95)
    z = stats.norm.ppf(0.975)
    assert conf[0] == pytest.approx(estimate - z * std_err, rel=1e-6)
    assert conf[1] == pytest.approx(estimate + z * std_err, rel=1e-6)
    assert conf[0] < estimate < conf[1]


def test_wider_confidence_level_gives_wider_interval():
    data = np.array([2.0, 4.0, 7.0, 9.0, 13.0, 20.0])
    _, _, _, conf90 = jackknife_stats(data, np.mean, confidence_level=0.90)
    _, _, _, conf99 = jackknife_stats(data, np.mean, confidence_level=0.99)
    assert (conf99[1] - conf99[0]) > (conf90[1] - conf90[0])


def test_vector_valued_statistic_returns_per_component_results():
    data = np.array([1.0, 2.0, 3.0, 4.0, 10.0])

    def two_stats(x):
        return np.array([np.mean(x), np.max(x)])

    estimate, bias, std_err, conf = jackknife_stats(data, two_stats)
    assert estimate.shape == (2,)
    assert std_err.shape == (2,)
    assert conf.shape == (2, 2)


def test_empty_data_raises():
    with pytest.raises(ValueError):
        jackknife_stats(np.array([]), np.mean)
