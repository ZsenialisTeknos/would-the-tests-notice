import numpy as np
from climate import monthly_mean, monthly_spread


def test_mean_of_a_full_month():
    assert np.isclose(monthly_mean([20.0, 22.0, 24.0]), 22.0)


def test_mean_with_equal_uncertainty():
    assert np.isclose(monthly_mean([20.0, 22.0, 24.0], [0.5, 0.5, 0.5]), 22.0)


def test_spread_is_positive():
    assert monthly_spread([20.0, 22.0, 24.0]) > 0
