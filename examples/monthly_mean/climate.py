import numpy as np


def monthly_mean(daily, uncertainty=None):
    """Mean temperature of a month in degrees Celsius.

    daily: one value per day, nan for days without data.
    uncertainty: standard error of each day; days with a smaller error count more.
    """
    daily = np.asarray(daily, dtype=float)
    if uncertainty is None:
        return np.nanmean(daily)
    valid = ~np.isnan(daily)
    weight = 1 / np.asarray(uncertainty, dtype=float)[valid] ** 2
    return np.average(daily[valid], weights=weight)


def monthly_spread(daily):
    """Sample standard deviation of the daily values, days without data are left out."""
    return np.nanstd(np.asarray(daily, dtype=float), ddof=1)
