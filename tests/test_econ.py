"""Offline tests for the economic-value study."""

import numpy as np

from ripple.models import econ


def test_ewma_uses_only_past_returns():
    rng = np.random.default_rng(0)
    ar = rng.normal(0, 0.01, (200, 2))
    v = econ.ewma_var(ar)
    ar2 = ar.copy()
    ar2[150:] *= 10  # change the future
    v2 = econ.ewma_var(ar2)
    assert np.allclose(v[:151], v2[:151]) and not np.allclose(v[152], v2[152])


def test_fit_k_finds_the_exponent_that_explains_variance():
    rng = np.random.default_rng(1)
    base = np.full((4000, 1), 1e-4)
    ratio = np.exp(rng.normal(0, 0.5, (4000, 1)))
    ar = rng.normal(0, 1, (4000, 1)) * np.sqrt(base * ratio**1.0)
    k = econ.fit_k(base, ratio, ar, np.ones_like(ar, bool))
    assert abs(k - 1.0) < 0.15


def test_inverse_vol_portfolio_prefers_low_variance_names():
    var = np.tile([1e-4, 4e-4], (300, 1))
    rng = np.random.default_rng(2)
    A = rng.normal(0, 1, (300, 2)) * np.sqrt(var)
    test = np.ones_like(A, bool)
    import pandas as pd

    s = econ.portfolio_stats("u", "x", var, A, test, pd.bdate_range("2020-01-01", periods=300))
    assert 0 < s["ann_vol_pct"] < 100 * 0.01 * np.sqrt(252) and s["daily_turnover"] == 0
