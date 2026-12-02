import numpy as np
import pandas as pd

from ripple.models import challengers as c
from ripple.models import hawkes as hk


def _data(T=300, n=12, seed=0):
    rng = np.random.default_rng(seed)
    sar = pd.DataFrame(rng.standard_t(4, (T, n)), index=pd.bdate_range("2017-01-02", periods=T))
    W = {"peer": (rng.random((n, n)) < 0.2).astype(float)}
    return sar, W


def test_features_use_only_past_days():
    sar, W = _data()
    N, _ = hk.events(sar)
    F, names, graph = c.features(sar, N, W)
    sar2 = sar.copy()
    sar2.iloc[-1] = 50.0  # a huge move on the last day must not leak into that day's row
    N2, _ = hk.events(sar2)
    F2, _, _ = c.features(sar2, N2, W)
    assert np.allclose(F[-1], F2[-1])
    assert np.allclose(F[:-1], F2[:-1])
    assert set(graph) <= set(names) and len(graph) == 4


def test_newey_west_matches_iid_case():
    rng = np.random.default_rng(1)
    a = rng.normal(0.01, 1, (2000, 5))
    b = np.zeros_like(a)
    t_nw = c.newey_west_t(a, b, lags=0)
    t_cl = hk.gain_test(a, b)["t"]
    assert abs(t_nw - t_cl) / abs(t_cl) < 0.01


def test_bern_ll_matches_hawkes_likelihood():
    lam = np.array([0.05, 0.3])
    y = np.array([1.0, 0.0])
    p = -np.expm1(-lam)
    hawkes = y * np.log(-np.expm1(-lam)) - (1 - y) * lam
    assert np.allclose(c.bern_ll(p, y), hawkes)
