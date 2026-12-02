"""Sanity, planted-effect and null tests on small synthetic fixtures (offline)."""

import numpy as np
import pandas as pd
import pytest

from ripple import events
from ripple.studies import power

HORIZONS = {"h5": [1, 5], "h20": [1, 20]}


def test_market_model_recovers_beta_and_ar():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2018-01-01", periods=600)
    rm = rng.normal(0, 0.01, 600)
    r = 0.0005 + 1.5 * rm + rng.normal(0, 0.01, 600)
    close = pd.DataFrame(
        {"^IDX": 100 * np.cumprod(1 + rm), "A": 50 * np.cumprod(1 + r)}, index=dates
    )
    mm = events.market_model(close, "^IDX", [-250, -30], 200)
    beta = mm["beta"]["A"].dropna()
    assert len(beta) > 300
    assert abs(beta.mean() - 1.5) < 0.1
    sar = mm["sar"]["A"].dropna()
    assert abs(sar.mean()) < 0.1 and 0.9 < sar.std() < 1.15


def test_detect_events_filters():
    dates = pd.bdate_range("2020-01-01", periods=100)
    sar = pd.DataFrame(0.0, index=dates, columns=["A", "B"])
    sar.iloc[30, 0] = 5  # kept
    sar.iloc[40, 0] = -5  # within 20-day gap of previous -> dropped
    sar.iloc[60, 0] = 4  # kept
    sar.iloc[50, 1] = 6  # market-wide day -> dropped
    sar.iloc[95, 1] = 6  # not enough post-event days -> dropped
    mday = np.zeros(100, bool)
    mday[50] = True
    ev, counts = events.detect_events(sar, mday, 3.0, 20, 10, 20)
    assert counts == {"raw": 5, "after_market_filter": 4, "clean": 2}
    assert ev["pos"].tolist() == [30, 60] and ev["sign"].tolist() == [1, 1]


def _synthetic(seed=1, T=700, N=60, n_events=400):
    rng = np.random.default_rng(seed)
    ar = pd.DataFrame(rng.normal(0, 0.02, (T, N)), columns=[f"T{i}" for i in range(N)])
    group_of = pd.Series([f"g{i % 6}" for i in range(N)], index=ar.columns)
    ev = pd.DataFrame(
        {
            "pos": np.sort(rng.integers(10, T - 21, n_events)),
            "ticker": rng.choice(ar.columns, n_events),
            "sign": rng.choice([-1.0, 1.0], n_events),
        }
    )
    lookup = power.CarLookup(ar)
    pairs = power.build_pairs(ev, group_of, power.members_table(group_of), lookup, HORIZONS)
    return rng, ar, group_of, ev, lookup, pairs


def test_pairs_exclude_self_and_match_car():
    _, ar, group_of, ev, _, pairs = _synthetic()
    assert (pairs["peer"] != pairs["ticker"]).all()
    assert len(pairs) == len(ev) * 9  # 10 firms per group, minus the source
    row = pairs.iloc[0]
    expected = ar[row["peer"]].iloc[row["pos"] + 1 : row["pos"] + 6].sum()
    assert row["car_h5"] == pytest.approx(expected)


def test_planted_effect_is_recovered_and_zero_effect_has_correct_size():
    rng, *_, pairs = _synthetic()
    curve = power.power_curve(pairs, "car_h5", [0, 50, 300], 200, rng, 0.05)
    p = curve.set_index("effect_bps")["power_hit"]
    assert p[0] <= 0.12  # size close to alpha = 0.05
    assert p[300] >= 0.95
    assert abs(curve.set_index("effect_bps").loc[0, "hit_lift_pp"]) < 1
    m_bps, m_pp = power.mde(curve, "power_hit", 0.8)
    assert 0 < m_bps <= 300 and m_pp > 0


def test_null_tests_centre_on_half():
    rng, ar, group_of, ev, lookup, _ = _synthetic()
    shuffled = power.null_shuffled_edges(ev, group_of, lookup, HORIZONS, "car_h5", 100, rng)
    valid = np.arange(10, len(ar) - 21)
    dates = power.null_random_dates(ev, group_of, lookup, HORIZONS, "car_h5", valid, 100, rng)
    for null in (shuffled, dates):
        s = power.null_summary(null, 0.95)
        assert s["contains_half"]
        assert abs(s["mean_hit_rate"] - 0.5) < 0.01


def test_clustered_se_is_larger_when_pairs_share_dates():
    x = np.r_[np.ones(50), np.zeros(50)]
    _, se_iid = power.clustered_mean(x, np.arange(100))
    _, se_clustered = power.clustered_mean(x, np.array([0, 50]))
    assert se_clustered > se_iid


def test_balanced_hit_rate_removes_skew_and_sign_imbalance_bias():
    """Mirror of the Nifty finding: right-skewed CARs + 70% up-shocks bias the raw hit
    rate below 0.5 under no effect; the sign-balanced hit rate stays at 0.5."""
    rng = np.random.default_rng(3)
    P = 200_000
    car = rng.lognormal(0, 1, P) - np.exp(0.5)  # mean 0, median < 0 (right-skewed)
    sign = np.where(rng.random(P) < 0.7, 1.0, -1.0)
    pairs = pd.DataFrame({"pos": np.sort(rng.integers(0, 5000, P)), "car_h5": car, "sign": sign})
    res = power.hit_rate_test(pairs, "car_h5")
    assert res["raw_hit_rate"] < 0.47
    assert abs(res["hit_rate"] - 0.5) < 0.005
    assert abs(res["z"]) < 3
