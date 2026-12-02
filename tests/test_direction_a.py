"""Offline test of the Direction A trade arithmetic (synthetic prices)."""

import numpy as np
import pandas as pd
import pytest

from ripple.studies import direction_a as da
from ripple.studies import graphs


def test_trade_enters_next_open_exits_day5_close_beta_hedged_signed():
    idx = pd.bdate_range("2024-01-01", periods=30)
    close = pd.DataFrame({"SRC": 100.0, "NEW": 100.0, da.INDEX: 1000.0}, index=idx)
    opn = close.copy()
    opn.loc[idx[11], "NEW"] = 50.0  # day-1 open (shock on day 10)
    close.loc[idx[15], "NEW"] = 55.0  # day-5 close: +10% from the open
    opn.loc[idx[11], da.INDEX] = 1000.0
    close.loc[idx[15], da.INDEX] = 1020.0  # index +2% over the same window
    ar = pd.DataFrame(0.0, index=idx, columns=["SRC", "NEW"])
    mm = {"ar": ar, "beta": pd.DataFrame(1.5, index=idx, columns=["SRC", "NEW"])}
    edges = pd.DataFrame({"ticker_a": ["NEW"], "ticker_b": ["SRC"], "mult": [1]})
    d = graphs.directed(edges)
    d = d[d["peer"] == "NEW"]
    for sign, want in ((1.0, 0.10 - 1.5 * 0.02), (-1.0, -(0.10 - 1.5 * 0.02))):
        ev = pd.DataFrame({"pos": [10], "ticker": ["SRC"], "sign": [sign], "date": [idx[10]]})
        p = da.trades(ev, d, mm, opn, close, cost=0.005)
        assert p["gross"].iloc[0] == pytest.approx(want)
        assert p["net"].iloc[0] == pytest.approx(want - 0.005)
    assert np.isfinite(p["car_h5"].iloc[0])
