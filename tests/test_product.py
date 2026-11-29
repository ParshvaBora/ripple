"""Offline tests for the product layer: ripple risk, portfolio view, book digest."""

import numpy as np
import pandas as pd

from ripple.monitor import notify, portfolio, risk


def _sar():
    idx = pd.bdate_range("2026-01-01", periods=120)
    rng = np.random.default_rng(0)
    s = pd.DataFrame(rng.normal(0, 0.7, (120, 4)), index=idx, columns=list("ABCD"))
    s.iloc[-1, 0] = 4.0  # A shocked on the last day
    return s


PARAMS = {"channels": ["self", "mkt", "peer"], "c": 1.0, "a": [0.2, 0.3, 0.5], "b": [0.5, 0.5, 0.5]}


def test_neighbour_shock_raises_tomorrows_risk_and_is_attributed():
    s = _sar()
    W = np.zeros((4, 4))
    W[1, 0] = W[0, 1] = 1.0  # A - B linked; C, D not
    r = risk.forecast(s, {"peer": W}, PARAMS).set_index("ticker")
    assert r.at["B", "p_1d"] > r.at["C", "p_1d"] and r.at["B", "graph_share"] > 0
    d = risk.drivers(s, {"peer": W}, PARAMS)
    assert ((d["ticker"] == "B") & (d["driver"] == "A") & (d["days_ago"] == 1)).any()


def test_chain_lists_next_hop_only_after_a_reaction():
    s = _sar()
    s.iloc[-1, 1] = 2.5  # B (direct link of A) reacted
    adj = {"A": {"B", "C"}, "B": {"A", "D"}, "C": {"A"}, "D": {"B"}}
    rk = pd.DataFrame({"ticker": list("ABCD"), "multiple": [1, 1, 1, 2.0], "p_5d": 0.2})
    sh = pd.DataFrame({"date": [s.index[-1]], "src": ["A"], "sar": [4.0]})
    ch = risk.chains(s, sh, adj, rk)
    assert set(ch.loc[ch["hop1"] == "B", "hop2"]) == {"D"}
    assert ch.loc[ch["hop1"] == "C", "hop2"].isna().all()


def test_portfolio_resolves_tickers_flags_path_and_trims_only_direct_links():
    rk = pd.DataFrame(
        {
            "ticker": ["TATASTEEL.NS", "AAPL", "MSFT"],
            "name": ["T", "A", "M"],
            "market": ["nifty200", "sp500", "sp500"],
            "p_1d": [0.15, 0.05, 0.04],
            "multiple": [2.5, 1.0, 0.8],
            "p_5d": [0.4, 0.2, 0.1],
            "graph_share": [0.3, 0.0, 0.0],
            "drivers": ["JSW", "", ""],
            "sigma_pct": [1.4, 1.5, 1.2],
        }
    )
    al = pd.DataFrame(
        {
            "source": ["live"],
            "date": ["2026-11-25"],
            "peer": ["AAPL"],
            "src": ["HPQ"],
            "expected_pct": [25.0],
            "relation": ["peer"],
            "reason": ["r"],
        }
    )
    h = portfolio.parse("TATASTEEL:100, AAPL:50, MSFT:50, NOPE:1")
    t, s = portfolio.book(h, rk, al, since="2026-11-20")
    st = dict(zip(t["ticker"], t["status"], strict=True))
    assert st == {"TATASTEEL.NS": "in path", "AAPL": "in path", "MSFT": "normal"}
    trim = dict(zip(t["ticker"], t["trim_pct"], strict=True))
    assert trim["AAPL"] == 100 * (1 - 1 / 1.25) and trim["TATASTEEL.NS"] == 0
    assert s["not_covered"] == ["NOPE"]
    text = notify.portfolio_digest(t, s, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {})
    assert "TATASTEEL.NS" in text and "trim ~20%" in text and "not advice" in text
    calm = t.assign(status="normal")
    assert (
        notify.portfolio_digest(calm, s, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {}) is None
    )
