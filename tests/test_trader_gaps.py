"""Offline tests: positions import, earnings radar, market-hours shocks, news homonyms."""

import numpy as np
import pandas as pd

from ripple.data.company_text import name_variants
from ripple.live import brokers, earnings, intraday, news


def test_positions_map_futures_to_stock_and_skip_options():
    pos = [
        {
            "tradingsymbol": "TATASTEEL26DECFUT",
            "exchange": "NFO",
            "quantity": -550,
            "last_price": 160.0,
        },
        {"tradingsymbol": "INFY", "exchange": "NSE", "quantity": 10, "last_price": 1500.0},
        {"trading_symbol": "BANKNIFTY26DEC50000PE", "exchange": "NFO", "quantity": 15},
        {"tradingsymbol": "NIFTY26DECFUT", "exchange": "NFO", "quantity": 75},
        {"tradingsymbol": "GOLDPETAL26DECFUT", "exchange": "MCX", "quantity": 1},
        {"tradingsymbol": "SBIN", "exchange": "NSE", "quantity": 0, "last_price": 800.0},
    ]
    rows, skipped = brokers.positions_to_rows(pos)
    h = brokers.to_holdings(rows, "zerodha").set_index("ticker")["value"]
    assert h.to_dict() == {"INFY.NS": 15000.0, "TATASTEEL.NS": -88000.0}  # short future
    assert len(skipped) == 3 and any("option" in s for s in skipped)


def test_earnings_radar_lists_holding_and_linked_reports():
    links = pd.DataFrame(
        {"src": ["B", "C"], "peer": ["A", "A"], "relation": ["competitor", "peer"]}
    )
    dates = pd.DataFrame(
        {
            "ticker": ["A", "B", "C"],
            "date": pd.to_datetime(["2026-12-10", "2026-12-03", "2027-03-01"]),
        }
    )
    r = earnings.radar(["A"], links, dates, "2026-12-01")
    assert list(r["reports"]) == ["B", "A"] and list(r["days_away"]) == [2, 9]


def test_intraday_flags_only_new_firm_specific_shocks():
    t = pd.date_range("2026-12-01 09:15", periods=20, freq="15min", tz="Asia/Kolkata")
    prev = pd.Timestamp("2026-11-30 15:15", tz="Asia/Kolkata")
    idx = t.insert(0, prev)
    close = pd.DataFrame({"A": 100.0, "B": 100.0, "C": 100.0, "^NSEI": 100.0}, index=idx)
    close.loc[t[-3:], "A"] = 106.0  # A jumps 6% late in the session
    close.loc[t[2:], "C"] = 95.0  # C fell early: already a shock 3 hours ago
    beta = pd.Series(1.0, index=["A", "B", "C"])
    sigma = pd.Series(1.5, index=["A", "B", "C"])
    mw = {"share_sigma": 2.0, "max_share_shocked": 0.9, "index_abs": 0.03}
    s, market_wide = intraday.detect(close, "^NSEI", beta, sigma, pd.Timedelta(hours=3), mw)
    assert list(s["ticker"]) == ["A"] and not market_wide and np.isclose(s["move"].iloc[0], 0.06)
    links = pd.DataFrame({"src": ["A"], "peer": ["B"], "relation": ["supply_chain"]})
    hits = intraday.touched(s, links, {"B"})
    msg = intraday.text(s, hits, {"A": "Alpha"}, "nifty200")
    assert "up 6.0% vs the market" in msg and "your B (supply chain)" in msg


def test_news_drops_homonyms_and_holdings_filler():
    def ok(title, ticker, firm):
        return news.relevant(title, ticker, name_variants(firm))

    assert not ok(
        "Anton Spycher Obituary (2026) - Corning, NY - Funeral Home", "GLW", "Corning Inc."
    )
    assert not ok("Dos Duo presents Tech Humana at Rimessa Fab in Rome", "HUM", "Humana")
    assert not ok(
        "Darden Restaurants $DRI Shares Acquired by Goldman Sachs", "DRI", "Darden Restaurants"
    )
    assert ok("Humana shares fall after Medicare rate update", "HUM", "Humana")
    assert ok(
        "Bajaj Auto Two-Wheeler Sales Rise 1% in November", "BAJAJ-AUTO.NS", "Bajaj Auto Ltd."
    )
