"""Offline tests for the frontend helpers: holdings-file import and chart builders."""

import pandas as pd

from ripple.live import brokers
from ripple.ui import charts


def test_kite_style_export_uses_current_value():
    raw = (
        b'"Instrument","Qty.","Avg. cost","LTP","Invested","Cur. val","P&L"\n'
        b'"TATASTEEL","100","140.5","150","14050","15,000","950"\n'
        b'"GOLDBEES-BE","10","50","55","500","550","50"\n'
    )
    h, skipped = brokers.from_export(raw)
    assert dict(zip(h["ticker"], h["value"], strict=True)) == {
        "GOLDBEES": 550.0,
        "TATASTEEL": 15000.0,
    }
    assert skipped == []


def test_console_style_export_finds_header_and_uses_qty_times_price():
    raw = (
        b"Client ID,AB1234\n"
        b"Statement,Holdings as on 2026-11-30\n"
        b"\n"
        b"Symbol,ISIN,Sector,Quantity Available,Average Price,Previous Closing Price\n"
        b"JSWSTEEL,INE019A01038,Metals,20,800,1000\n"
        b"Total,,,,,\n"
    )
    h, skipped = brokers.from_export(raw)
    assert list(h["ticker"]) == ["JSWSTEEL"] and h["value"].iloc[0] == 20000.0
    assert skipped == ["TOTAL"]


def test_charts_build_valid_specs():
    t = pd.DataFrame(
        {
            "holding": ["A", "B"],
            "status": ["in path", "normal"],
            "p_1d": [0.08, 0.03],
            "p_usual": [0.04, 0.03],
            "bad_week": [500.0, 200.0],
            "bad_week_txt": ["$500", "$200"],
        }
    )
    days = pd.Series(pd.to_datetime(["2026-11-03", "2026-11-03", "2026-06-01"]))
    for c in (
        charts.chance_bars(t),
        charts.risk_donut(t, "$700"),
        charts.shock_calendar(days, pd.Timestamp("2026-11-30")),
        charts.status_strip({"moved": 3, "not yet": 2, "stayed calm": 0}),
    ):
        assert c.to_dict()["$schema"].startswith("https://vega.github.io/schema/vega-lite")


def test_quotes_summarise_uses_each_tickers_own_session_and_previous_close():
    from ripple.live import quotes

    ix = pd.DatetimeIndex(["2026-12-01 09:35", "2026-12-01 09:40"], tz="US/Eastern")
    intraday = pd.DataFrame({"A": [101.0, 102.0], "B": [float("nan")] * 2}, index=ix)
    daily = pd.DataFrame(
        {"A": [99.0, 100.0, 102.0], "B": [50.0, 55.0, float("nan")]},
        index=pd.DatetimeIndex(["2026-11-27", "2026-11-30", "2026-12-01"]),
    )
    s = quotes.summarise(intraday, daily).set_index("ticker")
    assert s.at["A", "price"] == 102.0 and abs(s.at["A", "change_pct"] - 2.0) < 1e-9
    assert s.at["A", "spark"] == [100.0, 101.0, 102.0]
    # B has no bars today: last close vs the one before
    assert s.at["B", "price"] == 55.0 and abs(s.at["B", "change_pct"] - 10.0) < 1e-9
    c = charts.price_area(pd.Series([1.0, 2.0], index=ix), 1.5, True)
    assert "layer" in c.to_dict()


def test_filing_labels_and_flags():
    from ripple.live import filings

    assert filings.label("8-K", "4.02,9.01") == (
        "Past financial statements can no longer be relied on (restatement)",
        "red",
    )
    assert filings.label("8-K", "2.02,9.01") == ("Results of operations", "")
    assert filings.label("NT 10-K", "")[1] == "red"
    assert filings.label("8-K", "4.01")[1] == "amber"
    assert filings.label("10-K/A", "")[1] == "amber"
    assert "symbol=TATASTEEL" in filings.india_links("TATASTEEL.NS")["NSE announcements"]


def test_tradingview_symbols_and_widget():
    from ripple.live import quotes

    assert quotes.tv_symbol("TATASTEEL.NS") == "BSE:TATASTEEL"
    assert quotes.tv_symbol("M&M.NS") == "BSE:M_M"
    assert quotes.tv_symbol("BRK-B") == "BRK.B"
    assert not set(quotes.tv_symbol('AAPL"><script>')) & set("<>\"'")  # no markup
    html = quotes.tv_widget("BSE:TATASTEEL")
    assert '"symbol": "BSE:TATASTEEL"' in html and "html,body{height:100%" in html


def test_performance_strip_uses_live_price():
    import pandas as pd

    from ripple.live import quotes

    idx = pd.bdate_range("2025-12-01", "2026-12-01")
    d = pd.Series(100.0, index=idx)
    d.iloc[-1] = float("nan")  # today's daily bar not in yet
    p = quotes.performance(d, None, last=110.0, day=idx[-1].date())
    assert abs(p["5D"] - 10) < 1e-9 and abs(p["1Y"] - 10) < 1e-9


def test_results_radar_handles_no_upcoming_dates():
    import pandas as pd

    from ripple.live import earnings

    links = pd.DataFrame({"src": ["MSFT"], "peer": ["AAPL"], "relation": ["peer"]})
    today = pd.Timestamp("2026-12-01")
    empty = earnings.radar(["AAPL"], links, pd.DataFrame(columns=["ticker", "date"]), today)
    assert empty.empty and "days_away" in empty
    far = pd.DataFrame({"ticker": ["MSFT"], "date": [pd.Timestamp("2027-06-01")]})
    assert earnings.radar(["AAPL"], links, far, today).empty
    tz = pd.DataFrame({"ticker": ["MSFT"], "date": [pd.Timestamp("2026-12-10", tz="UTC")]})
    r = earnings.radar(["AAPL"], links, tz, today)
    assert list(r["days_away"]) == [9] and r["holding"].iloc[0] == "AAPL"
