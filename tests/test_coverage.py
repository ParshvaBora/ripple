import numpy as np
import pandas as pd

from ripple.feasibility.coverage import gate_g1, summarise, ticker_coverage
from ripple.feasibility.data import parse_nifty200, parse_sp500

G1 = {"min_tickers": 2, "min_years": 5, "max_missing": 0.05}


def _fixture():
    dates = pd.bdate_range("2015-01-01", "2021-12-31")
    n = len(dates)
    close = pd.DataFrame(
        {
            "^IDX": 100.0,
            "FULL": 10.0,  # complete 7 years
            "SHORT": np.where(np.arange(n) >= n - 500, 5.0, np.nan),  # ~2 years
            "HOLEY": np.where(np.arange(n) % 10 == 0, np.nan, 20.0),  # 10% missing
            "DEAD": np.nan,  # never resolves
        },
        index=dates,
    )
    volume = pd.DataFrame(1000.0, index=dates, columns=close.columns)
    return close, volume


def test_ticker_coverage_metrics():
    close, volume = _fixture()
    cov = ticker_coverage(close, volume, "^IDX").set_index("ticker")
    assert not cov.loc["DEAD", "resolved"]
    assert cov.loc["FULL", "missing_pct"] == 0
    assert cov.loc["FULL", "years"] > 6.9
    assert cov.loc["SHORT", "years"] < 2.1
    assert 9 < cov.loc["HOLEY", "missing_pct"] < 11
    assert cov.loc["FULL", "median_traded_value"] == 10_000


def test_zero_volume_counts_as_missing():
    close, volume = _fixture()
    volume.iloc[::4, volume.columns.get_loc("FULL")] = 0
    cov = ticker_coverage(close, volume, "^IDX").set_index("ticker")
    assert 24 < cov.loc["FULL", "missing_pct"] < 26


def test_gate_g1_and_summary():
    close, volume = _fixture()
    cov = gate_g1(ticker_coverage(close, volume, "^IDX"), G1).set_index("ticker")
    assert cov["passes_g1"].to_dict() == {
        "FULL": True,
        "SHORT": False,
        "HOLEY": False,
        "DEAD": False,
    }
    s = summarise("toy", cov.reset_index(), G1, "USD")
    assert (s["n_resolved"], s["n_passing_g1"], s["G1"]) == (3, 1, "FAIL")


def test_parse_constituent_sources():
    csv = "Company Name,Industry,Symbol,Series,ISIN Code\nMahindra,Automobile,M&M,EQ,X\n"
    nifty = parse_nifty200(csv, ".NS")
    assert nifty.loc[0, "ticker"] == "M&M.NS"
    html = (
        '<table id="constituents"><tr><th>Symbol</th><th>Security</th>'
        "<th>GICS Sector</th><th>GICS Sub-Industry</th></tr>"
        "<tr><td>BRK.B</td><td>Berkshire</td><td>Financials</td><td>Insurance</td></tr></table>"
    )
    sp = parse_sp500(html, "")
    assert sp.loc[0, "ticker"] == "BRK-B"
    assert sp.loc[0, "industry"] == "Insurance"
