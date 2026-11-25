"""Study 1: data coverage per ticker and gate G1."""

import numpy as np
import pandas as pd


def ticker_coverage(close: pd.DataFrame, volume: pd.DataFrame, market_index: str) -> pd.DataFrame:
    """One row per ticker.

    A day is "missing" if it is a market-index trading day inside the ticker's own
    first-to-last span where the close is NaN or the volume is zero (stale or halted).
    Traded value is adjusted close x volume, in local currency.
    """
    trading_days = close.index[close[market_index].notna()]
    rows = []
    for t in close.columns.drop(market_index):
        c = close[t].reindex(trading_days)
        v = volume[t].reindex(trading_days)
        valid = c.notna()
        if not valid.any():
            rows.append({"ticker": t, "resolved": False})
            continue
        first, last = c.index[valid][0], c.index[valid][-1]
        span = (c.index >= first) & (c.index <= last)
        bad = c[span].isna() | (v[span].fillna(0) <= 0)
        traded = (c * v)[span & valid.values & (v > 0).values]
        rows.append(
            {
                "ticker": t,
                "resolved": True,
                "first_date": first.date(),
                "last_date": last.date(),
                "years": (last - first).days / 365.25,
                "missing_pct": 100 * bad.mean(),
                "median_traded_value": float(traded.median()) if len(traded) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def gate_g1(cov: pd.DataFrame, g1: dict) -> pd.DataFrame:
    cov = cov.copy()
    cov["passes_g1"] = (
        cov["resolved"]
        & (cov["years"].fillna(0) >= g1["min_years"])
        & (cov["missing_pct"].fillna(100) < 100 * g1["max_missing"])
    )
    return cov


def summarise(universe: str, cov: pd.DataFrame, g1: dict, currency: str) -> dict:
    res = cov[cov["resolved"]]
    n_pass = int(cov["passes_g1"].sum())
    return {
        "universe": universe,
        "n_constituents": len(cov),
        "n_resolved": len(res),
        "median_years": round(float(res["years"].median()), 2),
        "median_missing_pct": round(float(res["missing_pct"].median()), 3),
        "median_traded_value": float(res["median_traded_value"].median()),
        "currency": currency,
        "n_passing_g1": n_pass,
        "g1_threshold": g1["min_tickers"],
        "G1": "PASS" if n_pass >= g1["min_tickers"] else "FAIL",
    }
