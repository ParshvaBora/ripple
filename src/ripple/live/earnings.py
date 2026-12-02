"""Earnings radar: upcoming results for your holdings and the firms linked to them.

A results day is the most common scheduled shock; when a linked firm reports, the
holding is exposed the same way as to any other shock of that firm. Dates come from
Yahoo (`yfinance.Ticker.calendar`), which lists the next expected results date.
"""

from concurrent.futures import ThreadPoolExecutor

import pandas as pd


def next_date(ticker: str):
    import yfinance as yf

    try:
        d = (yf.Ticker(ticker).calendar or {}).get("Earnings Date") or []
    except Exception:  # Yahoo is flaky; a missing date must not break the app
        return None
    return pd.Timestamp(d[0]) if len(d) else None


def upcoming(tickers: list[str], workers: int = 8) -> pd.DataFrame:
    with ThreadPoolExecutor(workers) as ex:
        dates = list(ex.map(next_date, tickers))
    return pd.DataFrame({"ticker": tickers, "date": dates}).dropna()


def radar(
    book: list[str], links: pd.DataFrame, dates: pd.DataFrame, today, days: int = 30
) -> pd.DataFrame:
    """Rows: who reports, when, and which of your holdings it touches (itself or a
    direct link). links: src, peer, relation. dates: ticker, date."""
    today = pd.Timestamp(today).normalize()
    when = pd.to_datetime(dates["date"], errors="coerce")
    if getattr(when.dt, "tz", None) is not None:
        when = when.dt.tz_localize(None)
    d = dates.assign(date=when)
    d = d[(d["date"] >= today) & (d["date"] <= today + pd.Timedelta(days=days))]
    rows = []
    for t, day in zip(d["ticker"], d["date"], strict=True):
        if t in book:
            rows.append({"date": day, "reports": t, "holding": t, "how": "your holding"})
        lk = links[(links["src"] == t) & links["peer"].isin(book)]
        for p, rel in zip(lk["peer"], lk["relation"], strict=True):
            rows.append({"date": day, "reports": t, "holding": p, "how": rel.replace("_", " ")})
    out = pd.DataFrame(rows, columns=["date", "reports", "holding", "how"])
    out["date"] = pd.to_datetime(out["date"])  # an empty frame would be object dtype
    out["days_away"] = (out["date"] - today).dt.days
    return out.drop_duplicates(["reports", "holding"]).sort_values(["date", "holding"])
