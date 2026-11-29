"""Plain-language descriptions of moves (no sigmas in anything a user reads).

A move is described by its size against the market (abnormal return, %) and by how rare
a move that large is for this stock: the share of its own trading days in the stored
history (about 3 years) with an abnormal move at least as large.
"""

import numpy as np
import pandas as pd

TRADING_DAYS = {"year": 252, "month": 21}


def rarity_days(history: pd.Series, x: float) -> tuple[float, int]:
    """(trading days per move this large, days of history). Includes the move itself."""
    h = history.dropna().abs()
    n = len(h)
    k = max(int((h >= abs(x) - 1e-12).sum()), 1)
    return n / k, n


def rarity_text(every: float, n: int) -> str:
    years = n / TRADING_DAYS["year"]
    if every >= n * 0.999:
        if years >= 1.5:
            return f"its biggest move in {years:.0f} years"
        return f"its biggest move in {n / TRADING_DAYS['month']:.0f} months"
    if every >= TRADING_DAYS["year"] * 1.5:
        return f"about once every {every / TRADING_DAYS['year']:.0f} years"
    if every >= TRADING_DAYS["year"] * 0.9:
        return "about once a year"
    if every >= TRADING_DAYS["month"] * 1.5:
        return f"about once every {every / TRADING_DAYS['month']:.0f} months"
    if every >= TRADING_DAYS["month"] * 0.7:
        return "about once a month"
    return "an ordinary-sized move"


def move_text(ar_pct: float) -> str:
    if np.isnan(ar_pct):
        return "n/a"
    return f"{'up' if ar_pct > 0 else 'down'} {abs(ar_pct):.1f}% vs the market"


def describe(history: pd.Series, ar: float) -> str:
    """'down 6.2% vs the market, its biggest move in 3 years' (ar as a fraction)."""
    every, n = rarity_days(history, ar)
    return f"{move_text(100 * ar)}, {rarity_text(every, n)}"


def money(x: float, market: str) -> str:
    sym = "₹" if market == "nifty200" else "$"
    if np.isnan(x):
        return "n/a"
    if sym == "₹" and abs(x) >= 1e5:
        return f"₹{x / 1e5:.2f} lakh"
    return f"{sym}{x:,.0f}"


def market_of(ticker: str) -> str:
    return "nifty200" if ticker.endswith(".NS") else "sp500"


def recent_table(ar: pd.DataFrame, days: int = 30) -> pd.DataFrame:
    """Last `days` trading days, long format: date, ticker, ar (fraction), every (trading
    days per move at least this large in the stock's history up to that day), n_hist."""
    rows = []
    for t in ar.columns:
        h = ar[t]
        for day in ar.index[-days:]:
            x = h.loc[day]
            if pd.isna(x):
                continue
            every, n = rarity_days(h.loc[:day], x)
            rows.append({"date": day, "ticker": t, "ar": float(x), "every": every, "n_hist": n})
    return pd.DataFrame(rows)


def phrase(row) -> str:
    """Text for one recent_table row."""
    return f"{move_text(100 * row['ar'])}, {rarity_text(row['every'], row['n_hist'])}"
