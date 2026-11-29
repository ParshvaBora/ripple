"""Event propagation: what one stock's move is doing to the firms linked to it.

For an event (a stock and a day, typically a headline), each directly linked firm gets:
  moved %      its cumulative move vs the market since the event day (day 0 included)
  status       moved with it / moved against it / not yet / stayed calm (5 days passed);
               "moved" = at least one day since the event of at least 2x its normal
               daily move
  expected     validated extra movement over the next 5 days for this link (evidence model)
  fades in     days until 90% of a shock's effect on this relation type has decayed, from
               the fitted typed Hawkes model
and the trader's money at risk: the typical 5-day swing of the holding, usually and now.
"""

import math

import numpy as np
import pandas as pd

from ripple.monitor import plain

REACT = 2.0  # a day of at least 2x the normal daily move counts as a reaction
WINDOW = 5


def fade_days(params: dict) -> dict[str, float]:
    """Relation -> trading days until 90% of the effect has decayed (geometric kernel)."""
    b = dict(zip(params["channels"], params["b"], strict=True))
    f = {k: math.log(0.1) / math.log(v) if 0 < v < 1 else np.nan for k, v in b.items()}
    out = {k: f[k] for k in ("peer", "competitor", "complementary") if k in f}
    out["substitute"] = f.get("complementary", np.nan)
    sc = [f[k] for k in ("supplier_to_customer", "customer_to_supplier") if k in f]
    out["supply_chain"] = max(sc) if sc else np.nan
    return out


def swing(value: float, sd_pct: float, extra_pct: float = 0.0) -> tuple[float, float]:
    """Typical 5-day swing of a position (one standard deviation), usual and now."""
    usual = value * sd_pct / 100 * math.sqrt(WINDOW)
    return usual, usual * (1 + max(extra_pct, 0.0) / 100)


def event(
    ticker: str,
    day,
    ar: pd.DataFrame,
    links: pd.DataFrame,
    sd_pct: pd.Series,
    fades: dict | None = None,
) -> dict | None:
    """ar: daily abnormal returns (fractions), one column per firm. sd_pct: each firm's
    normal daily move (%). Returns None when the day is after the stored data."""
    t0 = int(ar.index.searchsorted(pd.Timestamp(day)))
    if t0 >= len(ar) or ticker not in ar:
        return None
    since = ar.iloc[t0 : t0 + WINDOW + 1]
    src = float(since[ticker].iloc[0])
    lk = links[links["src"] == ticker].drop_duplicates("peer")
    lk = lk[lk["peer"].isin(ar.columns)]
    rows = []
    for r in lk.itertuples():
        x = since[r.peer]
        sd = float(sd_pct.get(r.peer, np.nan)) / 100
        z = (x.abs() / sd).max() if sd > 0 else np.nan
        cum = float(x.sum())
        if z >= REACT:
            status = "moved with it" if np.sign(cum) == np.sign(src) else "moved against it"
        elif len(since) > WINDOW:
            status = "stayed calm"
        else:
            status = "not yet"
        rows.append(
            {
                "peer": r.peer,
                "relation": r.relation,
                "confidence": r.confidence,
                "reason": r.reason,
                "expected_pct": r.expected_pct,
                "moved_pct": 100 * cum,
                "biggest_day_x_normal": z,
                "status": status,
                "fades_in_days": (fades or {}).get(r.relation, np.nan),
                "sd_pct": 100 * sd,
            }
        )
    linked = pd.DataFrame(rows)
    if len(linked):
        order = {"not yet": 0, "moved with it": 1, "moved against it": 2, "stayed calm": 3}
        linked = linked.sort_values(
            ["status", "expected_pct"],
            key=lambda s: s.map(order) if s.name == "status" else -s,
        ).reset_index(drop=True)
    every, n = plain.rarity_days(ar[ticker].iloc[: t0 + 1], src)
    return {
        "ticker": ticker,
        "date": str(ar.index[t0].date()),
        "ar_pct": 100 * src,
        "rarity": plain.rarity_text(every, n),
        "days_since": len(since) - 1,
        "linked": linked,
        "path": path(ar, ticker, t0, list(linked["peer"]) if len(linked) else []),
    }


def path(ar: pd.DataFrame, ticker: str, t0: int, peers: list[str], pre: int = 2) -> pd.DataFrame:
    """Cumulative move vs the market (%) from the day before `pre` days ahead of the
    event to today or day 5, long format for charting."""
    lo, hi = max(t0 - pre, 0), min(t0 + WINDOW, len(ar) - 1)
    w = ar.iloc[lo : hi + 1][[ticker, *peers]].fillna(0.0) * 100
    w = w.cumsum()
    w = w - w.iloc[t0 - lo - 1] if t0 - lo >= 1 else w
    w["day"] = np.arange(lo - t0, hi - t0 + 1)
    return w.melt(id_vars="day", var_name="ticker", value_name="moved_pct")


def exposure(linked: pd.DataFrame, ticker: str, book: pd.DataFrame) -> pd.DataFrame:
    """Holdings touched by the event: the stock itself and its direct links.
    book: covered ticker, value, market."""
    if book.empty:
        return pd.DataFrame(columns=["ticker", "value", "role"])
    own = book.set_index("ticker")["value"]
    rows = []
    if ticker in own.index:
        rows.append({"ticker": ticker, "value": own[ticker], "role": "the stock in the news"})
    for p in linked.get("peer", []):
        if p in own.index:
            rows.append({"ticker": p, "value": own[p], "role": "linked"})
    return pd.DataFrame(rows, columns=["ticker", "value", "role"])


def live_moves(tickers: list[str], index: str) -> pd.DataFrame:
    """Latest session's % move and move vs the index, from Yahoo (delayed ~15 minutes;
    the market-relative move assumes beta = 1)."""
    import yfinance as yf

    px = yf.download(
        [*tickers, index], period="5d", interval="1d", progress=False, auto_adjust=True
    )["Close"]
    ch = px.pct_change().iloc[-1] * 100
    out = pd.DataFrame({"ticker": tickers, "day_pct": [ch.get(t, np.nan) for t in tickers]})
    out["vs_index_pct"] = out["day_pct"] - ch.get(index, np.nan)
    out["as_of"] = str(px.index[-1].date())
    return out
