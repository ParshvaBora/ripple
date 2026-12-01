"""Market-hours alerts: catch a shock while the session is still open.

About half of a linked firm's reaction happens on the shock day itself, so an
after-close digest is late. During the session (Yahoo prices, delayed ~15 minutes):
  move vs the market   today's return - beta x the index's return (beta from the scan)
  shock                |move| >= 3 x the stock's normal daily move (same rule as the
                       daily scan), on a day that is not market-wide
  new                  a shock now that was not one `lookback` ago, so repeated runs
                       during the day do not repeat themselves
Each new shock is reported with the holdings it touches (itself or a direct link).
"""

import numpy as np
import pandas as pd

SHOCK = 3.0


def moves(close: pd.DataFrame, index: str, beta: pd.Series, at=None) -> pd.Series:
    """Move vs the market (fraction) since the previous session's close, using bars up
    to `at` (default: the latest bar)."""
    day = close.index.normalize()
    today = day.max()
    prev = close[day < today].ffill().iloc[-1]
    cur = close[day == today]
    if at is not None:
        cur = cur[cur.index <= at]
    if cur.empty:
        return pd.Series(dtype=float)
    now = cur.ffill().iloc[-1]
    r = now / prev - 1
    return (r.drop(index) - beta.reindex(r.index.drop(index)).fillna(1.0) * r[index]).dropna()


def detect(
    close: pd.DataFrame,
    index: str,
    beta: pd.Series,
    sigma_pct: pd.Series,
    lookback: pd.Timedelta,
    mw: dict,
) -> tuple[pd.DataFrame, bool]:
    """New shocks since `lookback` ago, and whether today looks market-wide."""
    now = moves(close, index, beta)
    sd = sigma_pct.reindex(now.index) / 100
    z = now / sd
    last = close.index.max()
    earlier = moves(close, index, beta, at=last - lookback)
    z0 = (earlier / sd.reindex(earlier.index)).reindex(z.index)
    share = float((z.abs() >= mw["share_sigma"]).mean()) if len(z) else 0.0
    day = close.index.normalize()
    prev = close[day < day.max()][index].ffill().iloc[-1]
    idx_move = close[index].ffill().iloc[-1] / prev - 1
    market_wide = share > mw["max_share_shocked"] or abs(idx_move) > mw["index_abs"]
    new = (z.abs() >= SHOCK) & ~(z0.abs() >= SHOCK)
    out = pd.DataFrame({"ticker": z.index, "move": now.to_numpy(), "z": z.to_numpy()})
    out = out[new.to_numpy()]
    out["as_of"] = last
    return out.sort_values("z", key=np.abs, ascending=False).reset_index(drop=True), market_wide


def touched(shocks: pd.DataFrame, links: pd.DataFrame, book: set[str]) -> pd.DataFrame:
    """Holdings touched by each new shock: the stock itself or a direct link."""
    rows = []
    for s in shocks["ticker"]:
        if s in book:
            rows.append({"src": s, "holding": s, "how": "your holding"})
        lk = links[(links["src"] == s) & links["peer"].isin(book)]
        for p, rel in zip(lk["peer"], lk["relation"], strict=True):
            rows.append({"src": s, "holding": p, "how": rel.replace("_", " ")})
    return pd.DataFrame(rows, columns=["src", "holding", "how"])


def text(shocks: pd.DataFrame, hits: pd.DataFrame, names: dict, market: str) -> str | None:
    """Telegram/email message (HTML-escaped). Only shocks that touch the book, or, with
    no book, every new shock."""
    import html

    from ripple.monitor import plain

    if shocks.empty:
        return None
    keep = shocks[shocks["ticker"].isin(hits["src"])] if len(hits) else shocks
    if keep.empty:
        return None
    tz = "Asia/Kolkata" if market == "nifty200" else "US/Eastern"
    at = pd.Timestamp(keep["as_of"].iloc[0]).tz_convert(tz)
    e = html.escape
    lines = [f"<b>Ripple, during the session</b> (prices delayed, as of {at:%H:%M} {at:%Z})"]
    for r in keep.itertuples():
        lines.append(
            f"\n<b>{e(r.ticker)}</b> {e(names.get(r.ticker, ''))}: "
            f"{e(plain.move_text(100 * r.move))} so far today"
        )
        for h in hits[hits["src"] == r.ticker].itertuples():
            lines.append(f"  → your {e(h.holding)} ({e(h.how)})")
    lines.append("\n<i>Analytics only, not investment advice.</i>")
    return "\n".join(lines)
