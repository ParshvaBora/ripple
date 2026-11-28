"""Context for a shock: recent headlines about the shocked firm (Yahoo Finance via yfinance).

Free and keyless, but only the ~10 most recent stories per ticker are available, so
headlines are fetched on the day a shock is detected and stored in app_data/news_{u}.csv.
"""

import re
import time

import pandas as pd
import yfinance as yf

from ripple.graph.text import name_variants

COLS = ["date", "src", "rank", "published", "title", "publisher", "url", "in_window"]


def _parse(item: dict) -> dict | None:
    c = item.get("content", item)
    title = c.get("title")
    if not title:
        return None
    url = (c.get("canonicalUrl") or c.get("clickThroughUrl") or {}).get("url", "")
    return {
        "published": pd.to_datetime(c.get("pubDate"), utc=True, errors="coerce"),
        "title": title.strip(),
        "publisher": (c.get("provider") or {}).get("displayName", ""),
        "url": url,
    }


def relevant(title: str, ticker: str, names: list[str]) -> bool:
    """The headline names the firm (any name variant) or its ticker symbol."""
    t = title.lower()
    base = ticker.split(".")[0]
    if len(base) >= 2 and re.search(rf"(?<![A-Za-z]){re.escape(base)}(?![A-Za-z])", title):
        return True
    return any(len(n) >= 4 and n.lower() in t for n in names)


def pick(items: list[dict], day: str, ticker: str = "", names=(), k: int = 3) -> pd.DataFrame:
    """Up to k stories about the firm (see `relevant`) published from the day before the
    shock to two days after it. If none fall in that window, keep the single most recent
    relevant story, flagged. Stories that do not name the firm are dropped."""
    rows = [r for r in (_parse(i) for i in items) if r and pd.notna(r["published"])]
    if ticker:
        rows = [r for r in rows if relevant(r["title"], ticker, list(names))]
    if not rows:
        return pd.DataFrame(columns=COLS[3:])
    df = pd.DataFrame(rows).sort_values("published", ascending=False)
    d = pd.Timestamp(day, tz="UTC")
    w = df[
        (df["published"] >= d - pd.Timedelta(days=1)) & (df["published"] < d + pd.Timedelta(days=3))
    ]
    if len(w):
        return w.head(k).assign(in_window=True)
    return df.head(1).assign(in_window=False)


def fetch(shocks: pd.DataFrame, names: dict | None = None, pause: float = 0.3) -> pd.DataFrame:
    """shocks: date (YYYY-MM-DD), src. names: ticker -> company name (for relevance).
    Returns stored-format rows; a shock with no relevant story gets no rows."""
    names = names or {}
    out = []
    for day, src in shocks[["date", "src"]].drop_duplicates().itertuples(index=False):
        try:
            items = yf.Ticker(src).news or []
        except Exception:  # yfinance raises many types on throttling / missing data
            items = []
        p = pick(items, day, src, name_variants(names.get(src, "")))
        for r, row in enumerate(p.itertuples(index=False)):
            out.append({"date": day, "src": src, "rank": r, **row._asdict()})
        time.sleep(pause)
    df = pd.DataFrame(out, columns=COLS)
    if len(df):
        df["published"] = pd.to_datetime(df["published"], utc=True).dt.strftime("%Y-%m-%d %H:%M")
    return df


def merge(old: pd.DataFrame | None, new: pd.DataFrame) -> pd.DataFrame:
    if old is None or old.empty:
        return new
    seen = set(zip(old["date"].astype(str), old["src"], strict=True))
    new = new[[(d, s) not in seen for d, s in zip(new["date"], new["src"], strict=True)]]
    return pd.concat([old, new], ignore_index=True)
