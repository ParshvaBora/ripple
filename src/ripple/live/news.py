"""Context for a shock: headlines about the shocked firm, stored in app_data/news_{u}.csv.

Two free, keyless sources: Google News RSS search (date-filtered; wide Indian coverage)
and Yahoo Finance via yfinance (only the ~10 most recent stories per ticker).
"""

import re
import time
import urllib.parse
import xml.etree.ElementTree as ET

import pandas as pd
import requests
import yfinance as yf

from ripple.data.company_text import name_variants

COLS = ["date", "src", "rank", "published", "title", "publisher", "url", "in_window", "feed"]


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


# A one-word company name ("Humana", "Corning", "Halliburton") is also a word, a town or a
# surname, so a headline that names the firm only that way must also read like business
# news. Off-topic and low-value patterns (obituaries, 13F holding filler) are dropped.
BUSINESS = re.compile(
    r"(?i)\b(shares?|stocks?|earnings|results?|profit|loss|revenue|sales|quarter(ly)?|q[1-4]|"
    r"fy\d*|h[12]|dividend|ceo|cfo|chairman|board|deal|acqui\w*|merger|stake|order|contract|"
    r"plant|launch\w*|analysts?|target|upgrade\w*|downgrade\w*|rating|guidance|outlook|"
    r"forecast|investors?|ipo|buyback|layoffs?|lawsuit|fine[sd]?|probe|regulator\w*|sebi|sec|"
    r"nyse|nasdaq|nse|bse|crore|lakh|billion|million|tariffs?|supply|customers?|project|"
    r"partnership|production|output|capacity|price[sd]?|demand|growth|market|unit|subsidiary|"
    r"insurer|bank|plans?|cuts?|raises?|jobs?|expan\w*|sells?|buys?)\b"
)
OFF_TOPIC = re.compile(
    r"(?i)(obituar|funeral|\bfoundation\b|shares (acquired|sold|bought) by|"
    r"(increases|decreases|boosts|trims|lowers|raises) (its )?(holdings|stake|position)|"
    r"insider trades|stock forecasts?|live price|latest updates)"
)


def relevant(title: str, ticker: str, names: list[str]) -> bool:
    """The headline is about the firm: it names it by its ticker (exact case), by a
    multi-word name, or by a one-word name in a business context (a capitalised word:
    "Intel" but not "latest intel"); off-topic and holdings-filler headlines are dropped."""

    def word(w):
        return re.search(rf"(?<![A-Za-z]){re.escape(w)}(?![A-Za-z])", title) is not None

    if OFF_TOPIC.search(title):
        return False
    base = ticker.split(".")[0]
    if len(base) >= 2 and word(base):
        return True
    if any(" " in n and word(n) for n in names):
        return True
    return any(len(n) >= 4 and word(n) for n in names) and bool(BUSINESS.search(title))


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


JUNK = ("share price", "stock price", "live nse", "live bse", "price today", "price chart")


def google_items(query: str, day: str, india: bool, k: int = 3) -> list[dict]:
    """Google News RSS search for `query`, restricted to the day before the shock through
    two days after it. Returns items in the same shape `_parse` reads."""
    d = pd.Timestamp(day)
    lo, hi = (d - pd.Timedelta(days=1)).date(), (d + pd.Timedelta(days=3)).date()
    return _google(f'"{query}" after:{lo} before:{hi}', india)


def _google(q: str, india: bool) -> list[dict]:
    loc = "hl=en-IN&gl=IN&ceid=IN:en" if india else "hl=en-US&gl=US&ceid=US:en"
    url = f"https://news.google.com/rss/search?q={urllib.parse.quote(q)}&{loc}"
    r = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0 (ripple-research)"})
    r.raise_for_status()
    out = []
    for it in ET.fromstring(r.content).findall(".//item"):
        src = it.findtext("source") or ""
        title = (it.findtext("title") or "").removesuffix(f" - {src}").strip()
        if not title or any(j in title.lower() for j in JUNK):
            continue
        out.append(
            {
                "content": {
                    "title": title,
                    "pubDate": it.findtext("pubDate"),
                    "provider": {"displayName": src},
                    "canonicalUrl": {"url": it.findtext("link") or ""},
                }
            }
        )
    return out


def fetch(shocks: pd.DataFrame, names: dict | None = None, pause: float = 0.3) -> pd.DataFrame:
    """shocks: date (YYYY-MM-DD), src. names: ticker -> company name (for relevance).
    Sources: Google News first for Indian firms (much wider Indian coverage), Yahoo first
    for US firms; the second source fills in when the first has nothing dated to the
    shock. Returns stored-format rows; a shock with no relevant story gets no rows."""
    names = names or {}
    out = []
    for day, src in shocks[["date", "src"]].drop_duplicates().itertuples(index=False):
        variants = name_variants(names.get(src, ""))
        india = src.endswith(".NS")

        def yahoo(src=src):
            return yf.Ticker(src).news or []

        def google(variants=variants, day=day, india=india):
            return google_items(variants[-1], day, india) if variants else []

        p = pd.DataFrame(columns=COLS[3:])
        for feed, get in (
            [("google", google), ("yahoo", yahoo)]
            if india
            else [("yahoo", yahoo), ("google", google)]
        ):
            try:
                items = get()
            except Exception:  # network errors, throttling, missing data: try the next feed
                items = []
            q = pick(items, day, src, variants).assign(feed=feed)
            if len(q) and q["in_window"].any():
                p = q
                break
            if p.empty:
                p = q  # keep the best fallback (latest relevant story) if nothing better
            time.sleep(pause)
        for r, row in enumerate(p.itertuples(index=False)):
            out.append({"date": day, "src": src, "rank": r, **row._asdict()})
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


def latest(
    tickers: list[str], names: dict, days: int = 3, per_ticker: int = 5, workers: int = 8
) -> pd.DataFrame:
    """Live feed: recent headlines naming each firm (Google News for all, plus Yahoo for
    US firms), newest first, at most `per_ticker` per firm. Network failures give no rows."""
    from concurrent.futures import ThreadPoolExecutor

    def one(t):
        variants = name_variants(names.get(t, ""))
        india = t.endswith(".NS")
        items = []
        for feed, get in (
            (
                "google",
                lambda: _google(f'"{variants[-1]}" when:{days}d', india) if variants else [],
            ),
            ("yahoo", lambda: [] if india else (yf.Ticker(t).news or [])),
        ):
            try:
                items += [(feed, i) for i in get()]
            except Exception:  # throttling or network errors: skip this source
                pass
        rows = []
        for feed, i in items:
            r = _parse(i)
            if r and pd.notna(r["published"]) and relevant(r["title"], t, variants):
                if not any(j in r["title"].lower() for j in JUNK):
                    rows.append(r | {"ticker": t, "feed": feed})
        return rows

    with ThreadPoolExecutor(workers) as ex:
        rows = [r for rs in ex.map(one, tickers) for r in rs]
    cols = ["ticker", "published", "title", "publisher", "url", "feed"]
    df = pd.DataFrame(rows, columns=cols)
    if df.empty:
        return df
    cut = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)
    df = df[df["published"] >= cut].sort_values("published", ascending=False)
    df = df.drop_duplicates(["ticker", "title"]).groupby("ticker").head(per_ticker)
    return df.reset_index(drop=True)
