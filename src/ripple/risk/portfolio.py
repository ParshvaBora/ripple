"""Portfolio view: today's ripple risk in the trader's own terms.

A portfolio is "TICKER:VALUE" pairs (comma/space/newline separated), e.g.
"AAPL:20000, HPQ:15000, TATASTEEL:50000", or a CSV with columns ticker,value. Indian
tickers may omit ".NS"; a negative value is a short. Values are in each stock's own
currency; weights are computed within each market.

Per holding (every figure passes a pre-registered out-of-sample test, docs/DECISIONS.md):
  p_1d / multiple   chance of a large move tomorrow, and vs this stock's usual chance
  p_5d              chance of one within 5 trading days (recalibrated)
  typical / bad     money: typical week (+/-) and a 1-in-20 bad week's loss, from the
                    position's real return (market included); widened when a directly
                    linked firm was just shocked, where that was shown to matter (S&P)
  trim              volatility targeting: cut that brings the holding back to its
                    usual (1-year) volatility, when it is swinging more than usual
  direct exposure   recent shocks in firms the LLM graph links directly to the holding
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from ripple.risk import bands
from ripple.ui import plain

PATH_MULTIPLE = 1.5  # "in the ripple's path" if tomorrow's risk >= 1.5x usual
WATCH_MULTIPLE = 1.2


def parse(text: str) -> pd.DataFrame:
    rows = []
    for tok in re.split(r"[,\s;]+", text.strip()):
        if not tok:
            continue
        t, _, v = tok.partition(":")
        rows.append({"ticker": t.strip().upper(), "value": float(v) if v else 1.0})
    return pd.DataFrame(rows, columns=["ticker", "value"])


def read(path_or_text: str) -> pd.DataFrame:
    p = Path(path_or_text)
    if p.suffix == ".csv" and p.exists():
        df = pd.read_csv(p)
        return df.assign(ticker=df["ticker"].str.upper())[["ticker", "value"]]
    return parse(path_or_text)


def resolve(holdings: pd.DataFrame, universe: set[str]) -> pd.DataFrame:
    """Map user tickers onto covered tickers (adds .NS, BRK.B -> BRK-B)."""

    def one(t):
        for c in (t, t + ".NS", t.replace(".", "-")):
            if c in universe:
                return c
        return None

    h = holdings.assign(covered=holdings["ticker"].map(one))
    return h


NORMAL = {"stock": {"q68": 1.0, "q05": -1.645}, "book": {"q68": 1.0, "q05": -1.645}}


def strength(alerts: pd.DataFrame, market: str, x: float) -> str:
    """Stronger / typical / weaker link by tercile of the link evidence (S&P only: the
    ranking held out of sample there, not in India; acceptance test T5)."""
    if market != "sp500" or alerts.empty or pd.isna(x):
        return ""
    e = alerts.loc[alerts["universe"] == market, "expected_pct"]
    lo, hi = e.quantile([1 / 3, 2 / 3])
    return "stronger link" if x >= hi else "weaker link" if x < lo else "typical link"


def book(
    holdings: pd.DataFrame,
    risk: pd.DataFrame,
    alerts: pd.DataFrame,
    since: str,
    calib: dict | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Per-holding risk table and a book summary. `risk` is risk_today rows (all markets);
    `alerts` the alert log (all markets); direct exposure uses live alerts since `since`;
    `calib` market -> bands.json (quantiles; normal ones if missing)."""
    calib = calib or {}
    h = resolve(holdings, set(risk["ticker"]))
    cov = h.dropna(subset=["covered"]).merge(
        risk, left_on="covered", right_on="ticker", suffixes=("_user", "")
    )
    a = alerts[(alerts["source"] == "live") & (alerts["date"] >= since)] if len(alerts) else alerts
    rows = []
    for r in cov.itertuples():
        d = a[a["peer"] == r.covered] if len(a) else a
        best = d.sort_values("expected_pct", ascending=False).head(1)
        if r.multiple >= PATH_MULTIPLE or (len(d) and r.multiple >= 1.0):
            status = "in path"
        elif r.multiple >= WATCH_MULTIPLE or len(d):
            status = "watch"
        else:
            status = "normal"
        cb = calib.get(r.market, NORMAL)
        widen = cb.get("exposed", {}).get("factor", 1.0) if len(d) else 1.0
        vol = getattr(r, "vol_pct", np.nan)
        vol = r.sigma_pct if pd.isna(vol) else vol
        vol_1y = getattr(r, "vol_1y_pct", np.nan)
        f = bands.figures(abs(r.value), vol / 100 * widen, cb["stock"])
        rows.append(
            {
                "ticker": r.covered,
                "name": r.name,
                "value": r.value,
                "market": r.market,
                "status": status,
                "p_1d": r.p_1d,
                "multiple": r.multiple,
                "p_5d": r.p_5d,
                "graph_share": r.graph_share,
                "drivers": r.drivers,
                "direct_shocks": ", ".join(sorted(set(d["src"]))) if len(d) else "",
                "direct_reason": best["reason"].iloc[0] if len(best) else "",
                "direct_relation": best["relation"].iloc[0] if len(best) else "",
                "direct_strength": strength(
                    alerts, r.market, best["expected_pct"].iloc[0] if len(best) else np.nan
                ),
                "widened_pct": 100 * (widen - 1),
                "daily_move_pct": r.sigma_pct,
                "vol_pct": vol,
                "typical": f["typical"],
                "bad_week": f["bad_week"],
                "typical_txt": plain.money(f["typical"], r.market),
                "bad_week_txt": plain.money(f["bad_week"], r.market),
                "trim_pct": max(0.0, 100 * (1 - vol_1y / vol)) if vol_1y > 0 else 0.0,
            }
        )
    t = pd.DataFrame(rows)
    summary = {
        "holdings": len(h),
        "covered": len(cov),
        "not_covered": sorted(h.loc[h["covered"].isna(), "ticker"]),
    }
    if len(t):
        t["weight"] = t["value"] / t["value"].abs().groupby(t["market"]).transform("sum")
        summary |= {
            "in_path": int((t["status"] == "in path").sum()),
            "watch": int((t["status"] == "watch").sum()),
            "max_multiple_ticker": t.loc[t["multiple"].idxmax(), "ticker"],
        }
        order = {"in path": 0, "watch": 1, "normal": 2}
        t = t.sort_values(
            ["status", "multiple"], key=lambda s: s.map(order) if s.name == "status" else -s
        ).reset_index(drop=True)
    return t, summary


def chains_for(chains: pd.DataFrame, tickers: set[str]) -> pd.DataFrame:
    """Chain rows where a holding is the shocked firm, a direct link or one hop beyond."""
    if chains.empty:
        return chains
    hit = chains["src"].isin(tickers) | chains["hop1"].isin(tickers)
    if "hop2" in chains:
        hit |= chains["hop2"].isin(tickers)
    return chains[hit]


def markets_of(risk_by_market: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return pd.concat([r.assign(market=m) for m, r in risk_by_market.items()], ignore_index=True)


def book_totals(t: pd.DataFrame, returns: dict, calib: dict | None = None) -> dict:
    """Per market: the whole book's typical week and bad-week loss from its own daily
    return (so holdings that offset each other count), and the sum of the holdings'
    separate bad-week losses for comparison. returns: market -> daily returns frame."""
    calib = calib or {}
    out = {}
    for mk, tm in t.groupby("market") if len(t) else []:
        r = returns.get(mk)
        gross = float(tm["value"].abs().sum())
        if r is None or gross == 0:
            continue
        w = pd.Series(tm["value"].to_numpy() / gross, index=tm["ticker"]).groupby(level=0).sum()
        series = bands.book_returns(r.reindex(columns=w.index), w)
        vol = float(bands.ewma_vol(series).iloc[-1])
        f = bands.figures(gross, vol, calib.get(mk, NORMAL)["book"])
        out[mk] = f | {"sum_bad_week": float(tm["bad_week"].sum()), "gross": gross}
    return out
