"""Portfolio view: today's ripple risk in the trader's own terms.

A portfolio is "TICKER:VALUE" pairs (comma/space/newline separated), e.g.
"AAPL:20000, HPQ:15000, TATASTEEL:50000", or a CSV with columns ticker,value.
Indian tickers may omit ".NS". Values are in each stock's own currency; weights are
computed within each market.

Per holding:
  p_1d / multiple   chance of a large move tomorrow, and vs this stock's usual chance
  direct exposure   recent shocks in firms the LLM graph links directly to the holding,
                    with the validated expected extra movement over the next 5 days
  weekly range      typical daily abnormal move, and the same scaled by that extra movement
  trim              size cut that keeps the holding's risk flat this week (1 - 1/m)
"""

import re
from pathlib import Path

import pandas as pd

from ripple.monitor import plain
from ripple.monitor.propagation import swing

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


def book(
    holdings: pd.DataFrame, risk: pd.DataFrame, alerts: pd.DataFrame, since: str
) -> tuple[pd.DataFrame, dict]:
    """Per-holding risk table and a book summary. `risk` is risk_today rows (all markets);
    `alerts` the alert log (all markets); direct exposure uses live alerts since `since`."""
    h = resolve(holdings, set(risk["ticker"]))
    cov = h.dropna(subset=["covered"]).merge(
        risk, left_on="covered", right_on="ticker", suffixes=("_user", "")
    )
    a = alerts[(alerts["source"] == "live") & (alerts["date"] >= since)] if len(alerts) else alerts
    rows = []
    for r in cov.itertuples():
        d = a[a["peer"] == r.covered] if len(a) else a
        best = d.sort_values("expected_pct", ascending=False).head(1)
        pct = max(float(best["expected_pct"].iloc[0]), 0.0) if len(best) else 0.0
        m = 1 + pct / 100
        # in path: tomorrow's risk clearly elevated, or a direct link was shocked and the
        # risk has not faded below usual; watch: mildly elevated, or a faded direct link
        if r.multiple >= PATH_MULTIPLE or (len(d) and r.multiple >= 1.0):
            status = "in path"
        elif r.multiple >= WATCH_MULTIPLE or len(d):
            status = "watch"
        else:
            status = "normal"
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
                "extra_move_pct": pct,
                "daily_move_pct": r.sigma_pct,
                "daily_move_week_pct": r.sigma_pct * m,
                "trim_pct": 100 * (1 - 1 / m),
                "swing_usual": swing(r.value, r.sigma_pct)[0],
                "swing_now": swing(r.value, r.sigma_pct, pct)[1],
                "swing_usual_txt": plain.money(swing(r.value, r.sigma_pct)[0], r.market),
                "swing_now_txt": plain.money(swing(r.value, r.sigma_pct, pct)[1], r.market),
            }
        )
    t = pd.DataFrame(rows)
    summary = {
        "holdings": len(h),
        "covered": len(cov),
        "not_covered": sorted(h.loc[h["covered"].isna(), "ticker"]),
    }
    if len(t):
        t["weight"] = t["value"] / t.groupby("market")["value"].transform("sum")
        rw = t["weight"] * t["daily_move_pct"]
        summary |= {
            "in_path": int((t["status"] == "in path").sum()),
            "watch": int((t["status"] == "watch").sum()),
            # risk-weighted average extra movement (ignores correlation: an approximation)
            "book_extra_move_pct": float((rw * t["extra_move_pct"]).sum() / rw.sum()),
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
