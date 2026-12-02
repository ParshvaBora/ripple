"""Alert log: one alert per (shock, linked peer), scored automatically 5 days later.

Each alert also gets a *control*: a random firm with no LLM link to the shocked firm,
drawn deterministically from the alert key. The scorecard compares the alerted peers'
realised excess volatility with the controls' on the same days.
"""

import hashlib

import numpy as np
import pandas as pd

from ripple.studies.volatility import BASE

KEY = ["universe", "source", "date", "src", "peer"]
OUTCOME = ["realised_excess", "control_excess", "scored"]


def _control(key: str, choices: np.ndarray) -> str:
    h = int(hashlib.sha256(key.encode()).hexdigest()[:12], 16)
    return str(choices[h % len(choices)])


def make_alerts(shocks, llm, pairs, rels, nodes, universe: str, source: str) -> pd.DataFrame:
    """shocks: date, src, sar. llm: directed LLM edges (src, peer, relation, confidence,
    reason). pairs/rels: fitted evidence. Returns one row per (shock, linked peer)."""
    a = shocks.merge(llm, on="src")
    a = a.merge(pairs[["src", "peer", "shrunk", "post_sd", "n"]], on=["src", "peer"], how="left")
    a = a.merge(rels[["relation", "prior", "base_abs_sar"]], on="relation", how="left")
    a["expected_excess"] = a["shrunk"].fillna(a["prior"])
    a["n_history"] = a["n"].fillna(0).astype(int)
    a["expected_pct"] = 100 * a["expected_excess"] / a["base_abs_sar"]
    linked = a.groupby("src")["peer"].agg(set).to_dict()
    nodes = np.asarray(sorted(nodes))
    a["control"] = [
        _control(f"{d}|{s}|{p}", nodes[~np.isin(nodes, [s, *linked[s]])])
        for d, s, p in zip(a["date"].astype(str), a["src"], a["peer"], strict=True)
    ]
    a = a.assign(universe=universe, source=source)
    for c in OUTCOME:
        a[c] = np.nan if c != "scored" else False
    cols = [
        *KEY,
        "sar",
        "relation",
        "confidence",
        "reason",
        "expected_excess",
        "expected_pct",
        "post_sd",
        "n_history",
        "control",
        *OUTCOME,
    ]
    return a[cols]


def excess(abs_sar: pd.DataFrame, date, ticker: str, h=(1, 5)) -> float:
    """Mean |SAR| over days h after `date` minus the [-60,-11] baseline (NaN if not yet
    observable or any day is missing)."""
    if ticker not in abs_sar or date not in abs_sar.index:
        return np.nan
    t = abs_sar.index.get_loc(date)
    if t + BASE[0] < 0 or t + h[1] >= len(abs_sar):
        return np.nan
    x = abs_sar[ticker].to_numpy()
    post, base = x[t + h[0] : t + h[1] + 1], x[t + BASE[0] : t + BASE[1] + 1]
    if np.isnan(post).any() or np.isnan(base).any():
        return np.nan
    return float(post.mean() - base.mean())


def score(alerts: pd.DataFrame, abs_sar: pd.DataFrame, h=(1, 5), ar=None) -> pd.DataFrame:
    """Fill outcomes for alerts whose window has fully passed in `abs_sar`. With `ar`
    (abnormal returns), also record whether the linked firm's CAR over `h` had the
    shock's sign, and its baseline |SAR| - the inputs the daily evidence refit needs."""
    a = alerts.copy()
    for c in ("same_dir", "base_abs"):
        if c not in a:
            a[c] = np.nan
    todo = ~a["scored"].astype(bool)
    for i in a.index[todo]:
        d = pd.Timestamp(a.at[i, "date"])
        p = a.at[i, "peer"]
        r = excess(abs_sar, d, p, h)
        if np.isnan(r):
            continue
        a.at[i, "realised_excess"] = r
        a.at[i, "control_excess"] = excess(abs_sar, d, a.at[i, "control"], h)
        t = abs_sar.index.get_loc(d)
        a.at[i, "base_abs"] = float(abs_sar[p].iloc[t + BASE[0] : t + BASE[1] + 1].mean())
        if ar is not None and p in ar:
            car = ar[p].iloc[t + h[0] : t + h[1] + 1].sum()
            a.at[i, "same_dir"] = float(car * np.sign(a.at[i, "sar"]) > 0)
        a.at[i, "scored"] = True
    return a


def live_history(log: pd.DataFrame, after) -> pd.DataFrame:
    """Scored live alerts as evidence rows (same columns as the build's history), for
    shocks after the last date already in the history (no double counting)."""
    if log is None or log.empty or "same_dir" not in log:
        return pd.DataFrame()
    m = (log["source"] == "live") & log["scored"].astype(bool) & (log["date"] > str(after))
    s = log[m].dropna(subset=["realised_excess", "same_dir", "base_abs"])
    return pd.DataFrame(
        {
            "date": pd.to_datetime(s["date"]),
            "src": s["src"],
            "peer": s["peer"],
            "relation": s["relation"],
            "x": s["realised_excess"],
            "base_abs": s["base_abs"],
            "same_dir": s["same_dir"],
        }
    )


def merge_log(old: pd.DataFrame | None, new: pd.DataFrame) -> pd.DataFrame:
    """Append new alerts; an existing alert (same key) keeps its stored row and outcome."""
    if old is None or old.empty:
        return new.reset_index(drop=True)
    new = new.assign(date=new["date"].astype(str))
    old = old.assign(date=old["date"].astype(str))
    out = pd.concat([old, new], ignore_index=True).drop_duplicates(KEY, keep="first")
    return out.sort_values(["date", "src", "peer"]).reset_index(drop=True)
