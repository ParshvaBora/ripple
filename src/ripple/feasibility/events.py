"""Market-model abnormal returns and source-shock event detection (Studies 2-3)."""

import numpy as np
import pandas as pd


def market_model(close: pd.DataFrame, market_index: str, window: list[int], min_obs: int) -> dict:
    """Rolling market model, with parameters from trading days [t+w0, t+w1] (w1 < 0).

    Returns AR (abnormal return), SAR (AR / residual sd) and zm (index return / its sd),
    all as date x ticker frames, using only data from before each day.
    """
    r = close / close.shift(1) - 1
    rm = r[market_index]
    R = r.drop(columns=market_index)
    w0, w1 = window
    length, lag = w1 - w0 + 1, -w1

    M = pd.DataFrame(np.where(R.notna(), rm.to_numpy()[:, None], np.nan), R.index, R.columns)
    roll = dict(min_periods=min_obs)
    n = R.rolling(length, **roll).count()
    er, em = R.rolling(length, **roll).mean(), M.rolling(length, **roll).mean()
    err, emm = (R * R).rolling(length, **roll).mean(), (M * M).rolling(length, **roll).mean()
    erm = (R * M).rolling(length, **roll).mean()
    var_m, cov = emm - em**2, erm - er * em
    beta = cov / var_m
    alpha = er - beta * em
    resid_var = (err - er**2 - beta * cov) * n / (n - 2)

    beta, alpha, sigma = (x.shift(lag) for x in (beta, alpha, np.sqrt(resid_var)))
    ar = R - alpha - beta.mul(rm, axis=0)
    sd_m = rm.rolling(length, min_periods=min_obs).std().shift(lag)
    return {"ar": ar, "sar": ar / sigma, "zm": rm / sd_m, "beta": beta}


def market_wide_days(sar: pd.DataFrame, zm: pd.Series, mw: dict) -> np.ndarray:
    shocked = (sar.abs() >= mw["share_sigma"]).sum(axis=1)
    share = shocked / sar.notna().sum(axis=1).replace(0, np.nan)
    return ((zm.abs() > mw["index_abs_sigma"]) | (share > mw["max_share_shocked"])).to_numpy()


def detect_events(
    sar: pd.DataFrame, market_day: np.ndarray, k: float, min_gap: int, pre: int, post: int
) -> tuple[pd.DataFrame, dict]:
    """Source shocks with |SAR| >= k. Returns clean events and the count at each filter step.

    Filters: drop market-wide days; need `pre` days before and `post` days after;
    per source, keep an event only if it is >= min_gap trading days after the last kept one.
    """
    S = sar.to_numpy()
    T = len(S)
    rows, cols = np.nonzero(np.abs(np.nan_to_num(S)) >= k)
    ev = pd.DataFrame({"pos": rows, "ticker": sar.columns[cols], "sar": S[rows, cols]})
    counts = {"raw": len(ev)}
    ev = ev[~market_day[ev["pos"]]]
    counts["after_market_filter"] = len(ev)
    ev = ev[(ev["pos"] >= pre) & (ev["pos"] + post <= T - 1)]

    keep, last = [], {}
    for i, t, p in ev.sort_values(["ticker", "pos"])[["ticker", "pos"]].itertuples():
        if p - last.get(t, -(10**9)) >= min_gap:
            keep.append(i)
            last[t] = p
    ev = ev.loc[keep].sort_values("pos").reset_index(drop=True)
    ev["sign"] = np.sign(ev["sar"])
    ev["date"] = sar.index[ev["pos"]]
    counts["clean"] = len(ev)
    return ev, counts


def event_time(ar: pd.DataFrame, ev: pd.DataFrame, pre: int, post: int) -> pd.DataFrame:
    """Mean signed abnormal return of the source stock for days -pre..post (Study 3)."""
    A = ar.to_numpy()
    j = ar.columns.get_indexer(ev["ticker"])
    rows = []
    for k in range(-pre, post + 1):
        x = A[ev["pos"].to_numpy() + k, j] * ev["sign"].to_numpy()
        x = x[~np.isnan(x)]
        rows.append({"day": k, "mean_signed_ar": x.mean(), "se": x.std(ddof=1) / np.sqrt(len(x))})
    return pd.DataFrame(rows)
