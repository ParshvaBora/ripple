"""Pairs and tests for P2: sign-balanced hit rate and signed CAR, date-clustered.

Same statistics as Phase 1 (ripple.feasibility.power), written in influence-function
form so that the difference between two graphs on the same events gets a clustered SE
that accounts for the shared event dates.
"""

import numpy as np
import pandas as pd


def build_pairs(ev: pd.DataFrame, dedges: pd.DataFrame, lookup, horizons: dict) -> pd.DataFrame:
    """One row per (event, linked peer). `dedges` is directed (src, peer, mult[, year]).
    pred = shock sign x mult. Rows sorted by event day."""
    e = ev[["pos", "ticker", "sign", "date"]].reset_index(names="event_id")
    e = e.rename(columns={"ticker": "src"})
    keys = ["src"]
    if "year" in dedges:
        e["year"] = e["date"].dt.year
        keys.append("year")
    e = e.merge(dedges, on=keys)
    e["pred"] = e["sign"] * e["mult"]
    t, j = e["pos"].to_numpy(), lookup.col[e["peer"]].to_numpy()
    for name, (h1, h2) in horizons.items():
        e[f"car_{name}"] = lookup.car(t, j, h1, h2)
    e = e.dropna(subset=[f"car_{n}" for n in horizons])
    return e.sort_values("pos", kind="stable").reset_index(drop=True)


def hit_influence(hit: np.ndarray, pred: np.ndarray) -> tuple[float, np.ndarray]:
    """Sign-balanced hit rate H = 0.5 (H_up + H_down) and each row's influence on H."""
    up = pred > 0
    n_up, n_dn = up.sum(), (~up).sum()
    h_up = hit[up].mean() if n_up else np.nan
    h_dn = hit[~up].mean() if n_dn else np.nan
    infl = np.where(up, (hit - h_up) / (2 * max(n_up, 1)), (hit - h_dn) / (2 * max(n_dn, 1)))
    return 0.5 * (h_up + h_dn), infl


def mean_influence(x: np.ndarray) -> tuple[float, np.ndarray]:
    m = x.mean()
    return m, (x - m) / len(x)


def clustered_se(infl: np.ndarray, pos: np.ndarray) -> float:
    """SE from influence values, clustered by event day (CR1 small-sample factor)."""
    s = pd.Series(infl).groupby(pos).sum().to_numpy()
    G = len(s)
    return float(np.sqrt(G / (G - 1) * (s**2).sum())) if G > 1 else np.nan


def _parts(p: pd.DataFrame, car_col: str):
    car, pred = p[car_col].to_numpy(), p["pred"].to_numpy()
    hit = (np.sign(car) == pred).astype(float)
    H, ih = hit_influence(hit, pred)
    C, ic = mean_influence(pred * car)  # signed CAR: positive = moved as predicted
    return H, ih, C, ic


def graph_test(p: pd.DataFrame, car_col: str) -> dict:
    if len(p) < 2:
        return {"n_pairs": len(p)}
    H, ih, C, ic = _parts(p, car_col)
    pos = p["pos"].to_numpy()
    se_h, se_c = clustered_se(ih, pos), clustered_se(ic, pos)
    return {
        "hit_rate": H,
        "hit_se": se_h,
        "hit_z": (H - 0.5) / se_h if se_h > 0 else np.nan,
        "car_bps": 1e4 * C,
        "car_se_bps": 1e4 * se_c,
        "car_t": C / se_c if se_c > 0 else np.nan,
        "n_pairs": len(p),
        "n_events": p["event_id"].nunique(),
        "n_dates": len(np.unique(pos)),
    }


def paired_diff(a: pd.DataFrame, b: pd.DataFrame, car_col: str) -> dict:
    """Graph a minus graph b on the same event set; SE clustered on the union of dates."""
    Ha, iha, Ca, ica = _parts(a, car_col)
    Hb, ihb, Cb, icb = _parts(b, car_col)
    pos = np.r_[a["pos"].to_numpy(), b["pos"].to_numpy()]
    se_h = clustered_se(np.r_[iha, -ihb], pos)
    se_c = clustered_se(np.r_[ica, -icb], pos)
    return {
        "diff_hit_pp": 100 * (Ha - Hb),
        "diff_hit_se_pp": 100 * se_h,
        "diff_hit_z": (Ha - Hb) / se_h,
        "diff_car_bps": 1e4 * (Ca - Cb),
        "diff_car_se_bps": 1e4 * se_c,
        "diff_car_t": (Ca - Cb) / se_c,
    }


def overlap(a: pd.DataFrame, b: pd.DataFrame) -> float:
    """Share of graph a's edges that are also in graph b (b may be per-year: any year)."""
    ka = set(zip(a["ticker_a"], a["ticker_b"], strict=True))
    kb = set(zip(b["ticker_a"], b["ticker_b"], strict=True))
    return len(ka & kb) / len(ka) if ka else np.nan


def car_path(p: pd.DataFrame, A: np.ndarray, lookup, days: int) -> pd.DataFrame:
    """Mean cumulative signed abnormal return of linked peers, days 1..days (no clustering)."""
    j = lookup.col[p["peer"]].to_numpy()
    t, pred = p["pos"].to_numpy(), p["pred"].to_numpy()
    rows, cum = [], np.zeros(len(p))
    for k in range(1, days + 1):
        cum = cum + np.nan_to_num(A[t + k, j]) * pred
        rows.append({"day": k, "mean_signed_car_bps": 1e4 * cum.mean()})
    return pd.DataFrame(rows)
