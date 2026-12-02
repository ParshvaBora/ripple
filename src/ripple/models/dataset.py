"""One row per (source event, candidate peer); features known at the close of day 0.

Rows use every shortlist pair (linked and LLM-rejected), each in both directions.
Target: the peer's CAR over the short horizon has the same sign as the source shock.
"""

import numpy as np
import pandas as pd

from ripple.graph.labeller import LABELS
from ripple.studies import stats

CONF = {"low": 0, "medium": 1, "high": 2}


def directed_candidates(g: pd.DataFrame, nodes: set[str]) -> pd.DataFrame:
    """All shortlist pairs in both directions, with the supply-chain role of the source:
    +1 = source supplies the peer, -1 = peer supplies the source, 0 = n/a or both."""
    g = g[g["ticker_a"].isin(nodes) & g["ticker_b"].isin(nodes)]
    sup = g["direction"].map({"A_to_B": 1, "B_to_A": -1}).fillna(0).to_numpy()
    cols = ["relation", "confidence", "expected_sign", "cosine", "same_sector"]
    fwd = g[cols].assign(
        src=g["ticker_a"].to_numpy(), peer=g["ticker_b"].to_numpy(), src_supplies=sup
    )
    bwd = g[cols].assign(
        src=g["ticker_b"].to_numpy(), peer=g["ticker_a"].to_numpy(), src_supplies=-sup
    )
    return pd.concat([fwd, bwd], ignore_index=True).assign(mult=1)


def prior_year_corr(ar: pd.DataFrame, years: list[int], min_obs: int) -> dict[int, pd.DataFrame]:
    """Abnormal-return correlation matrix of year Y-1, keyed by Y (no look-ahead)."""
    return {y: ar[ar.index.year == y - 1].corr(min_periods=min_obs) for y in years}


def build_dataset(prep: dict, g: pd.DataFrame, horizons: dict, short: str, min_obs: int):
    ev, lookup, mm = prep["ev"], prep["lookup"], prep["mm"]
    d = directed_candidates(g, set(prep["have"]))
    p = stats.build_pairs(ev, d, lookup, horizons)
    p = p.merge(ev[["pos", "ticker", "sar"]].rename(columns={"ticker": "src"}), on=["pos", "src"])
    p = p.sort_values("pos", kind="stable").reset_index(drop=True)

    # peer's own abnormal return on the shock day (known at the close of day 0)
    j = lookup.col[p["peer"]].to_numpy()
    p["peer_ar0_signed"] = lookup.A[p["pos"].to_numpy(), j] * p["sign"]
    p = p.dropna(subset=["peer_ar0_signed"]).reset_index(drop=True)

    years = sorted(p["date"].dt.year.unique())
    corr = prior_year_corr(mm["ar"], years, min_obs)
    p["year"] = p["date"].dt.year
    p["comove"] = np.nan
    for y, c in corr.items():
        m = (p["year"] == y).to_numpy()
        ci, cj = c.index.get_indexer(p.loc[m, "src"]), c.columns.get_indexer(p.loc[m, "peer"])
        p.loc[m, "comove"] = c.to_numpy()[ci, cj]

    grp = prep["group_of"]
    X = pd.DataFrame(
        {
            "linked": (p["relation"] != "unrelated").astype(int),
            "confidence": p["confidence"].map(CONF),
            "llm_sign": p["expected_sign"],
            "src_supplies": p["src_supplies"],
            "cosine": p["cosine"],
            "same_sector": p["same_sector"].astype(int),
            "same_industry": (grp[p["src"]].to_numpy() == grp[p["peer"]].to_numpy()).astype(int),
            "comove": p["comove"].fillna(0.0),
            "comove_missing": p["comove"].isna().astype(int),
            "shock_abs_sar": p["sar"].abs(),
            "shock_up": (p["sign"] > 0).astype(int),
            "peer_ar0_signed": p["peer_ar0_signed"],
        }
    )
    for r in LABELS:
        X[f"rel_{r}"] = (p["relation"] == r).astype(int)
    p["y"] = (np.sign(p[f"car_{short}"]) == p["sign"]).astype(int)
    keep = ["event_id", "pos", "date", "year", "src", "peer", "sign", "relation", "y"]
    return pd.concat([p[keep + [f"car_{h}" for h in horizons]], X], axis=1), list(X.columns)


def rule_score(df: pd.DataFrame) -> np.ndarray:
    """Rule baseline (P2 rule A as a score): linked & LLM sign >= 0 -> +1, LLM sign -1 ->
    -1, rejected pairs -> 0. Higher = more likely to move with the shock."""
    return np.where(df["linked"] == 0, 0.0, np.where(df["llm_sign"] < 0, -1.0, 1.0))
