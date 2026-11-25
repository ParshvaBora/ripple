"""Per-link evidence that sharpens as shocks accumulate (empirical-Bayes shrinkage).

For each directed link src -> peer, the outcome of one shock is the peer's excess
volatility x (mean |SAR| days 1-5 minus its own [-60,-11] baseline; the pre-registered
measure). A link with few past shocks is pulled toward the average of its relation type;
with more history its own record dominates (normal-normal model, method of moments):

    shrunk = mu_r + B (mean_i - mu_r),   B = tau2 / (tau2 + s2 / n_i)
"""

import numpy as np
import pandas as pd

KEY = ["src", "peer"]


def fit(df: pd.DataFrame, value: str = "x") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (pair table, relation table) fitted on the rows of `df`."""
    pairs, rels = [], []
    for r, g in df.groupby("relation"):
        mu = g[value].mean()
        by = g.groupby(KEY)[value].agg(n="size", raw_mean="mean")
        dev = g[value] - g.groupby(KEY)[value].transform("mean")
        N, P = len(g), len(by)
        s2 = (dev**2).sum() / (N - P) if N > P else g[value].var()
        tau2 = max(by["raw_mean"].var() - (s2 / by["n"]).mean(), 1e-6) if P > 1 else 1e-6
        B = tau2 / (tau2 + s2 / by["n"])
        by["shrunk"] = mu + B * (by["raw_mean"] - mu)
        by["post_sd"] = np.sqrt(1 / (1 / tau2 + by["n"] / s2))
        by["weight_own"] = B
        by["same_dir_share"] = g.groupby(KEY)["same_dir"].mean()
        pairs.append(by.reset_index().assign(relation=r, prior=mu))
        rels.append(
            {
                "relation": r,
                "prior": mu,
                "between_sd": np.sqrt(tau2),
                "within_sd": np.sqrt(s2),
                "n_obs": N,
                "n_links": P,
                "base_abs_sar": g["base_abs"].mean(),
                "same_dir_share": g["same_dir"].mean(),
            }
        )
    return pd.concat(pairs, ignore_index=True), pd.DataFrame(rels)


def predict(rows: pd.DataFrame, pairs: pd.DataFrame, rels: pd.DataFrame) -> pd.DataFrame:
    """Attach predictions to `rows`: global, relation prior, raw pair mean, shrunk.
    Links with no history fall back to their relation prior (then the global mean)."""
    glob = (rels["prior"] * rels["n_obs"]).sum() / rels["n_obs"].sum()
    out = rows.merge(rels[["relation", "prior"]], on="relation", how="left")
    out = out.merge(pairs[[*KEY, "raw_mean", "shrunk", "n"]], on=KEY, how="left")
    out["prior"] = out["prior"].fillna(glob)
    out["pred_global"] = glob
    out["pred_relation"] = out["prior"]
    out["pred_raw"] = out["raw_mean"].fillna(out["prior"])
    out["pred_shrunk"] = out["shrunk"].fillna(out["prior"])
    out["n"] = out["n"].fillna(0)
    return out


PREDS = ["pred_global", "pred_relation", "pred_raw", "pred_shrunk"]


def walk_forward(df: pd.DataFrame, first_year: int) -> pd.DataFrame:
    """Fit on all years before Y, predict each link-shock outcome in Y. Skill = % lower
    mean squared error than the global mean (positive = better than knowing nothing)."""
    rows = []
    for y in range(first_year, int(df["year"].max()) + 1):
        tr, te = df[df["year"] < y], df[df["year"] == y]
        if te.empty:
            continue
        p = predict(te, *fit(tr))
        mse = {c: ((p["x"] - p[c]) ** 2).mean() for c in PREDS}
        r = {"test_year": y, "n_test": len(p), "share_with_history": float((p["n"] > 0).mean())}
        for c in PREDS[1:]:
            r[f"skill_{c[5:]}_pct"] = 100 * (1 - mse[c] / mse["pred_global"])
            r[f"corr_{c[5:]}"] = p["x"].corr(p[c])
        rows.append(r)
    return pd.DataFrame(rows)
