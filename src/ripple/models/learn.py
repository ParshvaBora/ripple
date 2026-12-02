"""Walk-forward fitting (train on all years before Y, test on Y) and evaluation."""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ripple.models.dataset import rule_score
from ripple.studies import stats

MODELS = ["rule", "logistic", "lightgbm"]


def walk_forward(df: pd.DataFrame, feats: list[str], mcfg: dict, seed: int):
    preds, imps = [], []
    for y in range(mcfg["first_test_year"], int(df["year"].max()) + 1):
        tr, te = df[df["year"] < y], df[df["year"] == y]
        if te.empty:
            continue
        lr = make_pipeline(
            StandardScaler(), LogisticRegression(C=mcfg["logistic_C"], max_iter=2000)
        ).fit(tr[feats], tr["y"])
        gb = LGBMClassifier(**mcfg["lightgbm"], random_state=seed, verbose=-1)
        gb.fit(tr[feats], tr["y"])
        out = te[["event_id", "pos", "date", "year", "sign", "relation", "y"]].copy()
        out[[c for c in te if c.startswith("car_")]] = te[[c for c in te if c.startswith("car_")]]
        out["linked"] = te["linked"].to_numpy()
        out["p_base"] = tr["y"].mean()
        out["s_rule"] = rule_score(te)
        out["p_logistic"] = lr.predict_proba(te[feats])[:, 1]
        out["p_lightgbm"] = gb.predict_proba(te[feats])[:, 1]
        preds.append(out)
        gain = gb.booster_.feature_importance("gain")
        coef = lr[-1].coef_[0]
        imps.append(
            pd.DataFrame(
                {
                    "feature": feats,
                    "lgbm_gain_share": gain / gain.sum() if gain.sum() else 0.0,
                    "logit_coef_std": coef,
                    "test_year": y,
                }
            )
        )
    return pd.concat(preds, ignore_index=True), pd.concat(imps, ignore_index=True)


def score_col(m: str) -> str:
    return "s_rule" if m == "rule" else f"p_{m}"


def auc_ci(y: np.ndarray, s: np.ndarray, pos: np.ndarray, n_boot: int, rng):
    """AUC with a 95% bootstrap CI that resamples whole event days (keeps clustering)."""
    auc = roc_auc_score(y, s)
    days, inv = np.unique(pos, return_inverse=True)
    rows = pd.Series(np.arange(len(y))).groupby(inv).apply(np.array).to_list()
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([rows[k] for k in rng.integers(0, len(days), len(days))])
        if len(np.unique(y[idx])) == 2:
            boots.append(roc_auc_score(y[idx], s[idx]))
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return auc, lo, hi


def follow_calls(pr: pd.DataFrame, m: str, car: str, top: float | None = None) -> dict:
    """Hit rate (sign-balanced, date-clustered) when following the model's direction call:
    'same way as the shock' if score > 0.5 (rule: > 0), else 'opposite'. With `top`, only
    the most confident share of rows per test year."""
    s = pr[score_col(m)].to_numpy()
    mid = 0.0 if m == "rule" else 0.5
    q = pr.assign(conf=np.abs(s - mid), mult=np.where(s > mid, 1, -1))
    if m == "rule":
        q = q[q["linked"] == 1]  # the rule makes no call on rejected pairs
    if top is not None:
        cut = q.groupby("year")["conf"].transform(lambda c: c.quantile(1 - top))
        q = q[q["conf"] >= cut]
    q = q.assign(pred=q["sign"] * q["mult"]).sort_values("pos", kind="stable")
    return stats.graph_test(q, car)


def evaluate(pr: pd.DataFrame, car: str, n_boot: int, rng) -> tuple[pd.DataFrame, pd.DataFrame]:
    y, pos = pr["y"].to_numpy(), pr["pos"].to_numpy()
    rows = []
    ll_base = log_loss(y, pr["p_base"])
    for m in MODELS:
        s = pr[score_col(m)].to_numpy()
        auc, lo, hi = auc_ci(y, s, pos, n_boot, rng)
        r = {"model": m, "auc": auc, "auc_lo": lo, "auc_hi": hi, "n_rows": len(pr)}
        if m != "rule":
            r |= {
                "log_loss": log_loss(y, s),
                "log_loss_skill_pct": 100 * (1 - log_loss(y, s) / ll_base),
                "brier": brier_score_loss(y, s),
            }
        for tag, top in (("all", None), ("top10", 0.10)):
            # the rule scores every linked pair the same, so it has no "most confident" 10%
            f = {} if (m == "rule" and top) else follow_calls(pr, m, car, top)
            r |= {
                f"{tag}_hit_rate": f.get("hit_rate"),
                f"{tag}_hit_z": f.get("hit_z"),
                f"{tag}_car_bps": f.get("car_bps"),
                f"{tag}_n": f.get("n_pairs"),
            }
        rows.append(r)
    by_year = [
        {"model": m, "test_year": yr, "auc": roc_auc_score(g["y"], g[score_col(m)])}
        for m in MODELS
        for yr, g in pr.groupby("year")
    ]
    return pd.DataFrame(rows), pd.DataFrame(by_year)


def deciles(pr: pd.DataFrame) -> pd.DataFrame:
    """Share of peers that moved with the shock, by decile of predicted probability."""
    out = []
    for m in ("logistic", "lightgbm"):
        d = pd.qcut(pr[f"p_{m}"], 10, labels=False, duplicates="drop")
        g = pr.groupby(d).agg(p_mean=(f"p_{m}", "mean"), y_mean=("y", "mean"), n=("y", "size"))
        out.append(g.reset_index(names="decile").assign(model=m))
    return pd.concat(out, ignore_index=True)
