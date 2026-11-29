"""Economic value of the ripple risk forecast (pre-registered in docs/DECISIONS.md).

`python -m ripple.model.econ`. Variance forecasts of each firm's abnormal return:
  A  EWMA (lambda 0.94)
  B  A x (p_no_graph / p_usual)^k     Hawkes, self + market only
  C  A x (p_graph / p_usual)^k        typed LLM-graph Hawkes
k is fitted on the training years of each walk-forward step (minimum QLIKE).
"""

import sys
from math import erf, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import minimize_scalar

from ripple.model import hawkes as hk

LAMBDA = 0.94
FIRST = 2019


def ewma_var(ar: np.ndarray) -> np.ndarray:
    """Forecast for day t uses returns up to t-1 (NaN returns skipped)."""
    T, n = ar.shape
    out = np.full((T, n), np.nan)
    v = np.nanvar(ar[:60], axis=0)
    for t in range(T):
        out[t] = v
        x = ar[t]
        ok = np.isfinite(x)
        v = np.where(ok, LAMBDA * v + (1 - LAMBDA) * np.where(ok, x, 0) ** 2, v)
    return out


def qlike(var, ar):
    return np.log(var) + ar**2 / var


def fit_k(base, ratio, ar, mask):
    """Exponent k (0..3) minimising mean QLIKE on `mask` rows."""

    def loss(k):
        v = base * ratio**k
        q = qlike(v, ar)
        return np.nanmean(np.where(mask, q, np.nan))

    return minimize_scalar(loss, bounds=(0.0, 3.0), method="bounded").x


def run(cfg, fcfg, u):
    from ripple.study.__main__ import prepare

    prep = prepare(cfg, fcfg, u)
    sar = prep["mm"]["sar"]
    keep = sar.index >= sar.dropna(how="all").index[0]
    sar, ar = sar[keep], prep["mm"]["ar"][keep]
    firms = list(sar.columns)
    N, valid = hk.events(sar)
    years = sar.index.year.to_numpy()
    A = ar.to_numpy()
    base = ewma_var(A)
    g = pd.read_csv(Path(cfg["graph"]["dir"]) / f"llm_graph_{u}.csv")
    W = hk.layer_matrices(g, firms)

    var = {"A": base.copy(), "B": np.full_like(base, np.nan), "C": np.full_like(base, np.nan)}
    ks = []
    for Y in range(FIRST, int(years.max()) + 1):
        tr = valid & (years < Y)[:, None]
        te = valid & (years == Y)[:, None]
        if not te.any():
            continue
        mu = (N * tr).sum(axis=0) / np.maximum(tr.sum(axis=0), 1)
        mu = np.where(mu > 0, mu, N[tr].mean())
        p_usual = -np.expm1(-mu)
        for name, Wm in (("B", {}), ("C", W)):
            X = hk.drivers(N, Wm)
            m = hk.Hawkes(["self", "mkt", *Wm.keys()]).fit(X, mu, N, tr)
            lam = m.intensity(m.theta, X, mu)
            ratio = -np.expm1(-lam) / p_usual[None, :]
            fit_rows = tr & np.isfinite(A) & np.isfinite(base)
            k = fit_k(base, ratio, A, fit_rows)
            var[name][te] = (base * ratio**k)[te]
            ks.append({"universe": u, "test_year": Y, "model": name, "k": k})
    test = valid & (years >= FIRST)[:, None] & np.isfinite(A) & np.isfinite(base)

    def loss_diff(a, b):
        d = np.where(test, qlike(var[a], A) - qlike(var[b], A), np.nan)
        ok = np.isfinite(d)
        n = ok.sum()
        m = np.nansum(d) / n
        per_day = np.nansum(np.where(ok, d - m, 0.0), axis=1)
        G = (ok.sum(axis=1) > 0).sum()
        se = np.sqrt(G / (G - 1) * (per_day**2).sum()) / n
        return {
            "universe": u,
            "test": f"QLIKE {a} - {b} (negative = {a} better)",
            "mean": m,
            "se": se,
            "t": m / se,
            "p_one_sided_better": 0.5 * (1 + erf((m / se) / sqrt(2))),
            "n_firm_days": int(n),
        }

    res = [loss_diff("C", "B"), loss_diff("C", "A"), loss_diff("B", "A")]
    for name in ("A", "B", "C"):
        res.append(portfolio_stats(u, name, var[name], A, test, sar.index))
    return pd.DataFrame(res), pd.DataFrame(ks)


def portfolio_stats(u, name, var, A, test, idx):
    """Long-only inverse-volatility portfolio of abnormal returns, rebalanced daily."""
    rows = np.where(test.any(axis=1))[0]
    w = np.where(test & np.isfinite(var) & (var > 0), 1 / np.sqrt(var), 0.0)
    w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    r = np.nansum(w * np.nan_to_num(A), axis=1)[rows]
    turnover = np.abs(np.diff(w[rows], axis=0)).sum(axis=1).mean()
    cum = np.cumsum(r)
    dd = (cum - np.maximum.accumulate(cum)).min()
    return {
        "universe": u,
        "test": f"portfolio {name}",
        "ann_vol_pct": 100 * r.std() * sqrt(252),
        "ann_return_pct": 100 * r.mean() * 252,
        "sharpe": r.mean() / r.std() * sqrt(252),
        "max_drawdown_pct": 100 * dd,
        "daily_turnover": turnover,
        "n_days": len(r),
        "from": str(idx[rows[0]].date()),
        "to": str(idx[rows[-1]].date()),
    }


def main(argv=None) -> int:
    from ripple.feasibility.config import load_config
    from ripple.graph import freeze

    with open("configs/prototype.yaml") as f:
        cfg = yaml.safe_load(f)
    freeze.verify_lock(Path(cfg["graph"]["dir"]))
    fcfg = load_config(cfg["study"]["feasibility_config"])
    out = Path(cfg["study"]["results_dir"])
    R, K = [], []
    for u in (argv or sys.argv[1:]) or cfg["universes"]:
        r, k = run(cfg, fcfg, u)
        R.append(r)
        K.append(k)
    r, k = pd.concat(R, ignore_index=True), pd.concat(K, ignore_index=True)
    r.to_csv(out / "econ_tests.csv", index=False)
    k.to_csv(out / "econ_k.csv", index=False)
    pd.set_option("display.width", 240)
    print(r.round(5).to_string(index=False))
    print(k.pivot_table(index=["universe", "test_year"], columns="model", values="k").round(2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
