"""ML and neural-net challengers to the typed graph Hawkes model (pre-registered in
docs/DECISIONS.md, "ML and neural-net challengers").

Task = product test T1: P(|SAR| >= 2 tomorrow) per firm-day, walk-forward by year.
Challengers: LightGBM without / with graph features, and a small neural net (sklearn
MLP) with graph features. Also a learning curve (does more history help?) and the
graph's gain after the LLM's training cutoff.

`python -m ripple.model.challengers [universe ...]`
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

from ripple.model import hawkes as hk
from ripple.model.product_tests import ece

FIRST = 2019
SEED = 42
LGBM = dict(
    n_estimators=400,
    learning_rate=0.05,
    num_leaves=31,
    min_child_samples=1000,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    random_state=SEED,
    verbose=-1,
)
MLP = dict(
    hidden_layer_sizes=(64, 32),
    batch_size=4096,
    alpha=1e-4,
    max_iter=30,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=3,
    random_state=SEED,
)


# ---------------- features ----------------
def _lag(a: np.ndarray, k: int) -> np.ndarray:
    return np.vstack([np.zeros((k, a.shape[1])), a[:-k]])


def features(sar: pd.DataFrame, N: np.ndarray, W: dict) -> tuple[np.ndarray, list, list]:
    """F[t, i, k] from days before t only. Returns F, names, and the names that use
    the graph. The firm's training-period event rate is added per fold (`with_rate`)."""
    A = np.abs(np.nan_to_num(sar.to_numpy()))
    X = hk.drivers(N, W)
    cols, names = [], []

    def add(name, v):
        cols.append(v.astype(np.float32))
        names.append(name)

    for k in range(1, 6):
        add(f"abs_sar_lag{k}", _lag(A, k))
    roll = pd.DataFrame(A).rolling(20, min_periods=5).mean().shift(1).fillna(0).to_numpy()
    add("abs_sar_mean20", roll)
    for b in (0.5, 0.8, 0.95):
        add(f"own_events_decay{b}", hk.decay(X["self"], b)[0])
    add("mkt_share", X["mkt"])
    for b in (0.5, 0.8):
        add(f"mkt_share_decay{b}", hk.decay(X["mkt"], b)[0])
    add("mkt_abs_sar", np.repeat(_lag(A, 1).mean(axis=1, keepdims=True), A.shape[1], axis=1))
    graph = []
    lagA = _lag(A, 1)
    for r, w in W.items():
        for name, v in (
            (f"{r}_events", X[r]),
            (f"{r}_events_decay0.5", hk.decay(X[r], 0.5)[0]),
            (f"{r}_events_decay0.8", hk.decay(X[r], 0.8)[0]),
            (f"{r}_abs_sar", lagA @ w.T),
        ):
            add(name, v)
            graph.append(name)
    return np.stack(cols, axis=2), names, graph


def with_rate(F, mask, N, train) -> np.ndarray:
    """Rows of F under `mask`, plus the firm's event rate over the `train` days."""
    mu = (N * train).sum(axis=0) / np.maximum(train.sum(axis=0), 1)
    mu = np.where(mu > 0, mu, N[train].mean())
    rate = np.broadcast_to(mu.astype(np.float32), N.shape)[mask]
    return np.column_stack([F[mask], rate])


def make_model(kind: str):
    if kind == "mlp":
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(StandardScaler(), MLPClassifier(**MLP))
    from lightgbm import LGBMClassifier

    return LGBMClassifier(**LGBM)


def bern_ll(p, y):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return y * np.log(p) + (1 - y) * np.log1p(-p)


def walk_forward(F, keep, N, valid, years, kind, last_train=None, test_years=None):
    """Fit on years < Y (or <= last_train), score Y. Returns per firm-day log-lik and
    probability (T x n, NaN outside test years) and the last fold's model."""
    ll, prob = np.full(N.shape, np.nan), np.full(N.shape, np.nan)
    Fk = F[:, :, keep]
    m = None
    for Y in test_years or range(FIRST, int(years.max()) + 1):
        end = Y - 1 if last_train is None else last_train
        tr = valid & (years <= end)[:, None]
        te = valid & (years == Y)[:, None]
        if not te.any():
            continue
        m = make_model(kind).fit(with_rate(Fk, tr, N, tr), N[tr])
        p = m.predict_proba(with_rate(Fk, te, N, tr))[:, 1]
        prob[te], ll[te] = p, bern_ll(p, N[te])
        print(f"    {kind} test {Y} (train <= {end}): ll {np.nanmean(ll[te]):.5f}")
    return ll, prob, m


def newey_west_t(ll_a, ll_b, lags: int = 10) -> float:
    """t of the mean gain with a Newey-West (Bartlett, `lags` days) SE on the daily totals:
    allows serial correlation across days, on top of correlation within a day."""
    d = ll_a - ll_b
    ok = np.isfinite(d)
    rows = ok.any(axis=1)
    n = ok.sum()
    m = np.nansum(d) / n
    e = np.nansum(np.where(ok, d - m, 0.0), axis=1)[rows]
    lrv = (e**2).sum()
    for k in range(1, lags + 1):
        lrv += 2 * (1 - k / (lags + 1)) * (e[k:] * e[:-k]).sum()
    return float(m / (np.sqrt(lrv) / n))


def hawkes_fold(N, valid, years, W, Y, end):
    X = hk.drivers(N, W)
    tr = valid & (years <= end)[:, None]
    te = valid & (years == Y)[:, None]
    mu = (N * tr).sum(axis=0) / np.maximum(tr.sum(axis=0), 1)
    mu = np.where(mu > 0, mu, N[tr].mean())
    m = hk.Hawkes(["self", "mkt", *W.keys()]).fit(X, mu, N, tr)
    ll, _ = m.loglik(X, mu, N, te)
    return float(np.nanmean(np.where(te, ll, np.nan)))


def summary(u, name, ll, prob, N, ll_ref, years):
    te = np.isfinite(ll)
    p, y = prob[te], N[te]
    row = {
        "universe": u,
        "model": name,
        "loglik_per_firm_day": float(np.mean(ll[te])),
        "brier": float(np.mean((p - y) ** 2)),
        "auc": float(roc_auc_score(y, p)),
        "ece_pp": 100 * ece(p, y)[0],
        "n_firm_days": int(te.sum()),
    }
    if ll_ref is not None:
        g = hk.gain_test(ll, ll_ref)
        row |= {f"vs_hawkes_{k}": v for k, v in g.items() if k != "n_firm_days"}
        row["vs_hawkes_t_newey_west"] = newey_west_t(ll, ll_ref)
        d = pd.DataFrame({"y": years[np.where(te)[0]], "d": (ll - ll_ref)[te]})
        by = d.groupby("y")["d"].mean()
        row["years_better_than_hawkes"] = f"{int((by > 0).sum())}/{len(by)}"
    return row


def run(cfg, fcfg, u):
    from ripple.study.__main__ import prepare

    prep = prepare(cfg, fcfg, u)
    sar = prep["mm"]["sar"]
    sar = sar[sar.index >= sar.dropna(how="all").index[0]]
    firms = list(sar.columns)
    N, valid = hk.events(sar)
    years = sar.index.year.to_numpy()
    g = pd.read_csv(Path(cfg["graph"]["dir"]) / f"llm_graph_{u}.csv")
    W = hk.layer_matrices(g, firms, typed=True)
    F, names, graph = features(sar, N, W)
    no_graph = [k for k, n in enumerate(names) if n not in graph]
    every = list(range(len(names)))
    print(f"[{u}] {N.shape[1]} firms x {N.shape[0]} days, {len(names)} features")

    print(f"[{u}] Hawkes (typed graph, and no graph)")
    ll_h, p_h, _ = hk.walk_forward(N, valid, years, W, FIRST)
    ll_h0, p_h0, _ = hk.walk_forward(N, valid, years, {}, FIRST)
    lls = {"Hawkes, typed LLM graph": (ll_h, p_h), "Hawkes, no graph": (ll_h0, p_h0)}
    print(f"[{u}] LightGBM without graph")
    ll, p, _ = walk_forward(F, no_graph, N, valid, years, "lgbm")
    lls["LightGBM, no graph"] = (ll, p)
    print(f"[{u}] LightGBM with graph")
    ll, p, lgbm = walk_forward(F, every, N, valid, years, "lgbm")
    lls["LightGBM, with graph"] = (ll, p)
    print(f"[{u}] neural net (MLP) with graph")
    ll, p, _ = walk_forward(F, every, N, valid, years, "mlp")
    lls["Neural net (MLP), with graph"] = (ll, p)

    rows = [
        summary(u, k, ll, p, N, None if k.startswith("Hawkes, typed") else ll_h, years)
        for k, (ll, p) in lls.items()
    ]
    gml = hk.gain_test(lls["LightGBM, with graph"][0], lls["LightGBM, no graph"][0])
    rows.append(
        {"universe": u, "model": "graph gain inside LightGBM (with - without)"}
        | {f"vs_hawkes_{k}": v for k, v in gml.items()}
        | {
            "vs_hawkes_t_newey_west": newey_west_t(
                *(lls[k][0] for k in ("LightGBM, with graph", "LightGBM, no graph"))
            )
        }
    )
    imp = pd.Series(lgbm.booster_.feature_importance("gain"), index=[*names, "event_rate"])
    rows[3]["graph_feature_gain_share_pct"] = float(100 * imp[graph].sum() / imp.sum())

    # graph gain after the LLM's training cutoff (report only)
    cut = (sar.index >= pd.Timestamp(cfg["study"]["post_cutoff_start"]))[:, None]
    post = []
    for name, a, b in (
        ("Hawkes: typed graph - no graph", ll_h, ll_h0),
        (
            "LightGBM: with graph - without",
            lls["LightGBM, with graph"][0],
            lls["LightGBM, no graph"][0],
        ),
    ):
        for period, keep in (
            ("before cutoff (2019 - Jun 2026)", ~cut),
            ("after cutoff (Jul-Nov 2026)", cut),
        ):
            m = np.where(keep, 1.0, np.nan)
            post.append(
                {"universe": u, "comparison": name, "period": period}
                | hk.gain_test(a * m, b * m)
                | {"t_newey_west": newey_west_t(a * m, b * m)}
            )

    # learning curve (report only)
    curve = []
    for Y in (2025, 2026):
        for end in (2018, 2020, 2022, 2024, Y - 1):
            print(f"[{u}] learning curve: test {Y}, train <= {end}")
            h = hawkes_fold(N, valid, years, W, Y, end)
            ll_g, _, _ = walk_forward(F, every, N, valid, years, "lgbm", end, [Y])
            curve += [
                {
                    "universe": u,
                    "test_year": Y,
                    "train_to": end,
                    "model": "Hawkes, typed LLM graph",
                    "loglik_per_firm_day": h,
                },
                {
                    "universe": u,
                    "test_year": Y,
                    "train_to": end,
                    "model": "LightGBM, with graph",
                    "loglik_per_firm_day": float(np.nanmean(ll_g)),
                },
            ]
    return pd.DataFrame(rows), pd.DataFrame(post), pd.DataFrame(curve)


def main(argv=None) -> int:
    from ripple.feasibility.config import load_config
    from ripple.graph import freeze

    with open("configs/prototype.yaml") as f:
        cfg = yaml.safe_load(f)
    freeze.verify_lock(Path(cfg["graph"]["dir"]))
    fcfg = load_config(cfg["study"]["feasibility_config"])
    out = Path(cfg["study"]["results_dir"])
    R, P, C = [], [], []
    for u in (argv or sys.argv[1:]) or cfg["universes"]:
        r, p, c = run(cfg, fcfg, u)
        R.append(r)
        P.append(p)
        C.append(c)
    r, p, c = (pd.concat(x, ignore_index=True) for x in (R, P, C))
    r.to_csv(out / "challengers.csv", index=False)
    p.to_csv(out / "challengers_post_cutoff.csv", index=False)
    c.to_csv(out / "learning_curve.csv", index=False)
    pd.set_option("display.width", 250)
    print(r.to_string(index=False))
    print(p.to_string(index=False))
    print(c.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
