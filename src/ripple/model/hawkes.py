"""Typed graph Hawkes model of shock propagation (pre-registered in docs/DECISIONS.md).

Discrete-time (daily) multivariate Hawkes process. Firm i has an event on day t if
|SAR| >= 2. Its intensity uses only days before t:

    lambda_i(t) = c*mu_i + a_self*S_i(t) + a_mkt*M(t) + sum_r a_r*E_{r,i}(t)

S = own past events, M = share of all firms with an event, E_r = confidence-weighted past
events of i's neighbours in relation layer r; each is a geometrically decaying sum
E[t] = b*E[t-1] + (1-b)*X[t] with its own decay b. P(event) = 1 - exp(-lambda).
Fitted by maximum Bernoulli likelihood with exact gradients (L-BFGS-B).

`python -m ripple.model.hawkes` runs the pre-registered walk-forward test.
"""

import sys
from math import erf, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import minimize
from scipy.signal import lfilter

THRESH = 2.0
CONF_W = {"low": 0.5, "medium": 1.0, "high": 1.5}
LAYERS = ["peer", "competitor", "complementary", "supplier_to_customer", "customer_to_supplier"]


# ---------------- inputs ----------------
def events(sar: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """N[t, i] (0/1) and a validity mask (SAR observed)."""
    s = sar.to_numpy()
    valid = np.isfinite(s)
    return (np.abs(np.nan_to_num(s)) >= THRESH).astype(float), valid


def layer_matrices(g: pd.DataFrame, firms: list[str], typed: bool = True) -> dict:
    """W[layer][i, j] = weight with which an event at firm j excites firm i."""
    ix = {f: k for k, f in enumerate(firms)}
    n = len(firms)
    W = {r: np.zeros((n, n)) for r in LAYERS}
    g = g[(g["relation"] != "unrelated") & g["ticker_a"].isin(ix) & g["ticker_b"].isin(ix)]
    for a, b, rel, conf, d in g[
        ["ticker_a", "ticker_b", "relation", "confidence", "direction"]
    ].itertuples(index=False):
        i, j, w = ix[a], ix[b], CONF_W.get(conf, 1.0)
        if rel == "supply_chain":
            # A_to_B: A supplies B. supplier_to_customer: supplier's event excites customer.
            pairs = {
                "A_to_B": [(j, i, "supplier_to_customer"), (i, j, "customer_to_supplier")],
                "B_to_A": [(i, j, "supplier_to_customer"), (j, i, "customer_to_supplier")],
            }
            for x, y, layer in pairs.get(
                d,
                [
                    (j, i, "supplier_to_customer"),
                    (i, j, "supplier_to_customer"),
                    (j, i, "customer_to_supplier"),
                    (i, j, "customer_to_supplier"),
                ],
            ):
                W[layer][x, y] = w
        else:
            layer = "complementary" if rel in ("complementary", "substitute") else rel
            W[layer][i, j] = W[layer][j, i] = w
    if not typed:
        return {"graph": sum(W.values())}
    return {k: v for k, v in W.items() if v.any()}


def industry_matrix(group_of: pd.Series, firms: list[str]) -> dict:
    gr = group_of.reindex(firms).to_numpy()
    W = (gr[:, None] == gr[None, :]).astype(float)
    np.fill_diagonal(W, 0.0)
    return {"industry": W}


def shuffle(W: dict, rng) -> dict:
    p = rng.permutation(next(iter(W.values())).shape[0])
    return {k: v[np.ix_(p, p)] for k, v in W.items()}


def drivers(N: np.ndarray, W: dict) -> dict:
    """X[t] = yesterday's events seen through each channel (no same-day information)."""
    lag = np.vstack([np.zeros((1, N.shape[1])), N[:-1]])
    X = {"self": lag, "mkt": np.repeat(lag.mean(axis=1, keepdims=True), N.shape[1], axis=1)}
    for k, w in W.items():
        X[k] = lag @ w.T
    return X


# ---------------- model ----------------
def _sig(x):
    return 1 / (1 + np.exp(-x))


def decay(X, b):
    """E[t] = b E[t-1] + (1-b) X[t]  and  dE/db."""
    E = lfilter([1 - b], [1, -b], X, axis=0)
    Eprev = np.vstack([np.zeros((1, X.shape[1])), E[:-1]])
    D = lfilter([1.0], [1, -b], Eprev - X, axis=0)
    return E, D


class Hawkes:
    """Parameters: log c, then (log a, logit b) per channel ('self', 'mkt', layers...)."""

    def __init__(self, channels: list[str]):
        self.ch = channels
        self.theta = np.r_[0.0, np.tile([-2.0, 1.0], len(channels))]

    def unpack(self, th):
        c = np.exp(th[0])
        a = np.exp(th[1::2])
        b = _sig(th[2::2])
        return c, a, b

    def intensity(self, th, X, mu, grad=False):
        c, a, b = self.unpack(th)
        lam = c * mu[None, :] * np.ones((next(iter(X.values())).shape[0], 1))
        parts = []
        for k, ch in enumerate(self.ch):
            E, D = decay(X[ch], b[k])
            lam = lam + a[k] * E
            parts.append((E, D))
        return (np.maximum(lam, 1e-8), parts, c) if grad else np.maximum(lam, 1e-8)

    def nll(self, th, X, mu, y, mask):
        lam, parts, c = self.intensity(th, X, mu, grad=True)
        _, a, b = self.unpack(th)
        m = mask
        ll = np.where(m, y * np.log(-np.expm1(-lam)) - (1 - y) * lam, 0.0)
        dl = np.where(m, y / np.expm1(lam) - (1 - y), 0.0)  # d ll / d lambda
        n = m.sum()
        g = np.empty_like(th)
        g[0] = (dl * c * mu[None, :]).sum()
        for k, (E, D) in enumerate(parts):
            g[1 + 2 * k] = (dl * a[k] * E).sum()
            g[2 + 2 * k] = (dl * a[k] * D).sum() * b[k] * (1 - b[k])
        return -ll.sum() / n, -g / n

    def fit(self, X, mu, y, mask):
        r = minimize(
            self.nll,
            self.theta,
            args=(X, mu, y, mask),
            jac=True,
            method="L-BFGS-B",
            bounds=[(-12, 5)] + [(-15, 5), (-8, 8)] * len(self.ch),
            options={"maxiter": 500},
        )
        self.theta, self.result = r.x, r
        return self

    def loglik(self, X, mu, y, mask):
        lam = self.intensity(self.theta, X, mu)
        return np.where(mask, y * np.log(-np.expm1(-lam)) - (1 - y) * lam, np.nan), lam

    def params(self) -> dict:
        c, a, b = self.unpack(self.theta)
        out = {"baseline_scale": c}
        for k, ch in enumerate(self.ch):
            out[f"{ch}_strength"] = a[k]
            out[f"{ch}_half_life_days"] = np.log(0.5) / np.log(b[k]) if 0 < b[k] < 1 else np.nan
        return out


# ---------------- walk-forward ----------------
def walk_forward(N, valid, years, W: dict, first_year: int, rows_out: bool = True):
    """Fit on years < Y, score year Y. Returns per firm-day log-lik (T x n) for test
    years (NaN elsewhere), fitted params per year, and probabilities."""
    X = drivers(N, W)
    ch = ["self", "mkt", *W.keys()]
    ll = np.full(N.shape, np.nan)
    prob = np.full(N.shape, np.nan)
    params = []
    for Y in range(first_year, int(years.max()) + 1):
        tr = valid & (years < Y)[:, None]
        te = valid & (years == Y)[:, None]
        if not te.any():
            continue
        mu = (N * tr).sum(axis=0) / np.maximum(tr.sum(axis=0), 1)
        mu = np.where(mu > 0, mu, N[tr].mean())
        m = Hawkes(ch).fit(X, mu, N, tr)
        ll_y, lam = m.loglik(X, mu, N, te)
        ll[te], prob[te] = ll_y[te], -np.expm1(-lam[te])
        params.append({"test_year": Y, **m.params(), "converged": bool(m.result.success)})
    return ll, prob, pd.DataFrame(params)


def gain_test(ll_a, ll_b):
    """Mean log-lik gain per firm-day of model a over b, SE clustered by day."""
    d = ll_a - ll_b
    ok = np.isfinite(d)
    n = ok.sum()
    m = np.nansum(d) / n
    per_day = np.nansum(np.where(ok, d - m, 0.0), axis=1)
    G = (ok.sum(axis=1) > 0).sum()
    se = np.sqrt(G / (G - 1) * (per_day**2).sum()) / n
    p = 1 - 0.5 * (1 + erf((m / se) / sqrt(2)))
    return {"gain_per_firm_day": m, "se": se, "t": m / se, "p_one_sided": p, "n_firm_days": n}


def run(cfg, fcfg, u, n_shuffles=10, seed=42):
    from ripple.study.__main__ import prepare

    prep = prepare(cfg, fcfg, u)
    sar = prep["mm"]["sar"]
    sar = sar[sar.index >= sar.dropna(how="all").index[0]]
    firms = list(sar.columns)
    N, valid = events(sar)
    years = sar.index.year.to_numpy()
    g = pd.read_csv(Path(cfg["graph"]["dir"]) / f"llm_graph_{u}.csv")
    first = 2019
    models = {
        "no graph (self + market)": {},
        "LLM graph, typed": layer_matrices(g, firms, typed=True),
        "LLM graph, untyped": layer_matrices(g, firms, typed=False),
        "industry graph": industry_matrix(prep["group_of"], firms),
    }
    out, lls, params = {}, {}, []
    for name, W in models.items():
        print(f"[{u}] fitting: {name}")
        ll, prob, par = walk_forward(N, valid, years, W, first)
        lls[name], out[name] = ll, prob
        params.append(par.assign(model=name, universe=u))
    rng = np.random.default_rng(seed)
    shuffled = []
    for s in range(n_shuffles):
        print(f"[{u}] shuffled graph {s + 1}/{n_shuffles}")
        ll, _, _ = walk_forward(N, valid, years, shuffle(models["LLM graph, typed"], rng), first)
        shuffled.append(gain_test(ll, lls["no graph (self + market)"])["gain_per_firm_day"])
    base = lls["no graph (self + market)"]
    res = []
    for name in list(models)[1:]:
        res.append({"universe": u, "model": name} | gain_test(lls[name], base))
    typed = res[0]["gain_per_firm_day"]
    res.append(
        {
            "universe": u,
            "model": f"shuffled LLM graph (x{n_shuffles}), max gain",
            "gain_per_firm_day": max(shuffled),
            "beats_all_shuffles": typed > max(shuffled),
            "shuffle_gains": ";".join(f"{x:.2e}" for x in shuffled),
        }
    )
    te = np.isfinite(base)
    brier = {k: float(np.nanmean((out[k][te] - N[te]) ** 2)) for k in out}
    for r in res:
        r["brier"] = brier.get(r["model"])
    res.append(
        {
            "universe": u,
            "model": "no graph (self + market)",
            "brier": brier["no graph (self + market)"],
        }
    )
    p = out["LLM graph, typed"][te]
    y = N[te]
    q = pd.qcut(p, 10, labels=False, duplicates="drop")
    cal = pd.DataFrame({"decile": q, "p": p, "y": y}).groupby("decile").mean().assign(universe=u)
    return pd.DataFrame(res), pd.concat(params, ignore_index=True), cal.reset_index()


def main(argv=None) -> int:
    from ripple.feasibility.config import load_config
    from ripple.graph import freeze

    with open("configs/prototype.yaml") as f:
        cfg = yaml.safe_load(f)
    freeze.verify_lock(Path(cfg["graph"]["dir"]))
    fcfg = load_config(cfg["study"]["feasibility_config"])
    out = Path(cfg["study"]["results_dir"])
    unis = (argv or sys.argv[1:]) or cfg["universes"]
    R, P, C = [], [], []
    for u in unis:
        r, p, c = run(cfg, fcfg, u)
        R.append(r)
        P.append(p)
        C.append(c)
    r, p, c = (pd.concat(x, ignore_index=True) for x in (R, P, C))
    r.to_csv(out / "hawkes_tests.csv", index=False)
    p.to_csv(out / "hawkes_params.csv", index=False)
    c.to_csv(out / "hawkes_calibration.csv", index=False)
    pd.set_option("display.width", 240)
    print(r.drop(columns=["shuffle_gains"], errors="ignore").to_string(index=False))
    print(p[p["test_year"] == p["test_year"].max()].T.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
