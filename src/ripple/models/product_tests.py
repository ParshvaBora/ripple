"""Product acceptance tests (pre-registered in docs/DECISIONS.md): the numbers a trader reads.

`python -m ripple.models.product_tests`. Round 0 results: `product_*_round0.csv`.
  T1   chance of a big move tomorrow    Brier, skill, AUC, ECE, calibration slope
  T2   chance within 5 days             same; v0 no new shocks, v1 mean-field, v2 + Platt
  T3'  typical week / bad-week loss     real (raw) 5-day return, Kupiec + Christoffersen
  T5   extra movement after a shock     realised vs expected %, by tercile (round 0 rule)
  T6   book typical week / bad week     random 10-stock books
  T7   weeks after a linked shock       are the money bands exceeded more?
Everything out of sample: models and quantiles are fitted on years before the test year.
"""

import sys
from math import erf, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import yaml
from scipy.stats import chi2
from sklearn.metrics import roc_auc_score

from ripple.models import hawkes as hk
from ripple.risk import bands
from ripple.risk import forecast as risk
from ripple.studies.volatility import BASE

FIRST = 2019
H = 5
LEVELS = {"typical week": 0.3173, "bad week": 0.05}  # nominal exceedance


# ---------------- forecasts ----------------
def forecasts(N, valid, years, W: dict, first: int = FIRST, seed: int = 0):
    """Walk-forward P(event tomorrow); P(event within 5 days) as v0 no new shocks, v1
    mean-field (ripple.risk.forecast.project_5d), v2 v1 + Platt recalibration fitted on
    the training years; and the training-period event rate."""
    X = hk.drivers(N, W)
    ch = ["self", "mkt", *W.keys()]
    y5, ok5 = ahead(N, valid)
    rng = np.random.default_rng(seed)
    p1, rate = np.full(N.shape, np.nan), np.full(N.shape, np.nan)
    p5 = {v: np.full(N.shape, np.nan) for v in ("v0", "v1", "v2")}
    for Y in range(first, int(years.max()) + 1):
        tr, te = valid & (years < Y)[:, None], valid & (years == Y)[:, None]
        if not te.any():
            continue
        mu = (N * tr).sum(axis=0) / np.maximum(tr.sum(axis=0), 1)
        mu = np.where(mu > 0, mu, N[tr].mean())
        m = hk.Hawkes(ch).fit(X, mu, N, tr)
        c, a, b = m.unpack(m.theta)
        lam = np.broadcast_to(c * mu, N.shape).copy()
        lam0 = np.broadcast_to(H * c * mu, N.shape).copy()
        E = {}
        for k, name in enumerate(ch):
            E[name], _ = hk.decay(X[name], b[k])
            lam += a[k] * E[name]
            lam0 += a[k] * E[name] * (1 - b[k] ** H) / (1 - b[k])
        lam = np.maximum(lam, 1e-8)
        v1 = risk.project_5d(E, c, mu, a, b, ch, W)
        p1[te], rate[te] = (-np.expm1(-lam))[te], np.broadcast_to(mu, N.shape)[te]
        p5["v0"][te], p5["v1"][te] = (-np.expm1(-lam0))[te], v1[te]
        fit = np.flatnonzero((tr & ok5).ravel())  # Platt on training rows (subsample)
        fit = rng.choice(fit, min(len(fit), 300_000), replace=False)
        lg = sm.GLM(
            y5.ravel()[fit], sm.add_constant(logit(v1.ravel()[fit])), family=sm.families.Binomial()
        ).fit()
        z = lg.params[0] + lg.params[1] * logit(v1[te])
        p5["v2"][te] = 1 / (1 + np.exp(-z))
    return p1, p5, rate


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def ahead(N, valid, h: int = H):
    """Any event in days t..t+h-1 (and whether all those days are observed)."""
    T, n = N.shape
    y, ok = np.full((T, n), np.nan), np.zeros((T, n), bool)
    win = np.lib.stride_tricks.sliding_window_view
    y[: T - h + 1] = win(N, h, axis=0).max(axis=-1)
    ok[: T - h + 1] = win(valid, h, axis=0).all(axis=-1)
    return y, ok


# ---------------- probability metrics ----------------
def brier(p, y):
    return float(np.mean((p - y) ** 2))


def ece(p, y, bins: int = 10) -> tuple[float, pd.DataFrame]:
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    t = (
        pd.DataFrame({"bin": q, "p": p, "y": y})
        .groupby("bin")
        .agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    )
    return float((t["n"] * (t["p"] - t["y"]).abs()).sum() / t["n"].sum()), t.reset_index()


def calibration_line(p, y) -> tuple[float, float]:
    """Logistic recalibration y ~ a + b logit(p); perfect = (0, 1)."""
    r = sm.GLM(y, sm.add_constant(logit(p)), family=sm.families.Binomial()).fit()
    return float(r.params[0]), float(r.params[1])


def prob_block(label, u, p, p0, rate, y, yrs):
    """Metrics for forecast p (typed), p0 (no graph) and the base rate, on rows given."""
    e, rel = ece(p, y)
    a, s = calibration_line(p, y)
    auc, auc0 = roc_auc_score(y, p), roc_auc_score(y, p0)
    by_year = [
        (roc_auc_score(y[yrs == Y], p[yrs == Y]), roc_auc_score(y[yrs == Y], p0[yrs == Y]))
        for Y in np.unique(yrs)
    ]
    b, b0, br = brier(p, y), brier(p0, y), brier(rate, y)
    row = {
        "universe": u,
        "test": label,
        "n": int(len(y)),
        "event_rate": float(y.mean()),
        "mean_forecast": float(p.mean()),
        "brier": b,
        "brier_skill_vs_rate_pct": 100 * (1 - b / br),
        "brier_skill_vs_no_graph_pct": 100 * (1 - b / b0),
        "auc": auc,
        "auc_no_graph": auc0,
        "auc_rate_only": roc_auc_score(y, rate),
        "years_auc_beats_no_graph": f"{sum(x > z for x, z in by_year)}/{len(by_year)}",
        "ece_pp": 100 * e,
        "cal_intercept": a,
        "cal_slope": s,
    }
    return row, rel.assign(universe=u, test=label)


# ---------------- risk-band backtests ----------------
def kupiec(x: int, n: int, p: float) -> float:
    """Proportion-of-failures LR test p-value (chi2, 1 df)."""
    if n == 0:
        return np.nan
    ph = x / n
    ll0 = (n - x) * np.log(1 - p) + x * np.log(p)
    ll1 = (n - x) * np.log(1 - ph) + x * np.log(ph) if 0 < x < n else 0.0
    return float(chi2.sf(-2 * (ll0 - ll1), 1))


def christoffersen(hits: np.ndarray) -> float:
    """Independence LR test p-value: does an exceedance make the next one more likely?"""
    a, b = hits[:-1].astype(int), hits[1:].astype(int)
    n = np.array([[((a == i) & (b == j)).sum() for j in (0, 1)] for i in (0, 1)])
    if n[:, 1].sum() == 0 or n[:, 0].sum() == 0:
        return np.nan

    def ll(cnt, q):
        return sum(c * np.log(x) for c, x in zip(cnt, q, strict=True) if c > 0)

    p01, p11 = n[0, 1] / max(n[0].sum(), 1), n[1, 1] / max(n[1].sum(), 1)
    p = n[:, 1].sum() / n.sum()
    l1 = ll(n[0], (1 - p01, p01)) + ll(n[1], (1 - p11, p11))
    l0 = ll(n.sum(axis=0), (1 - p, p))
    return float(chi2.sf(max(-2 * (l0 - l1), 0.0), 1))


def hit_test(hits: dict, u: str, label: str) -> list[dict]:
    """hits[level]: windows x units (True = band exceeded, NaN = not observable)."""
    rows = []
    for level, hit in hits.items():
        nom = LEVELS[level]
        x, n = int(np.nansum(hit.to_numpy())), int(hit.notna().sum().sum())
        per = []
        for f in hit.columns:
            h = hit[f].dropna().to_numpy().astype(bool)
            if len(h) >= 50:
                per.append((kupiec(int(h.sum()), len(h), nom), christoffersen(h)))
        per = np.array(per) if per else np.full((0, 2), np.nan)
        rows.append(
            {
                "universe": u,
                "test": f"{label}: {level}",
                "n": n,
                "nominal_pct": 100 * nom,
                "exceed_pct": 100 * x / max(n, 1),
                "kupiec_p_pooled": kupiec(x, n, nom),
                "units": len(per),
                "units_reject_kupiec_pct": 100 * float(np.mean(per[:, 0] < 0.05))
                if len(per)
                else np.nan,
                "units_reject_indep_pct": 100 * float(np.nanmean(per[:, 1] < 0.05))
                if len(per)
                else np.nan,
            }
        )
    return rows


def walk_quantiles(z: pd.DataFrame, first: int = FIRST) -> dict:
    """Test year -> q68 / q05 from standardised moves of earlier years only (rows whose
    5-day window ends before the test year)."""
    out = {}
    for Y in range(first, z.index.year.max() + 1):
        cut = z.index[z.index < f"{Y}-01-01"]
        if len(cut) <= H:
            continue
        out[Y] = bands.quantiles(z.loc[: cut[-H - 1]].to_numpy().ravel())
    return out


def band_hits(r: pd.DataFrame, q: dict, start: str, widen: pd.DataFrame | None = None):
    """Non-overlapping weekly windows from `start`: did the real 5-day return leave the
    typical band / lose more than the bad-week figure? Band set at each window's start."""
    R5, s5 = bands.forward(r), bands.ewma_vol(r) * np.sqrt(H)
    if widen is not None:
        s5 = s5 * widen
    rows = r.index[r.index >= start][::H]
    R5, s5 = R5.loc[rows], s5.loc[rows]
    yrs = rows.year
    q68 = pd.Series([q[y]["q68"] for y in yrs], rows)
    q05 = pd.Series([q[y]["q05"] for y in yrs], rows)
    ok = R5.notna() & s5.notna()
    return {
        "typical week": (R5.abs() > s5.mul(q68, axis=0)).where(ok),
        "bad week": (R5 < s5.mul(q05, axis=0)).where(ok),
    }


def two_prop(h1: np.ndarray, h0: np.ndarray) -> float:
    p1, p0 = h1.mean(), h0.mean()
    p = np.r_[h1, h0].mean()
    return float((p1 - p0) / np.sqrt(p * (1 - p) * (1 / len(h1) + 1 / len(h0))))


def linked_shock_test(ev, g, ret, q, hits, u, firms) -> list[dict]:
    """T7: are the money bands exceeded more in weeks right after a linked firm's shock?
    If so (z > 2 at the typical level), widen exposed bands by the ratio of typical
    standardised moves on exposed vs other weeks, fitted on earlier years only."""
    g = g[g["relation"] != "unrelated"]
    week = hits["typical week"].index
    ex = bands.exposure(ev, g, ret.index, firms)
    X = ex.loc[week].to_numpy()
    rows = []
    for level, h in hits.items():
        H_ = h.to_numpy(float)
        ok = np.isfinite(H_)
        e, o = H_[ok & X], H_[ok & ~X]
        wk = np.broadcast_to(np.arange(len(week))[:, None], H_.shape)[ok]
        fit = sm.OLS(H_[ok], sm.add_constant(X[ok].astype(float))).fit(
            cov_type="cluster", cov_kwds={"groups": wk}
        )
        rows.append(
            {
                "universe": u,
                "test": f"T7 weeks after a linked shock: {level}",
                "n": len(e),
                "nominal_pct": 100 * LEVELS[level],
                "exceed_pct": 100 * e.mean(),
                "exceed_other_pct": 100 * o.mean(),
                "z_exposed_vs_other": two_prop(e, o),
                "z_clustered_by_week": float(fit.tvalues[1]),
            }
        )
    if rows[0]["z_exposed_vs_other"] <= 2:
        return rows
    z = bands.standardised(ret).abs()
    widen = pd.DataFrame(1.0, index=ret.index, columns=firms)
    for Y in range(FIRST, ret.index.year.max() + 1):
        past = z.index < f"{Y}-01-01"
        zp, xp = z.loc[past].to_numpy(), ex.loc[past].to_numpy()
        f = np.nanquantile(zp[xp], 0.6827) / np.nanquantile(zp[~xp], 0.6827)
        widen.loc[ret.index.year == Y] = np.where(ex.loc[ret.index.year == Y], f, 1.0)
        rows[-1].setdefault("widen_by_year", "")
        rows[-1]["widen_by_year"] += f"{Y}:{f:.3f} "
    hw = band_hits(ret, q, f"{FIRST}-01-01", widen=widen)
    for level, h in hw.items():
        H_ = h.to_numpy(float)
        e = H_[np.isfinite(H_) & X]
        rows.append(
            {
                "universe": u,
                "test": f"T7 widened bands on exposed weeks: {level}",
                "n": len(e),
                "nominal_pct": 100 * LEVELS[level],
                "exceed_pct": 100 * e.mean(),
                "kupiec_p_pooled": kupiec(int(e.sum()), len(e), LEVELS[level]),
            }
        )
    return rows


# ---------------- extra movement ----------------
def baseline(abs_sar: pd.DataFrame, date, ticker: str) -> float:
    """The linked firm's mean |SAR| over days [-60, -11] (as ripple.pipeline.alerts)."""
    d = pd.Timestamp(date)
    if ticker not in abs_sar or d not in abs_sar.index:
        return np.nan
    t = abs_sar.index.get_loc(d)
    return float(abs_sar[ticker].iloc[t + BASE[0] : t + BASE[1] + 1].mean()) if t >= 60 else np.nan


def extra_test(alerts: pd.DataFrame, u: str, abs_sar: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    a = alerts[alerts["scored"].astype(bool)].copy()
    miss = a["base_abs"].isna()
    a.loc[miss, "base_abs"] = [
        baseline(abs_sar, d, p)
        for d, p in zip(a.loc[miss, "date"], a.loc[miss, "peer"], strict=True)
    ]
    a = a.dropna(subset=["realised_excess", "base_abs"])
    a = a.assign(realised_pct=100 * a["realised_excess"] / a["base_abs"])
    a["tercile"] = pd.qcut(a["expected_pct"].rank(method="first"), 3, labels=[1, 2, 3])

    def ols(y, x):  # mean / difference with SEs clustered by shock day
        groups = pd.factorize(a.loc[y.index, "date"])[0]
        r = sm.OLS(y, x).fit(cov_type="cluster", cov_kwds={"groups": groups})
        return float(r.params.iloc[-1]), float(r.bse.iloc[-1])

    m, se = ols(a["realised_pct"], np.ones(len(a)))
    t = a.groupby("tercile", observed=True).agg(
        expected_pct=("expected_pct", "mean"),
        realised_pct=("realised_pct", "mean"),
        n=("date", "size"),
    )
    tb = a[a["tercile"].isin([1, 3])]
    dm, dse = ols(tb["realised_pct"], sm.add_constant((tb["tercile"] == 3).astype(float)))
    row = {
        "universe": u,
        "test": "T5 extra movement after a linked shock",
        "n": len(a),
        "shock_days": a["date"].nunique(),
        "expected_pct": float(a["expected_pct"].mean()),
        "realised_pct": float(m),
        "realised_se": float(se),
        "realised_t": float(m / se),
        "top_minus_bottom_tercile": float(dm),
        "top_minus_bottom_t": float(dm / dse),
        "p_one_sided_realised_gt_0": 1 - 0.5 * (1 + erf((m / se) / sqrt(2))),
    }
    return row, t.reset_index().assign(universe=u)


# ---------------- run ----------------
def run(cfg, fcfg, u):
    from ripple.studies.direction import load_prices, prepare

    prep = prepare(cfg, fcfg, u)
    mm = prep["mm"]
    sar = mm["sar"][mm["sar"].index >= mm["sar"].dropna(how="all").index[0]]
    firms = list(sar.columns)
    N, valid = hk.events(sar)
    years = sar.index.year.to_numpy()
    g = pd.read_csv(Path(cfg["graph"]["dir"]) / f"llm_graph_{u}.csv")
    print(f"[{u}] walk-forward: typed graph")
    p1, p5, rate = forecasts(N, valid, years, hk.layer_matrices(g, firms))
    print(f"[{u}] walk-forward: no graph")
    q1, q5, _ = forecasts(N, valid, years, {})
    yrs = np.broadcast_to(years[:, None], N.shape)
    rows, rel = [], []
    te = np.isfinite(p1) & valid
    r, c = prob_block("T1 big move tomorrow", u, p1[te], q1[te], rate[te], N[te], yrs[te])
    rows.append(r)
    rel.append(c)
    y5, ok5 = ahead(N, valid)
    te5 = np.isfinite(p5["v1"]) & ok5
    base5 = 1 - (1 - rate) ** H
    for v in ("v0", "v1", "v2"):
        r, c = prob_block(
            f"T2 big move within 5 days ({v})",
            u,
            p5[v][te5],
            q5[v][te5],
            base5[te5],
            y5[te5],
            yrs[te5],
        )
        rows.append(r)
        rel.append(c)

    print(f"[{u}] money bands")
    close = load_prices(cfg["study"], u, [], "", refresh=False)  # cached by prepare
    ret = close[firms].pct_change(fill_method=None)
    ret = ret[ret.index >= sar.index[0]]
    start = f"{FIRST}-01-01"
    q = walk_quantiles(bands.standardised(ret))
    hits = band_hits(ret, q, start)
    rows += hit_test(hits, u, "T3' stock, real 5-day return")

    books = bands.random_books(ret)
    hb = band_hits(books, walk_quantiles(bands.standardised(books)), start)
    rows += hit_test(hb, u, "T6 book of 10 stocks")

    rows += linked_shock_test(prep["ev"], g, ret, q, hits, u, firms)

    alerts = pd.read_csv(Path("app_data") / f"alerts_{u}.csv")
    r, t5 = extra_test(alerts, u, mm["sar"].abs())
    rows.append(r)
    return rows, pd.concat(rel, ignore_index=True), t5


def main(argv=None) -> int:
    from ripple.config import load_config
    from ripple.graph import freeze

    with open("configs/prototype.yaml") as f:
        cfg = yaml.safe_load(f)
    freeze.verify_lock(Path(cfg["graph"]["dir"]))
    fcfg = load_config(cfg["study"]["feasibility_config"])
    out = Path(cfg["study"]["results_dir"])
    R, C, T = [], [], []
    for u in (argv or sys.argv[1:]) or cfg["universes"]:
        r, c, t = run(cfg, fcfg, u)
        R += r
        C.append(c)
        T.append(t)
    res = pd.DataFrame(R)
    res.to_csv(out / "product_tests.csv", index=False)
    pd.concat(C, ignore_index=True).to_csv(out / "product_reliability.csv", index=False)
    pd.concat(T, ignore_index=True).to_csv(out / "product_extra_terciles.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    for u, d in res.groupby("universe", sort=False):
        print(f"\n== {u}")
        print(d.dropna(axis=1, how="all").drop(columns="universe").round(4).T.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
