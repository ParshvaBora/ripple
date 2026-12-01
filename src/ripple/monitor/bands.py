"""Money at risk: how much a holding (or the whole book) really moves in a week.

Filtered historical simulation (standard in market-risk practice):
  vol       RiskMetrics EWMA (lambda 0.94) of daily returns, known at the close
  typical   +/- q68 x vol x sqrt(5): a week stays inside this about 2 weeks in 3
  bad week  q05 x vol x sqrt(5): a loss at least this large about 1 week in 20
q68 (of |z|) and q05 (of z) are empirical quantiles of standardised 5-day returns
z = R5 / (vol x sqrt(5)), pooled across stocks (or across random books for the book
figure), so fat tails come from the data. Raw returns: the market's move is included.
Checked by `make evaluate` (docs/DECISIONS.md, product fixes round 1).
"""

import numpy as np
import pandas as pd

LAMBDA = 0.94
H = 5
MIN_OBS = 60


def ewma_vol(r: pd.DataFrame | pd.Series):
    """Daily volatility forecast for the next day, from returns up to each row."""
    v = (r**2).ewm(alpha=1 - LAMBDA, adjust=False, min_periods=MIN_OBS, ignore_na=True).mean()
    return np.sqrt(v)


def forward(r: pd.DataFrame | pd.Series, h: int = H):
    """Compounded return over the h days after each row (NaN if any day is missing)."""
    g = np.log1p(r).rolling(h, min_periods=h).sum().shift(-h)
    return np.expm1(g)


def standardised(r: pd.DataFrame | pd.Series, h: int = H):
    return forward(r, h) / (ewma_vol(r) * np.sqrt(h))


def quantiles(z) -> dict:
    z = np.asarray(z, float)
    z = z[np.isfinite(z)]
    return {"q68": float(np.quantile(np.abs(z), 0.6827)), "q05": float(np.quantile(z, 0.05))}


def book_returns(r: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Daily return of a book held at constant weights (signed: short < 0) per unit of
    gross exposure; a missing price re-weights the rest."""
    w = weights.reindex(r.columns).fillna(0.0)
    have = r.notna().mul(w.abs(), axis=1)
    return r.fillna(0.0).mul(w, axis=1).sum(axis=1) / have.sum(axis=1).replace(0, np.nan)


def figures(value: float, vol: float, q: dict, h: int = H) -> dict:
    """Money figures for a position (or book) of `value` with daily vol `vol`."""
    s = vol * np.sqrt(h)
    return {"typical": value * q["q68"] * s, "bad_week": -value * q["q05"] * s}


def random_books(r: pd.DataFrame, n: int = 300, size: int = 10, seed: int = 42):
    rng = np.random.default_rng(seed)
    cols = list(r.columns)
    books = {}
    for k in range(n):
        pick = list(rng.choice(cols, size, replace=False))
        books[f"book{k}"] = book_returns(r[pick], pd.Series(1.0 / size, index=pick))
    return pd.DataFrame(books)


def exposure(events: pd.DataFrame, g: pd.DataFrame, index: pd.DatetimeIndex, firms) -> pd.DataFrame:
    """True where a firm's week starts 0-4 trading days after a directly linked firm's
    clean shock (the shock day included)."""
    adj = {}
    for x, y in zip(g["ticker_a"], g["ticker_b"], strict=True):
        adj.setdefault(x, set()).add(y)
        adj.setdefault(y, set()).add(x)
    E = pd.DataFrame(False, index=index, columns=firms)
    pos = index.get_indexer(pd.to_datetime(events["date"]))
    for t, s in zip(pos, events["ticker"], strict=True):
        if t < 0:
            continue
        peers = [p for p in adj.get(s, ()) if p in E.columns]
        if peers:
            E.iloc[t : t + H, E.columns.get_indexer(peers)] = True
    return E


def exposed_widening(z: pd.DataFrame, ex: pd.DataFrame, hit: pd.DataFrame) -> dict:
    """In-sample version of acceptance test T7 for the product: widen exposed holdings'
    bands by the ratio of typical standardised moves (exposed vs other weeks) only if
    exposed weeks exceed the typical band significantly more often, with standard errors
    clustered by week (firms break their bands in the same volatile weeks)."""
    import statsmodels.api as sm

    zz, xx = z.abs().to_numpy(), ex.reindex(z.index).fillna(False).to_numpy(bool)
    f = float(np.nanquantile(zz[xx], 0.6827) / np.nanquantile(zz[~xx], 0.6827))
    h, xh = hit.to_numpy(float), ex.reindex(hit.index).fillna(False).to_numpy(bool)
    ok = np.isfinite(h)
    wk = np.broadcast_to(np.arange(len(hit))[:, None], h.shape)[ok]
    fit = sm.OLS(h[ok], sm.add_constant(xh[ok].astype(float))).fit(
        cov_type="cluster", cov_kwds={"groups": wk}
    )
    zstat = float(fit.tvalues[1])
    return {"factor": f if zstat > 2 else 1.0, "fitted_factor": f, "z_clustered": zstat}
