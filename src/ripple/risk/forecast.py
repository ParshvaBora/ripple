"""Daily ripple risk from the typed graph Hawkes model (see ripple.models.hawkes).

For every firm, after each close:
  p_1d       probability of a large move (|SAR| >= 2) tomorrow
  p_5d       probability of at least one over the next 5 trading days (no new shocks)
  multiple   p_1d / the firm's usual daily probability (its average over the window)
  graph_share  share of tomorrow's intensity that comes through graph links
  drivers    the neighbour shocks contributing most, with relation and lag
Plus chain status for recent shocks: which direct links reacted (confirmed) and the
risk now carried by the firms one hop further out.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ripple.models import hawkes as hk

LOOKBACK = 15  # days of past events used for attribution


def fit_params(sar: pd.DataFrame, W: dict) -> dict:
    """Fit the typed model on all of `sar` (offline, in `make app-data`)."""
    N, valid = hk.events(sar)
    X = hk.drivers(N, W)
    ch = ["self", "mkt", *W.keys()]
    mu = (N * valid).sum(axis=0) / np.maximum(valid.sum(axis=0), 1)
    mu = np.where(mu > 0, mu, N[valid].mean())
    m = hk.Hawkes(ch).fit(X, mu, N, valid)
    c, a, b = m.unpack(m.theta)
    return {
        "channels": ch,
        "c": float(c),
        "a": a.tolist(),
        "b": b.tolist(),
        "fitted_on": f"{sar.index[0].date()}..{sar.index[-1].date()}",
        "converged": bool(m.result.success),
    }


def save(params: dict, path: Path) -> None:
    path.write_text(json.dumps(params, indent=1))


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def forecast(sar: pd.DataFrame, W: dict, params: dict) -> pd.DataFrame:
    """Risk for the trading day after the last row of `sar`."""
    N, valid = hk.events(sar)
    n = N.shape[1]
    mu = (N * valid).sum(axis=0) / np.maximum(valid.sum(axis=0), 1)
    mu = np.where(mu > 0, mu, N[valid].mean())
    Next = np.vstack([N, np.zeros((1, n))])  # tomorrow's row: drivers use only the past
    X = hk.drivers(Next, {k: W[k] for k in params["channels"][2:] if k in W})
    c, a, b = params["c"], np.array(params["a"]), np.array(params["b"])
    lam_path = np.full((len(Next), n), c) * mu
    lam_ng = lam_path.copy()  # without graph layers
    lam_t, graph_t = c * mu, np.zeros(n)
    tom = {}
    for k, ch in enumerate(params["channels"]):
        if ch not in X:
            continue
        E, _ = hk.decay(X[ch], b[k])
        lam_path = lam_path + a[k] * E
        if ch in ("self", "mkt"):
            lam_ng = lam_ng + a[k] * E
        tom[ch] = a[k] * E[-1]
        lam_t = lam_t + tom[ch]
        if ch not in ("self", "mkt"):
            graph_t = graph_t + tom[ch]
    usual = np.nanmean(
        np.where(np.vstack([valid, np.ones((1, n), bool)]), lam_path, np.nan)[:-1], axis=0
    )
    E_t = {ch: hk.decay(X[ch], b[k])[0][-1:] for k, ch in enumerate(params["channels"]) if ch in X}
    Wl = {k: W[k] for k in params["channels"][2:] if k in W}
    p5 = platt(project_5d(E_t, c, mu, a, b, params["channels"], Wl)[0], params)
    p1 = -np.expm1(-lam_t)
    return pd.DataFrame(
        {
            "ticker": sar.columns,
            "p_1d": p1,
            "p_1d_no_graph": -np.expm1(-lam_ng[-1]),
            "p_usual": -np.expm1(-usual),
            "multiple": p1 / -np.expm1(-usual),
            "graph_share": graph_t / lam_t,
            "p_5d": p5,
        }
    )


def platt(p: np.ndarray, params: dict) -> np.ndarray:
    """Logistic recalibration of the 5-day probability (fitted in fit_platt)."""
    if "platt_5d" not in params:
        return p
    a, b = params["platt_5d"]
    q = np.clip(p, 1e-6, 1 - 1e-6)
    return 1 / (1 + np.exp(-(a + b * np.log(q / (1 - q)))))


def fit_platt(sar: pd.DataFrame, W: dict, params: dict, h: int = 5, seed: int = 0) -> list:
    """Fit the 5-day recalibration on the model's own history (acceptance test T2, v2):
    y = any |SAR| >= 2 in the next h days, x = logit of the mean-field projection."""
    import statsmodels.api as sm

    N, valid = hk.events(sar)
    mu = (N * valid).sum(axis=0) / np.maximum(valid.sum(axis=0), 1)
    mu = np.where(mu > 0, mu, N[valid].mean())
    Wl = {k: W[k] for k in params["channels"][2:] if k in W}
    X = hk.drivers(N, Wl)
    c, a, b = params["c"], np.array(params["a"]), np.array(params["b"])
    E = {ch: hk.decay(X[ch], b[k])[0] for k, ch in enumerate(params["channels"]) if ch in X}
    p = project_5d(E, c, mu, a, b, params["channels"], Wl)
    win = np.lib.stride_tricks.sliding_window_view
    T = len(N)
    y = np.full(N.shape, np.nan)
    ok = np.zeros(N.shape, bool)
    y[: T - h + 1] = win(N, h, axis=0).max(axis=-1)
    ok[: T - h + 1] = win(valid, h, axis=0).all(axis=-1)
    idx = np.flatnonzero(ok.ravel())
    idx = np.random.default_rng(seed).choice(idx, min(len(idx), 300_000), replace=False)
    q = np.clip(p.ravel()[idx], 1e-6, 1 - 1e-6)
    r = sm.GLM(
        y.ravel()[idx], sm.add_constant(np.log(q / (1 - q))), family=sm.families.Binomial()
    ).fit()
    return [float(r.params[0]), float(r.params[1])]


def project_5d(E: dict, c, mu, a, b, channels: list[str], W: dict, h: int = 5) -> np.ndarray:
    """P(at least one large move in the next h days), mean-field: each day's expected
    events (probabilities) feed the next day's intensity through every channel.
    E[ch]: (rows, firms) kernel state for the first day. Returns (rows, firms)."""
    E = {k: v.copy() for k, v in E.items()}
    total = 0.0
    for day in range(h):
        lam = c * mu[None, :] + sum(a[k] * E[ch] for k, ch in enumerate(channels) if ch in E)
        lam = np.maximum(lam, 1e-8)
        total = total + lam
        if day == h - 1:
            break
        p = -np.expm1(-lam)
        X = {"self": p, "mkt": np.repeat(p.mean(axis=1, keepdims=True), p.shape[1], axis=1)}
        X |= {k: p @ w.T for k, w in W.items()}
        for k, ch in enumerate(channels):
            if ch in E:
                E[ch] = b[k] * E[ch] + (1 - b[k]) * X[ch]
    return -np.expm1(-total)


def drivers(sar: pd.DataFrame, W: dict, params: dict, top: int = 3) -> pd.DataFrame:
    """Neighbour shocks behind each firm's graph intensity tomorrow (top contributors)."""
    N, _ = hk.events(sar)
    recent = N[-LOOKBACK:][::-1]  # row d-1 = d days ago
    ix = list(sar.columns)
    rows = []
    for k, ch in enumerate(params["channels"]):
        if ch not in W:
            continue
        a, b = params["a"][k], params["b"][k]
        w = (1 - b) * b ** np.arange(LOOKBACK)  # weight of an event d+1 days ago
        C = a * W[ch] * (w @ recent)[None, :]  # C[i, j]: j's recent shocks -> i
        lag = np.argmax(recent > 0, axis=0) + 1  # days since j's last shock in window
        i, j = np.nonzero(C > 0)
        for x, y in zip(i, j, strict=True):
            rows.append(
                {
                    "ticker": ix[x],
                    "driver": ix[y],
                    "relation": ch,
                    "contribution": C[x, y],
                    "days_ago": int(lag[y]),
                }
            )
    if not rows:
        return pd.DataFrame(columns=["ticker", "driver", "relation", "contribution", "days_ago"])
    d = pd.DataFrame(rows).sort_values("contribution", ascending=False)
    return d.groupby("ticker").head(top).reset_index(drop=True)


def chains(
    sar: pd.DataFrame, shocks: pd.DataFrame, adj: dict, risk: pd.DataFrame, react: float = 2.0
) -> pd.DataFrame:
    """For each recent shock: direct links, whether each reacted since the shock
    (|SAR| >= 2), and the firms one hop beyond confirmed links with their risk."""
    r = risk.set_index("ticker")
    out = []
    for day, src, s in shocks[["date", "src", "sar"]].itertuples(index=False):
        t0 = sar.index.get_loc(pd.Timestamp(day))
        since = sar.iloc[t0:]
        for h1 in sorted(adj.get(src, ())):
            if h1 not in sar:
                continue
            x = since[h1].abs()
            reacted = bool((x >= react).any())
            row = {
                "date": str(pd.Timestamp(day).date()),
                "src": src,
                "src_sar": s,
                "hop1": h1,
                "hop1_reacted": reacted,
                "hop1_max_sar": float(since[h1].loc[x.idxmax()]) if x.notna().any() else np.nan,
            }
            if not reacted:
                out.append(row | {"hop2": None})
                continue
            for h2 in sorted(adj.get(h1, ()) - {src} - adj.get(src, set())):
                if h2 in r.index:
                    out.append(
                        row
                        | {
                            "hop2": h2,
                            "hop2_multiple": r.at[h2, "multiple"],
                            "hop2_p_5d": r.at[h2, "p_5d"],
                        }
                    )
    return pd.DataFrame(out)


def sigma_pct(mm: dict) -> pd.Series:
    """Each firm's normal daily abnormal move (residual sd, %), from the market model."""
    s = (mm["ar"] / mm["sar"]).iloc[-1]
    return 100 * s
