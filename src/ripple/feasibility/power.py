"""PROXY graph pairs, planted-effect power, scaling and null tests (Studies 4-6).

Test statistic: sign-balanced hit rate = mean of the up-shock and down-shock hit rates,
where a hit is an (event, linked firm) pair whose CAR has the sign the link predicts.
Tested against 0.5 with standard errors clustered by event date. The raw pooled hit
rate is kept for reference (it is biased when CARs are skewed and shock signs unbalanced).
A signed-CAR t-test (same clustering) is reported alongside.
"""

from statistics import NormalDist

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint


# ---------- graph and pairs ----------
def members_table(group_of: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({"group": group_of.to_numpy(), "peer": group_of.index})


def graph_stats(group_of: pd.Series) -> dict:
    sizes = group_of.value_counts()
    degree = group_of.map(sizes) - 1
    return {
        "label": "PROXY",
        "n_nodes": len(group_of),
        "n_groups": len(sizes),
        "n_edges": int((sizes * (sizes - 1) // 2).sum()),
        "mean_degree": round(float(degree.mean()), 2),
        "isolated_nodes": int((degree == 0).sum()),
    }


class CarLookup:
    """CAR over days [t+h1, t+h2] for any (t, firm) from cumulative abnormal returns."""

    def __init__(self, ar: pd.DataFrame):
        A = ar.to_numpy()
        z = np.zeros((1, A.shape[1]))
        self.C = np.vstack([z, np.cumsum(np.nan_to_num(A), axis=0)])
        self.M = np.vstack([z, np.cumsum(np.isnan(A), axis=0)])
        self.col = pd.Series(np.arange(A.shape[1]), index=ar.columns)
        self.A = A

    def car(self, t: np.ndarray, j: np.ndarray, h1: int, h2: int) -> np.ndarray:
        s = self.C[t + h2 + 1, j] - self.C[t + h1, j]
        bad = self.M[t + h2 + 1, j] - self.M[t + h1, j] > 0
        return np.where(bad, np.nan, s)


def build_pairs(ev, group_of, members, lookup, horizons) -> pd.DataFrame:
    """One row per (event, linked firm), sorted by event date."""
    e = ev[["pos", "ticker", "sign"]].reset_index(names="event_id")
    e = e.assign(group=e["ticker"].map(group_of)).merge(members, on="group")
    e = e[e["peer"] != e["ticker"]]
    t, j = e["pos"].to_numpy(), lookup.col[e["peer"]].to_numpy()
    for name, (h1, h2) in horizons.items():
        e[f"car_{name}"] = lookup.car(t, j, h1, h2)
    return e.dropna(subset=[f"car_{n}" for n in horizons]).sort_values("pos", kind="stable")


# ---------- clustered statistics ----------
def cluster_starts(pos: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.r_[True, pos[1:] != pos[:-1]])


def clustered_mean(x: np.ndarray, starts: np.ndarray):
    """Mean and date-clustered SE of x (P,) or (P, S); rows sorted by date."""
    P = x.shape[0]
    sums = np.add.reduceat(x, starts, axis=0)
    n = np.diff(np.r_[starts, P]).reshape(-1, *([1] * (x.ndim - 1)))
    m = sums.sum(axis=0) / P
    G = len(starts)
    se = np.sqrt(G / (G - 1) * ((sums - m * n) ** 2).sum(axis=0)) / P
    return m, se


def balanced_hit_rate(hit: np.ndarray, pred: np.ndarray, starts: np.ndarray):
    """Sign-balanced hit rate 0.5 * (H_up + H_down) and its date-clustered SE.

    Exactly 0.5 under no effect even when CARs are skewed and shocks are mostly one sign
    (the raw pooled hit rate is not). SE from the linearised influence of each pair.
    Works on (P,) or (P, S) arrays.
    """
    P = hit.shape[0]
    up = pred > 0
    n_up = up.sum(axis=0)
    n_dn = P - n_up
    h_up = (hit * up).sum(axis=0) / n_up
    h_dn = (hit * ~up).sum(axis=0) / n_dn
    psi = np.where(up, (hit - h_up) * P / (2 * n_up), (hit - h_dn) * P / (2 * n_dn))
    _, se = clustered_mean(psi, starts)
    return 0.5 * (h_up + h_dn), se


def hit_rate_test(pairs: pd.DataFrame, car_col: str) -> dict:
    car, sign = pairs[car_col].to_numpy(), pairs["sign"].to_numpy()
    hit = (np.sign(car) == sign).astype(float)
    starts = cluster_starts(pairs["pos"].to_numpy())
    H, se = balanced_hit_rate(hit, sign, starts)
    return {
        "hit_rate": H,
        "se": se,
        "z": (H - 0.5) / se,
        "raw_hit_rate": hit.mean(),
        "share_up": float((sign > 0).mean()),
        "n_pairs": len(pairs),
    }


# ---------- Study 4: planted-effect power ----------
def power_curve(pairs, car_col, effects_bps, n_sims, rng, alpha, chunk=50) -> pd.DataFrame:
    """Power with real CARs but random shock signs (so the true effect is zero by design),
    then a known effect of `effect_bps` added to CAR in the predicted direction."""
    car = pairs[car_col].to_numpy()
    eid = pd.factorize(pairs["event_id"])[0]
    E = eid.max() + 1
    starts = cluster_starts(pairs["pos"].to_numpy())
    z = NormalDist().inv_cdf(1 - alpha)
    rej_h = np.zeros(len(effects_bps))
    rej_c = np.zeros(len(effects_bps))
    hsum = np.zeros(len(effects_bps))
    done = 0
    while done < n_sims:
        c = min(chunk, n_sims - done)
        pred = rng.choice([-1.0, 1.0], size=(E, c))[eid]
        for i, d in enumerate(effects_bps):
            cp = car[:, None] + d * 1e-4 * pred
            H, se = balanced_hit_rate((np.sign(cp) == pred).astype(float), pred, starts)
            rej_h[i] += ((H - 0.5) / se > z).sum()
            hsum[i] += H.sum()
            m, se_c = clustered_mean(pred * cp, starts)
            rej_c[i] += (m / se_c > z).sum()
        done += c
    out = pd.DataFrame({"effect_bps": effects_bps})
    for name, rej in (("hit", rej_h), ("car", rej_c)):
        lo, hi = proportion_confint(rej, n_sims, alpha=0.05, method="wilson")
        out[f"power_{name}"], out[f"power_{name}_lo"], out[f"power_{name}_hi"] = (
            rej / n_sims,
            lo,
            hi,
        )
    out["hit_lift_pp"] = 100 * (hsum / n_sims - 0.5)
    out["n_pairs"], out["n_events"], out["n_dates"] = len(pairs), E, len(starts)
    return out


def mde(curve: pd.DataFrame, power_col: str, target: float) -> tuple[float, float]:
    """Smallest effect (bps, and hit-rate pp lift) reaching target power; linear interpolation."""
    p, d, lift = (curve[c].to_numpy() for c in (power_col, "effect_bps", "hit_lift_pp"))
    idx = np.flatnonzero(p >= target)
    if len(idx) == 0:
        return np.nan, np.nan
    i = idx[0]
    if i == 0:
        return float(d[0]), float(lift[0])
    w = (target - p[i - 1]) / (p[i] - p[i - 1])
    return float(d[i - 1] + w * (d[i] - d[i - 1])), float(lift[i - 1] + w * (lift[i] - lift[i - 1]))


# ---------- Study 5: scaling ----------
def scaling_curve(pairs, car_col, counts, effects_bps, n_subsets, n_sims, rng, alpha, target):
    events = pairs["event_id"].unique()
    rows = []
    for n in counts:
        n = len(events) if n == "all" else int(n)
        if n > len(events):
            continue
        reps = 1 if n == len(events) else n_subsets
        curves = []
        for _ in range(reps):
            sub = rng.choice(events, n, replace=False)
            p = pairs[pairs["event_id"].isin(sub)]
            curves.append(power_curve(p, car_col, effects_bps, n_sims, rng, alpha))
        avg = pd.concat(curves).groupby("effect_bps", as_index=False).mean(numeric_only=True)
        m_bps, m_pp = mde(avg, "power_hit", target)
        rows.append({"n_events": n, "mde_bps": m_bps, "mde_pp": m_pp})
    return pd.DataFrame(rows)


# ---------- Study 6: null tests ----------
def null_shuffled_edges(ev, group_of, lookup, horizons, car_col, n_perm, rng):
    """Real events and shock signs, industry labels permuted across firms."""
    rows = []
    for _ in range(n_perm):
        g = pd.Series(rng.permutation(group_of.to_numpy()), index=group_of.index)
        pairs = build_pairs(ev, g, members_table(g), lookup, horizons)
        rows.append(hit_rate_test(pairs, car_col))
    return pd.DataFrame(rows).assign(null="shuffled_edges")


def null_random_dates(ev, group_of, lookup, horizons, car_col, valid_pos, n_perm, rng):
    """Real sources and links, event dates redrawn at random from valid non-market days;
    predicted sign = sign of the source's abnormal return on the random day."""
    members = members_table(group_of)
    src = lookup.col[ev["ticker"]].to_numpy()
    rows = []
    for _ in range(n_perm):
        pos = rng.choice(valid_pos, len(ev))
        sign = np.sign(lookup.A[pos, src])
        fake = pd.DataFrame({"pos": pos, "ticker": ev["ticker"].to_numpy(), "sign": sign})
        fake = fake[np.nan_to_num(sign) != 0].sort_values("pos").reset_index(drop=True)
        pairs = build_pairs(fake, group_of, members, lookup, horizons)
        rows.append(hit_rate_test(pairs, car_col))
    return pd.DataFrame(rows).assign(null="random_dates")


def null_summary(null: pd.DataFrame, band: float) -> dict:
    lo, hi = null["hit_rate"].quantile([(1 - band) / 2, (1 + band) / 2])
    return {
        "mean_hit_rate": null["hit_rate"].mean(),
        "band_lo": lo,
        "band_hi": hi,
        "reject_rate_5pct": float((null["z"].abs() > 1.96).mean()),
        "contains_half": bool(lo <= 0.5 <= hi),
        "raw_mean_hit_rate": null["raw_hit_rate"].mean(),
        "raw_contains_half": bool(
            null["raw_hit_rate"].quantile((1 - band) / 2)
            <= 0.5
            <= null["raw_hit_rate"].quantile((1 + band) / 2)
        ),
        "mean_share_up": null["share_up"].mean(),
    }
