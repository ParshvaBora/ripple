"""Chain reactions (pre-registered in docs/DECISIONS.md): does a shock travel along the
LLM graph hop by hop, and does a reacting hop-1 firm tell us which hop-2 firms are next?

`python -m ripple.study.chains`. Writes chains_profile.csv, chains_summary.csv and
fig_p9_chains.png to results/prototype/.
"""

import sys
from collections import deque
from math import erf, sqrt
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from ripple.feasibility.config import load_config
from ripple.graph import freeze
from ripple.study import stats
from ripple.study.__main__ import build_graphs, prepare
from ripple.study.plots import GRID

DAYS = range(0, 11)
GROUPS = ["hop1", "hop2", "hop3", "control"]
REACT = 2.0  # |SAR| that counts as a hop-1 reaction


def adjacency(edges: pd.DataFrame) -> dict[str, set[str]]:
    adj: dict[str, set[str]] = {}
    for a, b in zip(edges["ticker_a"], edges["ticker_b"], strict=True):
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    return adj


def hops(adj: dict, src: str, max_hop: int = 3) -> dict[str, int]:
    """Graph distance from `src` for every firm within `max_hop` (BFS)."""
    dist, q = {src: 0}, deque([src])
    while q:
        u = q.popleft()
        if dist[u] == max_hop:
            continue
        for v in adj.get(u, ()):
            if v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def baseline(abs_sar: pd.DataFrame) -> np.ndarray:
    """Mean |SAR| over days t-60..t-11, aligned to t."""
    return abs_sar.rolling(50, min_periods=40).mean().shift(11).to_numpy()


def p_one(m, se):
    return float(1 - 0.5 * (1 + erf(m / se / sqrt(2)))) if se > 0 else np.nan


def run_universe(cfg, fcfg, u):
    prep = prepare(cfg, fcfg, u)
    sar, ar, ev = prep["mm"]["sar"], prep["mm"]["ar"], prep["ev"]
    S = sar.to_numpy()
    A_ = S.__abs__()
    AR = ar.to_numpy()
    base = baseline(sar.abs())
    col = {t: i for i, t in enumerate(sar.columns)}
    adj = adjacency(build_graphs(cfg, prep, u)["LLM"])
    firms = list(sar.columns)
    T = len(sar)

    prof, t1, t2, dirn = [], [], [], []
    for e in ev.itertuples():
        t = e.pos
        if t < 60 or t + 10 >= T:
            continue
        dist = hops(adj, e.ticker)
        groups = {
            f"hop{k}": [col[f] for f, d in dist.items() if d == k and f in col] for k in (1, 2, 3)
        }
        groups["control"] = [col[f] for f in firms if f not in dist]
        b = base[t]
        means = {}
        for g, idx in groups.items():
            if not idx:
                continue
            x = A_[t + np.array(list(DAYS))][:, idx] - b[idx]  # days x firms
            m = np.nanmean(x, axis=1)
            means[g] = m
            for k, v in zip(DAYS, m, strict=True):
                prof.append({"event": e.Index, "pos": t, "group": g, "day": k, "excess": v})
        if "hop2" in means and "control" in means:
            t1.append(
                {
                    "pos": t,
                    "v": np.nanmean(means["hop2"][1:6] - means["control"][1:6]),
                    "v1": np.nanmean(means["hop1"][1:6] - means["control"][1:6])
                    if "hop1" in means
                    else np.nan,
                    "v3": np.nanmean(means["hop3"][1:6] - means["control"][1:6])
                    if "hop3" in means
                    else np.nan,
                }
            )
        # Test 2: hop-2 firms whose hop-1 neighbour reacted (|SAR| >= 2 on day 0 or 1)
        h1 = {f for f, d in dist.items() if d == 1 and f in col}
        reacted, nsign = [], []
        quiet = []
        for f, d in dist.items():
            if d != 2 or f not in col:
                continue
            j = col[f]
            nb = [n for n in adj.get(f, ()) if n in h1]
            best, sgn = 0.0, 0.0
            for n in nb:
                i = col[n]
                for k in (0, 1):
                    s = S[t + k, i]
                    if np.isfinite(s) and abs(s) >= REACT and abs(s) > best:
                        best, sgn = abs(s), np.sign(s)
            y = np.nanmean(A_[t + 2 : t + 6, j]) - b[j]
            if not np.isfinite(y):
                continue
            if best > 0:
                reacted.append(y)
                car = np.nansum(AR[t + 2 : t + 6, j])
                nsign.append(sgn * car)
            else:
                quiet.append(y)
        if reacted and quiet:
            t2.append(
                {
                    "pos": t,
                    "v": np.mean(reacted) - np.mean(quiet),
                    "share_reacted": len(reacted) / (len(reacted) + len(quiet)),
                }
            )
        if nsign:
            dirn.append({"pos": t, "v": np.mean(nsign)})

    def summ(rows, key, name):
        df = pd.DataFrame(rows).dropna(subset=[key]).sort_values("pos")
        m, infl = stats.mean_influence(df[key].to_numpy())
        se = stats.clustered_se(infl, df["pos"].to_numpy())
        return {
            "universe": u,
            "test": name,
            "mean": m,
            "se": se,
            "t": m / se,
            "p_one_sided": p_one(m, se),
            "n_events": len(df),
        }

    summary = [
        summ(t1, "v", "T1 primary: hop-2 minus control, excess |SAR| days 1-5"),
        summ(t1, "v1", "hop-1 minus control, days 1-5"),
        summ(t1, "v3", "hop-3 minus control, days 1-5"),
        summ(t2, "v", "T2 primary: hop-2 with reacting hop-1 minus without, days 2-5"),
        summ(dirn, "v", "T2 direction: hop-2 CAR days 2-5 in hop-1 reaction's direction"),
    ]
    share = float(np.mean([r["share_reacted"] for r in t2])) if t2 else np.nan
    summary.append(
        {"universe": u, "test": "share of hop-2 firms with a reacting hop-1 link", "mean": share}
    )
    p = pd.DataFrame(prof).sort_values("pos")
    profile = []
    for (g, k), q in p.groupby(["group", "day"]):
        q = q.dropna(subset=["excess"])
        m, infl = stats.mean_influence(q["excess"].to_numpy())
        profile.append(
            {
                "universe": u,
                "group": g,
                "day": k,
                "excess": m,
                "se": stats.clustered_se(infl, q["pos"].to_numpy()),
            }
        )
    return summary, profile


def figure(profile: pd.DataFrame):
    color = {"hop1": "#2a78d6", "hop2": "#eb6834", "hop3": "#1baf7a", "control": "#8a8985"}
    name = {"hop1": "1 hop", "hop2": "2 hops", "hop3": "3 hops", "control": "no path (control)"}
    us = profile["universe"].unique()
    fig, axes = plt.subplots(1, len(us), figsize=(11, 3.6), squeeze=False)
    for ax, u in zip(axes[0], us, strict=True):
        for g in GROUPS:
            q = profile[(profile["universe"] == u) & (profile["group"] == g)]
            ax.plot(q["day"], q["excess"], "-o", ms=4, lw=2, color=color[g], label=name[g])
        ax.axhline(0, color="#52514e", lw=1)
        ax.set_xlabel("trading days after the shock")
        ax.set_ylabel("excess |SAR| vs own normal")
        ax.set_title(u, loc="left", fontsize=10)
        ax.grid(axis="y", **GRID)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0][0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


def main(argv=None) -> int:
    matplotlib.use("Agg")
    with open("configs/prototype.yaml") as f:
        cfg = yaml.safe_load(f)
    freeze.verify_lock(Path(cfg["graph"]["dir"]))
    fcfg = load_config(cfg["study"]["feasibility_config"])
    out = Path(cfg["study"]["results_dir"])
    S, P = [], []
    for u in cfg["universes"]:
        s, p = run_universe(cfg, fcfg, u)
        S += s
        P += p
    s, p = pd.DataFrame(S), pd.DataFrame(P)
    s.to_csv(out / "chains_summary.csv", index=False)
    p.to_csv(out / "chains_profile.csv", index=False)
    figure(p).savefig(out / "figures" / "fig_p9_chains.png", dpi=150, bbox_inches="tight")
    pd.set_option("display.width", 220)
    print(s.round(4).to_string(index=False))
    print(
        p.pivot_table(index=["universe", "group"], columns="day", values="excess")
        .round(3)
        .to_string()
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
