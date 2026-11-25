"""Volatility spillover test (pre-registered in docs/DECISIONS.md).

`python -m ripple.study.volatility`. For each (source shock, linked peer):
excess = mean |SAR| over days [1,h] - mean |SAR| over days [-60,-11]. Do linked peers move
more than usual (either way) after a shock, beyond node-shuffled random links?
"""

import argparse
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from ripple.feasibility import power
from ripple.feasibility.config import load_config
from ripple.graph import freeze
from ripple.study import graphs, plots, stats
from ripple.study.__main__ import build_graphs, prepare

BASE = (-60, -11)
WINDOWS = {"v5": (1, 5), "v20": (1, 20)}


def vol_pairs(ev: pd.DataFrame, edges: pd.DataFrame, vlook) -> pd.DataFrame:
    """Rows per (event, peer) with excess |SAR| for each window (NaN rows dropped)."""
    assert (ev["pos"] + BASE[0] >= 0).all(), "events too early for the baseline window"
    wins = {**WINDOWS, "base": BASE}
    p = stats.build_pairs(ev, graphs.directed(edges), vlook, wins)
    base = p["car_base"] / (BASE[1] - BASE[0] + 1)
    for w, (h1, h2) in WINDOWS.items():
        p[f"x_{w}"] = p[f"car_{w}"] / (h2 - h1 + 1) - base
    return p


def mean_test(p: pd.DataFrame, col: str) -> dict:
    m, infl = stats.mean_influence(p[col].to_numpy())
    se = stats.clustered_se(infl, p["pos"].to_numpy())
    return {
        "mean_excess": m,
        "se": se,
        "t": m / se,
        "n_pairs": len(p),
        "n_events": p["event_id"].nunique(),
    }


def mean_diff(a: pd.DataFrame, b: pd.DataFrame, col: str) -> dict:
    ma, ia = stats.mean_influence(a[col].to_numpy())
    mb, ib = stats.mean_influence(b[col].to_numpy())
    pos = np.r_[a["pos"].to_numpy(), b["pos"].to_numpy()]
    se = stats.clustered_se(np.r_[ia, -ib], pos)
    return {"diff": ma - mb, "se": se, "t": (ma - mb) / se}


def run(cfg: dict, fcfg: dict, u: str, rng) -> dict:
    prep = prepare(cfg, fcfg, u)
    ev = prep["ev"]
    vlook = power.CarLookup(prep["mm"]["sar"].abs())
    G = build_graphs(cfg, prep, u)
    pairs = {k: vol_pairs(ev, g, vlook) for k, g in G.items()}
    res = [
        {"universe": u, "graph": k, "window": w} | mean_test(p, f"x_{w}")
        for w in WINDOWS
        for k, p in pairs.items()
    ]
    diffs = [
        {"universe": u, "window": w, "vs": k} | mean_diff(pairs["LLM"], pairs[k], f"x_{w}")
        for w in WINDOWS
        for k in G
        if k != "LLM"
    ]
    lp = pairs["LLM"]
    brk = [
        {"universe": u, "relation": r, "window": w} | mean_test(lp[lp["relation"] == r], f"x_{w}")
        for r in sorted(lp["relation"].unique())
        for w in WINDOWS
        if (lp["relation"] == r).sum() > 1
    ]
    nodes = np.array(prep["have"])
    rnd = [
        mean_test(vol_pairs(ev, graphs.shuffle_nodes(G["LLM"], nodes, rng), vlook), "x_v5")
        for _ in range(cfg["study"]["n_random"])
    ]
    rnd = pd.DataFrame(rnd)
    llm = next(r for r in res if r["graph"] == "LLM" and r["window"] == "v5")
    summ = {
        "universe": u,
        "n_random": len(rnd),
        "random_mean": rnd["mean_excess"].mean(),
        "random_lo": rnd["mean_excess"].quantile(0.025),
        "random_hi": rnd["mean_excess"].quantile(0.975),
        "llm_mean": llm["mean_excess"],
        "p_value": ((rnd["mean_excess"] >= llm["mean_excess"]).sum() + 1) / (len(rnd) + 1),
    }
    return {"results": res, "diffs": diffs, "breakdown": brk, "random_summary": [summ]}


def fig_vol(res: pd.DataFrame, rs: pd.DataFrame):
    us = res["universe"].unique()
    fig, axes = plt.subplots(1, len(us), figsize=(11, 3.2), squeeze=False)
    for ax, u in zip(axes[0], us, strict=True):
        r = res[(res["universe"] == u) & (res["window"] == "v5")]
        b = rs[rs["universe"] == u].iloc[0]
        ax.axvspan(b["random_lo"], b["random_hi"], color="#d9d8d4", alpha=0.7, lw=0)
        plots._dots(ax, r, "mean_excess", "se", 0.0, "excess mean |SAR|, days 1-5 vs [-60,-11]")
        ax.set_title(f"{u} (grey band: random graphs, 95%)", loc="left", fontsize=10)
    fig.tight_layout()
    return fig


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Ripple volatility spillover test")
    p.add_argument("--config", default="configs/prototype.yaml")
    a = p.parse_args(argv)
    matplotlib.use("Agg")
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    freeze.verify_lock(Path(cfg["graph"]["dir"]))
    fcfg = load_config(cfg["study"]["feasibility_config"])
    out = Path(cfg["study"]["results_dir"])
    parts = [run(cfg, fcfg, u, np.random.default_rng(cfg["seed"])) for u in cfg["universes"]]
    t = {k: pd.DataFrame([r for pt in parts for r in pt[k]]) for k in parts[0]}
    for k, v in t.items():
        v.to_csv(out / f"vol_{k}.csv", index=False)
    fig_vol(t["results"], t["random_summary"]).savefig(
        out / "figures" / "fig_p8_volatility.png", dpi=150, bbox_inches="tight"
    )
    print(t["random_summary"].round(4).to_string(index=False))
    r = t["results"]
    print(r[r["window"] == "v5"].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
