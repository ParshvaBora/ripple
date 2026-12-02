"""Figures for the P2 results. Each function returns a matplotlib Figure.

Colours: fixed categorical order per graph (never by rank), from the dataviz reference
palette; neutral grey for the LLM-rejected placebo and the random-graph band.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ORDER = ["LLM", "Industry", "Embedding", "Co-movement", "LLM-rejected"]
COLOR = {
    "LLM": "#2a78d6",
    "Industry": "#eb6834",
    "Embedding": "#1baf7a",
    "Co-movement": "#eda100",
    "LLM-rejected": "#8a8985",
}
GRID = dict(color="#e4e3df", lw=0.8)


def _style(ax):
    ax.grid(axis="x", **GRID)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def _dots(ax, df, val, se, ref, xlabel):
    df = df.set_index("graph").reindex([g for g in ORDER if g in df["graph"].values])
    y = np.arange(len(df))[::-1]
    for yi, (g, r) in zip(y, df.iterrows(), strict=True):
        ax.errorbar(r[val], yi, xerr=1.96 * r[se], fmt="o", ms=7, lw=2, capsize=0, color=COLOR[g])
    ax.axvline(ref, color="#52514e", lw=1, ls="--")
    ax.set_yticks(y, df.index)
    ax.set_xlabel(xlabel)
    _style(ax)


def fig_hit_rates(res: pd.DataFrame, rnd: pd.DataFrame, short: str):
    """Hit rate and signed CAR per graph (95% CI), with the random-graph 95% band."""
    us = res["universe"].unique()
    fig, axes = plt.subplots(len(us), 2, figsize=(11, 2.9 * len(us)), squeeze=False)
    for row, u in zip(axes, us, strict=True):
        r = res[(res["universe"] == u) & (res["sample"] == "all") & (res["horizon"] == short)]
        b = rnd[rnd["universe"] == u].iloc[0]
        row[0].axvspan(b["hit_lo"], b["hit_hi"], color="#d9d8d4", alpha=0.7, lw=0)
        _dots(row[0], r, "hit_rate", "hit_se", 0.5, "sign-balanced hit rate, CAR[1,5]")
        row[0].set_title(f"{u}: hit rate (grey band: random graphs, 95%)", loc="left", fontsize=10)
        row[1].axvspan(b["car_lo_bps"], b["car_hi_bps"], color="#d9d8d4", alpha=0.7, lw=0)
        _dots(row[1], r, "car_bps", "car_se_bps", 0.0, "mean signed CAR[1,5] (bps)")
        row[1].set_title(f"{u}: signed CAR", loc="left", fontsize=10)
    fig.tight_layout()
    return fig


def fig_car_path(path: pd.DataFrame):
    """Mean cumulative signed abnormal return of linked firms, days 1-20."""
    us = path["universe"].unique()
    fig, axes = plt.subplots(1, len(us), figsize=(11, 3.6), squeeze=False)
    for ax, u in zip(axes[0], us, strict=True):
        p = path[path["universe"] == u]
        for g in ORDER:
            q = p[p["graph"] == g]
            if len(q):
                ax.plot(q["day"], q["mean_signed_car_bps"], lw=2, color=COLOR[g], label=g)
        ax.axhline(0, color="#52514e", lw=1)
        ax.set_xlabel("trading days after the source shock")
        ax.set_ylabel("mean signed CAR (bps)")
        ax.set_title(u, loc="left", fontsize=10)
        ax.grid(axis="y", **GRID)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xlim(1, 20)
        ax.set_xticks([1, 5, 10, 15, 20])
    axes[0][0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


def fig_breakdown(brk: pd.DataFrame, short: str):
    """LLM graph: hit rate by relation type and by confidence (95% CI)."""
    us = brk["universe"].unique()
    fig, axes = plt.subplots(len(us), 2, figsize=(11, 2.9 * len(us)), squeeze=False)
    for row, u in zip(axes, us, strict=True):
        for ax, by in zip(row, ("relation", "confidence"), strict=True):
            b = brk[(brk["universe"] == u) & (brk["by"] == by) & (brk["horizon"] == short)]
            b = b[b["n_edges"] >= 20]  # e.g. 2 substitute links: too few to plot
            y = np.arange(len(b))[::-1]
            ax.errorbar(
                b["hit_rate"],
                y,
                xerr=1.96 * b["hit_se"],
                fmt="o",
                ms=7,
                lw=2,
                capsize=0,
                color=COLOR["LLM"],
            )
            labels = [
                f"{g}  (n={e:,} links)" for g, e in zip(b["group"], b["n_edges"], strict=True)
            ]
            ax.set_yticks(y, labels)
            ax.axvline(0.5, color="#52514e", lw=1, ls="--")
            ax.set_xlabel("sign-balanced hit rate, CAR[1,5]")
            ax.set_title(f"{u}: LLM graph by {by}", loc="left", fontsize=10)
            _style(ax)
    fig.tight_layout()
    return fig


def fig_cutoff(res: pd.DataFrame, short: str):
    """Hit rate before vs after the LLM's training-data cutoff (95% CI)."""
    us = res["universe"].unique()
    fig, axes = plt.subplots(1, len(us), figsize=(11, 3.4), squeeze=False)
    for ax, u in zip(axes[0], us, strict=True):
        r = res[(res["universe"] == u) & (res["horizon"] == short)]
        gs = [g for g in ORDER if g in r["graph"].values]
        y = np.arange(len(gs))[::-1]
        for off, s, mk in ((0.15, "pre_cutoff", "o"), (-0.15, "post_cutoff", "D")):
            q = r[r["sample"] == s].set_index("graph").reindex(gs)
            for yi, g in zip(y, gs, strict=True):
                ax.errorbar(
                    q.at[g, "hit_rate"],
                    yi + off,
                    xerr=1.96 * q.at[g, "hit_se"],
                    fmt=mk,
                    ms=6,
                    lw=2,
                    capsize=0,
                    color=COLOR[g],
                    mfc=COLOR[g] if s == "pre_cutoff" else "white",
                )
        ax.plot([], [], "o", color="#52514e", label="before cutoff (filled)")
        ax.plot([], [], "D", color="#52514e", mfc="white", label="after cutoff (open)")
        ax.axvline(0.5, color="#52514e", lw=1, ls="--")
        ax.set_yticks(y, gs)
        ax.set_xlabel("sign-balanced hit rate, CAR[1,5]")
        ax.set_title(u, loc="left", fontsize=10)
        ax.legend(fontsize=8, frameon=False, loc="lower right")
        _style(ax)
    fig.tight_layout()
    return fig
