"""Figures for the P3 results. Each function returns a matplotlib Figure."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ripple.studies.plots import GRID

COLOR = {"rule": "#8a8985", "logistic": "#2a78d6", "lightgbm": "#eb6834"}
NAME = {
    "rule": "Rule (LLM link, rule A)",
    "logistic": "Logistic regression",
    "lightgbm": "LightGBM",
}


def _clean(ax, grid_axis="y"):
    ax.grid(axis=grid_axis, **GRID)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def fig_auc_by_year(by_year: pd.DataFrame):
    """Out-of-sample AUC per test year; 0.5 = no better than chance."""
    us = by_year["universe"].unique()
    fig, axes = plt.subplots(1, len(us), figsize=(11, 3.6), squeeze=False, sharey=True)
    for ax, u in zip(axes[0], us, strict=True):
        b = by_year[by_year["universe"] == u]
        for m, c in COLOR.items():
            q = b[b["model"] == m]
            ax.plot(q["test_year"], q["auc"], "-o", lw=2, ms=6, color=c, label=NAME[m])
        ax.axhline(0.5, color="#52514e", lw=1, ls="--")
        ax.set_xticks(sorted(b["test_year"].unique()))
        ax.set_xlabel("test year (trained on all earlier years)")
        ax.set_title(u, loc="left", fontsize=10)
        _clean(ax)
    axes[0][0].set_ylabel("out-of-sample AUC")
    axes[0][0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


def fig_importance(imp: pd.DataFrame, top: int = 12):
    """LightGBM gain share, averaged over walk-forward folds."""
    us = imp["universe"].unique()
    fig, axes = plt.subplots(1, len(us), figsize=(11, 4.0), squeeze=False)
    for ax, u in zip(axes[0], us, strict=True):
        g = imp[imp["universe"] == u].groupby("feature")["lgbm_gain_share"].mean()
        g = g.sort_values().tail(top)
        ax.barh(np.arange(len(g)), 100 * g.to_numpy(), height=0.6, color=COLOR["lightgbm"])
        ax.set_yticks(np.arange(len(g)), g.index)
        ax.set_xlabel("share of LightGBM gain (%)")
        ax.set_title(u, loc="left", fontsize=10)
        _clean(ax, "x")
    fig.tight_layout()
    return fig


def fig_deciles(dec: pd.DataFrame):
    """Calibration: predicted vs actual share of peers moving with the shock."""
    us = dec["universe"].unique()
    fig, axes = plt.subplots(1, len(us), figsize=(11, 3.6), squeeze=False)
    for ax, u in zip(axes[0], us, strict=True):
        d = dec[dec["universe"] == u]
        lo = min(d["p_mean"].min(), d["y_mean"].min()) - 0.01
        hi = max(d["p_mean"].max(), d["y_mean"].max()) + 0.01
        ax.plot([lo, hi], [lo, hi], color="#52514e", lw=1, ls="--", label="perfect calibration")
        for m in ("logistic", "lightgbm"):
            q = d[d["model"] == m]
            ax.plot(q["p_mean"], q["y_mean"], "-o", lw=2, ms=6, color=COLOR[m], label=NAME[m])
        ax.set_xlabel("predicted probability (decile mean)")
        ax.set_ylabel("actual share moving with shock")
        ax.set_title(u, loc="left", fontsize=10)
        _clean(ax)
    axes[0][0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return fig
