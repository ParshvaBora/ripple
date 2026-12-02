"""Figures for the feasibility report. Each function returns a matplotlib Figure."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def fig_coverage(covs: dict[str, pd.DataFrame], summary: pd.DataFrame, g1: dict):
    """Figure 1: history length, % missing, median traded value per universe."""
    fig, axes = plt.subplots(len(covs), 3, figsize=(12, 3.2 * len(covs)), squeeze=False)
    for row, (u, cov) in zip(axes, covs.items(), strict=True):
        res = cov[cov["resolved"]]
        s = summary.set_index("universe").loc[u]
        row[0].hist(res["years"], bins=30, color="#4C72B0")
        row[0].axvline(g1["min_years"], color="k", ls="--", lw=1, label="G1 min years")
        row[0].set_xlabel("history length (years)")
        row[0].set_ylabel(f"{u}\nnumber of tickers")
        row[0].legend(fontsize=8)

        row[1].hist(res["missing_pct"].clip(upper=20), bins=40, color="#55A868")
        row[1].axvline(100 * g1["max_missing"], color="k", ls="--", lw=1, label="G1 max missing")
        row[1].set_xlabel("% missing days (clipped at 20)")
        row[1].legend(fontsize=8)

        row[2].hist(np.log10(res["median_traded_value"].dropna()), bins=30, color="#C44E52")
        row[2].set_xlabel(f"log10 median daily traded value ({s['currency']})")

        row[0].set_title(
            f"{u}: {s['n_resolved']}/{s['n_constituents']} resolved, "
            f"{s['n_passing_g1']} pass G1 (need {s['g1_threshold']})",
            loc="left",
            fontsize=10,
        )
    fig.tight_layout()
    return fig


COLORS = {"nifty200": "#4C72B0", "sp500": "#C44E52"}


def fig_events(counts: pd.DataFrame, g2: dict):
    """Figure 2: source-shock counts per threshold and filter step."""
    steps = ["raw", "after_market_filter", "clean", "clean_with_peers"]
    us = counts["universe"].unique()
    fig, axes = plt.subplots(1, len(us), figsize=(11, 3.8), squeeze=False)
    for ax, u in zip(axes[0], us, strict=True):
        c = counts[counts["universe"] == u].set_index("sigma")
        x = np.arange(len(c))
        for i, s in enumerate(steps):
            ax.bar(x + (i - 1.5) * 0.2, c[s], width=0.2, label=s.replace("_", " "))
        ax.axhline(g2["min_events"], color="k", ls="--", lw=1, label=f"G2 = {g2['min_events']}")
        ax.set_xticks(x, [f"{s:g}σ" for s in c.index])
        ax.set_yscale("log")
        ax.set_title(u, loc="left")
        ax.set_ylabel("number of source events")
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_event_time(et: pd.DataFrame):
    """Figure 3: mean signed abnormal return of the source stock around day 0."""
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for u, g in et.groupby("universe"):
        ax.plot(g["day"], 100 * g["mean_signed_ar"], marker="o", ms=3, color=COLORS[u], label=u)
        ax.fill_between(
            g["day"],
            100 * (g["mean_signed_ar"] - 1.96 * g["se"]),
            100 * (g["mean_signed_ar"] + 1.96 * g["se"]),
            color=COLORS[u],
            alpha=0.2,
        )
    ax.axhline(0, color="k", lw=0.8)
    ax.axvline(0, color="grey", lw=0.8, ls=":")
    ax.set_xlabel("trading day relative to shock")
    ax.set_ylabel("mean signed abnormal return (%)")
    ax.legend()
    fig.tight_layout()
    return fig


def fig_planted(power: pd.DataFrame, mdes: pd.DataFrame, target: float):
    """Figure 4: detection rate vs planted effect (hit-rate and CAR tests), 95% Wilson CI."""
    us = power["universe"].unique()
    fig, axes = plt.subplots(1, len(us), figsize=(11, 3.8), squeeze=False, sharey=True)
    for ax, u in zip(axes[0], us, strict=True):
        p = power[power["universe"] == u]
        for test, ls in (("hit", "-"), ("car", "--")):
            ax.plot(
                p["effect_bps"],
                p[f"power_{test}"],
                ls=ls,
                marker="o",
                ms=3,
                color=COLORS[u],
                label=f"{test}-rate test" if test == "hit" else "CAR t-test",
            )
            ax.fill_between(
                p["effect_bps"],
                p[f"power_{test}_lo"],
                p[f"power_{test}_hi"],
                color=COLORS[u],
                alpha=0.15,
            )
        m = mdes[mdes["universe"] == u].iloc[0]
        ax.axhline(target, color="k", ls=":", lw=1)
        ax.axvline(m["mde_bps"], color="k", lw=0.8)
        ax.set_title(
            f"{u}: MDE {m['mde_bps']:.1f} bps = {m['mde_pp']:.2f} pp hit rate",
            loc="left",
            fontsize=10,
        )
        ax.set_xscale("symlog", linthresh=10)
        ax.set_xlabel("planted CAR[1,5] effect (bps)")
        ax.set_ylabel("detection rate")
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_scaling(scaling: pd.DataFrame, g4: dict):
    """Figure 5: MDE (hit-rate pp) vs number of source events."""
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for u, g in scaling.groupby("universe"):
        ax.plot(g["n_events"], g["mde_pp"], marker="o", color=COLORS[u], label=u)
    ax.axhline(g4["max_mde_pp"], color="k", ls="--", lw=1, label=f"G4 = {g4['max_mde_pp']} pp")
    ax.set_xscale("log")
    ax.set_xlabel("number of source events (random subsets)")
    ax.set_ylabel("MDE (hit-rate pp, 80% power)")
    ax.legend()
    fig.tight_layout()
    return fig


def fig_null(null: pd.DataFrame, band: float):
    """Figure 6: null hit-rate distributions (shuffled edges, random dates)."""
    combos = null[["universe", "null"]].drop_duplicates().to_numpy()
    fig, axes = plt.subplots(1, len(combos), figsize=(3.2 * len(combos), 3.4), squeeze=False)
    for ax, (u, n) in zip(axes[0], combos, strict=True):
        h = null[(null["universe"] == u) & (null["null"] == n)]["hit_rate"]
        lo, hi = h.quantile([(1 - band) / 2, (1 + band) / 2])
        ax.hist(h, bins=30, color=COLORS[u], alpha=0.8)
        ax.axvline(0.5, color="k", lw=1.2, label="0.5")
        ax.axvspan(lo, hi, color="grey", alpha=0.2, label=f"{band:.0%} band")
        ax.set_title(f"{u}\n{n.replace('_', ' ')}", fontsize=9)
        ax.set_xlabel("hit rate")
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    return fig
