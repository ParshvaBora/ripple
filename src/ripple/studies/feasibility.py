"""Entry point: `python -m ripple.studies.feasibility --config configs/feasibility.yaml`.

Runs Studies 1-6 on both universes with the PROXY (same-industry) graph and writes
CSV tables + PNG figures to the results directory. The report reads only those files.
"""

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from ripple import events
from ripple.config import load_config
from ripple.data import coverage
from ripple.data import prices as data
from ripple.studies import feasibility_plots as plots
from ripple.studies import power

CURRENCY = {"nifty200": "INR", "sp500": "USD"}
PRE_DAYS = 10  # event-time plot starts at day -10


def run_coverage(cfg: dict, u: str, ucfg: dict, refresh: bool, results: Path):
    d = data.load_or_download(u, ucfg, cfg["data"], refresh=refresh)
    d["constituents"].to_csv(results / f"constituents_{u}.csv", index=False)
    cov = coverage.gate_g1(
        coverage.ticker_coverage(d["close"], d["volume"], ucfg["market_index"]), cfg["gates"]["G1"]
    )
    cov.to_csv(results / f"coverage_{u}.csv", index=False)
    return d, cov


def run_studies(cfg: dict, u: str, ucfg: dict, d: dict, cov: pd.DataFrame, rng) -> dict:
    ecfg, pcfg = cfg["events"], cfg["planted_effect"]
    horizons = {f"h{h2}": [h1, h2] for h1, h2 in cfg["horizons"].values()}
    short = f"h{cfg['horizons']['short'][1]}"
    post = max(h2 for _, h2 in horizons.values())

    tickers = cov.loc[cov["passes_g1"], "ticker"].tolist()
    mm = events.market_model(
        d["close"][tickers + [ucfg["market_index"]]],
        ucfg["market_index"],
        cfg["market_model"]["estimation_window"],
        cfg["market_model"]["min_estimation_obs"],
    )
    mday = events.market_wide_days(mm["sar"], mm["zm"], ecfg["market_wide_day"])
    group_of = d["constituents"].set_index("ticker")[cfg["proxy_graph"]["group_column"]]
    group_of = group_of.loc[tickers]
    members = power.members_table(group_of)
    lookup = power.CarLookup(mm["ar"])

    out = {"graph": [{"universe": u, **power.graph_stats(group_of)}]}
    counts, curves, mdes, pairs_by_k, ev_primary = [], [], [], {}, None
    for k in ecfg["sigma_thresholds"]:
        ev, c = events.detect_events(mm["sar"], mday, k, ecfg["min_gap_days"], PRE_DAYS, post)
        pairs = power.build_pairs(ev, group_of, members, lookup, horizons)
        c["clean_with_peers"] = pairs["event_id"].nunique()
        counts.append({"universe": u, "sigma": k, **c, "n_pairs": len(pairs)})
        pairs_by_k[k] = pairs
        if k == ecfg["primary_sigma"]:
            ev_primary = ev
        for h in horizons:
            print(f"[{u}] power: {k}σ, {h}")
            curve = power.power_curve(
                pairs, f"car_{h}", pcfg["effect_bps"], pcfg["n_sims"], rng, pcfg["alpha"]
            ).assign(universe=u, sigma=k, horizon=h)
            curves.append(curve)
            for test in ("hit", "car"):
                m_bps, m_pp = power.mde(curve, f"power_{test}", pcfg["target_power"])
                mdes.append(
                    {
                        "universe": u,
                        "sigma": k,
                        "horizon": h,
                        "test": test,
                        "mde_bps": m_bps,
                        "mde_pp": m_pp if test == "hit" else np.nan,
                        "size_at_zero": curve[f"power_{test}"].iloc[0],
                    }
                )
    out["counts"], out["power"], out["mde"] = counts, curves, mdes

    out["event_time"] = events.event_time(mm["ar"], ev_primary, PRE_DAYS, post).assign(universe=u)

    print(f"[{u}] scaling")
    scfg = cfg["scaling"]
    out["scaling"] = power.scaling_curve(
        pairs_by_k[ecfg["primary_sigma"]],
        f"car_{short}",
        scfg["event_counts"],
        pcfg["effect_bps"],
        scfg["n_subsets"],
        scfg["sims_per_subset"],
        rng,
        pcfg["alpha"],
        pcfg["target_power"],
    ).assign(universe=u)

    print(f"[{u}] null tests")
    T = len(mm["ar"])
    pos = np.arange(T)
    valid = mm["zm"].notna().to_numpy() & ~mday & (pos >= PRE_DAYS) & (pos + post <= T - 1)
    n_perm = cfg["null_tests"]["n_permutations"]
    out["null"] = pd.concat(
        [
            power.null_shuffled_edges(
                ev_primary, group_of, lookup, horizons, f"car_{short}", n_perm, rng
            ),
            power.null_random_dates(
                ev_primary, group_of, lookup, horizons, f"car_{short}", pos[valid], n_perm, rng
            ),
        ]
    ).assign(universe=u)
    return out


def main_mask(mdes: pd.DataFrame, k: float, short: str) -> pd.Series:
    return (mdes["sigma"] == k) & (mdes["horizon"] == short) & (mdes["test"] == "hit")


def gate_table(cfg, cov_summary, counts, mdes, null_sum) -> pd.DataFrame:
    g, k = cfg["gates"], cfg["events"]["primary_sigma"]
    short = f"h{cfg['horizons']['short'][1]}"
    rows = []
    for u in cov_summary["universe"]:
        s = cov_summary.set_index("universe").loc[u]
        rows.append(
            {
                "universe": u,
                "gate": "G1",
                "metric": "tickers with >=5y and <5% missing",
                "value": s["n_passing_g1"],
                "threshold": f">= {g['G1']['min_tickers']}",
                "result": s["G1"],
            }
        )
        n = counts[(counts["universe"] == u) & (counts["sigma"] == k)]["clean_with_peers"].iloc[0]
        rows.append(
            {
                "universe": u,
                "gate": "G2",
                "metric": f"clean source events at {k:g}σ",
                "value": n,
                "threshold": f">= {g['G2']['min_events']}",
                "result": "PASS" if n >= g["G2"]["min_events"] else "FAIL",
            }
        )
        ns = null_sum[null_sum["universe"] == u]
        ok = bool(ns["contains_half"].all())
        rows.append(
            {
                "universe": u,
                "gate": "G3",
                "metric": "0.5 inside null band (shuffled edges, random dates)",
                "value": " / ".join(
                    f"{a:.3f}–{b:.3f}" for a, b in ns[["band_lo", "band_hi"]].to_numpy()
                ),
                "threshold": f"{g['G3']['band']:.0%} band contains 0.5",
                "result": "PASS" if ok else "FAIL",
            }
        )
        m = mdes[(mdes["universe"] == u) & main_mask(mdes, k, short)]
        v = m["mde_pp"].iloc[0]
        rows.append(
            {
                "universe": u,
                "gate": "G4",
                "metric": f"MDE hit rate (pp), CAR[1,5], {k:g}σ",
                "value": round(v, 2),
                "threshold": f"<= {g['G4']['max_mde_pp']}",
                "result": "PASS" if v <= g["G4"]["max_mde_pp"] else "FAIL",
            }
        )
    out = pd.DataFrame(rows)
    out["primary"] = out["universe"] == cfg["primary_universe"]
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ripple Phase 1 feasibility study (PROXY graph)")
    parser.add_argument("--config", default="configs/feasibility.yaml")
    parser.add_argument("--refresh", action="store_true", help="re-download price data")
    args = parser.parse_args(argv)
    matplotlib.use("Agg")  # CLI only writes files; the report uses Jupyter's inline backend
    cfg = load_config(args.config)
    rng = np.random.default_rng(cfg["seed"])
    results = Path(cfg["data"]["results_dir"])
    figs = results / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    covs, cov_rows, acc = {}, [], {}
    for u, ucfg in cfg["universes"].items():
        print(f"[{u}] loading prices ...")
        d, cov = run_coverage(cfg, u, ucfg, args.refresh, results)
        covs[u] = cov
        cov_rows.append(coverage.summarise(u, cov, cfg["gates"]["G1"], CURRENCY[u]))
        for key, val in run_studies(cfg, u, ucfg, d, cov, rng).items():
            acc.setdefault(key, []).extend(val if isinstance(val, list) else [val])

    def frame(key):
        items = acc[key]
        return pd.concat(items) if isinstance(items[0], pd.DataFrame) else pd.DataFrame(items)

    cov_summary = pd.DataFrame(cov_rows)
    graph, counts, pw, mdes = frame("graph"), frame("counts"), frame("power"), frame("mde")
    et, scaling, null = frame("event_time"), frame("scaling"), frame("null")
    band = cfg["gates"]["G3"]["band"]
    null_sum = pd.DataFrame(
        [
            {"universe": u, "null": n, **power.null_summary(g, band)}
            for (u, n), g in null.groupby(["universe", "null"], sort=False)
        ]
    )
    gates = gate_table(cfg, cov_summary, counts, mdes, null_sum)

    tables = {
        "coverage_summary": cov_summary,
        "graph_stats": graph,
        "event_counts": counts,
        "event_time": et,
        "planted_power": pw,
        "mde": mdes,
        "scaling": scaling,
        "null_tests": null,
        "null_summary": null_sum,
        "gates": gates,
    }
    for name, df in tables.items():
        df.to_csv(results / f"{name}.csv", index=False)

    k, pc = cfg["events"]["primary_sigma"], cfg["planted_effect"]
    short = f"h{cfg['horizons']['short'][1]}"
    main_pw = pw[(pw["sigma"] == k) & (pw["horizon"] == short)]
    main_mde = mdes[main_mask(mdes, k, short)]
    figures = {
        "fig1_coverage": plots.fig_coverage(covs, cov_summary, cfg["gates"]["G1"]),
        "fig2_events": plots.fig_events(counts, cfg["gates"]["G2"]),
        "fig3_event_time": plots.fig_event_time(et),
        "fig4_planted": plots.fig_planted(main_pw, main_mde, pc["target_power"]),
        "fig5_scaling": plots.fig_scaling(scaling, cfg["gates"]["G4"]),
        "fig6_null": plots.fig_null(null, band),
    }
    for name, fig in figures.items():
        fig.savefig(figs / f"{name}.png", dpi=150)

    print(gates.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
