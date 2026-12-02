"""Entry point: `python -m ripple.studies --config configs/prototype.yaml`.

P2 real event study. Checks the frozen LLM graph against graph/GRAPH.lock, then tests
whether linked firms' abnormal returns move in the predicted direction after a source
shock, for the LLM graph and each baseline graph, on the same events. Writes CSV tables
and PNG figures to results/prototype/ (the report reads only those files).
"""

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

from ripple import events
from ripple.config import load_config
from ripple.data import company_text as text
from ripple.data import prices as data
from ripple.graph import freeze
from ripple.studies import graphs, plots, power, stats

PRE_DAYS = 10  # same as Phase 1


def load_prices(scfg: dict, u: str, tickers: list[str], index: str, refresh: bool):
    path = Path(scfg["cache_dir"]) / u / "close.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[{u}] downloading {len(tickers)} tickers {scfg['start']}..{scfg['end']}")
    close, _ = data.download_prices(tickers + [index], scfg["start"], scfg["end"])
    close.to_parquet(path)
    return close


def same_firm_pairs(emb: np.ndarray, tickers: np.ndarray, thr: float = 0.999) -> set:
    sim = emb @ emb.T
    i, j = np.nonzero(np.triu(sim >= thr, k=1))
    return {(min(a, b), max(a, b)) for a, b in zip(tickers[i], tickers[j], strict=True)}


def horizons_of(fcfg: dict) -> dict:
    return {f"h{h2}": [h1, h2] for h1, h2 in fcfg["horizons"].values()}


def prepare(cfg: dict, fcfg: dict, u: str, refresh: bool = False) -> dict:
    """Prices, market model, clean source events (from test_start) and CAR lookup.
    Shared by the P2 study and the P3 model so both use exactly the same events."""
    scfg, ucfg = cfg["study"], fcfg["universes"][u]
    ecfg, mcfg = fcfg["events"], fcfg["market_model"]
    post = max(h2 for _, h2 in horizons_of(fcfg).values())
    firms = text.universe_tickers(cfg, u)
    close = load_prices(scfg, u, firms["ticker"].tolist(), ucfg["market_index"], refresh)
    have = [t for t in firms["ticker"] if t in close and close[t].notna().sum() > 0]
    mm = events.market_model(
        close[have + [ucfg["market_index"]]],
        ucfg["market_index"],
        mcfg["estimation_window"],
        mcfg["min_estimation_obs"],
    )
    mday = events.market_wide_days(mm["sar"], mm["zm"], ecfg["market_wide_day"])
    ev, _ = events.detect_events(
        mm["sar"], mday, ecfg["primary_sigma"], ecfg["min_gap_days"], PRE_DAYS, post
    )
    ev = ev[ev["date"] >= scfg["test_start"]].reset_index(drop=True)
    print(f"[{u}] {len(have)} firms, {len(ev)} source events from {scfg['test_start']}")
    return {
        "firms": firms,
        "have": have,
        "mm": mm,
        "ev": ev,
        "lookup": power.CarLookup(mm["ar"]),
        "group_of": firms.set_index("ticker").loc[have, "industry"],
    }


def build_graphs(cfg: dict, prep: dict, u: str) -> dict:
    """The LLM graph and every baseline on the same nodes (same-firm pairs dropped)."""
    scfg, gdir = cfg["study"], Path(cfg["graph"]["dir"])
    mm, ev, node_set = prep["mm"], prep["ev"], set(prep["have"])
    llm_raw = pd.read_csv(gdir / f"llm_graph_{u}.csv")
    txt = pd.read_csv(gdir / f"company_text_{u}.csv").fillna({"description": ""})
    txt = txt[txt["description"] != ""].reset_index(drop=True)
    emb = np.load(gdir / f"embeddings_{u}.npy")
    in_u = txt["ticker"].isin(node_set).to_numpy()
    emb, emb_t = emb[in_u], txt["ticker"].to_numpy()[in_u]
    bad = same_firm_pairs(emb, emb_t)

    llm = graphs.llm_graph(llm_raw, node_set)
    n = len(llm)
    group_of = prep["group_of"]
    years = sorted(ev["date"].dt.year.unique())
    return {
        "LLM": llm,
        "LLM-rejected": graphs.rejected_graph(llm_raw, node_set),
        "Industry": graphs.drop_pairs(graphs.industry_graph(group_of), bad),
        "Embedding": graphs.embedding_graph(emb, emb_t, n),
        "Co-movement": graphs.drop_pairs(
            graphs.comove_graph(mm["ar"], years, n, scfg["comove_min_obs"]), bad
        ),
    }


def run_universe(cfg: dict, fcfg: dict, u: str, refresh: bool, rng) -> dict:
    scfg = cfg["study"]
    horizons = horizons_of(fcfg)
    post = max(h2 for _, h2 in horizons.values())
    prep = prepare(cfg, fcfg, u, refresh)
    ev, lookup = prep["ev"], prep["lookup"]
    nodes = np.array(prep["have"])
    G = build_graphs(cfg, prep, u)
    llm = G["LLM"]
    gstats = [
        {"universe": u, **graphs.stats(k, g, len(nodes)), "overlap_with_llm": stats.overlap(g, llm)}
        for k, g in G.items()
    ]
    pairs = {k: stats.build_pairs(ev, graphs.directed(g), lookup, horizons) for k, g in G.items()}

    # ---- main results, pre/post LLM cutoff split ----
    cut = pd.Timestamp(scfg["post_cutoff_start"])
    samples = {
        "all": lambda p: p,
        "pre_cutoff": lambda p: p[p["date"] < cut],
        "post_cutoff": lambda p: p[p["date"] >= cut],
    }
    res, diffs = [], []
    for s, f in samples.items():
        for h in horizons:
            col = f"car_{h}"
            for k, p in pairs.items():
                res.append(
                    {"universe": u, "sample": s, "horizon": h, "graph": k}
                    | stats.graph_test(f(p), col)
                )
            for k in G:
                if k != "LLM":
                    d = stats.paired_diff(f(pairs["LLM"]), f(pairs[k]), col)
                    diffs.append({"universe": u, "sample": s, "horizon": h, "vs": k} | d)

    # ---- LLM breakdowns (full sample) ----
    lp = pairs["LLM"]
    groups = (
        [("relation", r, lp[lp["relation"] == r]) for r in sorted(lp["relation"].unique())]
        + [("confidence", c, lp[lp["confidence"] == c]) for c in ("high", "medium", "low")]
        + [("llm_sign", "given (+1/-1)", lp[lp["expected_sign"] != 0])]
        + [("llm_sign", "unclear (0)", lp[lp["expected_sign"] == 0])]
    )
    brk = [
        {"universe": u, "by": by, "group": g, "horizon": h}
        | stats.graph_test(p, f"car_{h}")
        | {"n_edges": len(p[["src", "peer"]].drop_duplicates()) // 2}
        for by, g, p in groups
        for h in horizons
    ]

    # ---- placebo: node-shuffled copies of the LLM graph ----
    short = f"car_h{fcfg['horizons']['short'][1]}"
    rnd = []
    for _ in range(scfg["n_random"]):
        rg = graphs.shuffle_nodes(llm, nodes, rng)
        rnd.append(
            stats.graph_test(stats.build_pairs(ev, graphs.directed(rg), lookup, horizons), short)
        )
    rnd = pd.DataFrame(rnd).assign(universe=u)

    path = pd.concat(
        [stats.car_path(p, lookup.A, lookup, post).assign(graph=k) for k, p in pairs.items()]
    ).assign(universe=u)
    return {
        "graph_stats": gstats,
        "results": res,
        "diffs": diffs,
        "breakdown": brk,
        "random": rnd,
        "car_path": path,
    }


def random_summary(rnd: pd.DataFrame, res: pd.DataFrame, short: str) -> pd.DataFrame:
    rows = []
    for u, r in rnd.groupby("universe"):
        m = (res["universe"] == u) & (res["sample"] == "all") & (res["horizon"] == short)
        llm = res[m & (res["graph"] == "LLM")].iloc[0]
        rows.append(
            {
                "universe": u,
                "n_random": len(r),
                "hit_mean": r["hit_rate"].mean(),
                "hit_lo": r["hit_rate"].quantile(0.025),
                "hit_hi": r["hit_rate"].quantile(0.975),
                "car_mean_bps": r["car_bps"].mean(),
                "car_lo_bps": r["car_bps"].quantile(0.025),
                "car_hi_bps": r["car_bps"].quantile(0.975),
                "llm_hit_rate": llm["hit_rate"],
                "llm_car_bps": llm["car_bps"],
                "p_hit": ((r["hit_rate"] >= llm["hit_rate"]).sum() + 1) / (len(r) + 1),
                "p_car": ((r["car_bps"] >= llm["car_bps"]).sum() + 1) / (len(r) + 1),
            }
        )
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Ripple P2 real event study")
    p.add_argument("--config", default="configs/prototype.yaml")
    p.add_argument("--universe", default=None)
    p.add_argument("--refresh", action="store_true", help="re-download prices")
    a = p.parse_args(argv)
    matplotlib.use("Agg")
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    lock = freeze.verify_lock(Path(cfg["graph"]["dir"]))  # refuses if the graph changed
    print(f"graph lock OK ({lock['created']}); prompt version {lock['prompt_version']}")
    fcfg = load_config(cfg["study"]["feasibility_config"])
    rng = np.random.default_rng(cfg["seed"])
    out_dir = Path(cfg["study"]["results_dir"])
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    us = [a.universe] if a.universe else cfg["universes"]
    parts = {u: run_universe(cfg, fcfg, u, a.refresh, rng) for u in us}
    tables = {
        k: pd.concat([pd.DataFrame(parts[u][k]) for u in us], ignore_index=True)
        for k in ("graph_stats", "results", "diffs", "breakdown", "random", "car_path")
    }
    short = f"h{fcfg['horizons']['short'][1]}"
    tables["random_summary"] = random_summary(tables["random"], tables["results"], short)
    for k, df in tables.items():
        df.to_csv(out_dir / f"{k}.csv", index=False)

    figs = {
        "fig_p1_hit_rates": plots.fig_hit_rates(tables["results"], tables["random_summary"], short),
        "fig_p2_car_path": plots.fig_car_path(tables["car_path"]),
        "fig_p3_relations": plots.fig_breakdown(tables["breakdown"], short),
        "fig_p4_cutoff": plots.fig_cutoff(tables["results"], short),
    }
    for name, fig in figs.items():
        fig.savefig(out_dir / "figures" / f"{name}.png", dpi=150, bbox_inches="tight")

    r = tables["results"]
    show = r[(r["sample"] == "all") & (r["horizon"] == short)]
    cols = ["universe", "graph", "hit_rate", "hit_z", "car_bps", "car_t", "n_pairs", "n_events"]
    print(show[cols].round(3).to_string(index=False))
    print(f"wrote {len(tables)} tables and {len(figs)} figures to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
