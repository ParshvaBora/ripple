"""Direction A (pre-registered in docs/DECISIONS.md): Indian mid/small caps, traded.

`python -m ripple.studies.direction_a <step>`:
  universe  new firms (Nifty Midcap 150 + Smallcap 250, not in Nifty 200) + prices + gate
  text      business descriptions of the new firms
  shortlist candidates over Nifty 200 + new firms; keep pairs with >= 1 new firm
  label     Claude labels (Batch API, same prompt as P1)
  freeze    llm_graph_niftyext.csv; GRAPH.lock rewritten (existing files unchanged)
  run       the trade test (only after freeze)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import yfinance as yf

from ripple import events
from ripple.config import load_config
from ripple.data import company_text as text
from ripple.data import coverage
from ripple.data import prices as data
from ripple.graph import freeze, labeller, shortlist
from ripple.studies import graphs, power, stats

U = "niftyext"
INDEXES = ["niftymidcap150", "niftysmallcap250"]
INDEX = "^NSEI"
OUT = Path("results/prototype/direction_a")
RAW = Path("data/raw_prototype") / U


def cfgs():
    with open("configs/prototype.yaml") as f:
        cfg = yaml.safe_load(f)
    return cfg, load_config(cfg["study"]["feasibility_config"])


# ---------------- universe + prices ----------------
def universe(cfg, fcfg):
    OUT.mkdir(parents=True, exist_ok=True)
    n200 = pd.read_csv(cfg["universe_source"]["constituents"].format(universe="nifty200"))
    lists = []
    for name in INDEXES:
        url = f"https://niftyindices.com/IndexConstituent/ind_{name}list.csv"
        lists.append(data.parse_nifty200(data._get(url), ".NS").assign(index=name))
    allc = pd.concat(lists).drop_duplicates("ticker")
    new = allc[~allc["ticker"].isin(n200["ticker"])].reset_index(drop=True)
    tickers = new["ticker"].tolist() + [INDEX]
    px = yf.download(
        tickers,
        start=cfg["study"]["start"],
        end=cfg["study"]["end"],
        auto_adjust=True,
        progress=False,
        threads=True,
        group_by="column",
    )
    RAW.mkdir(parents=True, exist_ok=True)
    for k in ("Open", "Close", "Volume"):
        df = px[k].reindex(columns=tickers)
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df.to_parquet(RAW / f"{k.lower()}.parquet")
    close, vol = (pd.read_parquet(RAW / f"{k}.parquet") for k in ("close", "volume"))
    cov = coverage.gate_g1(coverage.ticker_coverage(close, vol, INDEX), fcfg["gates"]["G1"])
    new.to_csv(OUT / "constituents_new.csv", index=False)
    cov.to_csv(OUT / "coverage_new.csv", index=False)
    print(f"{len(new)} new firms; {int(cov['passes_g1'].sum())} pass the data gate")


def new_firms() -> pd.DataFrame:
    new = pd.read_csv(OUT / "constituents_new.csv")
    cov = pd.read_csv(OUT / "coverage_new.csv")
    return new[new["ticker"].isin(cov.loc[cov["passes_g1"], "ticker"])].reset_index(drop=True)


# ---------------- graph ----------------
def gpath(cfg, kind):
    ext = {"labels": "jsonl"}.get(kind, "csv")
    return Path(cfg["graph"]["dir"]) / f"{kind}_{U}.{ext}"


def step_text(cfg):
    f = new_firms()[["ticker", "name", "sector", "industry"]]
    df = text.fetch_descriptions(f, gpath(cfg, "company_text"))
    print(f"{(df['description'] != '').sum()}/{len(df)} new firms have a description")


def combined_texts(cfg) -> pd.DataFrame:
    gdir = Path(cfg["graph"]["dir"])
    old = pd.read_csv(gdir / "company_text_nifty200.csv")
    new = pd.read_csv(gpath(cfg, "company_text"))
    return pd.concat([old, new], ignore_index=True).fillna({"description": ""})


def step_shortlist(cfg):
    g = cfg["graph"]
    t = combined_texts(cfg)
    t = t[t["description"] != ""].reset_index(drop=True)
    emb = shortlist.embed(
        t["description"].str[: g["max_description_chars"]].tolist(), g["embedding_model"]
    )
    np.save(Path(g["dir"]) / f"embeddings_{U}.npy", emb)
    c = shortlist.candidate_pairs(t, emb, g["top_k_embedding"], g["top_k_sector"])
    newset = set(new_firms()["ticker"])
    c = c[c["ticker_a"].isin(newset) | c["ticker_b"].isin(newset)].reset_index(drop=True)
    c.to_csv(gpath(cfg, "candidates"), index=False)
    print(f"{len(c)} candidate pairs with at least one new firm")


def step_label(cfg, limit=None, sync=False):
    labeller.label_pairs(
        pd.read_csv(gpath(cfg, "candidates")),
        combined_texts(cfg).fillna(""),
        cfg["graph"],
        gpath(cfg, "labels"),
        limit=limit,
        sync=sync,
    )


def step_freeze(cfg):
    gdir = Path(cfg["graph"]["dir"])
    model = cfg["graph"]["llm"]["model"]
    lab = pd.DataFrame(
        labeller.load_cache(gpath(cfg, "labels"), labeller.prompt_version(model)).values()
    )
    g = freeze.build_graph(pd.read_csv(gpath(cfg, "candidates")), lab)
    if g["relation"].isna().any():
        raise SystemExit(f"{g['relation'].isna().sum()} pairs unlabelled: run `label` first")
    g.to_csv(gpath(cfg, "llm_graph"), index=False)
    lock = freeze.verify_lock(gdir)  # existing files must be unchanged
    files = [gdir / f for f in lock["files"]] + [
        gpath(cfg, k) for k in ("company_text", "candidates", "labels", "llm_graph")
    ]
    meta = {k: lock[k] for k in ("config", "prompt_version")}
    freeze.write_lock(gdir, files, meta)
    print(g["relation"].value_counts().to_string())
    print(f"GRAPH.lock now covers {len(files)} files")


# ---------------- trade test ----------------
def prepare_ext(cfg, fcfg):
    """Market model over Nifty 200 + new firms (Nifty 50 index), same rules as P2."""
    old = pd.read_parquet(Path(cfg["study"]["cache_dir"]) / "nifty200" / "close.parquet")
    new_close = pd.read_parquet(RAW / "close.parquet")
    nf = new_firms()["ticker"].tolist()
    n200 = text.universe_tickers(cfg, "nifty200")["ticker"].tolist()
    keep_old = [t for t in n200 if t in old and old[t].notna().any()]
    close = pd.concat(
        [old[keep_old + [INDEX]], new_close[[t for t in nf if t in new_close]]], axis=1
    ).sort_index()
    mm = events.market_model(
        close,
        INDEX,
        fcfg["market_model"]["estimation_window"],
        fcfg["market_model"]["min_estimation_obs"],
    )
    e = fcfg["events"]
    mday = events.market_wide_days(mm["sar"], mm["zm"], e["market_wide_day"])
    ev, _ = events.detect_events(mm["sar"], mday, e["primary_sigma"], e["min_gap_days"], 10, 20)
    ev = ev[ev["date"] >= cfg["study"]["test_start"]].reset_index(drop=True)
    return mm, ev, close, nf


def trades(ev, d, mm, opn, close, cost):
    """Rows (shock, linked new firm): beta-hedged return from day-1 open to day-5 close,
    in the predicted direction, net of `cost` round trip."""
    A = power.CarLookup(mm["ar"])
    p = stats.build_pairs(ev, d, A, {"h5": [1, 5]})  # also gives the P2 statistics
    idx, beta = close.index, mm["beta"]
    o, c = opn.reindex(idx), close.reindex(idx)
    m_o, m_c = opn[INDEX].reindex(idx), close[INDEX].reindex(idx)
    t = p["pos"].to_numpy()
    rows = []
    for i, r in enumerate(p.itertuples()):
        s1, s5 = o[r.peer].iloc[t[i] + 1], c[r.peer].iloc[t[i] + 5]
        i1, i5 = m_o.iloc[t[i] + 1], m_c.iloc[t[i] + 5]
        b = beta[r.peer].iloc[t[i]] if r.peer in beta else np.nan
        if np.isnan([s1, s5, i1, i5, b]).any() or s1 <= 0 or i1 <= 0:
            rows.append(np.nan)
            continue
        rows.append(r.pred * ((s5 / s1 - 1) - b * (i5 / i1 - 1)))
    p["gross"] = rows
    p["net"] = p["gross"] - cost
    return p.dropna(subset=["gross"]).sort_values("pos", kind="stable").reset_index(drop=True)


def mean_t(x, pos):
    m, infl = stats.mean_influence(np.asarray(x, float))
    se = stats.clustered_se(infl, np.asarray(pos))
    from math import erf, sqrt

    return {
        "mean": m,
        "se": se,
        "t": m / se,
        "p_one_sided": 1 - 0.5 * (1 + erf(m / se / sqrt(2))),
        "n_rows": len(x),
    }


def run(cfg, fcfg, seed=42, n_random=200):
    mm, ev, close, nf = prepare_ext(cfg, fcfg)
    opn = pd.read_parquet(RAW / "open.parquet")
    opn = pd.concat([opn, pd.read_parquet(RAW / "close.parquet")[[]]], axis=1)
    g = pd.read_csv(gpath(cfg, "llm_graph"))
    nodes = set(close.columns) - {INDEX}
    llm = graphs.llm_graph(g, nodes)
    d = graphs.directed(llm)
    d = d[d["peer"].isin(nf)]  # reactions measured on new firms only
    print(
        f"{len(ev)} shocks from {cfg['study']['test_start']}; {len(llm)} links touching "
        f"{len(set(d['peer']))} new firms"
    )
    rows = []
    base = trades(ev, d, mm, opn, close, 0.0)
    for cost in (0.003, 0.005, 0.008):
        long = base[base["pred"] > 0]
        rows.append(
            {"test": "long-only, net", "cost": cost} | mean_t(long["gross"] - cost, long["pos"])
        )
        rows.append(
            {"test": "both sides, net", "cost": cost} | mean_t(base["gross"] - cost, base["pos"])
        )
    long = base[base["pred"] > 0]
    rows.append({"test": "long-only, gross"} | mean_t(long["gross"], long["pos"]))
    rows.append({"test": "both sides, gross"} | mean_t(base["gross"], base["pos"]))
    p2 = stats.graph_test(base, "car_h5")
    rows.append(
        {
            "test": "P2 sign-balanced hit rate (new firms)",
            "mean": p2["hit_rate"],
            "se": p2["hit_se"],
            "t": p2["hit_z"],
            "n_rows": p2["n_pairs"],
        }
    )
    rows.append(
        {
            "test": "P2 signed CAR[1,5] bps (new firms)",
            "mean": p2["car_bps"],
            "se": p2["car_se_bps"],
            "t": p2["car_t"],
            "n_rows": p2["n_pairs"],
        }
    )
    liq = pd.read_csv(OUT / "coverage_new.csv").set_index("ticker")["median_traded_value"]
    terc = pd.qcut(liq.rank(method="first"), 3, labels=["low", "mid", "high"])
    long = long.assign(liq=terc.reindex(long["peer"]).to_numpy())
    for lv, q in long.groupby("liq", observed=True):
        rows.append({"test": f"long-only, gross, liquidity {lv}"} | mean_t(q["gross"], q["pos"]))
    rng = np.random.default_rng(seed)
    allnodes = np.array(sorted(nodes))
    rnd = []
    for _ in range(n_random):
        rg = graphs.directed(graphs.shuffle_nodes(llm, allnodes, rng))
        rg = rg[rg["peer"].isin(nf)]
        x = trades(ev, rg, mm, opn, close, 0.0)
        x = x[x["pred"] > 0]
        rnd.append(x["gross"].mean())
    rnd = np.array(rnd)
    llm_long = float(long["gross"].mean())
    rows.append(
        {
            "test": "long-only gross: random-link placebo 95% band",
            "mean": float(np.mean(rnd)),
            "se": np.nan,
            "t": np.nan,
            "p_one_sided": float(((rnd >= llm_long).sum() + 1) / (n_random + 1)),
            "n_rows": n_random,
            "band": f"{np.quantile(rnd, 0.025):.4f} to {np.quantile(rnd, 0.975):.4f}",
        }
    )
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "summary.csv", index=False)
    base.to_csv(OUT / "trades.csv", index=False)
    pd.set_option("display.width", 220)
    print(res.round(5).to_string(index=False))


def main(argv=None) -> int:
    args = argv or sys.argv[1:]
    step = args[0] if args else "run"
    cfg, fcfg = cfgs()
    if step == "universe":
        universe(cfg, fcfg)
    elif step == "text":
        step_text(cfg)
    elif step == "shortlist":
        step_shortlist(cfg)
    elif step == "label":
        step_label(cfg, limit=int(args[1]) if len(args) > 1 else None, sync=len(args) > 1)
    elif step == "freeze":
        step_freeze(cfg)
    elif step == "run":
        freeze.verify_lock(Path(cfg["graph"]["dir"]))
        lock = json.loads((Path(cfg["graph"]["dir"]) / "GRAPH.lock").read_text())
        if f"llm_graph_{U}.csv" not in lock["files"]:
            raise SystemExit("freeze the new graph before running the test")
        run(cfg, fcfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
