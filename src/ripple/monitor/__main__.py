"""`python -m ripple.monitor <step>`

build     history -> per-link evidence, walk-forward check, replay data (app_data/)
backfill  simulated alerts from monitor.backfill_start, evidence fitted before that date
scan      daily: download recent prices, detect today's shocks, log alerts, score old ones

The Streamlit app reads only the files these steps write. All steps check GRAPH.lock.
"""

import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import yaml

from ripple.feasibility import data, events
from ripple.feasibility.config import load_config
from ripple.graph import freeze, text
from ripple.monitor import alerts, evidence, history
from ripple.study.__main__ import build_graphs, prepare

PRE = 60  # baseline window needs 60 trading days before a shock


def llm_directed(cfg: dict, u: str, nodes: set) -> pd.DataFrame:
    g = pd.read_csv(Path(cfg["graph"]["dir"]) / f"llm_graph_{u}.csv")
    g = g[(g["relation"] != "unrelated") & g["ticker_a"].isin(nodes) & g["ticker_b"].isin(nodes)]
    cols = ["relation", "confidence", "reason", "expected_sign"]
    fwd = g[cols].assign(src=g["ticker_a"].to_numpy(), peer=g["ticker_b"].to_numpy())
    bwd = g[cols].assign(src=g["ticker_b"].to_numpy(), peer=g["ticker_a"].to_numpy())
    return pd.concat([fwd, bwd], ignore_index=True)


def log_path(cfg, u) -> Path:
    return Path(cfg["monitor"]["app_dir"]) / f"alerts_{u}.csv"


def read_log(cfg, u) -> pd.DataFrame | None:
    p = log_path(cfg, u)
    return pd.read_csv(p) if p.exists() else None


def build(cfg, fcfg, u) -> pd.DataFrame:
    out = Path(cfg["monitor"]["app_dir"]) / u
    out.mkdir(parents=True, exist_ok=True)
    prep = prepare(cfg, fcfg, u)
    h = history.history_rows(prep, build_graphs(cfg, prep, u)["LLM"])
    pairs, rels = evidence.fit(h)
    pairs.to_csv(out / "pair_evidence.csv", index=False)
    rels.to_csv(out / "relation_evidence.csv", index=False)
    prep["firms"].to_csv(out / "firms.csv", index=False)
    prep["ev"][["date", "ticker", "sar"]].to_csv(out / "events.csv", index=False)
    prep["mm"]["ar"].astype("float32").to_parquet(out / "ar.parquet", compression="zstd")
    print(f"[{u}] evidence for {len(pairs)} links from {len(h):,} link-shocks")
    return evidence.walk_forward(h, cfg["monitor"]["first_eval_year"]).assign(universe=u)


def backfill(cfg, fcfg, u) -> None:
    start = pd.Timestamp(cfg["monitor"]["backfill_start"])
    prep = prepare(cfg, fcfg, u)
    nodes = set(prep["have"])
    h = history.history_rows(prep, build_graphs(cfg, prep, u)["LLM"])
    pairs, rels = evidence.fit(h[h["date"] < start])  # only what was known before start
    ev = prep["ev"]
    shocks = ev[ev["date"] >= start].rename(columns={"ticker": "src"})[["date", "src", "sar"]]
    a = alerts.make_alerts(shocks, llm_directed(cfg, u, nodes), pairs, rels, nodes, u, "simulated")
    a["date"] = a["date"].dt.strftime("%Y-%m-%d")
    a = alerts.score(a, prep["mm"]["sar"].abs(), tuple(cfg["monitor"]["score_window"]))
    log = alerts.merge_log(read_log(cfg, u), a)
    log.to_csv(log_path(cfg, u), index=False)
    print(
        f"[{u}] backfill: {len(shocks)} shocks, {len(a)} simulated alerts, "
        f"{int(a['scored'].sum())} scored"
    )


def scan(cfg, fcfg, u) -> None:
    mcfg, ucfg, ecfg = cfg["monitor"], fcfg["universes"][u], fcfg["events"]
    firms = text.universe_tickers(cfg, u)
    start = (date.today() - timedelta(days=mcfg["history_days"])).isoformat()
    end = (date.today() + timedelta(days=1)).isoformat()
    close, _ = data.download_prices(firms["ticker"].tolist() + [ucfg["market_index"]], start, end)
    have = [t for t in firms["ticker"] if t in close and close[t].notna().sum() > 0]
    mm = events.market_model(
        close[have + [ucfg["market_index"]]],
        ucfg["market_index"],
        fcfg["market_model"]["estimation_window"],
        fcfg["market_model"]["min_estimation_obs"],
    )
    mday = events.market_wide_days(mm["sar"], mm["zm"], ecfg["market_wide_day"])
    ev, _ = events.detect_events(
        mm["sar"], mday, ecfg["primary_sigma"], ecfg["min_gap_days"], PRE, 0
    )
    recent = mm["sar"].index[-mcfg["recent_days"] :]
    shocks = ev[ev["date"].isin(recent)].rename(columns={"ticker": "src"})
    d = Path(mcfg["app_dir"]) / u
    pairs, rels = pd.read_csv(d / "pair_evidence.csv"), pd.read_csv(d / "relation_evidence.csv")
    nodes = set(have)
    a = alerts.make_alerts(
        shocks[["date", "src", "sar"]], llm_directed(cfg, u, nodes), pairs, rels, nodes, u, "live"
    )
    a["date"] = pd.to_datetime(a["date"]).dt.strftime("%Y-%m-%d")
    log = alerts.merge_log(read_log(cfg, u), a)
    log = alerts.score(log, mm["sar"].abs(), tuple(mcfg["score_window"]))
    log.to_csv(log_path(cfg, u), index=False)
    status = {
        "last_trading_day": str(mm["sar"].index[-1].date()),
        "market_wide_day": bool(mday[-1]),
        "shocks_in_window": int(len(shocks)),
        "new_alerts": int(len(a)),
        "scanned_at": date.today().isoformat(),
    }
    (d / "scan_status.json").write_text(json.dumps(status, indent=1))
    print(f"[{u}] scan {status}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Ripple Exposure Monitor")
    p.add_argument("step", choices=["build", "backfill", "scan"])
    p.add_argument("--config", default="configs/prototype.yaml")
    a = p.parse_args(argv)
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    freeze.verify_lock(Path(cfg["graph"]["dir"]))
    fcfg = load_config(cfg["study"]["feasibility_config"])
    if a.step == "build":
        ev = pd.concat([build(cfg, fcfg, u) for u in cfg["universes"]], ignore_index=True)
        ev.to_csv(Path(cfg["study"]["results_dir"]) / "p4_evidence_eval.csv", index=False)
        print(ev.round(3).to_string(index=False))
    else:
        for u in cfg["universes"]:
            {"backfill": backfill, "scan": scan}[a.step](cfg, fcfg, u)
    return 0


if __name__ == "__main__":
    sys.exit(main())
