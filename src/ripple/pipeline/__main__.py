"""`python -m ripple.pipeline <step>`

build     history -> per-link evidence, walk-forward check, replay data (app_data/)
calibrate 5-day probability recalibration and money-band quantiles (app_data/{u}/)
backfill  simulated alerts from monitor.backfill_start, evidence fitted before that date
scan      daily: download recent prices, detect today's shocks, log alerts, score old ones
refit     monthly: prices to today, refit the Hawkes model, 5-day calibration, money bands

The Streamlit app reads only the files these steps write. All steps check GRAPH.lock.
"""

import argparse
import copy
import json
import os
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import yaml

from ripple import events
from ripple.config import load_config
from ripple.data import company_text as text
from ripple.data import prices as data
from ripple.graph import freeze
from ripple.live import news
from ripple.models import hawkes as hk
from ripple.pipeline import alerts, bot, history, notify
from ripple.risk import bands, evidence, portfolio
from ripple.risk import forecast as risk
from ripple.studies.direction import build_graphs, load_prices, prepare
from ripple.ui import plain

PRE = 60  # baseline window needs 60 trading days before a shock


EXTRA = {"nifty200": "niftyext"}  # extra frozen graph merged into a market's monitor


def monitor_graph(cfg: dict, u: str) -> pd.DataFrame:
    """The frozen LLM graph(s) the monitor uses for a market (Nifty 200 + mid/small caps)."""
    gdir = Path(cfg["graph"]["dir"])
    gs = [pd.read_csv(gdir / f"llm_graph_{u}.csv")]
    if u in EXTRA and (gdir / f"llm_graph_{EXTRA[u]}.csv").exists():
        gs.append(pd.read_csv(gdir / f"llm_graph_{EXTRA[u]}.csv"))
    return pd.concat(gs, ignore_index=True).drop_duplicates(["ticker_a", "ticker_b"])


def monitor_firms(cfg: dict, u: str) -> pd.DataFrame:
    """Firms covered live: the study universe plus, for India, the mid/small caps."""
    firms = text.universe_tickers(cfg, u)
    if u in EXTRA:
        from ripple.studies import direction_a

        try:
            extra = direction_a.new_firms()[["ticker", "name", "sector", "industry"]]
            firms = pd.concat([firms, extra], ignore_index=True).drop_duplicates("ticker")
        except FileNotFoundError:
            pass
    return firms.reset_index(drop=True)


def adjacency(g: pd.DataFrame) -> dict:
    g = g[g["relation"] != "unrelated"]
    adj: dict = {}
    for a, b in zip(g["ticker_a"], g["ticker_b"], strict=True):
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    return adj


def llm_directed(cfg: dict, u: str, nodes: set) -> pd.DataFrame:
    g = monitor_graph(cfg, u)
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


def write_risk(cfg, u, mm, graph, log, names, close=None) -> pd.DataFrame:
    """Tomorrow's ripple risk per firm, top drivers and chain status -> app_data/{u}/."""
    d = Path(cfg["monitor"]["app_dir"]) / u
    sar = mm["sar"]
    params = risk.load(d / "hawkes.json")
    W = hk.layer_matrices(graph, list(sar.columns))
    r = risk.forecast(sar, W, params)
    r["sigma_pct"] = risk.sigma_pct(mm).reindex(r["ticker"]).to_numpy()
    if close is not None:  # money figures: real daily returns (bands.py)
        ret = close[list(sar.columns)].pct_change(fill_method=None)
        r["vol_pct"] = 100 * bands.ewma_vol(ret).iloc[-1].reindex(r["ticker"]).to_numpy()
        r["vol_1y_pct"] = 100 * ret.iloc[-252:].std().reindex(r["ticker"]).to_numpy()
        ret.iloc[-300:].astype("float32").to_parquet(d / "returns.parquet", compression="zstd")
    r["beta"] = mm["beta"].iloc[-1].reindex(r["ticker"]).to_numpy()
    r["name"] = r["ticker"].map(names)
    dr = risk.drivers(sar, W, params)
    txt = dr.groupby("ticker").apply(
        lambda g: "; ".join(
            f"{x.driver} ({x.relation}, {x.days_ago}d ago)" for x in g.itertuples()
        ),
        include_groups=False,
    )
    r["drivers"] = r["ticker"].map(txt).fillna("")
    r["as_of"] = str(sar.index[-1].date())
    r.to_csv(d / "risk_today.csv", index=False)
    recent = sar.index[-cfg["monitor"]["recent_days"] :]
    live = pd.DataFrame() if log is None else log[log["source"] == "live"]
    sh = live[live["date"] >= str(recent[0].date())][["date", "src", "sar"]].drop_duplicates()
    ch = risk.chains(sar, sh, adjacency(graph), r) if len(sh) else pd.DataFrame()
    ch.to_csv(d / "chains_today.csv", index=False)
    return r


def calib_of(app: Path, markets) -> tuple[dict, dict]:
    """bands.json and recent daily returns per market (written by calibrate / scan)."""
    calib, rets = {}, {}
    for u in markets:
        if (app / u / "bands.json").exists():
            calib[u] = json.loads((app / u / "bands.json").read_text())
        if (app / u / "returns.parquet").exists():
            rets[u] = pd.read_parquet(app / u / "returns.parquet")
    return calib, rets


def book_view(cfg, holdings_text: str):
    """Portfolio table, summary and whole-book money figures from app_data/."""
    app = Path(cfg["monitor"]["app_dir"])
    risk_all = portfolio.markets_of(
        {u: pd.read_csv(app / u / "risk_today.csv") for u in cfg["universes"]}
    )
    logs = [read_log(cfg, u) for u in cfg["universes"]]
    log = pd.concat([x for x in logs if x is not None], ignore_index=True)
    since = (pd.Timestamp(risk_all["as_of"].max()) - pd.Timedelta(days=7)).date().isoformat()
    calib, rets = calib_of(app, cfg["universes"])
    t, summary = portfolio.book(portfolio.read(holdings_text), risk_all, log, since, calib)
    return t, summary, portfolio.book_totals(t, rets, calib)


def build(cfg, fcfg, u) -> pd.DataFrame:
    out = Path(cfg["monitor"]["app_dir"]) / u
    out.mkdir(parents=True, exist_ok=True)
    prep = prepare(cfg, fcfg, u)
    h = history.history_rows(prep, build_graphs(cfg, prep, u)["LLM"])
    pairs, rels = evidence.fit(h)
    cols = ["date", "src", "peer", "relation", "x", "base_abs", "same_dir"]
    h[cols].to_parquet(out / "link_history.parquet", compression="zstd")  # daily refit base
    pairs.to_csv(out / "pair_evidence.csv", index=False)
    rels.to_csv(out / "relation_evidence.csv", index=False)
    monitor_firms(cfg, u).to_csv(out / "firms.csv", index=False)
    sar = prep["mm"]["sar"]
    sar = sar[sar.index >= sar.dropna(how="all").index[0]]
    g = pd.read_csv(Path(cfg["graph"]["dir"]) / f"llm_graph_{u}.csv")
    params = risk.fit_params(sar, hk.layer_matrices(g, list(sar.columns)))
    risk.save(params, out / "hawkes.json")  # typed graph Hawkes, fitted on full history
    prep["ev"][["date", "ticker", "sar"]].to_csv(out / "events.csv", index=False)
    prep["mm"]["ar"].astype("float32").to_parquet(out / "ar.parquet", compression="zstd")
    print(f"[{u}] evidence for {len(pairs)} links from {len(h):,} link-shocks")
    return evidence.walk_forward(h, cfg["monitor"]["first_eval_year"]).assign(universe=u)


def calibrate(cfg, fcfg, u) -> dict:
    """Product calibration from full history (validated out of sample by `make evaluate`):
    5-day probability recalibration -> hawkes.json; money-band quantiles -> bands.json."""
    out = Path(cfg["monitor"]["app_dir"]) / u
    prep = prepare(cfg, fcfg, u)
    sar = prep["mm"]["sar"]
    sar = sar[sar.index >= sar.dropna(how="all").index[0]]
    firms = list(sar.columns)
    g = pd.read_csv(Path(cfg["graph"]["dir"]) / f"llm_graph_{u}.csv")
    params = risk.load(out / "hawkes.json")
    params["platt_5d"] = risk.fit_platt(sar, hk.layer_matrices(g, firms), params)
    risk.save(params, out / "hawkes.json")
    close = load_prices(cfg["study"], u, [], "", refresh=False)  # cached by prepare
    ret = close[firms].pct_change(fill_method=None)
    ret = ret[ret.index >= sar.index[0]]
    z = bands.standardised(ret)
    q = bands.quantiles(z.to_numpy().ravel())
    weeks = ret.index[:: bands.H]
    s5 = bands.ewma_vol(ret) * bands.H**0.5
    hit = (bands.forward(ret).abs() > q["q68"] * s5).where(z.notna()).loc[weeks]
    ex = bands.exposure(prep["ev"], g[g["relation"] != "unrelated"], ret.index, firms)
    exp = bands.exposed_widening(z, ex, hit)
    # widen only if the out-of-sample acceptance test (T7, week-clustered) passed
    res = Path(cfg["study"]["results_dir"]) / "product_tests.csv"
    t7 = pd.read_csv(res) if res.exists() else pd.DataFrame(columns=["universe", "test"])
    t7 = t7[(t7["universe"] == u) & (t7["test"] == "T7 weeks after a linked shock: typical week")]
    oos = float(t7["z_clustered_by_week"].iloc[0]) if len(t7) else float("nan")
    exp |= {"z_clustered_out_of_sample": oos}
    if not oos > 2:
        exp["factor"] = 1.0
    out_b = {
        "stock": q,
        "book": bands.quantiles(bands.standardised(bands.random_books(ret)).to_numpy().ravel()),
        "exposed": exp,
        "fitted_on": f"{ret.index[0].date()}..{ret.index[-1].date()}",
    }
    (out / "bands.json").write_text(json.dumps(out_b, indent=1))
    print(f"[{u}] calibrated: platt {params['platt_5d']}, bands {out_b}")
    return out_b


def refit(cfg, fcfg, u) -> None:
    """Monthly expanding-window refit (the walk-forward tests refit yearly on all earlier
    data; this keeps the live model on the same footing as new days arrive). Prices go to
    a separate cache so the research dataset (study.end) is never overwritten."""
    cfg = copy.deepcopy(cfg)
    cfg["study"]["end"] = (date.today() + timedelta(days=1)).isoformat()
    cfg["study"]["cache_dir"] = cfg["monitor"]["refit_cache_dir"]
    out = Path(cfg["monitor"]["app_dir"]) / u
    sar = prepare(cfg, fcfg, u, refresh=True)["mm"]["sar"]
    sar = sar[sar.index >= sar.dropna(how="all").index[0]]
    g = pd.read_csv(Path(cfg["graph"]["dir"]) / f"llm_graph_{u}.csv")
    old = risk.load(out / "hawkes.json")
    params = risk.fit_params(sar, hk.layer_matrices(g, list(sar.columns)))
    params["platt_5d"] = old.get("platt_5d")  # replaced by calibrate() below
    risk.save(params, out / "hawkes.json")
    calibrate(cfg, fcfg, u)
    print(f"[{u}] refit: {old['fitted_on']} -> {params['fitted_on']}")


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
    firms = monitor_firms(cfg, u)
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
    win = tuple(mcfg["score_window"])

    # 1. score alerts whose 5-day window has now passed
    old = read_log(cfg, u)
    if old is not None:
        old = alerts.score(old, mm["sar"].abs(), win, ar=mm["ar"])

    # 2. refit per-link evidence: build history + every scored live alert (daily learning)
    hist = pd.read_parquet(d / "link_history.parquet")
    live = alerts.live_history(old, hist["date"].max().date())
    pairs, rels = evidence.fit(pd.concat([hist, live], ignore_index=True))
    pairs.to_csv(d / "pair_evidence.csv", index=False)
    rels.to_csv(d / "relation_evidence.csv", index=False)

    # 3. new shocks -> alerts with the refreshed evidence
    nodes = set(have)
    a = alerts.make_alerts(
        shocks[["date", "src", "sar"]], llm_directed(cfg, u, nodes), pairs, rels, nodes, u, "live"
    )
    a["date"] = pd.to_datetime(a["date"]).dt.strftime("%Y-%m-%d")
    log = alerts.merge_log(old, a)
    seen = set() if old is None else set(map(tuple, old[alerts.KEY].astype(str).to_numpy()))
    new = a[[tuple(k) not in seen for k in a[alerts.KEY].astype(str).to_numpy()]]
    log.to_csv(log_path(cfg, u), index=False)

    # 4. context: headlines for newly seen shocks
    npath = Path(mcfg["app_dir"]) / f"news_{u}.csv"
    old_news = pd.read_csv(npath) if npath.exists() else None
    have_news = (
        set()
        if old_news is None
        else set(zip(old_news["date"].astype(str), old_news["src"], strict=True))
    )
    recent_live = log[(log["source"] == "live") & (log["date"] >= str(recent[0].date()))]
    want = pd.concat([new[["date", "src"]], recent_live[["date", "src"]]]).drop_duplicates()
    want = want[[(d_, s_) not in have_news for d_, s_ in want.itertuples(index=False)]]
    fresh = (
        news.fetch(want, firms.set_index("ticker")["name"].to_dict())
        if len(want)
        else pd.DataFrame(columns=news.COLS)
    )
    all_news = news.merge(old_news, fresh)
    all_news.to_csv(npath, index=False)

    # 5. ripple risk for tomorrow (typed graph Hawkes) + live chain status
    names = firms.set_index("ticker")["name"].to_dict()
    write_risk(cfg, u, mm, monitor_graph(cfg, u), log, names, close)

    # 6. recent moves in plain language (size vs the market, how rare) for app + digest
    hist = mm["ar"]
    if (d / "ar.parquet").exists():  # longer history from the build, for rarity
        hist = hist.combine_first(pd.read_parquet(d / "ar.parquet")).sort_index()
    rec = plain.recent_table(hist)
    rec.to_parquet(d / "recent_moves.parquet", index=False)
    last = rec.assign(date=rec["date"].dt.strftime("%Y-%m-%d")).set_index(["date", "ticker"])
    new = new.assign(
        move=[
            plain.phrase(last.loc[(dt, s_)]) if (dt, s_) in last.index else ""
            for dt, s_ in zip(new["date"], new["src"], strict=True)
        ]
    )

    status = {
        "last_trading_day": str(mm["sar"].index[-1].date()),
        "market_wide_day": bool(mday[-1]),
        "shocks_in_window": int(len(shocks)),
        "new_alerts": int(len(new)),
        "live_alerts_in_evidence": int(len(live)),
        "scanned_at": date.today().isoformat(),
        "index_sd_pct": float(100 * close[ucfg["market_index"]].pct_change().iloc[-252:].std()),
    }
    (d / "scan_status.json").write_text(json.dumps(status, indent=1))
    print(f"[{u}] scan {status}")
    return new, all_news, names


def run_intraday(cfg, fcfg, u, dry_run: bool, lookback_h: float) -> None:
    """Market-hours check (ripple.live.intraday); sends only when something is new."""
    import yfinance as yf

    from ripple.live import intraday

    d = Path(cfg["monitor"]["app_dir"]) / u
    r = pd.read_csv(d / "risk_today.csv").set_index("ticker")
    status = json.loads((d / "scan_status.json").read_text())
    index = fcfg["universes"][u]["market_index"]
    close = yf.download(
        [*r.index, index], period="2d", interval="15m", progress=False, auto_adjust=True
    )["Close"]
    mwc = fcfg["events"]["market_wide_day"]
    mw = mwc | {"index_abs": mwc["index_abs_sigma"] * status.get("index_sd_pct", 1.0) / 100}
    beta = r["beta"] if "beta" in r else pd.Series(1.0, index=r.index)
    shocks, market_wide = intraday.detect(
        close, index, beta, r["sigma_pct"], pd.Timedelta(hours=lookback_h), mw
    )
    print(f"[{u}] intraday: {len(shocks)} new shocks, market-wide day: {market_wide}")
    seen_file = Path("data/private/intraday_sent.json")  # kept between runs (Actions cache)
    seen = json.loads(seen_file.read_text()) if seen_file.exists() else []
    stamp = lambda t: f"{pd.Timestamp(close.index.max()).date()} {t}"  # noqa: E731
    shocks = shocks[[stamp(t) not in seen for t in shocks["ticker"]]]
    if market_wide or shocks.empty:
        return
    book = set()
    if os.environ.get("RIPPLE_PORTFOLIO", "").strip():
        h = portfolio.resolve(portfolio.read(os.environ["RIPPLE_PORTFOLIO"]), set(r.index))
        book = set(h["covered"].dropna())
    hits = intraday.touched(shocks, llm_directed(cfg, u, set(r.index)), book)
    if book and hits.empty:
        print(f"[{u}] intraday: nothing touches the book")
        return
    msg = intraday.text(shocks, hits, r["name"].to_dict(), u)
    if msg is None:
        return
    if dry_run:
        print(msg)
        return
    if bot.muted():
        print("alerts are muted from the bot")
        return
    buttons = [[(f"{t.removesuffix('.NS')} links", f"links {t}")] for t in shocks["ticker"][:3]]
    print(notify.send_telegram(msg, buttons + notify.MENU))
    print(notify.send_email(msg, f"{notify.BRAND}: shock during the session"))
    seen_file.parent.mkdir(parents=True, exist_ok=True)
    seen_file.write_text(json.dumps((seen + [stamp(t) for t in shocks["ticker"]])[-400:]))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Ripple Exposure Monitor")
    p.add_argument("step", choices=["build", "calibrate", "backfill", "scan", "intraday", "refit"])
    p.add_argument("--market", choices=["sp500", "nifty200"], help="intraday: which market")
    p.add_argument("--lookback", type=float, default=3.0, help="intraday: hours since last run")
    p.add_argument("--config", default="configs/prototype.yaml")
    p.add_argument("--notify", action="store_true", help="scan: send the Telegram/email digest")
    p.add_argument("--dry-run", action="store_true", help="scan: print the digest, send nothing")
    a = p.parse_args(argv)
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    freeze.verify_lock(Path(cfg["graph"]["dir"]))
    fcfg = load_config(cfg["study"]["feasibility_config"])
    if a.step == "build":
        ev = pd.concat([build(cfg, fcfg, u) for u in cfg["universes"]], ignore_index=True)
        ev.to_csv(Path(cfg["study"]["results_dir"]) / "p4_evidence_eval.csv", index=False)
        print(ev.round(3).to_string(index=False))
    elif a.step == "intraday":
        for u in [a.market] if a.market else cfg["universes"]:
            run_intraday(cfg, fcfg, u, a.dry_run, a.lookback)
    elif a.step == "calibrate":
        for u in cfg["universes"]:
            calibrate(cfg, fcfg, u)
    elif a.step == "refit":
        for u in cfg["universes"]:
            refit(cfg, fcfg, u)
    elif a.step == "backfill":
        for u in cfg["universes"]:
            backfill(cfg, fcfg, u)
    else:
        res = [scan(cfg, fcfg, u) for u in cfg["universes"]]
        if a.notify or a.dry_run:
            new = pd.concat([r[0] for r in res], ignore_index=True)
            nws = pd.concat([r[1] for r in res], ignore_index=True)
            names = {k: v for r in res for k, v in r[2].items()}
            text = None
            if os.environ.get("RIPPLE_PORTFOLIO", "").strip():
                t, summary, totals = book_view(cfg, os.environ["RIPPLE_PORTFOLIO"])
                text = notify.portfolio_digest(t, summary, new, nws, names, totals)
                if text is None:
                    print("portfolio: nothing elevated and no new shocks")
                    return 0
            for line in notify.deliver(new, nws, names, dry_run=a.dry_run, text=text):
                print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
