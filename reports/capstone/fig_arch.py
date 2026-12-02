"""Architecture figures: block diagram, pipelines, data model, sequence, deployment."""

from drawing import (
    BEIGE,
    BLUE,
    GREY,
    INK,
    LIGHT,
    bottom,
    canvas,
    cluster,
    cylinder,
    edge,
    flow,
    left,
    node,
    record,
    right,
    save,
    sequence,
    top,
)


def block(path):
    fig, ax = canvas(12.6, 9.2)
    cluster(ax, 0.15, 6.0, 7.55, 9.05, "Offline research pipeline (Python 3.12, uv, make)")
    a = node(ax, 1.55, 8.0, 2.5, 0.75, "Prices (yfinance)\nS&P 500, Nifty 200")
    b = node(ax, 4.35, 8.0, 2.75, 0.75, "Company text, embeddings\n(all-mpnet-base-v2)")
    c = node(ax, 4.35, 6.65, 2.75, 0.75, "LLM labeller\n(Claude Haiku 5.5, JSON)", fill=BLUE)
    d = node(ax, 1.55, 6.65, 2.5, 0.75, "Studies and tests\n(event, volatility, Hawkes)")
    e = node(ax, 6.6, 7.33, 1.6, 0.75, "Frozen graph\nGRAPH.lock")
    edge(ax, bottom(b), top(c))
    edge(ax, right(c), (e[0], 7.15))
    edge(ax, left(c), right(d))
    edge(ax, bottom(a), top(d))

    cluster(ax, 7.85, 6.0, 12.45, 9.05, "Automation (GitHub Actions)")
    s = node(
        ax, 10.75, 8.15, 2.9, 0.62, "Daily scan (weekdays 22:30 UTC)\nshocks, alerts, risk, news"
    )
    g = node(ax, 10.75, 7.22, 2.9, 0.5, "Digest: Telegram / e-mail")
    m = node(ax, 10.75, 6.45, 2.9, 0.5, "Monthly refit (1st, 06:00 UTC)")
    edge(ax, bottom(s), top(g))

    st = cylinder(ax, 6.3, 4.85, 3.6, 0.95, "Committed files\ngraph/, app_data/, results/")
    edge(ax, bottom(d), (5.0, st[3] - 0.05))
    edge(ax, (6.6, e[1]), (6.6, st[3] - 0.02))
    edge(ax, left(m), (7.5, st[3] - 0.05))
    edge(ax, left(s), (7.9, st[3] - 0.03), label="commits", lx=0.15, ly=0.35)

    cluster(ax, 0.15, 0.2, 9.4, 3.95, "App (Streamlit 1.67, Streamlit Community Cloud)")
    p = node(
        ax,
        4.75,
        3.1,
        8.4,
        0.72,
        "Pages: My ripple risk, Stocks, News, Event ripple,\nToday's shocks, Ripple map, Scorecard, Evidence & method",
    )
    r1 = node(
        ax, 1.75, 1.75, 2.75, 0.75, "Risk figures\n(risk/forecast, bands, portfolio)", fill=BLUE
    )
    r2 = node(ax, 4.75, 1.75, 2.75, 0.75, "Events and charts\n(risk/propagation, ui/charts)")
    r3 = node(ax, 7.75, 1.75, 2.75, 0.75, "Live data adapters\n(live/quotes, news, filings)")
    node(ax, 4.75, 0.7, 4.2, 0.5, "Sign-in: Google OIDC, Zerodha / Upstox (read-only)")
    for r in (r1, r2, r3):
        edge(ax, (r[0] + 1.375, p[1]), top(r))
    edge(ax, (5.0, st[1]), (4.75, p[3]), label="reads", lx=0.12, ly=0.2)
    x = node(
        ax,
        11.0,
        1.75,
        2.75,
        1.25,
        "External sources\nYahoo Finance, Google\nNews RSS, SEC EDGAR,\nTradingView widget",
        fill=GREY,
    )
    edge(ax, right(r3), left(x), dashed=True, label="HTTPS", ly=0.14, lx=-0.25)
    edge(ax, (s[2], 8.0), (12.1, x[3]), dashed=True, rad=-0.05)
    save(fig, path)


def deployment(path):
    fig, ax = canvas(12.7, 4.6)
    u = node(ax, 0.75, 2.6, 1.2, 0.5, "Browser")
    cluster(ax, 1.75, 1.35, 6.6, 4.45, "Streamlit Community Cloud")
    a = node(
        ax, 4.15, 3.55, 3.9, 0.7, "app/ripple_app.py\n(app/requirements.txt, sys.path -> src/)"
    )
    sc = node(ax, 4.15, 2.15, 3.9, 0.62, "Secrets: [auth] OIDC client,\nRIPPLE_HOSTED, broker keys")
    edge(ax, right(u), (a[0], 3.45), label="HTTPS", ly=0.12, lx=-0.4)
    edge(
        ax,
        bottom(sc),
        (4.15, a[1]),
    )
    gh = cylinder(ax, 9.75, 3.55, 2.7, 0.9, "GitHub repository\n(main branch)", fill=BEIGE)
    edge(ax, (gh[0], 3.55), (a[2], 3.55), label="auto-deploy", ly=0.15, lx=-0.45)
    cluster(ax, 7.05, 0.15, 11.9, 2.75, "GitHub Actions")
    ci = node(ax, 9.0, 2.05, 3.5, 0.5, "CI: ruff + pytest on every push")
    sc2 = node(ax, 9.0, 1.4, 3.5, 0.5, "Daily scan / monthly refit / intraday")
    pg = node(ax, 9.0, 0.75, 3.5, 0.5, "Report: Quarto -> GitHub Pages")
    edge(ax, (11.0, sc2[3]), (11.0, gh[1] + 0.1), label="commit\napp_data/", lx=0.1)
    ext = node(
        ax,
        4.15,
        0.65,
        3.6,
        0.6,
        "Google OAuth, Yahoo, Google News,\nSEC EDGAR, Telegram / SMTP",
        fill=GREY,
    )
    edge(ax, (3.2, sc[1]), (3.2, ext[3]), dashed=True)
    edge(ax, (sc2[0], 1.4), (ext[2], 0.75), dashed=True)
    del ci, pg
    save(fig, path)


def data_types(path):
    fig, ax = canvas(12.4, 7.1)
    lk = record(
        ax,
        0.2,
        6.9,
        "Link (frozen graph row)",
        [
            "ticker_a, ticker_b",
            "relation: competitor | peer |",
            "  supply_chain | complementary |",
            "  substitute | unrelated",
            "direction, expected_sign",
            "confidence: low | medium | high",
            "reason (one line), model",
            "cosine, same_sector, source",
        ],
        w=2.6,
    )
    ev = record(
        ax,
        0.2,
        3.6,
        "Event (shock)",
        [
            "ticker, date",
            "AR, SAR = AR / residual sd",
            "|SAR| >= 3, not market-wide",
            "rarity: days per move this large",
        ],
        w=2.6,
    )
    hp = record(
        ax,
        3.6,
        6.9,
        "HawkesParams (hawkes.json)",
        [
            "channels: self, mkt, peer, competitor,",
            "  complementary, sup->cust, cust->sup",
            "c, a[k] (strength), b[k] (decay)",
            "platt_5d (5-day recalibration)",
            "fit window, market",
        ],
        w=2.95,
    )
    rk = record(
        ax,
        3.6,
        4.0,
        "RiskRow (risk_today.csv)",
        [
            "ticker, p_1d, p_1d_no_graph",
            "p_usual, multiple, graph_share",
            "p_5d (Platt-recalibrated)",
            "vol_pct (EWMA), vol_1y_pct, beta",
            "top drivers: neighbour, relation,",
            "  days ago",
        ],
        w=2.95,
    )
    hd = record(
        ax,
        7.4,
        6.9,
        "Holding (book)",
        [
            "ticker, value, market",
            "source: file | broker | sample",
            "status: in path | watch | normal",
            "typical week = q68 vol sqrt5",
            "bad week = q05 vol sqrt5",
        ],
        w=2.6,
    )
    al = record(
        ax,
        7.4,
        2.1,
        "Alert (alerts_{u}.csv)",
        [
            "date, src, peer, relation",
            "expected extra movement",
            "outcome after 5 days",
            "random unlinked control",
            "kind: simulated | live",
        ],
        w=2.6,
    )
    bd = record(
        ax,
        10.3,
        5.6,
        "Bands (bands.json)",
        ["q68, q05 per market", "book quantiles", "exposed-week factor (1.0)"],
        w=1.95,
    )
    edge(ax, right(lk), left(hp), label="layers W[r]", ly=0.12, lx=-0.45)
    edge(ax, bottom(lk), top(ev), label="links of the shocked firm", lx=0.08)
    edge(ax, bottom(hp), top(rk), label="forecast()", lx=0.08)
    edge(ax, right(rk), left(hd), label="joined on ticker", ly=0.13, lx=-0.5)
    edge(ax, (ev[2], ev[1] + 0.08), left(al), label="one per (shock, linked firm)", ly=0.0, lx=-1.0)
    edge(ax, left(bd), (hd[2], 6.1), dashed=True, label="money bands", ly=0.14, lx=-0.55)
    save(fig, path)


def data_files(path):
    fig, ax = canvas(12.4, 6.6)
    f = record(ax, 0.2, 6.4, "firms.csv", ["PK ticker", "name, sector, industry", "market"], w=2.2)
    g = record(
        ax,
        0.2,
        4.6,
        "llm_graph_{u}.csv",
        ["PK (ticker_a, ticker_b)", "relation, direction", "confidence, reason", "model"],
        w=2.2,
    )
    # noqa
    lock = record(
        ax,
        0.2,
        2.35,
        "GRAPH.lock",
        ["file -> SHA-256", "frozen_at, model", "prompt version"],
        w=2.2,
    )
    ar = record(
        ax,
        3.4,
        6.4,
        "ar.parquet",
        ["index date", "column per ticker", "abnormal return (float32)"],
        w=2.4,
    )
    rec = record(
        ax, 3.4, 4.75, "recent_moves.parquet", ["date, ticker", "ar, rarity (days)"], w=2.4
    )
    ev = record(ax, 3.4, 3.35, "events.csv", ["date, ticker", "AR %, every (days)"], w=2.4)
    hk = record(ax, 6.7, 6.4, "hawkes.json", ["channels", "c, a, b", "platt_5d"], w=2.2)
    rk = record(
        ax,
        6.7,
        4.8,
        "risk_today.csv",
        ["PK ticker", "p_1d, p_5d, multiple", "vol_pct, beta", "drivers"],
        w=2.2,
    )
    ch = record(
        ax, 6.7, 2.75, "chains_today.csv", ["src, date", "linked, reacted", "next-hop risk"], w=2.2
    )
    al = record(
        ax,
        9.9,
        6.4,
        "alerts_{u}.csv",
        ["date, src, peer", "expected, outcome", "control, kind"],
        w=2.3,
    )
    lh = record(
        ax, 9.9, 4.75, "link_history.parquet", ["src, peer, date", "excess |SAR| days 1-5"], w=2.3
    )
    pe = record(
        ax,
        9.9,
        3.35,
        "pair_evidence.csv",
        ["src, peer", "shrunk extra movement", "n shocks"],
        w=2.3,
    )
    edge(ax, right(f), (ar[0], 6.05), label="ticker", ly=0.12, lx=-0.35)
    edge(ax, bottom(f), top(g), label="ticker", lx=0.08)
    edge(ax, bottom(g), top(lock), label="hashed in", lx=0.08)
    edge(ax, bottom(ar), top(rec), label="extended by scan", lx=0.08)
    edge(ax, (g[2], g[1] + 0.25), (rk[0], rk[1] + 0.15), label="layers", ly=0.13, lx=-0.3)
    edge(ax, bottom(hk), top(rk), label="forecast", lx=0.08)
    edge(ax, right(ev), left(ch), label="recent shocks", ly=-0.2, lx=-0.45)
    edge(ax, bottom(al), top(lh), label="scored live alerts", lx=0.08)
    edge(ax, bottom(lh), top(pe), label="daily refit", lx=0.08)
    del hk
    save(fig, path)


def seq(path):
    sequence(
        path,
        ["Trader", "Streamlit page", "Monitor modules", "Committed files", "Yahoo / Google"],
        [
            ("Trader", "Streamlit page", "open Event ripple (stock, day)", False),
            (
                "Streamlit page",
                "Committed files",
                "load graph, ar.parquet, hawkes.json (cached)",
                False,
            ),
            ("Streamlit page", "Monitor modules", "propagation.event(stock, day, links)", False),
            ("Monitor modules", "Monitor modules", "status, extra movement, fade days", False),
            (
                "Monitor modules",
                "Yahoo / Google",
                "after last close: intraday board (delayed)",
                True,
            ),
            ("Yahoo / Google", "Monitor modules", "prices, change vs index", True),
            ("Monitor modules", "Streamlit page", "linked firms, exposure in money, path", False),
            ("Streamlit page", "Trader", "cards, path chart, linked-firm table", False),
        ],
    )


def pipelines(out):
    flow(
        out / "fig_research_flow.png",
        [
            ("Company\ndescriptions", "grey"),
            ("Embeddings,\ntop-10 + sector\ntop-5", "grey"),
            ("Name masking\n(Firm A / B)", "blue"),
            ("LLM label\n(JSON schema)", "blue"),
            ("Cache by pair\nand prompt hash", "grey"),
            ("Freeze + SHA-256\n(GRAPH.lock)", "blue"),
            ("Market model\nAR, SAR", "grey"),
            ("3σ shocks, not\nmarket-wide", "grey"),
            ("Pre-registered\ntests", "blue"),
            ("Walk-forward\nmodels", "blue"),
            ("Results CSVs\n(committed)", "beige"),
            ("Reports and\napp data", "beige"),
        ],
    )
    flow(
        out / "fig_scan_flow.png",
        [
            ("Download\nprices (800\ndays)", "grey"),
            ("Score alerts\nwhose 5 days\npassed", "grey"),
            ("Refit per-link\nevidence", "blue"),
            ("Detect new\nshocks", "blue"),
            ("Alerts with\nrandom\ncontrols", "blue"),
            ("Hawkes risk\nfor tomorrow", "blue"),
            ("Money bands\n(EWMA x FHS)", "grey"),
            ("Headlines\n(Yahoo, Google\nNews)", "grey"),
            ("Digest to\nTelegram /\ne-mail", "beige"),
            ("Commit\napp_data/", "beige"),
        ],
        per_row=5,
        box=(2.05, 1.15),
        gap=0.45,
    )


def module_flows(out):
    flow(
        out / "fig_m1_flow.png",
        [
            ("Constituents\n(NSE CSV,\nWikipedia)", "grey"),
            ("Prices, data\ngate G1", "grey"),
            ("Descriptions,\nembeddings", "blue"),
            ("Candidate\npairs", "blue"),
            ("Masked\nprompts", "blue"),
            ("LLM labels,\nbudget cap", "blue"),
            ("Frozen graph,\nGRAPH.lock", "beige"),
        ],
    )
    flow(
        out / "fig_m2_flow.png",
        [
            ("Market model\n(rolling OLS)", "grey"),
            ("Clean 3σ\nevents", "grey"),
            ("Baseline and\nplacebo graphs", "blue"),
            ("Balanced hit\nrate, CAR", "blue"),
            ("Volatility\nspillover", "blue"),
            ("Chain\nreactions", "blue"),
            ("Results and\nfigures", "beige"),
        ],
    )
    flow(
        out / "fig_m3_flow.png",
        [
            ("|SAR| >= 2\nevents", "grey"),
            ("Typed layers\nW[r]", "grey"),
            ("Hawkes fit\n(L-BFGS)", "blue"),
            ("Platt 5-day\nrecalibration", "blue"),
            ("EWMA x FHS\nmoney bands", "blue"),
            ("Acceptance\ntests T1-T8", "blue"),
            ("hawkes.json,\nbands.json", "beige"),
        ],
    )
    flow(
        out / "fig_m4_flow.png",
        [
            ("Sign-in or\nsample book", "grey"),
            ("Resolve\nholdings", "grey"),
            ("Risk, status,\nmoney figures", "blue"),
            ("Pages and\ncharts", "blue"),
            ("Live quotes,\nnews, filings", "blue"),
            ("Daily scan\nand digest", "blue"),
            ("Hosted app\n(Cloud)", "beige"),
        ],
    )


def make(out):
    block(out / "fig_block.png")
    deployment(out / "fig_deploy.png")
    data_types(out / "fig_types.png")
    data_files(out / "fig_files.png")
    seq(out / "fig_sequence.png")
    pipelines(out)
    module_flows(out)


__all__ = ["make", "INK", "LIGHT"]
