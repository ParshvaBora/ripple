"""Use-case and activity diagrams for the four modules (reference style, sans-serif)."""

from drawing import (
    a_edge,
    a_poly,
    act,
    actor,
    bar,
    boundary,
    canvas,
    diamond,
    finish,
    lanes,
    note,
    save,
    start,
    uc_edge,
    uc_legend,
    uc_point,
    usecase,
)

MODULES = {
    1: "Data and LLM Company-Linkage Graph",
    2: "Event Study and Statistical Testing",
    3: "Risk Models and Validation",
    4: "Exposure Monitor App and Deployment",
}


def _usecase_diagram(
    path,
    title,
    left_actors,
    right_actors,
    main,
    includes,
    extends=(),
    assoc_right=(),
    h=6.2,
    w=11.4,
    legend_left=False,
):
    """main: list of (key, text, x, y); includes / extends: (from_key, to_key, text, x, y)."""
    fig, ax = canvas(w, h, serif=False)
    boundary(ax, 1.55, 0.25, w - 1.55, h - 0.15, title)
    uc = {}
    for key, text, x, y in main:
        uc[key] = usecase(ax, x, y, text, w=1.85, h=0.6)
    for frm, key, text, x, y in includes:
        uc[key] = usecase(ax, x, y, text, w=1.75, h=0.48, size=8)
        uc_edge(ax, uc_point(uc[frm], (x, y)), uc_point(uc[key], uc[frm][:2]), "include")
    for frm, key, text, x, y in extends:
        uc[key] = usecase(ax, x, y, text, w=1.75, h=0.48, size=8)
        uc_edge(ax, uc_point(uc[key], uc[frm][:2]), uc_point(uc[frm], (x, y)), "extend")
    for name, y, keys in left_actors:
        actor(ax, 0.75, y, name)
        for k in keys:
            uc_edge(ax, (0.95, y + 0.2), uc_point(uc[k], (0.95, y + 0.2)))
    for name, y, keys in right_actors:
        actor(ax, w - 0.75, y, name)
        for k in keys:
            uc_edge(ax, (w - 0.95, y + 0.2), uc_point(uc[k], (w - 0.95, y + 0.2)))
    uc_legend(ax, 1.7 if legend_left else w - 3.7, 1.42 if extends else 1.25, extend=bool(extends))
    del assoc_right
    save(fig, path)


def usecases(out):
    _usecase_diagram(
        out / "fig_uc_m1.png",
        "Ripple - " + MODULES[1] + " (Module 1)",
        [("Researcher", 3.4, ["universe", "label", "freeze"])],
        [("Yahoo Finance", 4.55, ["desc"]), ("LLM API\n(Claude Haiku 5.5)", 2.6, ["llm"])],
        [
            ("universe", "Build Universe\nand Prices", 3.55, 5.0),
            ("label", "Label Candidate\nPairs", 3.55, 3.35),
            ("freeze", "Freeze Graph", 3.55, 1.3),
        ],
        [
            ("universe", "g1", "Apply Data\nGate G1", 6.4, 5.45),
            ("universe", "desc", "Fetch Company\nDescriptions", 6.4, 4.8),
            ("label", "short", "Shortlist Pairs\n(embeddings)", 6.4, 4.1),
            ("label", "mask", "Mask Firm\nNames", 6.4, 3.45),
            ("label", "llm", "Call LLM\n(JSON schema)", 6.4, 2.8),
            ("label", "budget", "Check Budget\nCap", 6.4, 2.15),
            ("freeze", "lock", "Hash Files\n(GRAPH.lock)", 6.4, 1.3),
        ],
    )
    _usecase_diagram(
        out / "fig_uc_m2.png",
        "Ripple - " + MODULES[2] + " (Module 2)",
        [("Researcher", 3.3, ["events", "vol", "chains", "direction"])],
        [("Results /\nReports", 3.75, ["perm"]), ("Module 1\n(frozen graph)", 2.0, ["base"])],
        [
            ("events", "Detect Clean\nShocks", 3.55, 5.0),
            ("vol", "Test Volatility\nSpillover", 3.55, 3.9),
            ("chains", "Test Chain\nReactions", 3.55, 2.85),
            ("direction", "Test Direction\nvs Baselines", 3.55, 1.6),
        ],
        [
            ("events", "mm", "Estimate Market\nModel", 6.4, 5.35),
            ("vol", "perm", "Permutation\np-value (x200)", 6.4, 3.9),
            ("direction", "base", "Build Baseline and\nPlacebo Graphs", 6.4, 2.2),
            ("direction", "hit", "Balanced Hit Rate,\nClustered SE", 6.4, 1.45),
        ],
        extends=[("direction", "cut", "Post-cutoff\nSplit", 6.4, 0.72)],
        h=6.0,
    )
    _usecase_diagram(
        out / "fig_uc_m3.png",
        "Ripple - " + MODULES[3] + " (Module 3)",
        [("Module 2\n(events, SAR)", 3.4, ["hawkes", "bands"])],
        [
            ("Exposure\nMonitor (Module 4)", 4.6, ["platt", "ewma"]),
            ("Researcher", 1.9, ["kupiec", "challenge"]),
        ],
        [
            ("hawkes", "Forecast Chance\nof a Big Move", 3.55, 5.05),
            ("bands", "Size Money\nat Risk", 3.55, 3.85),
            ("tests", "Run Acceptance\nTests", 3.55, 2.7),
            ("challenge", "Compare ML\nChallengers", 3.55, 1.45),
        ],
        [
            ("hawkes", "fit", "Fit Typed Graph\nHawkes (L-BFGS)", 6.4, 5.4),
            ("hawkes", "platt", "Recalibrate 5-day\n(Platt)", 6.4, 4.65),
            ("bands", "ewma", "EWMA x FHS\nQuantiles", 6.4, 3.85),
            ("tests", "kupiec", "Calibration and\nKupiec Checks", 6.4, 2.95),
        ],
        extends=[("hawkes", "refit", "Monthly Refit", 3.55, 6.05)],
        h=6.75,
    )
    _usecase_diagram(
        out / "fig_uc_m4.png",
        "Ripple - " + MODULES[4] + " (Module 4)",
        [("Trader\n(End User)", 3.5, ["signin", "risk", "event", "watch"])],
        [
            ("Google / Broker\n(OAuth)", 5.0, ["google", "csv"]),
            ("Yahoo, Google News,\nSEC EDGAR", 2.3, ["quotes"]),
            ("GitHub Actions\n(scheduler)", 0.75, ["digest"]),
        ],
        [
            ("signin", "Load Holdings\n/ Sign In", 3.55, 5.15),
            ("risk", "View Ripple\nRisk", 3.55, 4.1),
            ("event", "Explore Event\nRipple", 3.55, 3.05),
            ("watch", "Watch Stocks\nand News", 3.55, 2.0),
            ("digest", "Send Daily\nDigest", 6.4, 0.85),
        ],
        [
            ("signin", "google", "Google Sign-in\n(OIDC)", 6.4, 5.5),
            ("signin", "csv", "Upload CSV /\nBroker Import", 6.4, 4.8),
            ("risk", "money", "Money Figures\n(bands)", 6.4, 4.05),
            ("event", "status", "Linked Firms'\nStatus", 6.4, 3.25),
            ("watch", "addrm", "Add / Remove\nStocks", 6.4, 2.4),
            ("watch", "quotes", "Live Quotes\nand Headlines", 6.4, 1.65),
        ],
        extends=[("signin", "demo", "Sample Book", 3.55, 6.1)],
        h=6.95,
        legend_left=True,
    )


def _activity_m1(path):
    fig, ax = canvas(10.4, 6.4, serif=False)
    c = lanes(
        ax,
        0.2,
        10.2,
        0.2,
        5.75,
        ["RESEARCHER", "GRAPH BUILDER MODULE", "LLM API (CLAUDE HAIKU 5.5)"],
        [1.0, 1.9, 1.1],
        "UML Activity Diagram: Module 1 - Data and LLM Company-Linkage Graph",
        "For Capstone Project: Ripple - Shock Propagation through an LLM-Built Company Graph",
    )
    start(ax, c[0], 5.2)
    s1 = act(ax, c[0], 4.7, "Run make graph")
    a_edge(ax, (c[0], 5.11), (c[0], s1[3]))
    b1 = act(ax, c[1], 4.7, "Load company\ndescriptions")
    a_edge(ax, (s1[2], 4.7), (b1[0], 4.7))
    b2 = act(ax, c[1], 4.1, "Embed and shortlist\n(top-10 + sector top-5)", w=1.75)
    a_edge(ax, (c[1], b1[1]), (c[1], b2[3]))
    d = diamond(ax, c[1], 3.4, "Worst-case cost\n<= cap?", w=1.3, h=0.55)
    a_edge(ax, (c[1], b2[1]), (c[1], d[3]))
    stop = act(ax, c[0], 3.4, "Refuse run,\nraise cap or stop")
    a_edge(ax, (d[0], 3.4), (stop[2], 3.4), "no")
    finish(ax, c[0], 2.75)
    a_edge(ax, (c[0], stop[1]), (c[0], 2.86))
    b3 = act(ax, c[1], 2.65, "Mask names, build\nprompts (Firm A / B)", w=1.75)
    a_edge(ax, (c[1], d[1]), (c[1], b3[3]), "yes")
    l1 = act(
        ax,
        c[2],
        2.65,
        "Label pair as JSON:\nrelation, direction,\nconfidence, reason",
        w=1.6,
        h=0.55,
    )
    a_edge(ax, (b3[2], 2.65), (l1[0], 2.65))
    b4 = act(ax, c[1], 1.85, "Cache by pair and\nprompt-version hash", w=1.75)
    a_poly(ax, [(c[2], l1[1]), (c[2], 1.85), (b4[2], 1.85)])
    bar(ax, c[1] - 1.1, c[1] + 1.1, 1.38)
    a_edge(ax, (c[1], b4[1]), (c[1], 1.42))
    b5 = act(ax, c[1] - 0.6, 0.9, "Build graph\n(all candidates)", w=1.15)
    b6 = act(ax, c[1] + 0.65, 0.9, "Write GRAPH.lock\n(SHA-256)", w=1.15)
    a_edge(ax, (b5[0] + 0.57, 1.34), (b5[0] + 0.57, b5[3]))
    a_edge(ax, (b6[0] + 0.57, 1.34), (b6[0] + 0.57, b6[3]))
    note(
        ax,
        c[2] - 0.8,
        1.55,
        "Frozen graph",
        [
            "relation type",
            "direction, sign",
            "confidence",
            "one-line reason",
            "hash before any",
            "return test",
        ],
    )
    finish(ax, c[1] + 1.55, 0.9)
    a_edge(ax, (b6[2], 0.9), (c[1] + 1.44, 0.9))
    save(fig, path)


def _activity_generic(path, module, lanes_spec, steps, notes=None):
    """Simple vertical activity: steps = [(lane_index, text)], arrows follow order."""
    fig, ax = canvas(10.4, 6.4, serif=False)
    c = lanes(
        ax,
        0.2,
        10.2,
        0.2,
        5.75,
        [n for n, _ in lanes_spec],
        [w for _, w in lanes_spec],
        f"UML Activity Diagram: Module {module} - {MODULES[module]}",
        "For Capstone Project: Ripple - Shock Propagation through an LLM-Built Company Graph",
    )
    start(ax, c[steps[0][0]], 5.25)
    y, prev, prev_lane = 4.8, None, None
    dy = 4.0 / (len(steps) - 1)
    for k, (lane, text, kind) in enumerate(steps):
        x = c[lane]
        if kind == "decision":
            b = diamond(ax, x, y, text, w=1.35, h=0.5)
        else:
            b = act(ax, x, y, text, w=1.75, h=0.38)
        if prev is None:
            a_edge(ax, (x, 5.16), (x, b[3]))
        elif prev_lane == lane:
            a_edge(ax, (x, prev[1]), (x, b[3]), "yes" if steps[k - 1][2] == "decision" else None)
        else:
            px = (prev[0] + prev[2]) / 2
            a_poly(ax, [(px, prev[1]), (px, y), (b[0] if x > px else b[2], y)])
        prev, prev_lane = b, lane
        y -= dy
    finish(ax, c[prev_lane], prev[1] - 0.33)
    a_edge(ax, (c[prev_lane], prev[1]), (c[prev_lane], prev[1] - 0.22))
    if notes:
        for lane, yy, title, lines in notes:
            note(ax, c[lane] - 0.78, yy, title, lines)
    save(fig, path)


def activities(out):
    _activity_m1(out / "fig_act_m1.png")
    _activity_generic(
        out / "fig_act_m2.png",
        2,
        [
            ("MODULE 1 (FROZEN GRAPH)", 1.0),
            ("EVENT STUDY MODULE", 1.9),
            ("RESULTS (COMMITTED CSV)", 1.1),
        ],
        [
            (0, "Verify GRAPH.lock", "a"),
            (1, "Rolling market model:\nAR, SAR (t-250..t-30)", "a"),
            (1, "3σ shocks, drop market-\nwide days, 20-day gap", "a"),
            (1, "Build baseline and\nplacebo graphs (x200)", "a"),
            (1, "Pre-registered test\nwritten first?", "decision"),
            (1, "Balanced hit rate, excess\n|SAR|, date-clustered SE", "a"),
            (2, "results.csv, vol_*.csv,\nchains_*.csv, figures", "a"),
        ],
        notes=[
            (
                2,
                4.4,
                "Primary settings",
                ["S&P 500, CAR[1,5]", "3σ shocks", "clustered by date", "one-sided α = 0.05"],
            )
        ],
    )
    _activity_generic(
        out / "fig_act_m3.png",
        3,
        [("EVENT DATA (MODULE 2)", 1.0), ("RISK MODEL MODULE", 1.9), ("APP DATA (MODULE 4)", 1.1)],
        [
            (0, "|SAR| >= 2 events,\nlayer matrices W[r]", "a"),
            (1, "Fit Hawkes on years < Y\n(L-BFGS, Bernoulli)", "a"),
            (1, "Score year Y out of\nsample (2019-2026)", "a"),
            (1, "Platt 5-day, EWMA x FHS\nmoney quantiles", "a"),
            (1, "Acceptance tests\npass?", "decision"),
            (1, "Refit on all data\n(monthly, expanding)", "a"),
            (2, "hawkes.json,\nbands.json, risk_today", "a"),
        ],
        notes=[
            (
                2,
                4.4,
                "Tests",
                [
                    "T1 calibration, AUC",
                    "T2 5-day (Platt)",
                    "T3' / T6 Kupiec",
                    "T7 exposed weeks",
                    "T8 news relevance",
                ],
            )
        ],
    )
    _activity_generic(
        out / "fig_act_m4.png",
        4,
        [("TRADER", 1.0), ("STREAMLIT APP", 1.9), ("DATA FILES / LIVE SOURCES", 1.1)],
        [
            (0, "Sign in with Google,\nbroker, CSV or sample", "a"),
            (1, "Resolve holdings to\ntickers and markets", "a"),
            (2, "Read risk_today, bands,\ngraph (cached)", "a"),
            (1, "Status, chance, typical\nand bad week in money", "a"),
            (1, "Linked shock or\nmove >= 2x normal?", "decision"),
            (1, "Event ripple: linked\nfirms, fade, exposure", "a"),
            (0, "Read, watch, act\n(no advice given)", "a"),
        ],
        notes=[
            (
                2,
                2.9,
                "Live sources",
                [
                    "Yahoo quotes (~15 min)",
                    "Google News RSS",
                    "SEC EDGAR filings",
                    "TradingView widget",
                ],
            )
        ],
    )


def make(out):
    usecases(out)
    activities(out)
