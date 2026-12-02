"""Part A chapters 7-12, back matter and Part B of the capstone report."""

from content_a import FIG, MODULES, SHOT, TEAM, n, pc
from docx.shared import Inches


def _pt(F, u, t, col):
    return F["pt"].loc[(u, t), col]


def chapter7(R, F):
    g, ev = F["graph"], F["events3"]
    R.chapter_title("Implementation")
    R.h2("Methodology and Repository Structure")
    R.para(
        f"The system is a Python package (src/ripple, {F['py_files']} Python files, {n(F['loc_src'])} lines) plus "
        f"a Streamlit app ({n(F['loc_app'])} lines of Python and {F['loc_css']} lines of CSS) and "
        f"{F['test_files']} test files. Dependencies are pinned with uv; every step is a make target."
    )
    R.table(
        "Repository structure",
        ["Folder", "Contents"],
        [
            ["configs/", "Study settings (feasibility.yaml, prototype.yaml)"],
            ["docs/", "Project brief, specs, decision log with every pre-registration"],
            [
                "src/ripple/",
                "Packages by stage: data, events.py, graph, studies, models, risk, live, pipeline, ui (docs/CODE_GUIDE.md)",
            ],
            ["graph/", "Company texts, candidates, LLM labels, frozen graphs, GRAPH.lock"],
            ["app_data/", "Inputs of the app, updated by the daily scan"],
            ["results/", "Committed result tables and figures"],
            ["app/", "Streamlit app, theme CSS, app-only requirements"],
            ["tests/", "Offline tests with small fixtures (no network)"],
            ["reports/", "Quarto research reports; this report's generator (reports/capstone)"],
        ],
        [1.6, 4.8],
    )
    R.h2("Data Set")
    cov = F["cov"]
    R.para(
        f"Constituents come from the NSE CSV (Nifty 200) and the Wikipedia S&P 500 table. Of "
        f"{n(cov.at['sp500', 'n_constituents'])} S&P 500 and {n(cov.at['nifty200', 'n_constituents'])} Nifty 200 "
        f"members, {n(cov.at['sp500', 'n_passing_g1'])} and {n(cov.at['nifty200', 'n_passing_g1'])} have at "
        f"least five years of history with under 5% missing days (gate G1). Daily adjusted prices from yfinance "
        f"(median {cov.at['sp500', 'median_years']:.0f} years per stock) give "
        f"{n(ev.at['sp500', 'clean_with_peers'])} clean 3σ shocks with linked firms in the S&P 500 and "
        f"{n(ev.at['nifty200', 'clean_with_peers'])} in the Nifty 200. Company descriptions come from yfinance "
        f"({g['sp500']['firms']} S&P 500, {g['nifty200']['firms']} Nifty 200 and {g['niftyext']['firms']} Indian "
        "mid/small-cap firms)."
    )
    R.table(
        "The frozen LLM graph",
        ["", "S&P 500", "Nifty 200", "Indian mid/small caps"],
        [
            [
                "Candidate pairs labelled",
                *[n(g[u]["candidates"]) for u in ("sp500", "nifty200", "niftyext")],
            ],
            [
                "Linked (not 'unrelated')",
                *[n(g[u]["linked"]) for u in ("sp500", "nifty200", "niftyext")],
            ],
            *[
                [
                    f"  {rel.replace('_', ' ')}",
                    *[n(g[u]["relations"].get(rel, 0)) for u in ("sp500", "nifty200", "niftyext")],
                ]
                for rel in ("peer", "competitor", "supply_chain", "complementary", "substitute")
            ],
            [
                "High-confidence labels",
                *[n(g[u]["confidence"].get("high", 0)) for u in ("sp500", "nifty200", "niftyext")],
            ],
        ],
        [2.4, 1.3, 1.3, 1.6],
    )
    R.h2("Algorithm 1: Market Model and Shock Detection")
    R.para(
        "For each stock i and day t, a rolling ordinary-least-squares regression of the stock's daily return on "
        "the index return over days t-250 to t-30 (at least 200 observations) gives α and β. The abnormal return "
        "is AR = r - (α + β r_m) and the standardised abnormal return is SAR = AR / σ, where σ is the residual "
        "standard deviation of the same window. A shock is a day with |SAR| ≥ 3 that is not market-wide "
        "(|index return| > 2σ, or more than 10% of the universe at |SAR| ≥ 2), with at least 20 trading days "
        "since the stock's previous kept shock."
    )
    R.h2("Algorithm 2: LLM Graph Builder")
    R.bullets(
        [
            "Embed each description with all-mpnet-base-v2 (768 dimensions); take each firm's 10 most similar firms "
            "plus its 5 most similar same-sector firms; symmetrise; drop share classes of the same firm (cosine ≥ 0.999).",
            "Mask both firms' names and tickers ('Firm A', 'Firm B') and send one prompt per pair.",
            "The LLM returns JSON validated against a schema: relation, direction, expected sign, confidence, reason.",
            "Cache each answer by pair and prompt-version hash; refuse to start if the worst-case cost exceeds the cap.",
            "Write the graph and the SHA-256 hash of every input and output file to GRAPH.lock; tests fail if any "
            "hashed file changes.",
        ]
    )
    R.h2("Algorithm 3: Sign-Balanced Hit Rate")
    R.para(
        "For each (shock, linked firm) pair the predicted sign is the shock's sign (or the opposite for the few "
        "links the LLM marked negative). A hit is a linked firm whose CAR over days 1-5 has the predicted sign. "
        "Because abnormal returns are skewed and most Indian shocks are positive, the statistic is the average of "
        "the hit rates for up-shocks and down-shocks, which is exactly 0.5 under no effect. Its standard error is "
        "clustered by event date from each pair's linearised influence."
    )
    R.h2("Algorithm 4: Typed Graph Hawkes Model")
    R.para(
        "A firm has an event on day t if |SAR| ≥ 2. Its intensity uses only earlier days: λ_i(t) = c·μ_i + "
        "a_self·S_i(t) + a_mkt·M(t) + Σ_r a_r·E_r,i(t), where S is the firm's own past events, M the share of all "
        "firms with an event, and E_r the confidence-weighted events of its neighbours in relation layer r (peer, "
        "competitor, complementary, supplier-to-customer, customer-to-supplier). Each term is a geometrically "
        "decaying sum with its own decay b; P(event) = 1 - exp(-λ). Parameters are fitted by maximum Bernoulli "
        "likelihood with L-BFGS and an exact gradient (tested against a numerical one)."
    )
    R.h2("Algorithm 5: Money Bands and the Five-Day Chance")
    R.para(
        "Volatility is the RiskMetrics EWMA (λ = 0.94) of the position's daily returns [14]. The typical week is "
        "± q68 · vol · √5 and the bad week (1 in 20) is q05 · vol · √5, where q68 and q05 are empirical quantiles of "
        "standardised five-day returns pooled over the training years (filtered historical simulation). For a "
        "book, the same is applied to the book's own daily return, so correlation between holdings is included. "
        "The five-day chance of a big move projects the Hawkes model forward with mean-field expected events and "
        "is recalibrated with Platt scaling [18] fitted on training years."
    )
    R.h2("Algorithm 6: Per-Link Evidence (Learning Loop)")
    R.para(
        "Each directed link's average excess movement after past shocks is shrunk toward its relation type's "
        "average (empirical Bayes, normal-normal, method of moments). The daily scan scores every alert five "
        "trading days later against a random unlinked control on the same days, and adds scored live alerts to "
        "the link's history, so links with more evidence rely more on their own record."
    )
    R.h2("Frontend Implementation")
    R.para(
        f"The app is a single Streamlit script with a custom theme (white rounded cards on warm grey, lime and "
        "deep-green accents, black sidebar). Charts are Altair with one shared palette (checked for colour-blind "
        "safety); the ripple map uses pyvis; the professional chart is TradingView's free widget. Pages refresh "
        f"live parts every 60 seconds as Streamlit fragments. {R.next_figure()} onward show the main pages, "
        "captured from the running app with the built-in sample book (no real holdings)."
    )
    for f, c in [
        (
            "stocks",
            "Stocks page: chart with normal-day band and big-move lines, watchlist on the right",
        ),
        ("event", "Event ripple: a shock, its linked firms, status and exposure"),
        ("news", "News: live headlines for holdings and their links"),
        ("shocks", "Today's shocks: rare moves and which holdings they touch"),
        ("map", "Ripple map: every LLM link of a company, coloured by relation"),
        ("score", "Scorecard: alerts versus random controls, calibration, money-figure checks"),
        ("method", "Evidence and method page"),
    ]:
        R.figure(SHOT / f"{f}.png", c, 6.0)
    R.h2("Error Handling")
    R.bullets(
        [
            "Network calls (Yahoo, Google News, SEC, brokers) are wrapped; a failure shows a message and the rest of "
            "the page keeps working.",
            "Empty data (no upcoming results, no headlines, a market holiday) produces an explanatory caption, not an "
            "exception; a regression test covers the empty results radar.",
            "Headlines are escaped before rendering so that '$' signs or brackets cannot break links.",
            "The LLM labeller records refusals and schema failures instead of stopping the batch.",
        ]
    )
    R.h2("Implementation Status")
    R.table(
        "Status of the main parts",
        ["Part", "Status"],
        [
            ["Frozen graph (three universes)", "Complete, hashed in GRAPH.lock"],
            ["Feasibility study and report", "Complete, published on GitHub Pages"],
            ["Pre-registered studies (eight)", "Complete, results committed"],
            ["Risk models and acceptance tests", "Complete; failing figures withdrawn"],
            ["Streamlit app (eight pages)", "Complete, hosted on Streamlit Community Cloud"],
            ["Daily scan, digest, monthly refit", "Running on GitHub Actions"],
            ["Google sign-in", "Implemented; OAuth client created, secret to be added to the host"],
            ["Restatement-risk model", "Feasibility count only (not started)"],
        ],
        [3.0, 3.4],
    )


def chapter8(R, F):
    ft, pt = F["ftime"], F["ptime"]
    big = ft[(ft["days"] == 750)].iloc[-1]
    R.chapter_title("Performance Evaluation and Testing")
    R.h2("Time Complexity")
    R.para(
        "Let N be the number of firms, T the number of days, L the number of relation layers (five) and E the "
        "number of links (each firm has about nine). Market-model estimation is O(N·T) with rolling sums. The "
        "Hawkes forecast computes, for each layer, neighbour events (a sparse product, O(T·E)) and a decaying sum "
        "(O(N·T)), so one forecast is O(L·T·(N + E)); with E proportional to N it is linear in both N and T. A "
        "full fit multiplies this by the number of L-BFGS iterations. The direction and volatility tests are "
        "linear in the number of (shock, linked firm) pairs, and the placebo is 200 such passes."
    )
    R.para(
        f"{R.next_figure()} confirms the linear growth on the frozen S&P 500 graph: with T = 750 days the forecast "
        f"takes {1000 * big['seconds']:.0f} ms for {int(big['firms'])} firms, and time grows in proportion to both "
        "N and T (best of three runs on the M2 laptop)."
    )
    R.figure(FIG / "fig_timing.png", "Measured run time of the ripple-risk forecast", 6.0)
    R.h2("Testing Types and Tools")
    R.table(
        "Types of testing used",
        ["Type", "Tool", "What it checks"],
        [
            [
                "Unit tests",
                f"pytest {F['pytest']}",
                "Each statistic and model on small fixtures with known answers",
            ],
            [
                "No-look-ahead tests",
                "pytest",
                "Walk-forward splits and features never use the test year or later",
            ],
            ["Integrity tests", "pytest", "GRAPH.lock detects any change to the frozen graph"],
            [
                "Statistical acceptance tests",
                "make evaluate",
                "Calibration, Kupiec / Christoffersen backtests (T1-T8)",
            ],
            [
                "App render tests",
                "Streamlit AppTest",
                "Every page renders with no exception; render time",
            ],
            [
                "Browser checks",
                "Chrome (headless and manual)",
                "Layout, links, sign-in flow, phone width",
            ],
            ["Static checks", "ruff", "Lint and formatting on every push (CI)"],
        ],
        [1.6, 1.5, 3.3],
    )
    R.h2("Automated Test Results")
    R.para(
        f"The full suite has {F['tests_total']} tests in {F['test_files']} files. On the final run "
        f"(Python {F['python']}) {F['tests_passed']} passed, {F['tests_failed']} failed and "
        f"{F['tests_skipped']} were skipped, in {F['tests_seconds']:.1f} seconds. {R.next_figure()} shows the "
        "terminal output and the figure after it the number of tests per module."
    )
    R.figure(FIG / "fig_terminal.png", "Terminal output of the final test run", 6.0)
    R.figure(FIG / "fig_tests.png", "Number of tests per test module", 5.6)
    R.h2("Test Plan and Observed Results")
    per = F["tests_per_file"]
    status = "Pass" if F["tests_failed"] == 0 else "See run"
    plan = [
        (
            "Market model recovers β and AR",
            "Simulated returns with known β",
            "Estimates match",
            "test_studies",
            "test_market_model_recovers_beta_and_ar",
        ),
        (
            "Event filters",
            "Shocks on market-wide days, close repeats",
            "Dropped",
            "test_studies",
            "test_detect_events_filters",
        ),
        (
            "Planted effect recovered",
            "Effect added to linked firms",
            "Detected; size correct at zero",
            "test_studies",
            "test_planted_effect_is_recovered_and_zero_effect_has_correct_size",
        ),
        (
            "Balanced hit rate is unbiased",
            "Skewed CARs, one-sided shocks",
            "0.5 under no effect",
            "test_studies",
            "test_balanced_hit_rate_removes_skew_and_sign_imbalance_bias",
        ),
        (
            "Clustered SE",
            "Pairs sharing dates",
            "Larger than i.i.d. SE",
            "test_studies",
            "test_clustered_se_is_larger_when_pairs_share_dates",
        ),
        (
            "Names masked in prompts",
            "Description naming both firms",
            "No name or ticker left",
            "test_graph",
            "test_prompt_is_anonymised",
        ),
        (
            "Label schema",
            "Malformed LLM output",
            "Rejected",
            "test_graph",
            "test_parse_label_validates_schema",
        ),
        (
            "Budget cap",
            "Prompts above the cap",
            "Refused before any call",
            "test_graph",
            "test_budget_cap_refuses_before_any_call",
        ),
        (
            "Freeze lock",
            "Edit a frozen file",
            "Change detected",
            "test_graph",
            "test_freeze_lock_detects_changes",
        ),
        (
            "Placebo keeps degrees",
            "Shuffled graph",
            "Same links per firm",
            "test_study",
            "test_shuffle_keeps_degrees_and_embedding_graph_drops_same_firm",
        ),
        (
            "Co-movement graph has no look-ahead",
            "Pair correlations by year",
            "Uses previous year only",
            "test_study",
            "test_comove_graph_uses_only_the_previous_year",
        ),
        (
            "Hawkes gradient",
            "Random parameters",
            "Exact = numerical",
            "test_hawkes",
            "test_exact_gradient_matches_numerical",
        ),
        (
            "Hawkes recovers excitation",
            "Simulated graph process",
            "Beats no-graph model",
            "test_hawkes",
            "test_fit_recovers_graph_excitation_and_beats_no_graph",
        ),
        (
            "Walk-forward split",
            "Yearly folds",
            "Never sees test year",
            "test_model",
            "test_walk_forward_never_sees_the_test_year_or_later",
        ),
        (
            "Challenger features",
            "Feature matrix",
            "Only past days",
            "test_challengers",
            "test_features_use_only_past_days",
        ),
        (
            "Kupiec / Christoffersen",
            "Known exceedance series",
            "Correct statistics",
            "test_product_tests",
            "test_kupiec_and_christoffersen",
        ),
        (
            "Money bands",
            "Known distribution",
            "Nominal coverage",
            "test_product_tests",
            "test_money_bands_cover_a_known_distribution",
        ),
        (
            "Portfolio status",
            "Book with a shocked link",
            "In path; trim only direct links",
            "test_product",
            "test_portfolio_resolves_tickers_flags_path_and_trims_only_direct_links",
        ),
        (
            "News relevance filter",
            "Homonyms, holdings filler",
            "Dropped",
            "test_trader_gaps",
            "test_news_drops_homonyms_and_holdings_filler",
        ),
        (
            "Empty results radar",
            "No upcoming dates",
            "No crash",
            "test_frontend",
            "test_results_radar_handles_no_upcoming_dates",
        ),
    ]
    rows = []
    for k, (d, i, o, f, t) in enumerate(plan, start=1):
        assert t in per[f], t  # every row is a real test in the run
        rows.append([f"TC{k:02d}", d, i, o, status])
    R.table(
        "Test plan with desired and observed outputs",
        ["No.", "Description", "Input", "Desired output", "Result"],
        rows,
        [0.55, 1.9, 1.75, 1.6, 0.6],
        size=9,
    )
    R.h2("App Render Performance")
    R.para(
        f"Every page was rendered headless with the sample book (Streamlit AppTest); "
        f"{int((pt['exceptions'] == 0).sum())} of {len(pt)} pages rendered with no exception "
        f"({R.next_figure()}). The Stocks and News pages are slowest on first load because they fetch live "
        "quotes and headlines; results are then cached (60 seconds for quotes, 15 minutes for news)."
    )
    R.figure(FIG / "fig_pages.png", "Headless render time per app page", 5.6)
    R.h2("What the Tests Do Not Cover")
    R.bullets(
        [
            "Live external services are not called in the offline suite (fixtures stand in for them).",
            "The Google sign-in round trip needs the OAuth client secret on the host and was not run end to end.",
            "Statistical results depend on the data window; they are reproducible from the cache, not from a fixture.",
        ]
    )
    R.h2("Adverse Environmental Impact")
    R.para(
        "The main energy costs are one-off LLM labelling (a few thousand short classification requests through "
        "a batch API), a local walk-forward fit of a few minutes on a laptop, and a few minutes of GitHub Actions "
        "time per weekday. The app reads small files and needs no GPU or database. No hardware was bought."
    )


def chapter9(R, F):
    R.chapter_title("Deployment Strategies")
    R.h2("Deployment Configuration in the Repository")
    R.para(
        f"{R.next_figure()} shows the deployment. Streamlit Community Cloud runs app/ripple_app.py and installs "
        "only app/requirements.txt (so it never installs PyTorch); GitHub Actions runs CI, the daily scan, the "
        "monthly refit, a market-hours check and the report build."
    )
    R.figure(FIG / "fig_deploy.png", "Deployment view", 6.2)
    R.h2("Configuration Variables")
    R.table(
        "Environment variables and secrets",
        ["Variable", "Purpose"],
        [
            ["ANTHROPIC_API_KEY", "LLM labelling (offline, once)"],
            ["RIPPLE_HOSTED", "Marks a shared server: holdings stay in the browser session"],
            [
                "[auth] redirect_uri, client_id, client_secret, cookie_secret, server_metadata_url",
                "Google sign-in (OIDC)",
            ],
            ["KITE_API_KEY / KITE_API_SECRET, UPSTOX_API_KEY / SECRET", "Read-only broker import"],
            ["TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID, SMTP_*", "Daily digest delivery"],
            ["RIPPLE_PORTFOLIO, RIPPLE_WATCHLIST", "Holdings / watchlist for the cloud digest"],
            ["SEC_USER_AGENT", "Contact string required by www.sec.gov (offline CIK list)"],
        ],
        [3.4, 3.0],
    )
    R.h2("Deployment Procedure")
    R.bullets(
        [
            "Push to main; CI runs ruff and pytest.",
            "Streamlit Cloud redeploys the app from main; secrets are set in the app's Secrets box.",
            "The daily scan commits refreshed app_data/ every weekday at 22:30 UTC; the app picks it up on redeploy.",
            "The monthly refit (1st of the month, 06:00 UTC) refits the Hawkes model and money bands on all data to date.",
        ]
    )
    R.h2("Security Aspects")
    R.bullets(
        [
            "Secrets live in .env locally and in host secret stores; .env and .streamlit/secrets.toml are git-ignored.",
            "Hosted visitors' holdings are never written to the shared disk unless they sign in; then they are stored "
            "under the first 24 hex characters of the SHA-256 of their e-mail address, so no address is written.",
            "Broker access is read-only; access tokens stay in memory and expire daily.",
            "Embedded widget symbols are sanitised; headlines are escaped before rendering.",
        ]
    )
    R.h2("Configured versus Deployed")
    R.para(
        "The app, the scheduled workflows and the GitHub Pages reports are deployed and running. Google sign-in "
        "is implemented and its OAuth client exists; it becomes active once the client secret is added to the "
        "host's secrets. Streamlit Cloud's disk is not permanent, so a database would be needed for saved lists to "
        "survive reboots."
    )


def chapter10(R, F):
    p2, rnd, vol, vr = F["p2"], F["p2_rand"], F["vol"], F["vol_rand"]
    hk, ch = F["hawkes"], F["chall"]
    R.chapter_title("Results and Analysis")
    R.h2("How the Experiments Were Performed")
    R.para(
        "Every result below is a test written into the decision log before it was run, run once, on events from "
        "2017 onward (the first year with a full prior-year co-movement baseline), with the S&P 500 as the "
        "primary market. Model comparisons are walk-forward: each test year 2019-2026 is scored by a model "
        "fitted on earlier years only. Standard errors are clustered by date."
    )
    R.h2("Feasibility Gates")
    gt = F["gates"]
    R.table(
        "Feasibility gates (results/feasibility/gates.csv)",
        ["Market", "Gate", "Value", "Threshold", "Result"],
        [
            [
                {"sp500": "S&P 500", "nifty200": "Nifty 200"}[r.universe],
                f"{r.gate}: {r.metric}",
                r.value,
                r.threshold,
                r.result,
            ]
            for r in gt.itertuples()
        ],
        [0.9, 2.6, 1.3, 1.1, 0.6],
        size=9,
    )
    R.h2("Direction: Do Linked Firms Move the Same Way?")
    sp, ni = p2.loc[("sp500", "LLM")], p2.loc[("nifty200", "LLM")]
    R.para(
        f"In the S&P 500 the LLM graph's sign-balanced hit rate over days 1-5 is {sp['hit_rate']:.3f} "
        f"(z = {sp['hit_z']:.2f}, {n(sp['n_pairs'])} pairs from {n(sp['n_events'])} shocks), inside the band of 200 "
        f"shuffled graphs ({rnd.at['sp500', 'hit_lo']:.3f}-{rnd.at['sp500', 'hit_hi']:.3f}, p = "
        f"{rnd.at['sp500', 'p_hit']:.2f}): no direction effect. In the Nifty 200 it is {ni['hit_rate']:.3f} "
        f"(z = {ni['hit_z']:.2f}), above every shuffled copy (p = {rnd.at['nifty200', 'p_hit']:.3f}), but the "
        f"industry, embedding and co-movement baselines reach similar rates ({R.next_figure()})."
    )
    R.figure(
        FIG / "fig_direction.png",
        "Sign-balanced hit rate by graph; hatched box = random placebo band",
        6.0,
    )
    R.h2("Volatility Spillover: Do Linked Firms Move More?")
    vs, vn = vol.loc[("sp500", "LLM")], vol.loc[("nifty200", "LLM")]
    R.para(
        f"The pre-registered primary test passes. After a shock, LLM-linked firms' |SAR| over days 1-5 exceeds "
        f"their own baseline by {vs['mean_excess']:.3f} in the S&P 500 (t = {vs['t']:.1f}) against "
        f"{vr.at['sp500', 'random_mean']:.3f} for shuffled graphs (95% band {vr.at['sp500', 'random_lo']:.3f}-"
        f"{vr.at['sp500', 'random_hi']:.3f}, p = {vr.at['sp500', 'p_value']:.3f}); in the Nifty 200 "
        f"{vn['mean_excess']:.3f} (t = {vn['t']:.1f}) against {vr.at['nifty200', 'random_mean']:.3f} (p = "
        f"{vr.at['nifty200', 'p_value']:.3f}). Pairs the LLM rejected move much less "
        f"({vol.loc[('sp500', 'LLM-rejected'), 'mean_excess']:.3f}), so the labelling step adds information over "
        f"the shortlist ({R.next_figure()})."
    )
    R.figure(
        FIG / "fig_volatility.png", "Excess movement of linked firms after a shock, by graph", 6.0
    )
    R.h2("Chain Reactions")
    c = F["chains"].set_index(["universe", "test"])
    t1 = [k for k in c.index if k[1].startswith("T1")]
    t2 = [k for k in c.index if k[1].startswith("T2 primary")]
    R.para(
        f"Both primary tests pass in both markets. Firms two steps from the shocked firm move more than "
        f"unconnected firms (S&P 500 t = {c.loc[t1[0], 't']:.1f}, Nifty 200 t = {c.loc[t1[1], 't']:.1f}), and "
        f"the effect shrinks with distance ({R.next_figure()}). Within the same event, second-step firms whose "
        f"first-step link has already reacted move more on days 2-5 (t = {c.loc[t2[0], 't']:.1f} and "
        f"{c.loc[t2[1], 't']:.1f}). Direction does not propagate."
    )
    R.figure(
        FIG / "fig_chains.png",
        "Excess movement by graph distance from the shocked firm (95% CI)",
        5.6,
    )
    R.h2("Typed Graph Hawkes Model")
    a, b = hk.loc[("sp500", "LLM graph, typed")], hk.loc[("nifty200", "LLM graph, typed")]
    R.para(
        f"Out of sample (2019-2026), the typed LLM-graph model beats the same model without graph layers by "
        f"{a['gain_per_firm_day']:.2e} log-likelihood per firm-day in the S&P 500 (t = {a['t']:.1f}) and "
        f"{b['gain_per_firm_day']:.2e} in the Nifty 200 (t = {b['t']:.1f}), and beats all ten shuffled graphs "
        f"in both markets. The industry graph gains about half as much in the S&P 500 and nothing significant "
        f"in India ({R.next_figure()}). The gain is small in absolute terms: most predictability comes from a "
        "firm's own recent moves and the market."
    )
    R.figure(FIG / "fig_hawkes.png", "Out-of-sample gain of the Hawkes model with each graph", 5.8)
    R.h2("Product Acceptance Tests")
    t1s = "T1 big move tomorrow"
    R.para(
        f"The chance of a big move tomorrow is calibrated ({R.next_figure()}): expected calibration error "
        f"{_pt(F, 'sp500', t1s, 'ece_pp'):.2f} percentage points (S&P 500) and "
        f"{_pt(F, 'nifty200', t1s, 'ece_pp'):.2f} (Nifty 200), AUC {_pt(F, 'sp500', t1s, 'auc'):.3f} and "
        f"{_pt(F, 'nifty200', t1s, 'auc'):.3f}. The money bands leave their promised share of weeks within "
        f"tolerance for single stocks and for ten-stock books (figure after next)."
    )
    R.figure(FIG / "fig_calibration.png", "Calibration of the one-day chance of a big move", 4.6)
    R.figure(
        FIG / "fig_money.png", "Share of weeks outside the money bands versus the promise", 5.6
    )
    rows = []
    T3 = "T3' stock, real 5-day return: "
    for u, name in (("sp500", "S&P 500"), ("nifty200", "Nifty 200")):
        rows += [
            [
                name,
                "T1 chance tomorrow",
                f"ECE {_pt(F, u, t1s, 'ece_pp'):.2f} pp, slope {_pt(F, u, t1s, 'cal_slope'):.2f}",
                "Pass",
            ],
            [
                name,
                "T2 chance in 5 days (v2)",
                f"ECE {_pt(F, u, 'T2 big move within 5 days (v2)', 'ece_pp'):.2f} pp",
                "Pass",
            ],
            [
                name,
                "T3' stock typical / bad week",
                f"{_pt(F, u, T3 + 'typical week', 'exceed_pct'):.1f}% / {_pt(F, u, T3 + 'bad week', 'exceed_pct'):.2f}%",
                "Pass",
            ],
            [
                name,
                "T6 book typical / bad week",
                f"{_pt(F, u, 'T6 book of 10 stocks: typical week', 'exceed_pct'):.1f}% / "
                f"{_pt(F, u, 'T6 book of 10 stocks: bad week', 'exceed_pct'):.2f}%",
                "Pass",
            ],
        ]
    rows.append(
        ["Both", "T8 headline relevance", f"{F['news_on']} of {F['news_n']} on-topic", "Pass"]
    )
    rows.append(
        ["Both", "T5 per-link extra movement", "Realised below expected", "Fail (figure withdrawn)"]
    )
    R.table(
        "Product acceptance tests (results/prototype/product_tests.csv)",
        ["Market", "Test", "Result", "Verdict"],
        rows,
        [0.9, 2.0, 2.4, 1.2],
        size=9,
    )
    R.h2("Machine-Learning and Neural-Network Challengers")
    lg, ml = (
        ch.loc[("sp500", "LightGBM, with graph")],
        ch.loc[("sp500", "Neural net (MLP), with graph")],
    )
    R.para(
        f"No challenger beats the Hawkes model ({R.next_figure()}). In the S&P 500 LightGBM with graph features "
        f"ties it (gain {1e4 * lg['vs_hawkes_gain_per_firm_day']:.1f}e-4, t = {lg['vs_hawkes_t']:.2f}); the neural "
        f"network is clearly worse (t = {ml['vs_hawkes_t']:.1f}, AUC {ml['auc']:.2f}), overfitting a rare event "
        "with a weak signal. Graph features still help inside LightGBM, a second model family."
    )
    R.figure(
        FIG / "fig_challengers.png",
        "Challengers' gain over the typed graph Hawkes model (95% CI)",
        6.0,
    )
    post = F["post"].set_index(["universe", "comparison", "period"])
    pa = post.loc[("sp500", "Hawkes: typed graph - no graph", "after cutoff (Jul-Nov 2026)")]
    pb = post.loc[("nifty200", "Hawkes: typed graph - no graph", "after cutoff (Jul-Nov 2026)")]
    R.para(
        f"After the LLM's training cutoff (July-November 2026) the Nifty 200 keeps the graph gain (t = "
        f"{pb['t']:.1f}) but the S&P 500 does not (t = {pa['t']:.1f}). For US stocks part of the earlier gain could "
        "be LLM look-ahead; the sample is short, and the live record is the clean test from here on."
    )
    R.h2("Trading Tests (Reported Although They Fail)")
    op, da = F["options"], F["dira"]
    rv = op[op["test"] == "relative value, gross (no costs)"].iloc[0]
    lo = da[(da["test"] == "long-only, net") & (da["cost"] == 0.005)].iloc[0]
    gr = da[da["test"] == "long-only, gross"].iloc[0]
    R.para(
        f"Buying linked firms' option volatility does not pay: gross of costs, linked straddles return the same as "
        f"random controls ({100 * rv['mean']:.2f}%, t = {rv['t']:.1f}, {n(rv['n_rows'])} rows) because implied "
        f"volatility reprices on day 1. In Indian mid and small caps the direction signal replicates on firms never "
        f"studied before (long-only gross +{100 * gr['mean']:.2f}% per trade, t = {gr['t']:.1f}) but loses after a "
        f"0.5% round-trip cost ({100 * lo['mean']:.2f}%, t = {lo['t']:.1f})."
    )
    R.h2("Live Scorecard")
    al = F["alerts"]
    R.para(
        f"The alert log holds {n(al['sp500']['n'])} S&P 500 and {n(al['nifty200']['n'])} Nifty 200 alerts "
        f"(simulated from July 2026 and live since the first scan). Of scored alerts, the linked firm moved more "
        f"than a random unlinked control on the same days in {pc(al['sp500']['beat'])} (S&P 500, "
        f"{al['sp500']['days']} shock days) and {pc(al['nifty200']['beat'])} (Nifty 200, {al['nifty200']['days']} "
        "shock days); alerts from the same day move together, so a few dozen shock days say little either way."
    )
    R.h2("Discussion")
    R.para(
        "The LLM graph does not tell an investor which way a linked stock will move, but it does tell them which "
        "stocks will move more than usual after a shock, along multi-step chains, beyond what random or "
        "industry links show. That is a risk-management result, and the product is built around it: it shows "
        "exposure and calibrated probabilities, sizes money at risk with standard validated methods, and "
        "withdrew the one figure that failed its test."
    )
    R.h2("Limitations of the Evaluation")
    R.bullets(
        [
            "Survivorship bias and a static graph; links are not dated.",
            "The post-cutoff period is five months; the US graph gain is not confirmed there.",
            "Effects are small in absolute terms; daily risk is dominated by ordinary volatility clustering.",
            "Headline relevance labels were produced by one rater (an LLM) and are kept for audit.",
        ]
    )


def chapter11(R, F):
    R.chapter_title("Applications")
    for h, t in [
        (
            "Portfolio Risk Monitoring",
            "An investor sees each morning which holdings are in the path of recent "
            "shocks, the calibrated chance of a big move and the money a typical and a bad week could cost.",
        ),
        (
            "Event-Driven Research",
            "After an earnings shock, the Event ripple page lists every linked firm, whether "
            "it has reacted yet, how fast that kind of link usually fades, and the exposure in the user's book.",
        ),
        (
            "Supply-Chain Risk Screening",
            "Supplier and customer links with one-line reasons help a credit or "
            "procurement analyst see second-order exposure to a distressed firm.",
        ),
        (
            "Auditing LLM-Generated Data",
            "The freeze-test-placebo method can be reused to test any LLM-labelled "
            "relationship data before it is trusted.",
        ),
        (
            "Teaching",
            "The reports and code demonstrate event studies, clustered errors, pre-registration, "
            "walk-forward evaluation and VaR backtesting on real data.",
        ),
        (
            "Alerts and Integrations",
            "The daily digest (Telegram or e-mail) and committed CSV files let other tools "
            "consume the alerts without running the app.",
        ),
    ]:
        R.h2(h)
        R.para(t)


def chapter12(R, F):
    R.chapter_title("Conclusion and Future Scope")
    R.h2("Accomplishments")
    R.para(
        "The project built and froze an LLM company-linkage graph for three universes, showed that the question "
        "is testable, ran eight pre-registered studies, and found that linked firms move more than usual after a "
        "shock and that this propagates along the graph, while direction does not. It turned that finding into a "
        "deployed, automated risk monitor whose figures pass out-of-sample checks."
    )
    R.h2("Objectives: Planned and Achieved")
    R.table(
        "Objectives and their outcome",
        ["Objective", "Outcome"],
        [
            ["O1 Frozen LLM graph", "Achieved (GRAPH.lock)"],
            ["O2 Feasibility gates", "Achieved (all pass in the primary market)"],
            [
                "O3 Direction and volatility tests",
                "Achieved: volatility passes, direction does not (reported)",
            ],
            ["O4 Hawkes model vs challengers", "Achieved: Hawkes passes; no challenger beats it"],
            ["O5 Validated product figures", "Achieved for shown figures; T5 figure withdrawn"],
            [
                "O6 Automation and deployment",
                "Achieved; Google sign-in awaits the client secret on the host",
            ],
        ],
        [2.8, 3.6],
    )
    R.h2("Limitations")
    R.bullets(
        [
            "Static graph, survivorship bias, free data with delays.",
            "Small absolute effects; US graph gain unconfirmed after the LLM's cutoff.",
            "No permanent per-user storage on the free host.",
        ]
    )
    R.h2("Future Scope")
    R.bullets(
        [
            "Point-in-time (dated) links rebuilt from filings each year, following [7].",
            "Restatement-risk score: EDGAR lists 8-K Item 4.02 filings across all SEC filers; a model would need "
            "all filers, not only the S&P 500 (feasibility count done).",
            "Revisit machine-learning models as history accumulates (the learning curve favours LightGBM with more data).",
            "A small database for durable per-user watchlists and alert preferences.",
            "Real-time data through a licensed broker feed.",
        ]
    )


REFERENCES = [
    'L. Cohen and A. Frazzini, "Economic links and predictable returns," Journal of Finance, vol. 63, no. 4, 2008.',
    'G. Hoberg and G. Phillips, "Text-based network industries and endogenous product differentiation," Journal of Political Economy, vol. 124, no. 5, 2016.',
    'Y. Huang, Z. Fan, K. Hu and Y. Ye, "Cross-Stock Predictability via LLM-Augmented Semantic Networks," arXiv:2604.19476, 2026.',
    'H. Zhou, L. F. Costa Sperb and T. Ma, "Zero-shot extraction of stock relationship graphs with LLMs," in Proc. 10th Workshop on Financial Technology and Natural Language Processing (FinNLP), pp. 12-18, 2025.',
    'Q. Sun, J. Zheng, B. Jin, L. Chen and Y. Peng, "InterCorpRel-LLM: Enhancing Financial Relational Understanding with Graph-Language Models," arXiv:2510.09735, 2025.',
    'S. Köse, C. Diem, E. Dervic, K. Friesenbichler, G. Heiler, J. Hurt, H. Picatto and P. Klimek, "Reconstructing temporal multi-relational firm networks at scale using large language models. The case of the semiconductor industry," arXiv:2605.15842, 2026.',
    'F. Yang and L. Zhang, "LLM Latent Edge Measurement: Point-in-Time Economic Graphs for Quantitative Investing from Corporate Disclosures," arXiv:2607.15640, 2026.',
    'A. C. MacKinlay, "Event studies in economics and finance," Journal of Economic Literature, vol. 35, no. 1, 1997.',
    'M. Zelvyte and J. E. Griffin, "A Multiplex Network Hawkes Model for Systemic Risk Measurement," arXiv:2606.15755, 2026.',
    'J. Jung and K. Lee, "Common Signals, Spurious Cross-Excitation, and Identification in Multivariate Hawkes Processes," arXiv:2610.19428, 2026.',
    'A. G. Hawkes, "Spectra of some self-exciting and mutually exciting point processes," Biometrika, vol. 58, no. 1, 1971.',
    'A. Efe, S. Sapra and B. Ahmed, "Do Earnings Calls Help Predict Financial Restatements? Evaluating Text Beyond Public Firm Information," arXiv:2611.01123, 2026.',
    'Z. Liu, Y. He, Q. Ou, T. Zhu, X. Guo, X. Peng and S. Ananiadou, "AuditFraudBench: Benchmarking Audit Judgment in Detecting Fraudulent Misstatements," arXiv:2606.08345, 2026.',
    'J.P. Morgan / Reuters, "RiskMetrics - Technical Document," 4th ed., 1996.',
    'P. H. Kupiec, "Techniques for verifying the accuracy of risk measurement models," Journal of Derivatives, vol. 3, no. 2, 1995.',
    'K.-Y. Liang and S. L. Zeger, "Longitudinal data analysis using generalized linear models," Biometrika, vol. 73, no. 1, 1986.',
    'P. F. Christoffersen, "Evaluating interval forecasts," International Economic Review, vol. 39, no. 4, 1998.',
    'J. Platt, "Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods," in Advances in Large Margin Classifiers, MIT Press, 1999.',
    'G. Ke et al., "LightGBM: A highly efficient gradient boosting decision tree," in Advances in Neural Information Processing Systems 30, 2017.',
    'N. Reimers and I. Gurevych, "Sentence-BERT: Sentence embeddings using Siamese BERT-networks," in Proc. EMNLP-IJCNLP, 2019.',
    'W. K. Newey and K. D. West, "A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix," Econometrica, vol. 55, no. 3, 1987.',
]


def back_matter(R, F):
    R.chapter_title("References", numbered=False)
    for k, ref in enumerate(REFERENCES, start=1):
        p = R.para(f"[{k}] {ref}", indent=False, size=11)
        p.paragraph_format.left_indent = Inches(0.4)
        p.paragraph_format.first_line_indent = Inches(-0.4)
    R.page_break()
    R.chapter_title("Publication Details", numbered=False)
    R.para(
        "No paper from this project had been submitted or published on the date of this report. "
        "[To be completed by the team if a submission is made: title, venue, date, status.]",
        indent=False,
    )
    R.page_break()
    R.chapter_title("Appendix A: Base Research Papers", numbered=False)
    R.para(
        "**Huang, Fan, Hu and Ye (2026), Cross-Stock Predictability via LLM-Augmented Semantic Networks, "
        "arXiv:2604.19476.** A two-stage method builds a sparse candidate graph from 10-K embeddings, then uses an "
        "LLM to classify and filter edges by economic relation. Ripple's graph builder follows this design "
        "(embedding shortlist, LLM classification, masked names), with company descriptions instead of 10-K text, "
        "a sector shortlist added, and direction, confidence and a reason in the output.",
        indent=False,
    )
    R.para(
        "**Zelvyte and Griffin (2026), A Multiplex Network Hawkes Model for Systemic Risk Measurement, "
        "arXiv:2606.15755.** The network Hawkes framework is extended with several excitation layers. Ripple's "
        "propagation model uses one layer per LLM relation type, a separate market term (following Jung and Lee, "
        "arXiv:2610.19428), and maximum likelihood instead of MCMC.",
        indent=False,
    )
    R.page_break()
    R.chapter_title("Appendix B: Plagiarism Report", numbered=False)
    R.para(
        "[Placeholder: paste the screenshot or PDF of the plagiarism check on the final text here. The check "
        "must be run by the team on the submitted version of this report.]",
        indent=False,
    )


def part_b(R, F):
    pk, per = F["loc_by_pkg"], F["tests_per_file"]
    spec = [
        (
            MODULES[0],
            "fig_m1_flow.png",
            [
                "Build the universes and pass gate G1",
                "Fetch and mask company descriptions",
                "Label candidate pairs with an LLM under a cost cap",
                "Freeze and hash the graph",
            ],
            [
                [
                    "data/company_text.py",
                    "fetch_descriptions(), mask_names()",
                    "Company text and masking",
                ],
                ["graph/shortlist.py", "embed(), candidate_pairs()", "Embedding shortlist"],
                [
                    "graph/labeller.py",
                    "build_prompts(), parse_label(), check_budget(), label_pairs()",
                    "LLM labelling",
                ],
                ["graph/freeze.py", "build_graph(), write_lock(), verify_lock()", "Freeze lock"],
                ["data/coverage.py", "coverage metrics, gate G1", "Data quality"],
            ],
            ["test_graph", "test_coverage", "test_config"],
            ["data", "graph"],
            "Pandas, sentence-transformers, anthropic; outputs graph/ files read by Modules 2-4.",
        ),
        (
            MODULES[1],
            "fig_m2_flow.png",
            [
                "Detect clean shocks with a rolling market model",
                "Build baseline and placebo graphs",
                "Run the direction, volatility and chain tests",
                "Report results with date-clustered errors",
            ],
            [
                ["events.py", "market model, detect events", "Shocks"],
                ["studies/graphs.py", "baseline and shuffled graphs", "Comparisons"],
                ["studies/stats.py", "balanced hit rate, clustered SE", "Statistics"],
                ["studies/volatility.py", "excess |SAR| test", "Volatility spillover"],
                ["studies/chains.py", "hops, within-event test", "Chain reactions"],
            ],
            ["test_studies", "test_study", "test_chains", "test_options", "test_direction_a"],
            ["events.py", "studies"],
            "Needs Module 1's frozen graph; writes results/prototype used by Modules 3 and 4.",
        ),
        (
            MODULES[2],
            "fig_m3_flow.png",
            [
                "Fit the typed graph Hawkes model walk-forward",
                "Size money at risk with EWMA and filtered historical simulation",
                "Validate every product figure",
                "Compare ML and neural-network challengers",
            ],
            [
                ["models/hawkes.py", "layer_matrices(), fit, gain test", "Propagation model"],
                ["risk/forecast.py", "forecast(), fit_platt(), project_5d()", "Daily risk"],
                ["risk/bands.py", "ewma_vol(), quantiles", "Money bands"],
                ["models/product_tests.py", "T1-T8 acceptance tests", "Validation"],
                ["models/challengers.py", "LightGBM, MLP, Newey-West", "Challengers"],
            ],
            ["test_hawkes", "test_product_tests", "test_challengers", "test_econ", "test_model"],
            ["models", "risk"],
            "Needs SAR and events from Module 2 and the graph from Module 1; writes hawkes.json and bands.json.",
        ),
        (
            MODULES[3],
            "fig_m4_flow.png",
            [
                "Present holdings' exposure, probabilities and money figures",
                "Automate the daily scan, alerts and digest",
                "Provide live quotes, news and filings",
                "Deploy with private per-user data and sign-in",
            ],
            [
                ["app/ripple_app.py", "eight pages, sign-in, watchlist", "User interface"],
                ["pipeline/__main__.py", "scan, refit, app-data", "Automation"],
                ["risk/portfolio.py", "book(), resolve()", "Holdings"],
                ["risk/propagation.py", "event(), live_moves()", "Event ripple"],
                ["live/quotes.py, news.py, filings.py", "live data adapters", "Live data"],
            ],
            ["test_frontend", "test_monitor", "test_events_ux", "test_trader_gaps", "test_product"],
            ["live", "pipeline", "ui"],
            "Reads committed files from Modules 1-3; Streamlit Cloud and GitHub Actions for deployment.",
        ),
    ]
    for k, ((code, name), flowfig, objectives, ifaces, tests, pkgs, deps) in enumerate(spec):
        student, prn = TEAM[k]
        R.chapter_title(
            f"Individual Contribution: {student}",
            part="PART B: INDIVIDUAL CONTRIBUTION" if k == 0 else None,
        )
        R.h2("Problem Statement")
        R.para(
            "Ripple: shock propagation and exposure monitoring through an LLM-built company-linkage graph."
        )
        R.h2("Student and Module")
        R.table(
            "Student and module",
            ["Name of the student", "PRN", "Module title"],
            [[student, prn, f"{code}: {name}"]],
            [2.2, 1.2, 3.0],
        )
        R.h2("Module Objectives and Scope")
        R.bullets(objectives)
        R.h2("Hardware and Software Requirements")
        R.para(
            "Apple M2 laptop with 8 GB RAM; Python 3.12 with the pinned packages of Table 4.3; Git and GitHub."
        )
        R.h2("Module Interfaces")
        R.table(
            f"Interfaces of {code}",
            ["File", "Functions", "Purpose"],
            ifaces,
            [2.0, 2.8, 1.6],
            size=9,
        )
        R.h2("Module Dependencies")
        R.para(deps)
        R.h2("Module Design")
        R.figure(FIG / flowfig, f"Flow of {code}", 6.0)
        R.h2("Module Implementation")
        lines = sum(pk[p][1] for p in pkgs)
        files = sum(pk[p][0] for p in pkgs)
        R.para(
            f"The module's code ({', '.join('src/ripple/' + p for p in pkgs)}) spans {files} files and "
            f"{n(lines)} lines. Chapter 7 describes the algorithms."
        )
        R.h2("Module Testing Strategies")
        cnt = sum(len(per.get(t, [])) for t in tests)
        R.para(
            f"{cnt} automated tests in {', '.join(t + '.py' for t in tests)}, all passing on the final run."
        )
        R.h2("Module Deployment")
        R.para(
            "Runs through make targets locally and, where scheduled, in GitHub Actions; results are committed."
        )
        R.h2("Limitations and Future Work")
        R.para("[To be completed by the student.]")
    R.h2("Project to Outcome Mapping")
    R.table(
        "Project to outcome mapping",
        ["Sr. No.", "PRN", "Student name", "Individual objective", "Learning outcomes (guide)"],
        [
            [str(k + 1), TEAM[k][1], TEAM[k][0], f"{MODULES[k][0]}: {MODULES[k][1]}", ""]
            for k in range(4)
        ],
        [0.6, 0.9, 1.4, 2.3, 1.4],
    )
