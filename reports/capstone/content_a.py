"""Part A, chapters 1-6, of the capstone report. Numbers come from facts.load()."""

from pathlib import Path

HERE = Path(__file__).parent
FIG = HERE / "figures"
SHOT = HERE / "screens"
TEAM = [
    ("[Student 1 Name]", "[PRN]"),
    ("[Student 2 Name]", "[PRN]"),
    ("[Student 3 Name]", "[PRN]"),
    ("[Student 4 Name]", "[PRN]"),
]
GUIDE = "[Guide Name]"
GROUP = "[Group No.]"
TITLE = (
    "Ripple: Shock Propagation and Exposure Monitoring through an LLM-Built Company-Linkage Graph"
)
MODULES = [
    ("Module 1", "Data and LLM Company-Linkage Graph"),
    ("Module 2", "Event Study and Statistical Testing"),
    ("Module 3", "Risk Models and Validation"),
    ("Module 4", "Exposure Monitor App and Deployment"),
]


def pc(x, d=1):
    return f"{100 * x:.{d}f}%"


def n(x):
    return f"{int(x):,}"


def chapter1(R, F):
    g = F["graph"]
    R.chapter_title("Introduction", part="PART A: GROUP / TEAM CONTRIBUTION")
    R.h2("Project Statement")
    R.para(
        "Ripple is a research system and a working risk-monitoring application that studies how a large, "
        "firm-specific move in one stock spreads to the companies linked to it, and that tells an investor which "
        "of their holdings are exposed to such a move, why, and how much money is at stake. The links between "
        "companies (competitor, peer, supplier and customer, complementary, substitute) are built once by a large "
        "language model (LLM) from company descriptions only, frozen and hashed before any price data is "
        "examined, and then tested against price data with pre-registered statistical tests."
    )
    R.h2("Project Area")
    R.para(
        "The project lies in applied machine learning for finance (financial technology, risk management). "
        "It combines natural-language processing (sentence embeddings and LLM classification of company "
        "pairs), econometrics (event studies with market-model abnormal returns, clustered standard errors), "
        "point-process models (a graph-based Hawkes model of shock propagation), forecast evaluation "
        "(calibration, Value-at-Risk backtests) and full-stack data products (a Streamlit web application with "
        "automated daily data pipelines on GitHub Actions)."
    )
    R.h2("Introduction and Motivation")
    R.para(
        "Companies do not move alone. When a semiconductor firm warns on demand, its suppliers, customers and "
        "rivals often move too, sometimes on the same day and sometimes over the following days. Professional "
        "investors track these relationships through expensive supply-chain databases; individual investors "
        "usually see a list of 'related stocks' with no reason given and no evidence that the relationship "
        "matters for prices. At the same time, recent work has shown that large language models can read company "
        "descriptions and label economic relationships between firms at scale [3], [5], [6], [7]."
    )
    R.para(
        "Ripple asks whether such an LLM-built graph carries real, testable information about how shocks spread, "
        "and turns only the parts that survive testing into a product. The project therefore has two halves: a "
        "research half, in which every claim is a pre-registered test run once on out-of-sample data, and a "
        "product half, in which every number shown to a user passes a standard out-of-sample check."
    )
    R.h2("Need for the Project")
    R.bullets(
        [
            "**Exposure is invisible to most investors.** A holding can be hit by news about a company the investor "
            "does not own. Without a map of links, the investor learns this only from the price.",
            "**Relationship data is expensive or opaque.** Commercial supply-chain data is costly, and free "
            "'related stocks' lists give no reason and no evidence.",
            "**LLM outputs need testing.** An LLM can produce plausible links that carry no information, and it may "
            "remember how stocks moved (look-ahead). A credible system must freeze the graph before testing it and "
            "check results after the model's training cutoff.",
            "**Risk figures must be honest.** Numbers such as 'chance of a big move tomorrow' or 'a bad week could "
            "lose ₹X' are only useful if they are calibrated; the project tests each one out of sample.",
        ]
    )
    R.h2("Aim")
    R.para(
        "To build, test and deploy a system that (a) constructs a company-linkage graph with an LLM from text "
        "alone, (b) measures with pre-registered tests whether shocks propagate along that graph, and (c) "
        "delivers a portfolio-first risk monitor whose every figure is validated out of sample, without ever "
        "giving buy or sell advice."
    )
    R.h2("Implementation Overview")
    R.para(
        f"The graph covers the S&P 500 (United States) and the Nifty 200 (India), plus {g['niftyext']['firms']} "
        f"Indian mid- and small-cap firms added for a later test. Candidate pairs come from sentence embeddings of "
        f"company descriptions plus same-sector peers ({n(g['sp500']['candidates'])} S&P 500 and "
        f"{n(g['nifty200']['candidates'])} Nifty 200 pairs); {g['sp500']['model']} labels each pair with a "
        f"relation, direction, confidence and a one-line reason, with firm names masked. The graph is frozen with "
        f"SHA-256 hashes in GRAPH.lock before any return is computed."
    )
    R.para(
        "Daily prices from Yahoo Finance feed a rolling market model; days on which a stock moves at least three "
        "standard deviations against the market, outside market-wide days, are shocks. Linked firms' responses "
        "are tested against baseline graphs (same industry, embedding similarity, past co-movement) and 200 "
        "randomly shuffled copies of the graph. A typed graph Hawkes model turns the result into a daily forecast "
        "of each firm's chance of a big move. The Streamlit application, refreshed every weekday by a GitHub "
        "Actions scan, shows an investor's holdings, which are in the path of recent shocks, money at risk, the "
        "linked firms of any event, live prices, headlines and company filings."
    )
    R.h2("Project Objectives")
    R.bullets(
        [
            "O1. Build a reproducible LLM company-linkage graph for two markets, frozen and hashed before testing.",
            "O2. Show with a feasibility study that the effect is testable at the available sample size (pass gates "
            "G1-G4).",
            "O3. Test, with pre-registered rules, whether linked firms move in the predicted direction and whether "
            "they move more than usual after a shock.",
            "O4. Model shock propagation as a typed graph Hawkes process and compare it with machine-learning and "
            "neural-network challengers out of sample.",
            "O5. Deliver a portfolio-first monitor whose probabilities and money figures pass calibration and "
            "Value-at-Risk backtests.",
            "O6. Automate data refresh, alerts and delivery, and deploy the application with private, per-user data.",
        ]
    )
    R.h2("Project Team and Module Allocation")
    R.para(
        f"The work was divided into four modules, one per team member. {R.next_table()} lists the allocation; "
        "Part B describes each member's module in detail."
    )
    R.table(
        "Team members and module allocation",
        ["Member", "PRN", "Module", "Main responsibility"],
        [
            [
                TEAM[0][0],
                TEAM[0][1],
                MODULES[0][1],
                "Universe, prices, descriptions, LLM labelling, frozen graph",
            ],
            [
                TEAM[1][0],
                TEAM[1][1],
                MODULES[1][1],
                "Market model, events, direction / volatility / chain tests",
            ],
            [
                TEAM[2][0],
                TEAM[2][1],
                MODULES[2][1],
                "Graph Hawkes model, money bands, acceptance tests, challengers",
            ],
            [
                TEAM[3][0],
                TEAM[3][1],
                MODULES[3][1],
                "Streamlit app, daily scan, sign-in, live data, deployment",
            ],
        ],
        [1.3, 0.8, 1.9, 2.6],
    )
    R.h2("Applications")
    R.para(
        "Portfolio risk monitoring for individual investors and small funds; event-driven research (which firms "
        "react to a peer's earnings shock); supply-chain risk screening; teaching material on event studies and "
        "forecast validation; and a reusable, auditable method for testing any LLM-generated relationship data "
        "before it is used. Chapter 11 discusses these in detail."
    )
    R.h2("Organisation of the Report")
    R.para(
        "Chapter 2 surveys related work. Chapter 3 defines the problem, scope and objectives. Chapter 4 lists the "
        "requirements and risks, and Chapter 5 the design. Chapter 6 gives the project plan, Chapter 7 the "
        "implementation, Chapter 8 the performance evaluation and testing, and Chapter 9 the deployment. "
        "Chapter 10 presents the results, Chapter 11 the applications and Chapter 12 the conclusions. Part B "
        "(Chapters 13-16) gives each member's individual contribution."
    )


def chapter2(R, F):
    R.chapter_title("Literature Survey")
    R.h2("Scope and Method of the Survey")
    R.para(
        "The survey covers two kinds of work. The first is background: classic studies that defined the problem of "
        "economic links and return predictability and the event-study method. The second, which the project's "
        "methods are taken from, is recent work (2025-2026) on LLM-built company networks, network Hawkes "
        "models and the evaluation of LLMs on financial data. Sources were found on arXiv and the ACL Anthology "
        "and checked against their abstract pages; one paper found during the search (arXiv:2606.29290) was "
        "withdrawn by its author and is not cited."
    )
    R.h2("Economic Links and Return Predictability (Background)")
    R.para(
        "Cohen and Frazzini [1] showed that news about a firm's major customers predicts the returns of its "
        "suppliers, because investors pay limited attention to the link. Hoberg and Phillips [2] built "
        "industry networks from the text of company filings, showing that text captures product-market "
        "relationships better than fixed industry codes. Both rely on hand-collected customer data or on "
        "word-overlap similarity; neither can label the type of relationship at scale, and both predate LLMs."
    )
    R.h2("Event-Study Methodology (Background)")
    R.para(
        "MacKinlay [8] describes the standard event study: estimate a market model before the event, measure "
        "abnormal returns after it, and aggregate them across events. Ripple uses this framework for detecting "
        "shocks and measuring responses. A known limitation is that events on the same day are correlated, so "
        "standard errors must be clustered by date [16]; Ripple does this throughout."
    )
    R.h2("LLM-Built Company Networks (2025-2026)")
    R.para(
        "Huang, Fan, Hu and Ye [3] build a sparse candidate graph from 10-K text embeddings and use an LLM to "
        "classify and filter edges by economic relation; in an S&P 500 backtest (2011-2019) LLM filtering raised "
        "a long-short strategy's Sharpe ratio from 0.742 to 0.820. Ripple's graph builder follows this two-stage "
        "design (embedding shortlist, then LLM classification with masked firm names) and is the project's base "
        "paper (Appendix A)."
    )
    R.para(
        "Zhou, Costa Sperb and Ma [4] extract stock relationship graphs zero-shot with LLMs. Sun et al. [5] "
        "(InterCorpRel-LLM) combine graph neural networks with a 7B LLM trained on proprietary FactSet "
        "supply-chain data and report an F-score of 0.8543 on supply-relation identification. Köse et al. [6] "
        "classify supply-chain, partnership and ownership links from 170 million semiconductor-firm web pages "
        "(precision 0.884). Yang and Zhang [7] extract a point-in-time, weighted, directed network for 42 Nasdaq "
        "100 firms and audit its edges. These works show that LLMs can recover firm links, but they evaluate the "
        "links against labelled data or a trading backtest; none tests, with pre-registered rules and placebo "
        "graphs, whether the links carry shocks in prices, and none turns the result into a validated risk "
        "product."
    )
    R.h2("Network Hawkes Models of Contagion (2026)")
    R.para(
        "Zelvyte and Griffin [9] extend the network Hawkes model with several excitation layers whose weights "
        "depend on edge covariates and find sparse contagion in CDS data concentrated in a few firms. Jung and "
        "Lee [10] show that a latent common signal can create apparent cross-excitation in a multivariate Hawkes "
        "process. Ripple's propagation model takes the multi-layer idea from [9] (one layer per relation type) "
        "and, following [10], includes an explicit market-wide term so that common shocks are not mistaken for "
        "propagation. The Hawkes process itself goes back to [11]."
    )
    R.h2("LLM Look-Ahead and Financial Text (2026)")
    R.para(
        "Efe, Sapra and Ahmed [12] find that an LLM named the exact ticker in 66% of masked earnings-call "
        "transcripts, so apparent predictive power can come from memory of later events. Liu et al. [13] "
        "(AuditFraudBench) show that current LLMs struggle to reason jointly over financial figures and "
        "restatement evidence. These results motivate two design rules in Ripple: firm names are masked in "
        "prompts, and every graph-based result is checked on data after the LLM's training cutoff."
    )
    R.h2("Comparison of Existing Research")
    rows = [
        [
            "[1] Cohen & Frazzini (2008)",
            "Customer-supplier links, return predictability",
            "Hand-collected links, one relation type",
        ],
        [
            "[2] Hoberg & Phillips (2016)",
            "Text-based industry networks",
            "Similarity only, no relation type",
        ],
        ["[8] MacKinlay (1997)", "Event-study method", "Method only; no network"],
        [
            "[3] Huang et al. (2026)",
            "Embedding shortlist + LLM edge filter",
            "Trading backtest; no placebo graphs, no risk use",
        ],
        [
            "[4] Zhou et al. (2025)",
            "Zero-shot LLM relationship graphs",
            "Evaluated on extraction quality",
        ],
        ["[5] Sun et al. (2025)", "GNN + LLM, supply relations", "Proprietary training data"],
        [
            "[6] Köse et al. (2026)",
            "LLM firm networks from web pages",
            "One industry; no price tests",
        ],
        [
            "[7] Yang & Zhang (2026)",
            "Point-in-time LLM economic graphs",
            "42 firms; edge audit only",
        ],
        [
            "[9] Zelvyte & Griffin (2026)",
            "Multiplex network Hawkes (CDS)",
            "Covariate layers; no LLM graph",
        ],
        ["[10] Jung & Lee (2026)", "Common signals vs cross-excitation", "Identification theory"],
        ["[12] Efe et al. (2026)", "LLM look-ahead in financial text", "Restatement task"],
        ["[13] Liu et al. (2026)", "Benchmark of audit judgement", "Work in progress"],
    ]
    R.table(
        "Summary of the surveyed works",
        ["Work", "Idea", "Limitation for our problem"],
        rows,
        [1.9, 2.3, 2.3],
    )
    R.h2("Identified Research Gap")
    R.para(
        "No surveyed work (i) freezes an LLM-built company graph before looking at returns, (ii) tests it with "
        "pre-registered rules against both alternative graphs and randomly shuffled copies of itself, (iii) "
        "checks the result after the LLM's training cutoff, and (iv) converts only the surviving effect into "
        "a risk product whose figures are validated out of sample. Ripple addresses this gap, and reports "
        "negative results (for example, no reliable direction effect in the S&P 500) as they are."
    )
    R.h2("Relation of the Surveyed Work to the Implemented System")
    R.table(
        "Surveyed ideas and their counterparts in the code",
        ["Idea (source)", "Where in Ripple"],
        [
            [
                "Embedding shortlist + LLM classification [3]",
                "graph/shortlist.py, graph/labeller.py",
            ],
            [
                "Masked firm names against look-ahead [3], [12]",
                "data/company_text.py mask_names(); post-cutoff checks",
            ],
            ["Market-model event study [8]", "events.py, studies/stats.py"],
            ["Date-clustered standard errors [16]", "studies/stats.py, every test"],
            ["Multi-layer network Hawkes [9]", "models/hawkes.py (one layer per relation)"],
            ["Explicit common (market) term [10]", "Hawkes 'mkt' channel"],
            ["Volatility forecasts (RiskMetrics EWMA) [14]", "risk/bands.py"],
            ["VaR backtests (Kupiec, Christoffersen) [15], [17]", "models/product_tests.py"],
        ],
        [3.4, 3.0],
    )
    R.para(
        "Standard statistical tools (EWMA volatility [14], Kupiec and Christoffersen backtests [15], [17], "
        "Platt scaling [18], gradient boosting [19], sentence embeddings [20], Newey-West errors [21]) are used as "
        "tools, not as research ideas; the project's research methods are taken from the 2025-2026 work above."
    )
    R.h2("Chapter Summary")
    R.para(
        "LLMs can label company links at scale, and network Hawkes models can describe contagion, but the "
        "literature has not combined them into a tested, frozen graph with a validated risk product. The next "
        "chapter defines that problem precisely."
    )


def chapter3(R, F):
    R.chapter_title("Problem Statement, Scope and Objectives")
    R.h2("Problem Definition")
    R.para(
        "Given only company descriptions, build a company-linkage graph with an LLM; determine, with tests fixed "
        "in advance, whether large firm-specific moves propagate to linked firms (in direction, in size of "
        "movement, along multi-step chains); and, for an investor's holdings, report exposure to recent shocks "
        "and money at risk using only figures that pass out-of-sample validation."
    )
    R.h2("Limitations of Existing Approaches")
    R.bullets(
        [
            "Free 'related stocks' lists give no relation type, no reason and no evidence of price impact.",
            "Research on LLM firm networks evaluates link quality or a trading backtest, not propagation against "
            "placebo graphs, and rarely checks LLM look-ahead.",
            "Retail risk tools show volatility or beta, but not which current event a holding is exposed to.",
        ]
    )
    R.h2("Proposed System")
    R.para(
        "A four-module system: (1) an LLM graph builder with a freeze lock; (2) an event-study and testing module "
        "with pre-registered tests; (3) risk models (graph Hawkes forecast, money bands) with acceptance tests; "
        "and (4) a Streamlit monitor fed by an automated daily scan."
    )
    R.h2("Project Scope")
    R.bullets(
        [
            f"Markets: S&P 500 (primary) and Nifty 200 (secondary), plus {F['graph']['niftyext']['firms']} Indian "
            "mid/small caps for the Direction A test and the Indian monitor.",
            "Data: free daily and intraday prices (Yahoo Finance via yfinance), company descriptions, Google News "
            "RSS and Yahoo headlines, SEC EDGAR filings.",
            "Outputs: frozen graph, research results (committed CSV files and two Quarto reports), and a hosted "
            "web application with daily alerts and an optional Telegram / e-mail digest.",
            "Out of scope: trade execution, buy/sell recommendations, real-time exchange feeds, options data beyond "
            "the one pre-registered Indian options test.",
        ]
    )
    R.h2("Project Assumptions")
    R.bullets(
        [
            "Yahoo Finance prices are adequate for daily abnormal returns (data quality checked in gate G1).",
            "Company descriptions are stable enough over the sample that one frozen graph can be used for all years.",
            "A move of at least three residual standard deviations against the market, outside market-wide days, "
            "is a firm-specific shock.",
            "The LLM's prior knowledge is limited by name masking; results after its training cutoff are the check.",
        ]
    )
    R.h2("Project Limitations")
    R.bullets(
        [
            "Survivorship bias: the universes are today's index members.",
            "The graph is static; links that formed or ended during the sample are not dated.",
            "yfinance is an unofficial interface; data and availability can change.",
            "Live prices are delayed by about 15 minutes; real-time exchange data would require a paid feed.",
            "Liquid large-cap stocks were expected to show small or null effects, and largely do.",
        ]
    )
    R.h2("Project Objectives")
    R.table(
        "Objectives and the evidence used to judge them",
        ["Objective", "Evidence"],
        [
            ["O1 Frozen LLM graph", "GRAPH.lock hashes; test_graph.py freeze tests"],
            ["O2 Feasibility gates", "results/feasibility/gates.csv (G1-G4)"],
            [
                "O3 Direction and volatility tests",
                "results.csv, vol_results.csv, placebo summaries",
            ],
            ["O4 Hawkes model vs challengers", "hawkes_tests.csv, challengers.csv"],
            ["O5 Validated product figures", "product_tests.csv (T1-T8)"],
            [
                "O6 Automation and deployment",
                "GitHub Actions workflows, hosted app, privacy checks",
            ],
        ],
        [2.6, 3.8],
    )


def chapter4(R, F):
    pins = F["pins"]
    R.chapter_title("Project Requirements")
    R.h2("Human Resources")
    R.table(
        "Human resources",
        ["Role", "Person", "Responsibility"],
        [
            ["Project guide", GUIDE, "Review of scope, design and results"],
            *[[f"Developer, {m[0]}", t[0], m[1]] for t, m in zip(TEAM, MODULES, strict=True)],
        ],
        [1.7, 1.7, 3.0],
    )
    R.h2("Reusable Components")
    R.para(
        "Several components are written once and used by many parts of the system, which keeps the research "
        "results and the product consistent (the app shows exactly the numbers the tests evaluate)."
    )
    R.table(
        "Reusable components",
        ["Component", "Used by"],
        [
            [
                "Market model and SAR (events.py)",
                "Feasibility, all studies, daily scan",
            ],
            [
                "Clustered statistics (studies/stats.py)",
                "Direction, volatility, chains, product tests",
            ],
            [
                "Layer matrices and Hawkes drivers (models/hawkes.py)",
                "Hawkes study, risk forecast, challengers",
            ],
            [
                "Money bands, EWMA x FHS (risk/bands.py)",
                "Home page, Stocks chart, digest, tests T3'/T6",
            ],
            ["Plain-language moves (ui/plain.py)", "App, digest, alerts"],
            ["Chart theme (ui/charts.py)", "Every app chart"],
        ],
        [3.4, 3.0],
    )
    R.h2("Software Requirements")
    R.table(
        "Software requirements (pinned versions from pyproject.toml)",
        ["Layer", "Requirement"],
        [
            [
                "Language and tooling",
                f"Python {F['python']} (>= 3.12), uv, ruff {pins.get('ruff', '')}, pytest {pins.get('pytest', '')}",
            ],
            [
                "Data",
                f"pandas {pins['pandas']}, numpy {pins['numpy']}, pyarrow {pins['pyarrow']}, yfinance {pins['yfinance']}",
            ],
            [
                "Statistics and ML",
                f"statsmodels {pins['statsmodels']}, scipy {pins['scipy']}, scikit-learn {pins['scikit-learn']}, lightgbm {pins['lightgbm']}",
            ],
            [
                "NLP and LLM",
                f"sentence-transformers {pins['sentence-transformers']}, anthropic {pins['anthropic']}",
            ],
            [
                "App",
                f"streamlit {pins['streamlit']}, pyvis {pins['pyvis']}, authlib {pins['authlib']} (Google sign-in)",
            ],
            ["Reports", "Quarto with Typst (research reports); python-docx (this report)"],
            [
                "Automation",
                "GitHub Actions (CI, daily scan, monthly refit, intraday check, report)",
            ],
        ],
        [1.6, 4.8],
    )
    R.h2("Hardware Requirements")
    R.table(
        "Hardware requirements",
        ["Item", "Requirement"],
        [
            [
                "Development machine",
                "Apple M2 laptop with 8 GB RAM (used for every run in this report)",
            ],
            [
                "Hosted app",
                "Streamlit Community Cloud container; the running app uses about 205 MB of memory",
            ],
            ["App install size", "About 468 MB with only app/requirements.txt (no PyTorch)"],
            ["Network", "Broadband for price downloads, LLM labelling and live data"],
            ["Display", "Any modern browser; the layout adapts from phone width to desktop"],
        ],
        [1.8, 4.6],
    )
    R.h2("Requirements Rationale")
    R.table(
        "Rationale for the main requirements",
        ["Requirement", "Rationale"],
        [
            [
                "Freeze and hash the graph before tests",
                "Prevents the LLM or the team from adjusting links after seeing returns",
            ],
            ["Pre-register every test", "A test written after seeing results can be tuned to pass"],
            [
                "Date-clustered standard errors",
                "Shocks on the same day are correlated; i.i.d. errors would overstate significance",
            ],
            [
                "Walk-forward evaluation",
                "Each test year is scored by a model fitted on earlier years only",
            ],
            ["Free data sources", "Reproducible by any student; no paid licences"],
            [
                "App reads committed files only",
                "Runs anywhere the repository is cloned; no database needed",
            ],
        ],
        [2.6, 3.8],
    )
    R.h2("Risk Management")
    R.table(
        "Project risk factors",
        ["Risk", "Level", "Mitigation"],
        [
            [
                "LLM look-ahead (memory of later prices)",
                "High",
                "Name masking; post-cutoff split; frozen graph",
            ],
            [
                "Null results on liquid stocks",
                "High",
                "Feasibility power study first; report nulls as-is; volatility test pre-registered",
            ],
            [
                "yfinance changes or outages",
                "Medium",
                "Local price cache; retries; app handles missing data",
            ],
            ["LLM cost overrun", "Medium", "Hard spend cap checked before any call (max_usd)"],
            [
                "Private holdings exposed on a shared server",
                "High",
                "Session-only storage unless signed in; per-account files",
            ],
            [
                "Over-claiming in the product",
                "Medium",
                "Acceptance tests; withdrawn figures (T5) not shown",
            ],
            ["Broker API single-user limits", "Low", "CSV upload for any broker"],
        ],
        [2.6, 0.8, 3.0],
    )
    R.h2("Functional Specifications")
    R.h3("Interfaces")
    R.table(
        "Main interfaces exposed by the modules",
        ["Interface", "Action"],
        [
            ["make graph / python -m ripple.graph", "Build candidates, label pairs, freeze graph"],
            ["make study, make volatility", "Run the direction and volatility tests"],
            ["make model, make challengers", "Learned models and ML / neural-network challengers"],
            ["make evaluate", "Product acceptance tests T1-T8"],
            ["make app-data, make scan, make refit", "Fit app data, daily scan, monthly refit"],
            ["risk.forecast(sar, W, params)", "Tomorrow's chance of a big move per firm"],
            ["propagation.event(ticker, day, ...)", "Status of every linked firm since an event"],
            [
                "portfolio.book(holdings, risk, ...)",
                "Status, money figures and drivers per holding",
            ],
            ["make app", "Open the Streamlit application"],
        ],
        [3.0, 3.4],
    )
    R.h3("External, Internal and Communication Interfaces")
    R.bullets(
        [
            "**External:** Yahoo Finance (prices, intraday quotes, headlines), Google News RSS, SEC EDGAR "
            "(data.sec.gov submissions), Anthropic API (graph labelling), TradingView chart widget, Zerodha and "
            "Upstox (read-only holdings), Google OpenID Connect (sign-in), Telegram Bot API and SMTP (digest).",
            "**Internal:** committed files (graph/, app_data/, results/) are the contract between the offline "
            "pipeline, the daily scan and the app.",
            "**Communication:** HTTPS for all external calls; GitHub Actions commits updated app data to the "
            "repository, from which Streamlit Cloud redeploys.",
        ]
    )
    R.h3("Graphical User Interface and Interactions")
    R.para(
        f"The app has eight pages, chosen from a sidebar. A user signs in with Google, imports holdings from a "
        f"broker, uploads a CSV, or tries a sample book. {R.next_figure()} shows the portfolio home page; the "
        "others are shown in Chapter 7."
    )
    R.figure(
        SHOT / "home.png",
        "My ripple risk: book-level bad week, holdings in the path, chance of a big move",
        6.2,
    )
    R.h3("Sustainability, Quality Management and Security")
    R.bullets(
        [
            f"**Sustainability:** the graph is labelled once through the Batch API (half price) under a hard cap of "
            f"${F['lock']['config']['llm']['max_usd']:.0f} per run, and reused; daily jobs take minutes of CI time; "
            "the app reads small committed files instead of running a database.",
            "**Quality management:** ruff and pytest run on every push (CI); every test is pre-registered in "
            "docs/DECISIONS.md before it is run; every number in the reports is read from result files by code.",
            "**Security:** no secrets in git (.env and .streamlit/secrets.toml are ignored); broker access is "
            "read-only and tokens stay in memory; hosted visitors' holdings stay in their browser session unless they "
            "sign in, in which case they are stored under a hash of the e-mail address.",
        ]
    )


def chapter5(R, F):
    R.chapter_title("System Analysis and Design")
    R.h2("Design Considerations")
    R.bullets(
        [
            "**Separation of research and product.** Research code writes results; the product reads them. The same "
            "functions compute the numbers in both (for example the money bands).",
            "**Freeze before test.** The graph and every test design are fixed before outcomes are examined.",
            "**Files as the interface.** Committed CSV, Parquet and JSON files connect the pipeline, the scan and the "
            "app, so the app runs anywhere and every figure is auditable.",
            "**Plain language.** Users never see sigmas; moves are shown as % against the market and how rare they are.",
        ]
    )
    R.h2("Assumptions and Dependencies")
    R.bullets(
        [
            "Free data services stay available (Yahoo Finance, Google News RSS, SEC EDGAR).",
            "GitHub Actions runs the scheduled jobs on the default branch.",
            "Streamlit Community Cloud hosts the app from the repository.",
        ]
    )
    R.h2("General Constraints")
    R.bullets(
        [
            "One-week build window and free tiers only; a hard cap on LLM spend.",
            "A laptop with 8 GB of memory; models must fit and train in minutes.",
            "No investment advice: the product sizes risk and shows links, never recommends trades.",
        ]
    )
    R.h2("System Block Diagram")
    R.para(
        f"{R.next_figure()} shows the main blocks. The offline pipeline builds the frozen graph and runs the "
        "studies; GitHub Actions refreshes app data every weekday and refits the model monthly; the Streamlit app "
        "reads the committed files and calls external sources for live prices, headlines and filings."
    )
    R.figure(FIG / "fig_block.png", "Block diagram of the implemented system", 6.3)
    R.h2("System Architecture")
    R.para(
        f"The research pipeline is a sequence of stages, each writing its output to disk ({R.next_figure()}). "
        "Shaded stages are the ones that decide the outcome; the beige stages are outputs."
    )
    R.figure(FIG / "fig_research_flow.png", "Stages of the research pipeline", 6.2)
    R.para(
        f"The daily scan ({R.next_figure()}) runs on weekdays at 22:30 UTC, after both markets have closed. It "
        "scores alerts whose five-day window has passed, refits the per-link evidence, detects new shocks, "
        "writes alerts with random controls, recomputes tomorrow's risk and money bands, fetches headlines, sends "
        "the digest and commits the updated files."
    )
    R.figure(FIG / "fig_scan_flow.png", "Stages of the daily scan", 6.2)
    R.h2("Modules of the Project")
    R.table(
        "The four modules and their products",
        ["Module", "Input", "Output", "Main source files"],
        [
            [
                "1: Data and LLM graph",
                "Constituents, prices, descriptions",
                "Frozen graph, GRAPH.lock",
                "data/*, events.py, graph/*",
            ],
            [
                "2: Event study and tests",
                "Prices, frozen graph",
                "Results CSVs, figures",
                "studies/*",
            ],
            [
                "3: Risk models",
                "SAR, graph layers",
                "hawkes.json, bands.json, test results",
                "models/hawkes.py, models/product_tests.py, models/challengers.py, risk/forecast.py, risk/bands.py",
            ],
            [
                "4: Monitor and deployment",
                "App data, holdings, live sources",
                "Web app, alerts, digest",
                "app/*, pipeline/*, risk/portfolio.py, risk/propagation.py, live/*, ui/*",
            ],
        ],
        [1.5, 1.5, 1.5, 2.0],
    )
    R.h2("Low-Level Design")
    R.h3("Data model")
    R.para(
        f"The main records exchanged between modules are shown in {R.next_figure()}. A link row of the frozen "
        "graph becomes a weighted entry in one relation layer of the Hawkes model; the fitted parameters produce "
        "one risk row per firm, which is joined to the user's holdings."
    )
    R.figure(FIG / "fig_types.png", "Main data types of the system", 6.2)
    R.h3("Sequence of an event-ripple request")
    R.para(
        f"{R.next_figure()} shows what happens when a user opens the Event ripple page for a stock and a day. "
        "Stored history answers past days; after the last stored close the page switches to delayed live quotes."
    )
    R.figure(FIG / "fig_sequence.png", "Sequence of an event-ripple request", 6.2)
    R.h3("Data files and their references")
    R.para(
        f"All persistent data is in files under graph/ and app_data/ ({R.next_figure()}). The daily scan appends "
        "to the alert log and recent moves; the monthly refit rewrites hawkes.json and bands.json."
    )
    R.figure(FIG / "fig_files.png", "Data files and their logical references", 6.2)
    R.h2("UML Diagrams")
    for k, (code, name) in enumerate(MODULES, start=1):
        R.h3(f"{code}: {name}")
        R.figure(FIG / f"fig_uc_m{k}.png", f"Use case diagram of {code}", 5.8)
        R.figure(FIG / f"fig_act_m{k}.png", f"Activity diagram of {code}", 6.0)
    R.h2("Mapping of Source Files to Modules")
    pk = F["loc_by_pkg"]
    R.table(
        "Source packages (file and line counts from the repository)",
        ["Package", "Files", "Lines", "Module"],
        [
            ["src/ripple/data", pk["data"][0], n(pk["data"][1]), "1"],
            ["src/ripple/graph", pk["graph"][0], n(pk["graph"][1]), "1"],
            ["src/ripple/events.py", pk["events.py"][0], n(pk["events.py"][1]), "2"],
            ["src/ripple/studies", pk["studies"][0], n(pk["studies"][1]), "2"],
            ["src/ripple/models", pk["models"][0], n(pk["models"][1]), "3"],
            ["src/ripple/risk", pk["risk"][0], n(pk["risk"][1]), "3"],
            ["src/ripple/live", pk["live"][0], n(pk["live"][1]), "4"],
            ["src/ripple/pipeline", pk["pipeline"][0], n(pk["pipeline"][1]), "4"],
            ["src/ripple/ui", pk["ui"][0], n(pk["ui"][1]), "4"],
            ["src/ripple/config.py", pk["config.py"][0], n(pk["config.py"][1]), "all"],
            ["app/ripple_app.py, app/theme.css", 2, n(F["loc_app"] + F["loc_css"]), "4"],
            ["tests/", F["test_files"], n(F["loc_tests"]), "all"],
        ],
        [2.6, 0.8, 0.9, 1.2],
    )


def chapter6(R, F, phases):
    R.chapter_title("Project Plan")
    R.h2("Development Methodology")
    R.para(
        "The project followed an iterative, milestone-based process with a research twist: every test was "
        "written into docs/DECISIONS.md and committed before it was run, run once, and reported whether it passed "
        "or failed. Later phases were unlocked only when earlier gates passed (Phase 2 was locked until the "
        "feasibility gates passed). Each milestone ended with a summary, run commands and a list of problems."
    )
    R.h2("Project Schedule")
    R.para(
        f"The schedule below is taken from the repository's commit history ({F['commits']} commits from "
        f"{F['first_day']} to {F['last_day']}, of which {F['bot_commits']} are automated daily-scan commits). "
        f"{R.next_figure()} shows each phase from its first to its last commit."
    )
    R.figure(FIG / "fig_gantt.png", "Timeline chart of the project (from commit history)", 6.2)
    R.table(
        "Phase-wise execution schedule (from commit history)",
        ["Phase", "Start", "End", "Commits"],
        [
            [r.phase, f"{r.start:%d %b %H:%M}", f"{r.end:%d %b %H:%M}", r.commits]
            for r in phases.itertuples()
        ],
        [3.4, 1.1, 1.1, 0.8],
    )
    R.h2("Milestones")
    R.table(
        "Pre-registered milestones and their outcome",
        ["Milestone", "Outcome"],
        [
            ["Feasibility gates G1-G4", "All pass in the S&P 500 (primary)"],
            ["P2 direction test vs baselines", "No reliable direction effect in the S&P 500"],
            ["Volatility spillover test", "Pass in both markets"],
            ["P3 learned direction model", "No better than chance"],
            ["Indian options volatility trade", "Fail (options reprice immediately)"],
            ["Direction A (Indian mid/small caps)", "Signal replicates; does not cover costs"],
            ["Chain reactions (multi-hop)", "Pass in both markets"],
            ["Typed graph Hawkes model", "Pass in both markets"],
            ["Economic value of the forecast", "Fail (EWMA dominates daily risk)"],
            [
                "Product acceptance tests",
                "T1, T2 (v2), T3', T6, T8 pass; T5 fails; T7 not significant",
            ],
            ["ML and neural-network challengers", "None beats the Hawkes model"],
        ],
        [3.0, 3.4],
    )
    R.h2("Status Against the Plan")
    R.para(
        "All planned phases of the project brief are complete: the frozen graph, the feasibility study, the real "
        "study, the learned model, the app and the results report. The optional graph neural network was not "
        "built; the neural-network challenger (Chapter 10) covers the question of whether a neural model would "
        "help. The restatement-risk extension stopped at a feasibility count (Chapter 12)."
    )
