# Code guide: what happens where

This is a plain-language walk through Ripple, in the order the work actually happens:
data → shocks → the company map → the studies → the risk models → the daily scan → the app.
Each step names the file, the main functions, the command that runs it and where its output lands.

## The layout at a glance

```
src/ripple/
├── config.py            load + validate the YAML settings (configs/*.yaml)
├── data/                STAGE 1  the raw material
│   ├── prices.py            index members (NSE CSV, Wikipedia) and daily prices (yfinance, cached)
│   ├── coverage.py          data-quality gate G1 (history length, missing days)
│   └── company_text.py      company descriptions, name masking for the LLM
├── events.py            STAGE 2  market model, abnormal returns (AR/SAR), shock detection
├── graph/               STAGE 3  the company map (built once, then frozen)
│   ├── shortlist.py         sentence embeddings → candidate pairs
│   ├── labeller.py          LLM labels each pair (relation, direction, confidence, reason)
│   ├── freeze.py            build the graph file, hash everything into GRAPH.lock
│   └── __main__.py          CLI: python -m ripple.graph text|shortlist|label|freeze|verify
├── studies/             STAGE 4  pre-registered tests of the map
│   ├── feasibility.py       Phase 1 (is it testable?)   + power.py, feasibility_plots.py
│   ├── direction.py         P2 direction test vs baseline graphs (also shared prepare())
│   ├── graphs.py, stats.py  baseline/placebo graphs; hit rate and clustered errors
│   ├── volatility.py        do linked firms move MORE after a shock? (passes)
│   ├── chains.py            does it travel along the graph? (passes)
│   └── options.py, direction_a.py, niche.py   trading tests and coverage analysis
├── models/              STAGE 5  forecasting models and their validation
│   ├── hawkes.py            typed graph Hawkes model (the one the product uses)
│   ├── dataset.py, learn.py P3 learned direction model (logistic, LightGBM)
│   ├── challengers.py       LightGBM / neural-net challengers to the Hawkes model
│   ├── econ.py              economic-value test
│   └── product_tests.py     acceptance tests T1-T8 for every number the app shows
├── risk/                STAGE 6  the numbers a user reads
│   ├── forecast.py          tomorrow's chance of a big move per firm (applies hawkes.py)
│   ├── bands.py             money at risk: typical week / bad week (EWMA × FHS)
│   ├── portfolio.py         a user's holdings → status, money figures, drivers
│   ├── propagation.py       one event → every linked firm's status since then
│   └── evidence.py          per-link evidence, shrunk toward its relation's average
├── live/                live data adapters: quotes, news, filings, brokers, intraday, earnings
├── pipeline/            AUTOMATION: daily scan, monthly refit, app data, alerts, digest
│   └── __main__.py          CLI: python -m ripple.pipeline build|calibrate|backfill|scan|intraday|refit
└── ui/                  charts.py (Altair theme) and plain.py (moves in plain words)
app/ripple_app.py        the Streamlit app (reads committed files + live adapters)
tests/                   offline tests, one file per area
```

Data folders (not code): `graph/` (frozen map), `app_data/` (what the app reads, refreshed
daily), `results/` (study outputs), `data/` (price cache, gitignored).

---

## 1. The data

**What:** two universes, the S&P 500 (primary) and the Nifty 200 (secondary). For each we need
the list of members, daily prices, and a short business description of every company.

- Members and prices: [data/prices.py](../src/ripple/data/prices.py)
  - `fetch_constituents()` reads the NSE CSV (Nifty 200) and the Wikipedia table (S&P 500).
  - `download_prices()` pulls adjusted daily prices from Yahoo (yfinance) in batches;
    `load_or_download()` caches them in `data/raw/` so reruns are offline.
- Is the data good enough? [data/coverage.py](../src/ripple/data/coverage.py)
  - `ticker_coverage()` measures history length and missing days (zero volume counts as missing);
  - `gate_g1()` keeps stocks with ≥ 5 years and < 5% missing (gate **G1**).
- Descriptions: [data/company_text.py](../src/ripple/data/company_text.py)
  - `fetch_descriptions()` saves each firm's description to `graph/company_text_{u}.csv`;
  - `mask_names()` replaces the firm's own names with "Firm A"/"Firm B" before the LLM sees them.

Settings live in [configs/feasibility.yaml](../configs/feasibility.yaml), loaded by
[config.py](../src/ripple/config.py) `load_config()`.

## 2. What we did with the prices: shocks

**Idea:** a stock's move only counts as a *shock* if it is large compared to what the market
explains. [events.py](../src/ripple/events.py):

- `market_model()` — for every stock and day, regress the stock on the index over days
  t-250…t-30; abnormal return **AR** = actual − predicted, **SAR** = AR ÷ its usual size.
- `market_wide_days()` — days when the whole market moved (index > 2σ or > 10% of stocks
  shocked) are excluded, because then nothing is firm-specific.
- `detect_events()` — a shock is |SAR| ≥ 3 on a non-market-wide day, at least 20 days after
  the stock's previous shock.

## 3. How we built the map (the company-linkage graph)

**Idea:** let an LLM read pairs of company descriptions and say how the two firms relate, then
freeze the answers *before* looking at any returns (so nothing can be tuned to the results).
Command: `make graph` → `python -m ripple.graph ...` ([graph/__main__.py](../src/ripple/graph/__main__.py)).

1. **Shortlist** — [graph/shortlist.py](../src/ripple/graph/shortlist.py): `embed()` turns each
   description into a vector (all-mpnet-base-v2); `candidate_pairs()` takes each firm's 10 most
   similar firms plus its 5 most similar same-sector firms. Output `graph/candidates_{u}.csv`.
2. **Label** — [graph/labeller.py](../src/ripple/graph/labeller.py): `build_prompts()` (names
   masked), `check_budget()` (refuses to start if the worst-case cost is over the cap),
   `label_pairs()` (Claude Haiku via the Batch API, answers cached by pair + prompt version),
   `parse_label()` (validates the JSON: relation, direction, sign, confidence, reason).
   Output `graph/labels_{u}.jsonl`.
3. **Freeze** — [graph/freeze.py](../src/ripple/graph/freeze.py): `build_graph()` writes
   `graph/llm_graph_{u}.csv`; `write_lock()` stores the SHA-256 of every input and output in
   `graph/GRAPH.lock`; `verify_lock()` (and a test) fail if any frozen file changes.

## 4. The studies (does the map mean anything?)

Every study was written into [docs/DECISIONS.md](DECISIONS.md) before it was run, and run once.

| Question | Code | Command | Output | Result |
|---|---|---|---|---|
| Is it testable at all? (gates G1-G4) | [studies/feasibility.py](../src/ripple/studies/feasibility.py), [power.py](../src/ripple/studies/power.py) | `make feasibility` | `results/feasibility/` | all gates pass |
| Do linked firms move the **same way**? | [studies/direction.py](../src/ripple/studies/direction.py) `run_universe()`, [stats.py](../src/ripple/studies/stats.py), [graphs.py](../src/ripple/studies/graphs.py) | `make study` | `results/prototype/results.csv` | no (S&P 500) |
| Do they move **more** than usual? | [studies/volatility.py](../src/ripple/studies/volatility.py) | `make volatility` | `vol_*.csv` | yes, both markets |
| Does it travel along chains? | [studies/chains.py](../src/ripple/studies/chains.py) | `python -m ripple.studies.chains` | `chains_*.csv` | yes |
| Can it be traded? | [options.py](../src/ripple/studies/options.py), [direction_a.py](../src/ripple/studies/direction_a.py) | see Makefile | `options_*`, `direction_a/` | no, after costs |

`direction.py` also holds `prepare()` (prices + SAR + shocks for a universe) and
`build_graphs()` (the LLM graph plus the industry, embedding, co-movement and shuffled
baselines); later steps reuse both.

## 4b. Auditing the map without labels (research add-on)

[research/graph_audit.py](../src/ripple/research/graph_audit.py) scores any version of the graph
by its predictive validity (PVS): `Audit.pvs()` fits the graph Hawkes model walk-forward and
returns its gain over the no-graph model. `rewire()` damages the graph by known amounts (E1),
`scramble_types()` shuffles relation labels (E2), `confidence()` and `consistency()` compare
equal-sized link subsets (E3, E4), `swap_labels()` re-asks the LLM with the firms swapped.
`controls.py` runs the fairness checks. The order-swap filter
([graph/refine.py](../src/ripple/graph/refine.py)) is research only; the app uses the original map.
Command: `make audit`; output `results/research/`.

## 5. The models

- [models/hawkes.py](../src/ripple/models/hawkes.py) — the propagation model the product uses.
  `layer_matrices()` turns the graph into one matrix per relation type; `drivers()` and `decay()`
  build "recent events of my neighbours"; `walk_forward()` fits on earlier years and scores the
  next; `gain_test()` compares against the same model without the graph. Run with
  `python -m ripple.models.hawkes`.
- [models/challengers.py](../src/ripple/models/challengers.py) — LightGBM and a neural net on the
  same task (`make challengers`). Neither beats the Hawkes model.
- [models/product_tests.py](../src/ripple/models/product_tests.py) — `make evaluate`: calibration
  (`ece()`), VaR backtests (`kupiec()`, `christoffersen()`) for every figure the app shows.
- [models/learn.py](../src/ripple/models/learn.py) + [dataset.py](../src/ripple/models/dataset.py) —
  the P3 direction model (`make model`).

## 6. The numbers the app shows

- [risk/forecast.py](../src/ripple/risk/forecast.py) `forecast()` — tomorrow's chance of a big move
  per firm, how much of it comes through graph links; `fit_platt()` calibrates the 5-day chance.
- [risk/bands.py](../src/ripple/risk/bands.py) — `ewma_vol()` and `quantiles()` give the typical
  week (±q68·vol·√5) and bad week (q05·vol·√5) in money.
- [risk/portfolio.py](../src/ripple/risk/portfolio.py) `book()` — holdings → status (in path /
  watch / normal), money figures, drivers.
- [risk/propagation.py](../src/ripple/risk/propagation.py) `event()` — for one shock, every linked
  firm's move since then, status and fade time.
- [risk/evidence.py](../src/ripple/risk/evidence.py) — per-link evidence (the learning loop).

## 7. The daily scan (automation)

[pipeline/__main__.py](../src/ripple/pipeline/__main__.py) is the "main" of the live system:

- `build()` / `calibrate()` / `backfill()` — `make app-data`: fit the Hawkes model and money
  bands on full history, write `app_data/{u}/`.
- `scan()` — `make scan`, and every weekday at 22:30 UTC in
  [.github/workflows/monitor.yml](../.github/workflows/monitor.yml): score old alerts
  ([pipeline/alerts.py](../src/ripple/pipeline/alerts.py) `score()`), refit link evidence, detect
  new shocks, write alerts with random controls (`make_alerts()`), recompute risk
  (`write_risk()`), fetch headlines ([live/news.py](../src/ripple/live/news.py)), send the digest
  ([pipeline/notify.py](../src/ripple/pipeline/notify.py) `deliver()`), commit `app_data/`.
- `refit()` — `make refit`, 1st of each month ([refit.yml](../.github/workflows/refit.yml)).
- `run_intraday()` — market-hours check ([intraday.yml](../.github/workflows/intraday.yml)).

## 8. The app

[app/ripple_app.py](../app/ripple_app.py) (`make app`) reads the committed files through
[pipeline/appdata.py](../src/ripple/pipeline/appdata.py) `load()`, and calls the live adapters in
[live/](../src/ripple/live) (quotes, news, filings, brokers). Each page is an `elif page == ...`
block: `home` (book risk), `stocks`, `news`, `event` (uses `propagation.event()`), `shocks`,
`map` (pyvis), `score`, `method`. Charts come from [ui/charts.py](../src/ripple/ui/charts.py);
moves are written in plain words by [ui/plain.py](../src/ripple/ui/plain.py). Deep links:
`?page=stocks`, `?demo=1` (sample book).

## Where is `main`?

| Entry point | What it runs |
|---|---|
| `python -m ripple.studies.feasibility` (`make feasibility`) | Phase 1 feasibility studies |
| `python -m ripple.graph <step>` (`make graph`) | build / label / freeze the map |
| `python -m ripple.studies` (`make study`) | P2 direction study |
| `python -m ripple.studies.volatility` (`make volatility`) | volatility spillover test |
| `python -m ripple.studies.chains`, `.options`, `.direction_a`, `.niche` | other studies |
| `python -m ripple.models` (`make model`) | P3 learned model |
| `python -m ripple.models.hawkes` | graph Hawkes study |
| `python -m ripple.models.econ` | economic-value test |
| `python -m ripple.models.product_tests` (`make evaluate`) | acceptance tests |
| `python -m ripple.models.challengers` (`make challengers`) | ML / neural-net challengers |
| `python -m ripple.pipeline <step>` (`make app-data`, `scan`, `refit`) | live pipeline |
| `python -m ripple.live.filings ciks\|count` | SEC helper steps |
| `streamlit run app/ripple_app.py` (`make app`) | the web app |
| `make test` | the offline test suite |
