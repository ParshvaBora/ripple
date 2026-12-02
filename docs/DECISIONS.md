# Decisions log

Every non-obvious choice is recorded here with its date and reason. Changes to gate
thresholds must be made, and logged here, before the relevant results are seen.

## 2026-11-25: Phase 1 setup

- **Repo location.** The enclosing git repo was the user's home folder, so the project
  now has its own repo (`git init` in the project folder). The specs were moved from the
  project root into `docs/` to match CLAUDE.md.
- **Folder name not changed yet.** The current folder name ends in a dot and a space.
  Renaming it is still recommended but was deferred because it would break the open
  working session. All Makefile and CI paths are relative, so the name doesn't affect
  the build.
- **Tooling.** Dependencies are managed by uv, with exact `==` pins in `pyproject.toml`
  plus `uv.lock`. CI runs `uv sync --locked`.
- **Phase 1 dependencies.** Only the Phase 1 stack (pandas, numpy, statsmodels,
  yfinance) plus the plumbing it needs: matplotlib (figures), pyarrow (parquet price
  cache), pyyaml (config). The Phase 2 libraries (scikit-learn, LightGBM,
  sentence-transformers, networkx, Streamlit) are deferred until Phase 2 is unlocked.
- **Primary statistic (agreed).** Sign hit-rate on CAR[1,5], with date-clustered
  (block-bootstrap) intervals, because same-day events are correlated. Effects are
  planted in basis points and also reported as hit-rate percentage points. A CAR t-test
  is reported alongside.
- **Primary shock threshold.** The pass gates are evaluated at 3σ. 2.5σ and 4σ are
  reported as sensitivity checks.
- **Universe choice (agreed).** All studies run on both Nifty 200 and S&P 500. The
  universe is chosen at the gate summary table.
- **Report and CI (agreed).** `make feasibility` runs locally and writes small results
  files to `results/`, which are committed. CI renders the report from those files
  without downloading data. Quarto renders the PDF with Typst (no LaTeX).
- **Market proxy.** `^NSEI` (Nifty 50) and `^GSPC` are the starting market-model
  benchmarks. Both are to be confirmed in the data check (M2).
- **Market-wide day rule (starting values).** A day is dropped if |index return| > 2σ or
  if more than 10% of the universe shocks that day. Same-source events within 20 trading
  days of each other are dropped. These are set in `configs/feasibility.yaml`.
- **`make graph` / `make app`** print LOCKED and exit with an error, because they belong
  to Phase 2.
- **Python 3.12+.** The pinned numpy (2.5.5) needs Python 3.12 or newer, so
  `requires-python` is `>=3.12`. This is still within the spec's "3.11+".

## 2026-11-25: M2 data check

- **Sources.** Nifty 200 constituents come from the NSE CSV. It has a coarse `Industry`
  column (about 20 groups), which is used as both sector and industry. S&P 500
  constituents come from the Wikipedia table (GICS Sector and Sub-Industry). Yahoo
  tickers use `-` in place of `.` (for example BRK.B becomes BRK-B). Both lists are
  saved to `results/constituents_*.csv` as the universe snapshot (survivorship bias:
  these are the current members).
- **Prices.** yfinance 1.8.0 `download` with `auto_adjust=True`, in batches of 100.
  Failed tickers are retried once. Prices are cached in `data/raw/` (git-ignored);
  `--refresh` re-downloads them. The config `end` date is exclusive, so it was changed
  to 2026-01-01 before any results were seen; data runs to 2025-12-31.
- **Explicit pins for requests and lxml.** Both were already installed as yfinance
  dependencies. They're now listed in `pyproject.toml` because our code imports them
  directly (pandas `read_html` needs lxml).
- **Missing-day definition.** A day counts as missing if it is a market-index trading
  day inside the ticker's first-to-last span where the close is NaN or the volume is 0.
  The zero-volume rule matters in practice: yfinance stitches predecessor histories
  with zero volume for SW, FERG and AMCR (30–50% zero-volume days). G1 excludes them.
- **Traded value.** Adjusted close × volume, median over valid days, in local
  currency (INR or USD). It's only used to describe liquidity, so no FX conversion.

## 2026-11-25: M3 study design (written before results were seen)

- **Config additions, made before any study results.** `share_sigma: 2.0` (the |SAR|
  level that counts as "shocked" for the market-wide-day rule). A finer planted-effect
  grid (0–200 bps, 12 points) so the MDE isn't driven by grid spacing. Scaling sizes now
  include 1600 events, with 10 random subsets × 40 sims per size.
- **Study universe.** Only tickers that pass G1 are used for Studies 2–6.
- **Market model.** Rolling OLS of each stock's daily simple return on the index
  return, with parameters from days [t−250, t−30] (at least 200 observations). AR uses
  each day's own pre-event parameters (a rolling market model). SAR = AR / residual sd.
- **Clean events.** Drop market-wide days. Require 10 days before and 20 after. Per
  source, keep an event only if it is ≥20 trading days after the previous *kept*
  event (greedy). G2 counts clean events that have at least one PROXY-linked firm.
- **PROXY graph.** Firms are linked if they share a `group_column` label (NSE Industry
  for Nifty, GICS Sub-Industry for S&P). The predicted sign is the source shock's sign.
- **Phase 1 never measures the real effect.** In the power study the shock signs are
  randomised in every simulation, so the baseline effect is exactly zero by
  construction. Real CARs, dates and link structure are kept, which preserves
  volatility and cross-correlation. The planted effect δ bps is added to CAR[1,5] in the
  (random) predicted direction. The real PROXY hit rate is a Phase 2 result.
- **Inference.** Date-clustered (Liang–Zeger) standard errors computed analytically.
  This was chosen over the block bootstrap agreed in the M1 plan because the
  simulations need thousands of tests; the two are equivalent in large samples. Tests
  are one-sided at α = 0.05. The power curve's CI bands are Wilson intervals across
  simulations. MDE is the smallest δ with power ≥ 0.8 (linear interpolation), and it is
  converted to hit-rate pp as the mean simulated lift at that δ.
- **G3 operationalised.** For each null (shuffled edges = industry labels permuted
  across firms; random dates = valid non-market days drawn at random, with the sign of
  the source's AR on that day), the 2.5–97.5 percentile band of the null hit rate must
  contain 0.5. Rejection rates at 5% are reported too.
- **Gate settings.** G2, G3 and G4 are evaluated at 3σ on CAR[1,5]. Results at 2.5σ,
  4σ and CAR[1,20] go in `results/mde.csv` as sensitivity checks.

## 2026-11-25: M3 finding, awaiting user decision

- **Nifty 200 fails G3 (shuffled-edges null).** The mean null hit rate is 0.490 and 82%
  of permutations reject. Cause: Nifty abnormal returns are right-skewed (median
  CAR[1,5] −19 bps, mean ≈ 0, only 47.7% positive) and 71% of 3σ shocks are positive,
  so the raw hit rate sits below 0.5 even for unrelated firms. S&P 500 is sign-balanced
  (48% positive shocks) and passes. This is a property of the raw hit-rate statistic,
  not a code bug. The power study (G4) isn't affected because it randomises shock signs.
  Gates are reported as pre-set. No method change has been made; the options are with
  the user.

## 2026-11-25: G3 resolution (user-approved, made after seeing M3 results)

- **Primary universe = S&P 500.** It is the only universe that passed all four gates
  under the statistic as pre-set (`primary_universe` in the config). Nifty 200 stays as
  a secondary universe.
- **Primary statistic changed to the sign-balanced hit rate**, 0.5 × (up-shock hit rate
  + down-shock hit rate), with a date-clustered SE from each pair's linearised influence.
  It is exactly 0.5 under no effect even when CARs are skewed and shocks are mostly one
  sign. This change was made *after* seeing results, so the report must show the
  original raw-hit-rate G3 failure for Nifty (kept in `null_summary.csv` as
  `raw_mean_hit_rate` / `raw_contains_half`). It is fixed in advance for Phase 2.
- **Outcome after the change.** Nifty shuffled-edges null mean is 0.501 (rejection
  1.8%), and G3 passes for both universes. MDE is essentially unchanged (Nifty 1.09 pp,
  S&P 1.08 pp).
- **Remaining caveat.** The Nifty random-dates null rejects 8.2% at a nominal 5%, so
  the Nifty standard errors are slightly too small. A likely cause is overlapping CAR
  windows on nearby dates combined with the dense PROXY graph. This is reported as a
  limitation, and it's one more reason S&P is the primary universe.

## 2026-11-25: M4 report

- **Figures are generated at render time** from the `results/*.csv` files by calling
  `ripple.feasibility.plots`, so captions, labels and cross-references are Quarto's own,
  and Typst never has to read image files outside `reports/`. The PNGs in
  `results/figures/` are kept as quick-look copies.
- **Every number in the report text is an inline `{python}` expression**. Tables use a
  10-line Markdown helper rather than adding `tabulate`.
- **Report dependencies**: a `report` dependency group (ipykernel, nbclient, nbformat,
  pinned). `make setup` installs every group.
- **CI** (`report.yml`) renders from the committed `results/` folder (about 0.9 MB),
  with no download, and deploys to GitHub Pages: the HTML becomes `index.html` and the
  PDF is linked alongside it. Repo Settings → Pages → Source must be set to "GitHub
  Actions".

## 2026-11-25: Phase 2 unlocked

- The project owner unlocked Phase 2 (prototype) after all Phase 1 gates passed in the
  primary universe (S&P 500). Fixed for Phase 2: the sign-balanced hit rate, 3σ events,
  CAR[1,5] as the primary horizon (CAR[1,20] secondary), date-clustered SEs, S&P 500
  primary and Nifty 200 secondary.

## 2026-11-25: P1 LLM graph builder design

- **Literature basis (2025+, per project guidance).** The two-stage design follows Huang,
  Fan, Hu & Ye (2026), *Cross-Stock Predictability via LLM-Augmented Semantic Networks*,
  arXiv 2604.19476:
  - candidate edges by cosine top-K on text embeddings, symmetrised;
  - an LLM classifies each pair into {competitor, supply_chain, complementary,
    substitute, peer, unrelated};
  - firm names are anonymised as Firm A / Firm B to limit recall of memorised,
    ticker-specific knowledge.
  Related 2025+ work: Zhou et al. (FinNLP 2025), zero-shot LLM extraction of stock
  relationship graphs; InterCorpRel-LLM (arXiv 2510.09735); LLM firm-network
  reconstruction (arXiv 2605.15842); point-in-time LLM economic graphs
  (arXiv 2607.15640).
- **Differences from the paper.**
  - Text: yfinance business summaries (free and available for both markets) instead
    of 10-K sections.
  - Candidates: top-10 by embedding plus top-5 in the same sector (the spec asks for
    about 15 per firm), rather than top-5 alone.
  - Extra output fields required by our spec: direction, expected sign, confidence and
    a one-line reason. The paper gives no label definitions, so ours are written in
    `labeller.py`.
- **Embedding model.** `sentence-transformers/all-mpnet-base-v2` (768-d, matching the
  paper's dimension). Embeddings aren't committed; they are reproducible from the
  committed texts.
- **Same-firm pairs.** Pairs with near-identical descriptions (cosine ≥ 0.999: GOOG/GOOGL,
  NWS/NWSA, FOX/FOXA) are excluded, because share classes of one firm co-move by
  construction. Phase 2 baselines will drop the same pairs. (The Phase 1 PROXY graph
  included them; Phase 1 is frozen and is not changed.)
- **LLM.** Claude Opus 5.5, effort `low`, through the Message Batches API (50% price).
  Structured JSON output is enforced by a JSON schema. Sampling parameters
  (`temperature`) are not accepted by this model, so labels are not guaranteed to be
  deterministic. Caching by pair and prompt-version hash makes the frozen labels the
  single source of truth. Server-side refusal fallbacks can't be used in batches, so
  refusals are recorded as `refused` and counted.
- **Coverage.** 659 of 660 firms have a description (FISV has none and gets no links).
  Candidate pairs: 3,580 for S&P 500 and 1,323 for Nifty 200.
- **Known leak.** Masking removes firm names and tickers but not product names
  (e.g. "GeForce"), so the LLM can sometimes still identify a firm. This is the same
  limitation as the paper, and the post-cutoff split in P2 is the check for it.
- **LLM provider switched to local Ollama** (user choice: no paid API). Model `qwen3:4b`
  (Qwen3, 2025), the largest recent open model that runs comfortably on the 8 GB M2 used
  here; thinking mode is off and output is constrained to the same JSON schema, at
  temperature 0. A 4B model is weaker than a frontier model, so the 50-pair trial is
  checked by hand before the full run. The Anthropic path stays in the code, unused.
- **Ollama trial result (qwen3:4b, 50 S&P pairs, 4 min).** Not usable as-is. Reasons
  often contradicted the label (e.g. AAPL–AVGO: reason says "supplier-customer", label
  `competitor`); expected_sign was 0 for 49/50 and confidence `high` for 48/50. A second
  trial with `reason` placed first in the schema was worse: the model copied the prompt's
  instruction text into `reason` for 40/50 pairs. That change was reverted. Trial rows
  are in `graph/labels_sp500.jsonl`; a different model or prompt gets a new version hash,
  so they are ignored automatically.
- **LLM: Claude Haiku 5.5 via the API, with a hard spend cap** (replaces Opus 5.5 and
  the failed local qwen3:4b). Free options were checked (Nov 2026): Gemini's free tier
  and Groq's allow too few requests or tokens per day for 4,903 pairs (weeks of runs),
  and a Google AI Pro subscription does not include API quota. Haiku 5.5 is Anthropic's
  low-cost classification model ($0.10 / $0.50 per MTok); thinking is disabled for this
  single-label task. Worst-case cost from `estimate_usd` (≈3 chars/token, full
  `max_tokens` of output billed): $1.18 (S&P) + $0.43 (Nifty) via Batch. `max_usd` in
  the config is a per-run cap: the run refuses to start if the worst case is above it,
  and sync runs stop once measured spend passes it.

## P2 - real event study

- **Sign rule A** (user choice): every LLM link predicts "moves the same way" except the
  links the LLM marked -1. Baselines predict +1 for every link. The LLM's own sign calls
  are tested separately (links where it gave +1/-1 vs "unclear").
- **Same events, same rules as Phase 1.** Market model, 3σ threshold, market-wide-day
  filter, 20-day gap and horizons are read from `configs/feasibility.yaml` unchanged.
  Only the price window is extended (to 2026-11-25, separate cache `data/raw_prototype`),
  over the Phase 1 G1 tickers.
- **Test sample starts 2017-01-01**, the first year with a full prior-year co-movement
  graph, so every graph is tested on the same events.
- **Baselines.** Industry = the Phase 1 PROXY graph as it is (not size-matched; it is
  the reference). Embedding = the top-N most similar descriptions overall, where
  N = number of LLM links (matched in total, not per firm). Co-movement = for each year,
  the top-N pairs by abnormal-return correlation in the previous year only (no
  look-ahead). LLM-rejected = shortlist pairs the LLM labelled `unrelated`: it isolates
  what the labelling step adds over the shortlist. Same-firm share-class pairs are
  dropped from every graph.
- **Random placebo** = 200 copies of the LLM graph with firm names shuffled (keeps the
  number of links per firm and the network shape). Reported as a 95% band and a
  one-sided permutation p-value.
- **LLM vs baseline** = paired difference on the same events, SE clustered on the union
  of event dates (both graphs share dates, so their errors are correlated).
- **Primary result** = S&P 500, CAR[1,5], sign-balanced hit rate (as pre-set in Phase 1).
  CAR[1,20], Nifty 200, the pre/post-cutoff split and the breakdowns by relation,
  confidence and LLM sign are secondary/exploratory: 2 universes x 2 horizons x 4
  baselines x 2 statistics = 32 comparisons, so single |z| near 2 are not claims.
- **Post-cutoff split** (events from 2026-07-01, after the LLM's training data) is a
  small sample (a few hundred S&P events), reported as a robustness check only.

## P3 - learned model

- **Rows** = every (source event, shortlist pair) in both directions, including pairs
  the LLM rejected, so the models can learn whether the LLM's label matters.
  **Target** = the peer's CAR[1,5] has the same sign as the shock (base rate ~0.50).
- **Features**, all known at the close of the shock day: LLM link / relation /
  confidence / sign, which side of a supply-chain link the shocked firm is on,
  description cosine, same sector / industry, previous-year abnormal-return
  correlation of the pair, |SAR| and direction of the shock, and the peer's own
  abnormal return on the shock day.
- **Walk-forward by calendar year**: train on 2017..Y-1, test on Y, for 2019-2026.
  LightGBM settings are fixed and conservative (300 trees, 15 leaves, 200 rows per
  leaf); nothing is tuned on test years. Logistic regression uses standardised
  features and C = 1.
- **Rule baseline** = P2 rule A as a score (+1 linked, -1 LLM-negative, 0 rejected).
- **Evaluation**: pooled out-of-sample AUC with a 95% bootstrap CI over event days;
  log loss vs the training-period base rate; and the P2 hit-rate statistic when
  following each model's direction call (all rows, and the 10% most confident per
  test year). The rule has no "most confident 10%" (all linked pairs score the same).
- `scikit-learn==1.9.1` (already installed through sentence-transformers) and
  `lightgbm==4.7.0` added and pinned. No GNN (optional stretch goal in the brief).

## Volatility spillover test - pre-registered (written and committed before any run)

New hypothesis, added after P2/P3 found no reliable *direction* effect (so it is a
second, separately labelled test, not a re-analysis of the first).

- **H1:** after a source shock, firms linked in the LLM graph move *more than usual*
  (either way) over days 1-5, beyond what random links show.
- **Measure per (event, linked peer):** excess abnormal volatility
  `x = mean |SAR| over days [1,5]  -  mean |SAR| over days [-60,-11]`, where SAR is the
  peer's market-model standardised abnormal return (parameters estimated before each
  day, no look-ahead). Pairs with any missing day are dropped.
- **Same events and graphs as P2** (3σ shocks from 2017-01-01, market-wide days
  excluded; LLM, Industry, Embedding, Co-movement, LLM-rejected).
- **Primary test:** S&P 500, days [1,5], LLM graph mean x vs 200 node-shuffled copies of
  the LLM graph (one-sided permutation p-value; a random peer on the same days absorbs
  market-wide volatility). Date-clustered SE reported alongside.
- **Secondary:** Nifty 200; days [1,20]; paired LLM-minus-baseline differences (SE
  clustered on event dates); by relation type. Treated as exploratory.
- **Pass:** primary permutation p < 0.05. Reported as-is either way.
- **Ran as registered** (`make volatility`, results in `results/prototype/vol_*.csv`,
  `fig_p8_volatility.png`). No setting was changed after the first run. Units are
  standardised |abnormal return|; the summary converts them to "% above the peer's
  normal" using the peer's own baseline window.

## P4 - Exposure Monitor with a learning loop (user chose approach A)

- **Product claim:** a risk map, not a signal. It shows which firms are linked to a new
  shock, why (LLM reason), and how much *extra movement* (either direction) that link
  has brought after past shocks - the only effect that passed a test.
- **Per-link evidence** = empirical-Bayes shrinkage of each directed link's excess
  volatility toward its relation-type average (normal-normal, method of moments).
  Links with little history lean on the relation average; more shocks -> more weight on
  their own record. Checked walk-forward by year (`results/prototype/p4_evidence_eval.csv`).
- **Alerts** = one per (shock, linked firm), logged in `app_data/alerts_{u}.csv` and
  scored 5 trading days later with the pre-registered measure. Each alert gets a
  deterministic random **control** (a firm with no LLM link to the shocked firm) scored
  on the same days, so the scorecard compares like with like.
- **Simulated alerts** from 2026-07-01 (after the LLM's training cutoff) use evidence
  fitted only on earlier events, and are labelled `simulated` everywhere. Live alerts
  start with the first daily scan (2026-11-26). Gap: shocks between the end of the
  backfill (events need 20 later days in the study data) and the first scan's 5-day
  catch-up window are in neither log.
- **Live scan** recomputes the market model on the last 800 calendar days of prices
  (same estimation window and shock rules as the study). The GitHub Action runs on
  weekdays at 22:30 UTC on the default branch and commits `app_data/`.
- **App reads only committed files** (graph/, app_data/, results/prototype/), so it
  runs anywhere the repo is cloned. `ar.parquet` (float32 abnormal returns, ~10 MB for
  both markets) powers the event replay. Dependencies: `streamlit==1.67.0`,
  `pyvis==0.3.2`.

## P5 - results report

- **Separate file, not appended** (`reports/results.qmd`). The spec says "appended to the
  report"; a second short-paper document keeps the Phase 1 feasibility report exactly
  as delivered and gives deliverable (4), "results suitable for a short paper", its own
  file. `make report` renders both; the Pages workflow publishes both.
- Every number is read at render time from `results/prototype/` and `app_data/`; the
  scorecard table therefore updates as the daily scan scores new alerts.
- Figures are shown from code cells (Typst cannot read images outside `reports/`).
- References checked against the sources (2026-11-28): exact titles and authors are
  used. arXiv:2606.29290 (supply-chain propagation of text signals) was withdrawn by
  its author and is no longer cited. Huang et al. (2026) is described from its abstract
  (LLM filters edges of a 10-K-embedding network), not more specifically.

## Monitor v2 - daily refit, headlines, delivery; coverage analysis

- **Evidence refit runs daily inside the scan** (was manual). Order each weekday: score
  alerts whose 5-day window has passed -> refit per-link evidence on the build history
  (`app_data/{u}/link_history.parquet`) plus every scored *live* alert -> detect new
  shocks -> alert with the refreshed evidence. Simulated alerts are never added (they
  are already in the history), and live alerts dated on or before the last history date
  are skipped, so nothing is counted twice. Refit costs seconds.
- **Refit speed is not alert speed.** Alerts go out the same evening as the shock either
  way; the refit only changes how much weight each link's own record gets. A link's
  outcome is known 5 trading days after a shock, so daily is the most frequent refit
  that can add information.
- **Headlines** for each new live shock come from Yahoo Finance via yfinance (free, no
  key, ~10 most recent stories per ticker). Only stories that name the firm or its
  ticker are kept; up to 3 dated from the day before to two days after the shock, else
  the latest one, flagged as not dated to the shock. Indian coverage is thin (often
  earnings-call summaries); a second source (e.g. Google News RSS) is a possible addition.
- **Delivery**: a digest of new shocks (headline + top 5 linked firms by expected extra
  movement + disclaimer) to Telegram (Bot API) and/or email (SMTP, TLS), configured only
  by environment variables / repository secrets; missing settings skip that channel;
  nothing is sent on days with no new shocks. Optional `RIPPLE_WATCHLIST` limits it to
  shocks touching listed tickers (the portfolio-adaptive version comes later).
- **Coverage analysis** (`python -m ripple.study.niche`, `results/prototype/niche_*.csv`)
  is exploratory, not pre-registered: splits by liquidity tercile (Phase 1 median traded
  value) of the linked and the shocked firm, by sector, and the day-by-day decay of the
  excess movement. Used to choose where to extend coverage, not as evidence on its own.
- **Google News RSS added as a headline source** (free, keyless, date-filtered search:
  `"<company name>" after:<day-1> before:<day+3>`). Indian shocks query Google first
  (much wider Indian coverage: Reuters, Economic Times, Business Standard, Moneycontrol),
  US shocks query Yahoo first; the other source fills in when the first has nothing
  dated to the shock. Stock-quote pages are dropped. On the first live week, Indian
  shocks with a story dated to the shock went from 2 of 6 (Yahoo) to 6 of 6. Short
  tickers can still match unrelated stories (e.g. "DLF"); each headline shows its source.

## Volatility trade in Indian stock options - pre-registered (committed before any run)

Question: is the extra movement of linked firms after a shock (volatility test, passed)
*already priced* in their options? If not, buying their volatility is an arbitrage.

- **Data:** NSE F&O daily bhavcopy (free; UDiFF format, older format as fallback),
  stock options only (`STO` / `OPTSTK`). Cached under `data/` (git-ignored).
- **Events:** Nifty 200, same 3σ shocks and LLM graph as P2, dated 2019-01-01 onward.
  Rows: (event, LLM-linked firm) where the linked firm has listed stock options.
- **Contract:** for each firm, the nearest expiry falling after day 5; the at-the-money
  strike = the strike where call and put closing prices are closest, among strikes
  where both traded (volume > 0) on the entry day.
- **Timing:** the scan detects a shock after the day-0 close, so entry is the **day-1
  close** (primary) and exit the **day-5 close**. Exit uses the close if the option traded
  that day, else NSE's settlement price (flagged). Secondary: entry at the day-1 open.
- **Straddle return** = (call + put at exit) / (call + put at entry) - 1.
- **Control:** for each row, a deterministic random firm with options and *no* LLM link
  to the shocked firm, same days, same contract rules.
- **Costs:** 2% of premium per side per straddle (4% round trip each); sensitivity at
  1% and 3%.
- **Primary test:** relative-value trade - long the linked firm's straddle, short the
  control's - net return = r_linked - r_control - 2 x round-trip cost. Mean over rows,
  SE clustered by event date. **Pass:** mean > 0, one-sided p < 0.05.
- **Secondary (reported either way):** the same without costs (is volatility
  mispriced at all?); the long linked straddle alone, net; change in at-the-money
  implied volatility (Black-Scholes, r = 6.5%) from day -1 to day 1, linked vs control
  (did the options market already react?); entry at the day-1 open.
- **If it fails** and no pre-stated variant fixes it, the next step is Direction A
  (Indian mid/small caps, next-day-open entry, costs).
- **Result (ran once, as registered): FAIL.** 2,391 Nifty shocks since 2019, 15,361
  linked-firm rows (`results/prototype/options_summary.csv`, `options_trades.csv`). Gross of
  costs, linked straddles return the same as random-control straddles over days 1-5
  (difference -0.16%, t = -0.4); net of costs the relative-value trade loses (-8.2% at 2%
  per side). The day-1-open variant does not help (-0.58%, t = -1.5). The reason: the
  options market reprices immediately - at-the-money implied volatility of linked firms
  rises from day -1 to day 1 (+0.38 vol points, t = 4.2) more than for controls (+0.15).
  Long straddles lose about 2.9% gross over four days either way (the usual volatility
  risk premium), which is not specific to our signal. Note the sample is F&O stocks,
  i.e. the larger, more liquid Indian names. Decision: move to Direction A.

## Direction A - Indian mid/small caps, tradable direction test - pre-registered
(committed before any price of the new firms is examined)

Exploratory P2/niche result: in the Nifty 200, the least-liquid linked firms drift in the
predicted direction (+39 bps over days 1-5). This tests it on **new firms** and as a
**trade**.

- **New firms:** Nifty Midcap 150 + Nifty Smallcap 250 members that are *not* in the
  Nifty 200 list used so far, passing the Phase 1 data gate (>= 5 years, < 5% missing).
- **Graph:** same pipeline and prompt as P1 (description embeddings + sector shortlist
  over Nifty 200 + new firms together, Claude Haiku 5.5 labels), only pairs with at least
  one new firm are labelled; frozen into GRAPH.lock (existing files unchanged) before any
  return is computed.
- **Shocks:** 3σ market-model shocks in *any* firm of the combined universe (Nifty 50 as
  the market index, same filters as P2), 2017-01-01 onward. Rows: (shock, LLM-linked
  **new** firm). Predicted sign: rule A.
- **Trade:** the scan sees the shock after the day-0 close, so enter at the **day-1
  open**, exit at the **day-5 close**. Return = predicted sign x (stock return -
  beta x Nifty 50 return over the same window), beta from the market model (hedge with
  index futures).
- **Costs:** 0.5% round trip (taxes, fees, spread/impact for small caps); sensitivity
  0.3% and 0.8%.
- **Primary test (implementable side):** long-only - rows where the predicted sign is +1
  (cash-market shorting beyond one day is not available for most of these stocks). Mean
  net return, SE clustered by event date. **Pass:** mean > 0, one-sided p < 0.05.
- **Secondary (reported either way):** both sides; gross; the P2 statistics (sign-balanced
  hit rate, signed CAR[1,5]) on the new firms; split by liquidity tercile; random-link
  placebo (node-shuffled graph) for the long-only trade.
- **Result (ran once, as registered): primary FAILS; the signal replicates but does not
  pay for costs.** 7,485 shocks, 1,532 links touching 219 new firms
  (`results/prototype/direction_a/summary.csv`, `trades.csv`).
  - Primary, long-only net of 0.5% round trip: **-0.19%** per trade (t = -2.5). Fail.
  - Gross: long-only **+0.32%** per trade (t = 4.2); both sides +0.28% (t = 4.8). So the
    break-even cost is about 0.3% round trip; at 0.3% the long-only net is +0.02% (t = 0.2).
  - The direction effect **replicates on firms never studied before**: sign-balanced hit
    rate 51.2% (z = 2.6), signed CAR[1,5] +24.5 bps (t = 4.1).
  - Random-link placebo: shuffled graphs earn +0.21% gross long-only (95% band
    0.14%-0.28%), so part of the gross return is generic (e.g. small caps vs a Nifty 50
    hedge); the LLM graph beats every shuffled copy (p = 0.005), an LLM-specific edge of
    about +0.11% per trade.
  - Least-liquid third of the new firms: +0.43% gross (t = 4.5), still below realistic
    small-cap costs.
  Not pre-registered, so only ideas for a future registered test: larger shocks only,
  high-confidence or competitor links, hedging with a small-cap index instead of Nifty 50.

## Chain reactions (multi-hop propagation) - pre-registered (committed before any run)

Question: does a shock travel *along* the graph (event -> firm 1 -> firm 2 -> firm 3), and
can watching the first hop react tell us, live, which firms are next? A graph that only
lists neighbours is "one prompt away"; propagation with a delay would not be.

- **Graph and events:** the frozen LLM graph (linked pairs, undirected) and the same 3σ
  shocks as P2, from 2017. Primary: S&P 500; secondary: Nifty 200.
- **Hops:** for each shock, firms at graph distance 1, 2 and 3 from the shocked firm;
  **control** = firms with no path of length <= 3, same days.
- **Measure:** excess |SAR| (|SAR| on the day minus the firm's own mean over days -60..-11),
  per day 0..10, averaged within each hop set per event; SEs clustered by event date.
- **Test 1 - does it propagate? (primary):** hop-2 minus control, excess |SAR| averaged
  over days 1-5. **Pass:** > 0, one-sided p < 0.05.
- **Test 2 - is it usable live? (primary for usefulness):** for hop-2 firms, compare those
  whose hop-1 link reacted (|SAR| >= 2 on day 0 or 1) with those whose hop-1 links did not,
  within the same event; outcome = excess |SAR| over days 2-5 (after the hop-1 reaction is
  observable). **Pass:** within-event difference > 0, one-sided p < 0.05. Direction: hop-2
  signed abnormal return over days 2-5 in the direction of the hop-1 reaction (secondary).
- **Secondary:** hop-1 and hop-3 vs control; day-by-day profiles (does the peak arrive
  later at hop 2 than hop 1?).
- **Known confound:** firms near reacting firms often share a sector, so a sector-wide
  move can look like a chain. The within-event comparison reduces but does not remove it.
- **Result (ran once, as registered): both primary tests PASS in both markets.**
  (`results/prototype/chains_summary.csv`, `chains_profile.csv`, `fig_p9_chains.png`)
  - T1, propagation: hop-2 firms move more than unconnected firms over days 1-5 (S&P
    +0.016, t = 6.5; Nifty +0.013, t = 3.7), and the effect shrinks with distance
    (hop 1 > hop 2 > hop 3 > control in both markets).
  - T2, live: hop-2 firms whose hop-1 link reacted on day 0-1 move more on days 2-5 than
    hop-2 firms whose hop-1 links stayed quiet, within the same event (S&P +0.016,
    t = 3.5; Nifty +0.015, t = 1.9, p = 0.03). About 36-37% of hop-2 firms have a reacting
    hop-1 link.
  - Direction does not propagate (hop-2 CAR in the hop-1 reaction's direction: t = 0.8
    S&P, 1.1 Nifty).
  - Timing: most of hop-1 and hop-2's reaction is on day 0; hop-3's excess peaks on day
    1-2, i.e. later than the shock day. Sizes are small (hop-2 about 2% more movement
    than normal). Sector-wide moves remain a possible confound.

## Typed graph Hawkes model - pre-registered (committed before any fit)

Model of the chain reaction as self-exciting events on the LLM graph, in the spirit of
multiplex network Hawkes models (arXiv 2606.15755), with an explicit common (market)
term because shared signals can masquerade as cross-excitation (arXiv 2610.19428).

- **Events:** firm i has an event on day t if |SAR| >= 2 (`N[t, i] = 1`). Days in the
  data window, all firms in the market's universe.
- **Discrete-time intensity** (all terms use days before t only):
  `lambda_i(t) = c * mu_i + a_self * S_i(t) + a_mkt * M(t) + sum_r a_r * E_{r,i}(t)`,
  where S, M, E are geometrically decaying sums of past events, each with its own decay
  `b`: own past events (S); share of all firms with an event (M); and, per layer r,
  confidence-weighted events of i's graph neighbours (E). `P(event) = 1 - exp(-lambda)`.
- **Layers (typed):** peer, competitor, complementary (incl. the 2 substitute links),
  supply chain "supplier shocked -> customer", supply chain "customer shocked ->
  supplier" (undirected supply links: both). Edge weight by LLM confidence: low 0.5,
  medium 1, high 1.5 (fixed).
- **Fit:** maximum Bernoulli likelihood (L-BFGS), mu_i = firm's training event rate.
  Walk-forward: fit on all years before Y, predict every firm-day of year Y, Y = 2019-2026.
- **Primary test (S&P 500):** out-of-sample log-likelihood gain per firm-day of the typed
  LLM-graph model over the same model with no graph layers (self + market only),
  pooled 2019-2026; SE clustered by day. **Pass:** gain > 0 (one-sided p < 0.05) **and**
  gain larger than for every one of 10 node-shuffled copies of the LLM graph.
- **Secondary:** Nifty 200; untyped (one layer) vs typed; industry graph instead of LLM
  graph; Brier score; calibration of 5-day event probabilities; fitted layer strengths
  and decays (which relations carry ripples, how fast).
- **If it passes:** next stage (registered separately) is the economic-value test - does
  sizing with the model's forecasts give a better volatility-targeted portfolio.
- **Result (ran once, as registered): PASS in both markets.**
  (`results/prototype/hawkes_tests.csv`, `hawkes_params.csv`, `hawkes_calibration.csv`)
  - S&P 500 (primary): typed LLM-graph Hawkes beats the self + market model out of sample
    (2019-2026) by +2.85e-4 log-likelihood per firm-day (t = 5.9, p < 1e-8), and beats all
    10 shuffled graphs (best shuffle +1.1e-5). Nifty 200: +1.43e-4 (t = 3.8), beats all
    shuffles.
  - LLM graph vs industry graph: the industry graph gains about half as much in the S&P
    (+1.34e-4) and nothing significant in the Nifty (+1.4e-5, t = 0.5).
  - Typed vs untyped: no accuracy gain from typing (untyped +2.99e-4 S&P); the layers add
    interpretation, not prediction.
  - Fitted dynamics (2026 fit): supply-chain links carry ripples **more slowly** than
    peer/competitor links (half-life ~2.7-3.5 days vs ~1.3-1.4 in the S&P; ~1.2-1.8 vs
    ~0.4-0.6 in the Nifty), and in the Nifty they are the strongest layers.
  - The improvement is small in absolute terms (Brier 0.05026 -> 0.05020 S&P): most of
    the predictability is own-history and market-wide, as expected.

## Economic value of the ripple risk forecast - pre-registered (committed before any run)

Question: does sizing positions with the graph Hawkes forecast give better risk control
than the same procedure without the graph? (Supports the product's "trim X%" guidance.)

- **Forecasts of tomorrow's abnormal-return variance per firm** (walk-forward, test years
  2019-2026, each year's model fitted on earlier years only):
  - A: EWMA of daily abnormal returns (RiskMetrics, lambda = 0.94).
  - B: A x (p_no-graph / p_usual)^k - Hawkes with self + market terms only.
  - C: A x (p_graph / p_usual)^k - the typed LLM-graph Hawkes.
  p = Hawkes probability of |SAR| >= 2 tomorrow; p_usual = the firm's training-period
  event rate; k fitted per model on the training years (1-D search minimising QLIKE).
- **Primary (S&P 500):** forecast loss QLIKE = log(s^2) + AR^2 / s^2 per firm-day, C vs B;
  mean difference with SEs clustered by day. **Pass:** C has lower loss, one-sided
  p < 0.05.
- **Economic (secondary, reported either way):** long-only inverse-volatility portfolio
  of all firms' abnormal returns (market-hedged), rebalanced daily with each forecast:
  realised annualised volatility (lower is better for the same holdings), maximum
  drawdown, Sharpe ratio, and daily turnover. C vs B and vs A. Nifty 200 as secondary.
- **Result (ran once, as registered): primary FAILS.** (`results/prototype/econ_tests.csv`,
  `econ_k.csv`) S&P 500, 902k firm-days 2019-2026: QLIKE of C (graph) vs B (no graph)
  -0.00002 (t = -0.4); the fitted exponent k on the Hawkes ratio is close to 0 in every
  year (0.00-0.08), i.e. the variance forecast is essentially the EWMA. Inverse-volatility
  portfolios are indistinguishable (annualised volatility 6.41% for A, B and C; drawdown
  -23.5% for all). Nifty 200: no difference either. Both Hawkes variants beat EWMA only
  slightly in the S&P (t = -2.0 to -2.1), not in the Nifty.
  **Implication for the product:** used on every stock every day, Ripple does not improve
  portfolio risk forecasts over a standard volatility model; ordinary volatility
  clustering dominates daily risk. Its supported value is event-conditional: when a
  holding is linked to a fresh shock, the extra 5-day movement is measured (volatility
  test), the event probabilities are calibrated and graph-driven (Hawkes test), and the
  chain is tracked live. The "trim" figure is therefore shown only for holdings with a
  direct shocked link, and labelled as conditional. A sizing test restricted to exposed
  holdings would need its own pre-registration.

## Product completion - portfolio-first monitor

- **Ripple risk engine** (`ripple.monitor.risk`): the typed graph Hawkes model is fitted on
  full history in `make app-data` (`app_data/{u}/hawkes.json`) and applied after every
  close: per firm, P(|SAR| >= 2 tomorrow), P over 5 days (assuming no new shocks),
  multiple of its usual probability, share coming through graph links, and the top
  neighbour shocks driving it (relation, days ago). Live chain status: for each recent
  shock, which direct links reacted (|SAR| >= 2 since the shock) and the next hop's risk.
- **Portfolio-first** (`ripple.monitor.portfolio`): holdings as TICKER:VALUE (Indian
  tickers without `.NS` accepted). Status *in path* = tomorrow's risk >= 1.5x usual, or a
  direct link shocked and risk not below usual; *watch* = >= 1.2x or a faded direct link.
  Sizing ("trim to keep risk flat" = 1 - 1/(1 + extra movement)) only for holdings with a
  direct shocked link, using the validated 5-day evidence; book number = risk-weighted
  average extra movement (ignores correlation). Holdings are private: they come from the
  `RIPPLE_PORTFOLIO` secret / `.env`, never the repo.
- **Digest:** with a portfolio set, the daily message is about the book (holdings in the
  path, why, drivers, ranges, trims), then up to 5 live chain updates (chains reaching a
  holding first), then the 3 largest other new shocks; nothing is sent when nothing in
  the book is elevated and nothing is new.
- **Coverage:** the Indian monitor now includes the 223 mid/small caps (frozen
  `llm_graph_niftyext.csv` merged with the Nifty 200 graph). This changes the live
  market-wide-day filter's universe for India; Hawkes parameters are fitted on the Nifty
  200 history and applied to the merged graph; new links use relation-level evidence
  until they gather their own.

## Risk-management product: events in plain language, propagation view, news, brokers

- **No sigmas in anything a user reads.** A move is shown as its size against the market
  (abnormal return, %) plus how rare it is for that stock: trading days per move at least
  that large in the stock's own stored history (the build's abnormal returns from 2015,
  extended by the scan's; about 14 months for the mid/small caps added later), the same
  history in the digest and the app. "Big move" in the risk table = more than twice the stock's
  normal daily move beyond the market (the model's |SAR| >= 2), shown as a % threshold.
  Money: typical 5-day swing of a position = value x normal daily move x sqrt(5), scaled
  by the link's validated extra movement when a direct link was shocked. The scan writes
  the last 30 days of moves with their rarity to `app_data/{u}/recent_moves.parquet`.
- **Hops demoted.** Hop-2 effects are about half of hop-1 (0.016 vs 0.035 excess |SAR|,
  S&P) and carry no direction, and a prompt can list second-order names. The "next hop"
  lines are removed from the digest, home page and map. What a prompt cannot give is
  kept: per direct link, whether it has already reacted since the event (live data),
  the validated extra movement, and how fast that kind of link fades.
- **Event propagation view** (`ripple.monitor.propagation`, app page *Event ripple*): for
  any stock and day, every direct link's move since the event, status (moved with it /
  against it / not yet / stayed calm after 5 days; "moved" = a day of at least 2x its
  normal move), expected extra movement, fade time (days to 90% decay of the fitted
  Hawkes kernel for that relation; supply chain = slower of its two directions,
  substitute = complementary layer, as in the model), the trader's exposure in money, and
  a path chart. After the last stored close it switches to delayed Yahoo prices for the
  current session; the market-relative move there assumes beta = 1 (labelled).
- **News feed** (app page *News*): live Google News RSS (`when:3d`) for every stock plus
  Yahoo for US stocks, filtered to headlines naming the firm, at most 5 per stock, cached
  15 minutes. Scope: the holdings and up to 4 strongest links per holding, or the latest
  big movers (moves rarer than about once a quarter), or one stock. Headlines link to the
  source (full articles are not embedded: most sites forbid framing and copying them).
  "See the ripple" opens the propagation view; a headline published after the close maps
  to the next session.
- **Brokers: Zerodha (Kite Connect Personal) and Upstox, both free.** Called with
  `requests` against the documented REST endpoints (session token + holdings only)
  rather than the SDKs, which pull in websocket/Twisted dependencies we do not need.
  Both use a browser login that redirects back to the app; tokens stay in memory
  (Zerodha's expires 6 AM next day, Upstox's daily). Upstox's 1-year read-only analytics
  token was not used: reading holdings with it requires a whitelisted static IP, which
  GitHub Actions and home connections do not have. Holdings imported in the app are
  saved to `data/private/holdings.csv` (gitignored). The daily cloud digest still reads
  holdings from the `RIPPLE_PORTFOLIO` secret, since a daily broker login cannot run
  unattended.

## Product acceptance tests - pre-registered (written before any run)

Standard forecast-evaluation and risk-backtest checks of the numbers a trader actually
reads, run by `make evaluate` (`ripple.model.product_tests`), out of sample (each test
year 2019-2026 uses a model fitted on earlier years only; the swing band uses the
market model's lagged parameters, so it never sees the week it describes). Results go to
`results/prototype/product_tests.csv` and `product_reliability.csv`.

- **T1 "Chance of a big move tomorrow"** (typed graph Hawkes, |SAR| >= 2). Brier score,
  Brier skill vs the firm's training-period rate and vs the no-graph Hawkes, ROC AUC
  (typed vs no-graph, overall and per test year), expected calibration error (ECE, 10
  equal-count bins), logistic calibration intercept and slope.
  **Pass:** ECE <= 0.5 percentage points, slope in [0.8, 1.2], and typed AUC > no-graph
  AUC overall and in at least 6 of 8 test years.
- **T2 "Within 5 days"** (same model, decayed over 5 days with no new shocks, exactly as
  the app computes it). Same metrics; outcome = any |SAR| >= 2 in the next 5 days.
  **Pass:** ECE <= 1.0 pp and slope in [0.8, 1.2] (the no-new-shocks assumption should
  make it under-forecast; reported either way).
- **T3 "Typical 5-day swing" (money at risk)** = normal daily abnormal move x sqrt(5).
  Per firm, non-overlapping 5-day windows: share of windows whose abnormal move exceeds
  1x the band (nominal 31.7% if normal) and 2x the band (nominal 4.6%, the usual 95% VaR
  level); Kupiec proportion-of-failures and Christoffersen independence tests per firm.
  **Pass:** pooled exceedance within 2 pp of nominal at 1x and within 1 pp at 2x, and at
  most 10% of firms reject Kupiec at 5% at 2x.
- **T4 Real-money check of the same band** (diagnostic, reported either way): the band
  above is for the move *vs the market*; the holding's value also moves with the market.
  Same exceedance shares using the stock's raw 5-day return. A large excess means the
  money shown understates what the position actually swings.
- **T5 "Extra movement" after a linked shock** (the % shown per link, and the swing
  "now" and trim built from it): simulated out-of-sample alerts (Jul-Nov 2026) and live
  alerts; realised extra movement in % of the linked firm's own baseline vs the expected
  %, overall and by tercile of expected %, SEs clustered by shock day.
  **Pass:** realised extra > 0 (t > 2) and the top tercile's realised > the bottom's.
- **Software:** full pytest suite, ruff, and every app page rendered headless in both
  markets with no exception, with render time per page.
- **Result (ran once, as registered).** (`results/prototype/product_tests.csv`,
  `product_reliability.csv`, `product_extra_terciles.csv`; walk-forward 2019-2026, S&P
  958k / Nifty 336k firm-days.)
  - **T1 PASSES** in both markets: ECE 0.43 / 0.48 pp, calibration slope 1.11 / 1.10,
    AUC 0.702 vs 0.700 without the graph (S&P; better in 8/8 years) and 0.675 vs 0.674
    (Nifty; 6/8). The probability is honest, but the graph adds only ~0.002 AUC: almost
    all of the ranking comes from the stock's own and the market's recent shocks. The
    firm's training-period rate alone has AUC 0.47-0.48 (the threshold is per-firm, so
    a stock's "usual chance" carries no information on its own).
  - **T2 FAILS** on calibration: ECE 7.8 / 6.5 pp. The 5-day figure under-forecasts
    (mean 13.9% vs 21.7% observed, S&P; 15.3% vs 21.7%, Nifty) because it assumes no new
    shocks; ranking is fine (AUC 0.65 / 0.63, slope 0.89 / 0.87).
  - **T3 FAILS**: the 1x swing is exceeded in 27.4% / 26.5% of weeks (nominal 31.7%) and
    the 2x band in 6.5% / 6.0% (nominal 4.6%); 40% / 25% of firms reject Kupiec at 2x and
    34% / 36% reject independence. Fat tails plus a slow-moving 1-year residual sd: the
    typical swing is slightly wide, the extreme weeks are under-covered and cluster.
  - **T4 (diagnostic): the money shown understates the position's real swing.** On raw
    5-day returns the 2x band is exceeded in 10.1% / 9.0% of weeks (more than twice
    nominal), because the band excludes the market's own move.
  - **T5 FAILS**: after a linked shock, realised extra movement over the linked firm's
    own baseline is +0.5% (t = 0.1) in the S&P and +2.9% (t = 0.8) in the Nifty, against
    an expected 6.8% / 4.5% (Jul-Nov 2026 simulated alerts). The ranking holds in the S&P
    (top minus bottom tercile +9.4 pp, t = 2.4), not in the Nifty (-1.6 pp, t = -0.4).
    (Relative to random unlinked firms on the same days the S&P alerts still lead, as
    the scorecard reports; the period's volatility fell overall.)
  - **Software:** full suite and ruff pass; all 7 pages render headless in both markets
    with no exception (first load 2.3 s, News 3.1 s with a cold feed, others <= 0.3 s).
    Streamlit warns that `use_container_width` and `components.v1.html` are deprecated.

## Product fixes, round 1 - pre-registered (written before any fix was run)

The acceptance tests above stay the yardstick. Rules for fixing: each fix is a standard
method named here in advance; anything it fits is fitted on years before the year it
is scored on (walk-forward, as before); every attempt is reported, pass or fail; the
tests are evaluated on the product's own code (the functions the scan and app call).

- **5-day chance (T2).** v1: mean-field forward projection of the same fitted Hawkes
  model (each day's expected events feed the next day's intensity through the self,
  market and graph channels) instead of "no new shocks". v2, only if v1 still fails:
  v1 plus logistic (Platt) recalibration fitted on the training years. Pass rule
  unchanged (ECE <= 1.0 pp, slope in [0.8, 1.2]).
- **Money at risk (T3 + T4 replaced by T3').** The figures shown become the position's
  real 5-day move (raw return, market included): volatility = RiskMetrics EWMA (lambda
  0.94) of daily returns; "typical week" = +/- q68 x vol x sqrt(5) and "bad week (1 in
  20)" loss = q05 x vol x sqrt(5), where q68 / q05 are the empirical quantiles of
  standardised 5-day returns pooled over all firms in the training years (filtered
  historical simulation; fat tails come from the data). **Pass:** typical band exceeded
  in 31.7% +/- 2 pp of non-overlapping weeks, bad-week loss exceeded in 5% +/- 1 pp, and
  at most 10% of firms reject Kupiec at the bad-week level.
- **T6 Book (new).** The same method on the book's own daily return (weights x
  returns), with q68 / q05 from random 10-stock equal-weight books in the training
  years, so correlation between holdings is included. Test on 300 random books per
  market (seeded). **Pass:** as T3' (31.7% +/- 2 pp, 5% +/- 1 pp, <= 10% of books
  reject Kupiec).
- **T7 Does a shocked link matter for the money number? (new).** Firm-weeks starting
  within 5 trading days after a directly LLM-linked firm's shock (clean events, |SAR|
  >= 3, not market-wide) vs all other firm-weeks: exceedance of the T3' bands. If
  exposed weeks are exceeded more (two-proportion z > 2 at the typical level), the
  product widens exposed holdings' bands by the ratio of standardised-move spread on
  exposed vs other weeks, fitted walk-forward on training years, and the widened bands
  must then pass T3' on exposed weeks. If not, the shocked link is shown as context
  only and does not change the money figures.
- **T5 response.** The registered result stands (fail). The per-link "+X% extra
  movement" figure is withdrawn from what traders read. In the S&P, where the ranking
  held (t = 2.4), links are shown as stronger / typical / weaker by tercile of the
  evidence; in India, no strength claim. "Trim" becomes volatility targeting:
  1 - (the stock's 1-year average volatility / its current EWMA volatility), only when
  positive.
- **T8 News relevance (new).** 40 headlines from the live feed for seeded random
  stocks (20 India, 20 US), each labelled on-topic (about the firm's business or
  stock) or not; labels are mine (Claude), saved to `results/prototype/news_labels.csv`
  for audit. **Pass:** >= 90% on-topic.
- **Result, round 1 (ran as registered; T7 counting bug fixed and re-run once).**
  (`results/prototype/product_tests.csv`, `product_reliability.csv`; round 0 kept as
  `product_*_round0.csv`; `news_labels.csv`.)
  - **T2 v1 (mean-field) still FAILS** (ECE 3.3 / 4.2 pp: now over-forecasts, 25.0% vs
    21.7%). **v2 (v1 + Platt on training years) PASSES**: ECE 0.62 / 0.72 pp, slope
    0.98 / 1.01. The graph adds nothing to the 5-day figure (AUC vs no-graph better in
    only 4/8 and 3/8 years). The product uses v2 (`risk.fit_platt`, `make app-data`).
  - **T3' PASSES** (S&P / Nifty): typical band left in 32.4% / 32.4% of weeks (31.7
    +/- 2), bad-week loss exceeded in 5.24% / 5.26% (5 +/- 1), 4.5% / 4.0% of firms
    reject Kupiec (<= 10%). With 190k / 68k weeks the pooled Kupiec test still rejects
    these small deviations (p < 0.01), so the figures are slightly optimistic by about
    0.6 pp and 0.25 pp; independence rejected for 2.7% / 10.3% of firms.
  - **T6 PASSES**: books 32.5% / 31.8% and 5.6% / 5.2%; 1% / 1% of books reject Kupiec.
  - **T7: the registered rule passes in the S&P but a robustness check reverses it.**
    Weeks right after a linked firm's shock exceed the bands more: 33.1% vs 32.2%
    (typical) and 5.8% vs 5.1% (bad week); two-proportion z = 3.5 / 6.2 as registered.
    That z treats every firm-week as independent; firms break their bands in the same
    volatile weeks, and with standard errors clustered by week (the convention used
    everywhere else in this project) z = 1.2 / 1.3, not significant. **Decision (made
    after seeing results, in the conservative direction):** the product widens bands
    only if the week-clustered out-of-sample z > 2; it is not, so no widening in either
    market (`bands.json`: factor 1.0; the fitted 3% S&P factor is stored for the
    record). India: no effect at all (z = -1.9 / -1.2).
  - **T5** stays a fail (the figure is withdrawn as registered); with the scan's newly
    scored live alerts (1,272 alerts, 56 shock days) India's realised extra movement is
    +6.0% vs 4.5% expected (t = 1.6, not significant) and the tercile ranking still
    fails (t = -0.1); S&P unchanged (+0.5%, t = 0.1; ranking t = 2.4).
  - **T8 PASSES**: 39 of 40 sampled headlines on-topic (97.5%; the miss is "PTC
    Punjabi", a TV channel, for PTC Inc.); 6 of 40 are on-topic but low-value (holdings
    filler, SEO stock pages). Labels are Claude's, one rater, in `news_labels.csv`.
  - **What this means for "is the ripple of value".** Every number shown to a trader
    now passes a standard out-of-sample check (calibration / Kupiec). Those checks are
    met by standard risk methods (EWMA, filtered historical simulation, recalibration),
    not by the link map. The link map's statistically established contributions remain:
    linked firms move more after a shock than randomly linked firms (pre-registered
    volatility test), the one-day probability's likelihood gain (t = 5.9 S&P, 3.8 Nifty,
    clustered by day; better AUC in 8/8 S&P years, sign test p = 0.004), and which
    holdings are exposed to which event (the propagation view, news, intraday alerts).
    Its effect on a holding's weekly money at risk is too small to detect (T7).

## Frontend: design language, sign-in, visualisations (2026-12-01)
- **Stack unchanged: Streamlit + Altair + pyvis, no new dependencies.** The look from
  `design/` (white rounded cards on warm grey, lime and deep-green accents, black sidebar,
  big numbers, pill buttons) is a theme in `.streamlit/config.toml` plus `app/theme.css`.
  Cards are `st.container(key="card_*" | "lime_*" | "dark_*")` styled by key. A React
  rewrite would look closer to the shots but doubles the code; not worth it for a
  one-week project. Font: Urbanist (Google Fonts, loaded by the Streamlit theme).
- **Charts take their colours from one module** (`ripple.monitor.charts`), rendered with
  `theme=None` so Streamlit's chart theme does not override them. The relation palette
  was re-picked and run through the dataviz colour-blind validator (all checks pass on
  white). Status colours (in path / watch / normal) always appear with a text label.
- **Sign-in = the broker login.** There is no separate Ripple account system. A user
  signs in with Zerodha or Upstox (OAuth, read-only), uploads a holdings CSV, types a list,
  or tries a sample book. A Google/email login (`st.login`) would need the Authlib
  dependency and an OIDC client: not added; ask first if wanted.
- **Both brokers' standard API apps are single-user** (the account that created the app):
  Kite Connect returns "user is not enabled for the app" for others; Upstox needs a
  multi-client app arranged with them. Until approved, other people use the CSV upload,
  which works for any broker. Steps in docs/SETUP.md.
- **Privacy.** `RIPPLE_HOSTED=1` (shared server) keeps holdings in the browser session
  only. Locally the list is also saved to `data/private/` (gitignored) so a returning user
  lands on the dashboard; Sign out deletes that file. Access tokens are never stored.
- **Holdings CSV parser** finds the header row (exports often start with account rows),
  a symbol column and either a current-value column or quantity x last price. XLSX is
  not read (would need openpyxl); save as CSV.
- **New visuals:** book bad-week hero number with a US/India toggle; donut of where the
  bad-week risk sits (by status); chance-of-a-big-move bars with the usual chance as a
  tick; results timeline; a GitHub-style calendar of shocks on your holdings or their
  links over 12 months (build `events.csv` plus the alert log for the days after the
  build, deduplicated); event status strip; calibration plot (said vs happened, from
  `product_reliability.csv`); money-figure exceedance vs promise bars (from
  `product_tests.csv`). Every figure is read from the same files as before.
- **Stocks page (live view, 2026-12-01).** Watchlist = your holdings, stocks you add, then
  the 3 most strongly linked firms per holding; price chart with 1D-5Y ranges; day stats;
  linked firms' moves today; headlines. Prices are Yahoo via yfinance (already a
  dependency; ~15 min delayed, no key). The page is a Streamlit fragment that refreshes
  every 60 s, and quotes are cached for 60 s. Day change is measured against each ticker's
  own previous session close, because US and Indian sessions do not line up. Real-time
  exchange data would need a paid feed (e.g. Kite Connect's market-data plan), so it was
  not added.

## ML and neural-net challengers, learning curve, post-cutoff check - pre-registered (2026-12-02, written before any run)

Question from review: would a machine-learning model (or a neural network) forecast the
product's "chance of a big move tomorrow" better than the typed graph Hawkes model, does
the model get better as data accumulates, and does the graph's gain survive after the
LLM's training cutoff? Run by `make challengers` (`ripple.model.challengers`).

- **Task = T1 exactly:** firm i has an event on day t if |SAR| >= 2; same firm-days, same
  validity mask, walk-forward by calendar year (fit on years < Y, score Y, Y = 2019-2026).
- **Features** (all from days before t): own |SAR| at lags 1-5 and its 20-day mean; own
  past events decayed at b = 0.5 / 0.8 / 0.95; share of all firms with an event yesterday,
  decayed at 0.5 / 0.8; cross-firm mean |SAR| yesterday; the firm's training-period
  event rate. **Graph features** (only in "with graph" models): per LLM layer, yesterday's
  confidence-weighted neighbour events (raw, decayed 0.5 / 0.8) and neighbour |SAR|.
  The ML models see continuous |SAR|, so they get more information than the Hawkes model.
- **Challengers** (settings fixed in advance, nothing tuned on test years):
  - LightGBM without graph features, and LightGBM with graph features: 400 trees,
    learning rate 0.05, 31 leaves, min 1,000 rows per leaf, 80% row / feature sampling.
  - Neural net (scikit-learn MLPClassifier, already installed, no new dependency) with
    graph features: 2 hidden layers (64, 32), ReLU, Adam, batch 4,096, L2 1e-4, at most
    30 epochs with early stopping on a 10% slice of the training years; standardised
    features (scaler fitted on training years).
- **Primary metric:** out-of-sample Bernoulli log-likelihood per firm-day vs the typed
  graph Hawkes model, SE clustered by day (same `gain_test` as the Hawkes study). Also
  Brier, AUC and ECE (10 equal-count bins).
- **Decision rule:** a challenger "beats" the Hawkes model in a market if its gain > 0
  with one-sided p < 0.05. If one does, in both markets, the product's chance figure moves
  to it (the Hawkes model keeps the "why" and fade days), provided its ECE is no more
  than 0.25 pp worse; otherwise the Hawkes model stays. "Does the graph help ML?" = LightGBM
  with vs without graph features, same test.
- **Learning curve** (report only): for test years 2025 and 2026, fit the typed Hawkes
  model and LightGBM-with-graph on training windows ending 2018, 2020, 2022, 2024 and
  Y-1; log-likelihood per firm-day on the test year.
- **Post-cutoff check** (report only, small sample): graph gain (typed Hawkes vs no-graph
  Hawkes, and LightGBM with vs without graph) on days from 2026-07-01, after Haiku 5.5's
  training data ends, so the LLM cannot have seen how these stocks moved.
- **Result (ran once, as registered; 8 min on the M2).** (`results/prototype/challengers.csv`,
  `challengers_post_cutoff.csv`, `learning_curve.csv`; walk-forward 2019-2026.)
  - **No challenger beats the Hawkes model; the Hawkes model stays.** S&P: LightGBM with
    graph +1.1e-4 log-lik per firm-day (t = 0.25, n.s.; Brier 0.05009 vs 0.05020, AUC
    0.702 vs 0.701, ECE 0.39 vs 0.43 pp: a tie); LightGBM without graph -2.2e-4 (t = -0.5).
    Nifty: LightGBM is worse (with graph -1.0e-3, t = -2.8; without -1.4e-3, t = -3.8).
  - **The neural net (MLP) is clearly worse** in both markets (S&P -0.011, t = -5.1, AUC
    0.66; Nifty -0.038, t = -6.8, AUC 0.55, ECE 2.8 pp). With a ~5.6% event rate and a
    weak signal, it overfits; its loss is erratic from year to year.
  - **The graph helps inside LightGBM too** (a second model family): with vs without
    graph features +3.2e-4 (S&P, t = 2.3) and +3.4e-4 (Nifty, t = 2.8), about the size
    of the Hawkes graph gain. Graph features carry 4% (S&P) / 14% (Nifty) of LightGBM's
    split gain in the 2026 fold.
  - **Robustness (added after registration, not used for decisions):** Newey-West
    (10-day) t of the Hawkes graph gain: 3.7 (S&P), 3.8 (Nifty), vs 5.9 / 3.8 clustered
    by day only. The LightGBM graph gain is weaker under Newey-West in the S&P (t = 1.6).
  - **Post-cutoff (report only, Jul-Nov 2026, ~5 months):** Nifty keeps the graph gain
    (Hawkes +3.8e-4, t = 1.9; LightGBM +9.2e-4, t = 2.0). **S&P does not** (Hawkes -2.1e-4,
    t = -1.4; LightGBM +1.6e-4, t = 0.3). For the US, the in-sample-era gain could partly
    be LLM look-ahead (the model may know which firms later moved together); the sample
    is too short to tell. The live record is the clean test from here on.
  - **Learning curve (report only):** more history helps a little, and ML gains more from
    it. Scoring 2026: Hawkes trained to 2018 -> 2025 improves -0.26050 -> -0.25961 (S&P),
    flat in the Nifty (-0.26371 -> -0.26376); LightGBM improves -0.26077 -> -0.25941 (S&P)
    and -0.26858 -> -0.26327 (Nifty), and with all data to 2025 it edges the Hawkes model
    in 2026 in both markets. ML is a candidate to revisit once more history accrues.

## Monthly refit of the live model (2026-12-02)

- **Before:** the per-link evidence was refit daily inside the scan, but the Hawkes
  parameters, the 5-day calibration and the money-band quantiles were fitted once (by
  `make app-data`, data to 2026-11-25) and never updated.
- **Now:** `make refit` / `.github/workflows/refit.yml` (1st of each month, same
  concurrency group as the daily scan) downloads prices to today, refits the Hawkes model
  on all data so far, then reruns `calibrate`, and commits `hawkes.json` / `bands.json`.
  Expanding window, the scheme the walk-forward tests validate (they refit yearly on all
  earlier years). Monthly because a month adds ~21 days to ~2,700; daily refits would
  cost minutes of CI for no measurable change.
- Prices for the refit go to `data/raw_refit` (gitignored), so the research dataset
  (`study.end` = 2026-11-25) is never overwritten and every reported test still
  reproduces.
- No automatic champion/challenger gate: comparing old vs new parameters on recent
  months would favour the new fit (it has seen those months). The out-of-sample check is
  the yearly walk-forward in `make evaluate` / `make challengers`.

## Stocks page: pro chart, summary, filings; hosting; restatement feasibility (2026-12-02)
- **Editable chart = TradingView's free Advanced Chart widget** (embed script in
  `st.iframe`, no new dependency): drawing tools, indicators, intervals, compare. It sits
  below the self-refreshing part of the page so the 60 s refresh does not wipe drawings.
  TradingView does not license NSE data to embedded widgets ("This symbol is only
  available on TradingView", checked in the browser), so Indian stocks use their BSE
  listing, which the widget shows at end of day; the live NSE price stays in the card
  above. Symbols are sanitised to letters, digits and `: . _` before embedding.
- **Summary card** (TradingView-style): change over 5D/1M/6M/YTD/1Y/5Y (dividend-adjusted,
  so total return; end point = the live price, because Yahoo's daily bar for the
  current session often arrives late or empty), Ripple's chance of a big move, and a few
  Yahoo company facts. Open/high/low now come from today's 5-minute bars when they exist
  (the daily bar lagged a day and showed a low above the current price).
- **Filings card:** US = SEC EDGAR submissions JSON (data.sec.gov, free), latest 10-K /
  10-Q / 8-K with plain-words item labels and flags (warning: 8-K 4.02 restatement,
  late-filing notice, delisting notice, default; watch: auditor change, impairment,
  amended report). India = links to NSE announcement / annual-report / results pages
  and Screener's documents tab (NSE and BSE have no open filings API).
  www.sec.gov needs a contact e-mail in the User-Agent; the ticker -> CIK list is built
  once offline (`make sec-ciks`, `SEC_USER_AGENT` in .env) and committed, so the app
  only calls data.sec.gov.
- **Hosting:** Streamlit Community Cloud. `app/requirements.txt` (app packages only) sits
  next to the entrypoint, so Cloud uses it instead of the root uv.lock and never installs
  PyTorch / sentence-transformers. The app puts `src/` on `sys.path` (Cloud does not
  install the project). Checked in a clean venv with only those packages (468 MB): all 8
  pages render in both markets with no exception. The running app uses ~205 MB.
- **Restatement prediction: feasibility only** (spec draft in docs/RESTATEMENT_SPEC.md,
  not started). EDGAR full-text search found 2,598 Item 4.02 filings from 1,825 firms
  (2016 - Nov 2026), but only 17 from 15 S&P 500 firms, so a model would have to be
  trained on all SEC filers. The preliminary count was run from a scratch script with a
  placeholder contact before the SEC contact rule was settled; `make restatement-count`
  reproduces it once SEC_USER_AGENT is set.

## Hosted privacy, Google sign-in, Stocks page fixes (2026-12-02)
- **Bug: on the hosted app every visitor saw the same holdings.** `RIPPLE_HOSTED` was
  not set there, so a list was saved to the server's `data/private/` and loaded for the
  next visitor. Now a list is saved only (a) under a signed-in account, or (b) when the
  app is opened at localhost on the machine running it; otherwise it stays in the
  browser session. Streamlit Cloud is detected by its `/mount/src` mount, so the server
  never shares a list even if `RIPPLE_HOSTED` is forgotten. Checked headless: a hosted
  visitor's typed list writes no file, and a second session sees no holdings.
- **Google sign-in = Streamlit's built-in `st.login` (OpenID Connect)**, which needs
  `authlib` (added, pinned 1.6.5; the user asked for login). Lists are stored per account
  under `data/private/users/<sha256(e-mail)[:24]>/`, so no address is written to disk.
  Signing out logs out of Google and keeps the list for next time. Streamlit Cloud's
  disk is not permanent, so saved lists can vanish on a reboot; a database is the
  durable fix (not added). Not tested end to end here: it needs the user's Google OAuth
  client (docs/SETUP.md §6).
- **Home page crash on the hosted app** (`TypeError` in `earnings.radar`): when no stock
  or linked firm reports within 30 days, the empty table's date column had object dtype.
  Dates are now coerced (and time zones dropped); regression test added.
- **"See the ripple" showed n/a:** the live view used Yahoo's daily bar for today, which
  is often empty. It now uses the intraday quotes board (same as the Stocks page), and
  says plainly when the stock's own move is normal-sized (< 2x a normal day).
- **Watchlist -> "Your stocks and their links":** each holding (or stock you added),
  followed by its 3 strongest links, with % change next to the name and "why it's here"
  (e.g. "competitor of AMD"). Search sits inside the list. Times now show in each
  stock's exchange time (a mixed US/India download had put Indian stocks on New York time).
- **Size of the move on the chart:** 1D shades the normal-day range (±1 daily vol around
  the previous close) and draws the big-move lines at 2x; 1M and longer draw a cone over
  the next week from the last price (typical week ±q68·vol·√5, bad week q05·vol·√5, the
  same numbers as the money figures). A line under the chart states today's move as a
  multiple of a normal day and, for holdings, the week figures in money.

## Stocks layout, news links, fluid UI (2026-12-02)
- **Stocks page: chart first, watchlist on the right.** The selected stock's card (price,
  range, chart with the normal-day band and big-move lines) takes the left 2/3; the
  watchlist card sits on the right and drops below the chart when there is no room
  (phone, or a narrow window with the sidebar open). Add a stock with the search box at
  the top of the list; each stock's card has a Remove / Watch button. Removing a holding
  only hides it from the list (session state `watch_hidden`); the book is unchanged. A
  multiselect was tried first and dropped: it offers "Select all" (would add ~700
  stocks) and the chip box overflowed. The list's columns are stock, change, link (the
  relation; the card's pill says "competitor of X"); the sparkline column was cut to fit
  the narrower card.
- **Broken news links:** headlines with two `$` signs (e.g. "$10 million ... $500 mill")
  were read as a LaTeX formula, which swallowed the link. All headline links now go
  through `link()`, which escapes Markdown characters (`$ [ ] * _ ~ \``) and encodes
  spaces and brackets in the URL.
- **Fluid layout (CSS only):** rows of cards wrap once a card would be narrower than
  300px instead of squashing; segmented controls wrap instead of hiding options behind a
  scroll; card padding and big type shrink below 1100px and 640px; the sidebar starts
  closed on a phone; content refreshing every minute dims to 85% instead of greying out.
- **Circle charts:** the risk donut's radius now follows its box (Vega expression), so a
  narrow column shrinks the ring instead of clipping it. The ripple map (pyvis) had an
  empty `<h1>` above the canvas and kept running physics after layout, so nodes drifted
  out of view at the top; the heading is removed, physics stops once the layout settles,
  and the graph re-fits on resize.

## Code layout by pipeline stage (2026-12-02)
- **Why:** shared building blocks lived in `feasibility/` (prices, market model, config) and
  `monitor/` mixed the scan, risk figures, live adapters and app helpers, so it was hard to see
  what happens where. Modules now sit in packages named after the stage they belong to:
  `data/`, `events.py`, `graph/`, `studies/`, `models/`, `risk/`, `live/`, `pipeline/`, `ui/`,
  with `config.py` at the top. Walkthrough: `docs/CODE_GUIDE.md`.
- **Moves only, no logic change.** Files moved with `git mv`; imports, `python -m` commands
  (Makefile, workflows), Quarto reports and tests rewritten by one script. Renames: `monitor/risk.py`
  -> `risk/forecast.py`, `study/__main__.py` -> `studies/direction.py` (with a thin
  `studies/__main__.py` so `python -m ripple.studies` still runs it), `feasibility/__main__.py` ->
  `studies/feasibility.py`, `feasibility/plots.py` -> `studies/feasibility_plots.py`,
  `graph/text.py` -> `data/company_text.py`. `make` target names are unchanged; result folders
  (`results/feasibility/` etc.) are unchanged.
- **Checked after the move:** ruff clean, 83 tests pass, every `python -m` entry point starts,
  all 8 app pages render headless with no exception.

## Google sign-in fix: httpx (2026-12-02)
- The hosted "Continue with Google" returned HTTP 500: Streamlit 1.67 serves login through
  Starlette, and Authlib's Starlette client imports `httpx`, which Streamlit does not install.
  `httpx==0.28.1` added to pyproject and app/requirements.txt. Checked locally in hosted mode:
  the button now redirects to Google's sign-in page.
- Google OAuth app published (In production) with homepage and a public privacy notice at
  `?page=privacy`; only name and e-mail are requested, so no Google verification is needed.

## Research add-on: predictive-validity audit of LLM-built graphs - pre-registered (2026-12-02, before any run)

**Gap (literature check, 2026-12-02).** Work on LLM-extracted relation graphs evaluates them
against gold labels (precision/F1), with LLM judges, ontology conformance, or a trading backtest.
LLM priors refined by event data already exist (LMT, arXiv:2606.09892; PRCD-MAP,
arXiv:2605.01669) and so do name-masking look-ahead tests (Glasserman & Lin, arXiv:2309.17322);
those are not claimed. Not found: a label-free score for an LLM-built graph that (a) is
calibrated against degree-preserving null graphs, (b) is shown to fall as the graph is
corrupted by known amounts, and (c) is used to test which of the LLM's own uncertainty signals
mark reliable edges. Search terms and hits go in `results/research/literature.csv`.

**Score (PVS, predictive-validity score):** walk-forward (2019-2026) log-likelihood gain per
firm-day of the typed graph Hawkes model with a graph G over the same model without a graph
(the existing `hawkes.walk_forward` / `gain_test`), S&P 500 primary, Nifty 200 secondary.

- **E1 Sensitivity (is PVS a measuring instrument?).** Rewire a fraction p in {0, 0.25, 0.5,
  0.75, 1.0} of the LLM graph's edges by degree-preserving double-edge swaps within each layer
  (2 seeds per p > 0). Pass: PVS falls monotonically on average (Spearman rho between p and PVS
  < -0.8) and PVS(p = 0) exceeds every PVS(p >= 0.5).
- **E2 Relation types.** Same edges, relation labels permuted across edges (layer sizes kept).
  Reported either way: does the typing carry information beyond the edges? (Earlier: typed and
  untyped tie in accuracy, so a tie is expected.)
- **E3 Verbal confidence.** Size-matched subgraphs of high- vs medium-confidence edges (equal
  edge counts by seeded random subsampling of the larger set, 3 draws). Reported: PVS per
  subgraph. Claim only if high > medium in all 3 draws in both markets.
- **E4 Order-swap self-consistency (text-only uncertainty).** Relabel every linked pair with
  Firm A / Firm B swapped (same model, prompt and schema; cost under the existing cap). An edge
  is *consistent* if the relation type is unchanged. Size-matched PVS of consistent vs
  inconsistent edges (3 draws). Pass: consistent > inconsistent in all 3 draws, primary market.
  If it passes, test a *text-only refined graph* (inconsistent edges dropped) against the full
  graph on PVS; adopt it for the product only if PVS does not fall (sparser graph, no loss).
  The refinement uses no price data, so the graph stays "built from text only, frozen before
  testing".

### Results E1-E4 (ran as registered) and E5 registration (2026-12-02)
- **E1 PASS both markets.** PVS falls steadily with rewiring: S&P 2.85 -> ~1.92 -> ~1.10 ->
  ~0.46 -> ~0.18 (x1e-4, p = 0, .25, .5, .75, 1; mean of 2 seeds); Nifty 1.43 -> ~0.95 ->
  ~0.50 -> ~0.09 -> ~0.02. PVS(0) beats every p >= 0.5. (`results/research/sensitivity_*.csv`)
- **E2:** permuting relation types leaves PVS unchanged (S&P 2.83/3.03 vs 2.85; Nifty 1.44/1.48
  vs 1.43): the edges carry the information, the type labels do not.
- **E3 PASS both markets:** high-confidence edges beat size-matched medium ones in all 3 draws
  (S&P 1.76 vs 0.45-0.49; Nifty 0.60 vs 0.19-0.31, x1e-4).
- **E4 PASS (narrowly), refined graph NOT adopted.** Order-swap relabelling (Haiku, $0.26 S&P,
  $0.09 Nifty): relation type unchanged for 63.9% / 62.4% of edges. Type-consistent edges beat
  inconsistent ones in all 3 draws (S&P 1.14-1.51 vs 1.04; Nifty 0.52-0.85 vs 0.27), but the
  type-consistent-only graph loses PVS (S&P 2.85 -> 2.14; Nifty 1.43 -> 1.38), so the rule keeps
  the full graph.
- **E4b (exploratory, defined after E2/E4):** "existence consistency" = the swapped label is not
  `unrelated`. 87.9% / 91.2% of edges survive the swap. Edges that do not survive carry ~no
  signal (S&P 0.06 x1e-4, t = 1.5; Nifty 0.002, t = 0.03) vs size-matched surviving edges
  (S&P 0.42-0.72, t 2.9-4.1; Nifty -0.13 to 0.32, small sample of 67 edges).
- **E5 registered now (before running):** text-only refined graph = drop edges the LLM calls
  `unrelated` when the order is swapped. Adopt it for the product if its PVS is not lower than
  the full graph's in both markets. Because the rule was derived from E4b on the same data,
  any adoption is reported as exploratory-derived, with the live record as the clean test.
- **E5 PASS, adopted.** Swap-stable graph vs full graph, PVS x1e-4: S&P 2.96 vs 2.85
  (t 6.16 vs 5.92; 1,917 vs 2,182 edges); Nifty 1.54 vs 1.43 (t 3.94 vs 3.76; 698 vs 765).
  The product now uses it: `ripple.graph.refine.swap_stable()` is applied wherever the monitor
  loads the graph (scan, build/calibrate/refit, app data); swap labels are frozen as
  `graph/swap_check_{u}.csv` and hashed in GRAPH.lock (existing hashes unchanged). The live
  Hawkes parameters were refit on it (`make refit`). The Indian mid/small-cap graph has no swap
  check yet and is used unchanged. Exploratory-derived (E4b on the same data); the live record
  is the clean test.
- **Novelty check after results** (`results/research/literature.csv`, 9 queries): order-swap
  checks of LLM judges, self-consistency as uncertainty, LLM priors refined by event data and
  null-model likelihood comparisons all exist and are not claimed. Not found: an order-swap
  filter for LLM-extracted relation edges validated by label-free downstream predictive
  validity, or a label-free graph score shown to fall with controlled corruption.

### Correction and control tests (2026-12-02, registered before running)
- **Correction.** The entries above overstate two things. (1) The swap filter was chosen after
  seeing price-based results (E4b), so the cleaned graph is NOT "frozen before testing"; only
  the original graph is. (2) E5 only required "not lower": no significance test and no control.
  E1 (score falls under rewiring) is a sanity check, not a discovery. The literature search was
  ten web queries read as snippets, so it supports "we did not find", not "does not exist".
- **C1 paired test:** log-likelihood of swap-stable graph minus full graph, day-clustered t
  (`gain_test`). Claim "improves" only if one-sided p < 0.05 in both markets.
- **C2 random control:** drop the same number of links at random (10 seeds). Claim "better than
  random pruning" only if swap-stable PVS exceeds all 10 in that market.
- **C3 confidence control:** drop the same number of lowest-confidence links (ties random, 5
  seeds). Claim "adds to the LLM's own confidence" only if swap-stable exceeds all 5.
- **C4 confidence-matched value:** dropped links vs kept links with the same confidence mix
  (10 draws, same size). Claim "low-value links" only if kept > dropped in at least 9 of 10.
- **C5 after cutoff:** PVS of full and swap-stable graphs before / from 2026-07-01 (report only).
- **Control results.** C1 fails in both markets (p = 0.103 / 0.125). C2 passes in both (10 of 10).
  C3: 2 of 5 (S&P, fail), 5 of 5 (Nifty). C4 passes in both (10 of 10). C5: after the cutoff the
  full-graph score is negative in the S&P (t = -1.4) and positive in the Nifty (t = 1.9).
- **C6 second, independent check (registered before running):** excess |SAR| on days 1-5 after
  3-sigma shocks (the volatility-study measure, no Hawkes model): kept minus withdrawn links, all
  and with withdrawn links' confidence mix (reweighted); high minus medium confidence. Date-
  clustered t. "Agrees" only if the sign is positive with one-sided p < 0.05.
- **C7 descriptive:** how labels change under the swap, and withdrawal rate by confidence,
  relation and text similarity.

## Accounts, portfolio page, bot and menu trim (2026-12-03)

- **Saved data is one JSON document per person** (holdings, watchlist, own price lines), in
  `live/userstore.py`. Disk by default; Supabase over plain HTTP when its two settings exist.
  Reason: the free host's disk is wiped on restart. Supabase was tested against a fake server
  only; no real project has been connected.
- **Sign out shows only when signed in with Google.** Guests see "Start over". Guest holdings
  do not carry over a Google sign-in because the redirect starts a new session.
- **Own price lines** replace the hope that TradingView drawings persist (the free widget
  cannot save them).
- **Zerodha removed from the app** (broker functions kept in `live/brokers.py`, unused).
- **Scorecard, full link map and method merged** into "About & evidence": they are the same for
  every user, so they left the menu. My portfolio has a map of the user's own holdings.
- **Telegram bot** (`pipeline/bot.py`): long polling, no new dependency, answers one chat only.
  Runs in the hosted app's background thread, from `make bot`, or once per session check.
- **Session check every 30 minutes** with a remembered list of sent shocks (Actions cache),
  instead of twice a day. GitHub may start scheduled runs late.
- Error messages from Telegram never include the request URL, because it contains the token.
