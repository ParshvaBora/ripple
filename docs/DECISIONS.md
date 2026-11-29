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
