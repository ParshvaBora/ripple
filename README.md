# Ripple

A college CS research project (finance sector): it studies how a large move in one
stock spreads to linked stocks, using a company-linkage graph.

**This is not a trading system.** It produces exposure maps and research evidence, and
never buy or sell advice.

## Status

| Phase | What | State |
|---|---|---|
| 1 | Feasibility study, run on a **PROXY** (same-industry) graph | done: all gates pass ([report](reports/feasibility.qmd)) |
| 2 | P1 LLM graph (Claude Haiku 5.5, frozen + hashed) | done |
| 2 | P2 event study vs baseline graphs: direction | done: no reliable direction effect |
| 2 | Volatility spillover test (pre-registered) | done: passes in both markets |
| 2 | P3 learned model (walk-forward) | done: no better than chance |
| 2 | P4 Exposure Monitor app with a learning loop | done |
| 2 | P5 results report ([reports/results.qmd](reports/results.qmd)) | done |
| 2 | Chain reactions (multi-hop) and typed graph Hawkes model | done: both pass |
| 2 | Option-volatility trade, Direction A trade, economic-value sizing test | done: all fail (reported) |
| 2 | Portfolio-first monitor: ripple risk, live chains, Telegram/email digest | done |

Specs: [`docs/PROJECT_BRIEF.md`](docs/PROJECT_BRIEF.md),
[`docs/FEASIBILITY_SPEC.md`](docs/FEASIBILITY_SPEC.md),
[`docs/PROTOTYPE_SPEC.md`](docs/PROTOTYPE_SPEC.md). Design choices are logged in
[`docs/DECISIONS.md`](docs/DECISIONS.md). A plain-language walk through the code is in
[`docs/CODE_GUIDE.md`](docs/CODE_GUIDE.md).

## Quick start

Requires Python 3.12+, [uv](https://docs.astral.sh/uv/) and, for the report,
[Quarto](https://quarto.org/).

```bash
make setup        # install pinned dependencies into .venv
make test         # run the offline test suite
make lint         # ruff check + format check
make feasibility  # run the Phase 1 studies (downloads price data)
make report       # render both reports (feasibility + results)
make graph        # P1: build the LLM graph (needs ANTHROPIC_API_KEY; already committed)
make study        # P2: direction study vs baseline graphs
make volatility   # pre-registered volatility spillover test
make model        # P3: walk-forward learned model
make app-data     # P4: per-link evidence + simulated alerts from history
make scan         # P4: daily scan (also runs as a GitHub Action on main)
make app          # P4: open the Exposure Monitor (Streamlit)
```

Settings live in [`configs/feasibility.yaml`](configs/feasibility.yaml) (Phase 1) and
[`configs/prototype.yaml`](configs/prototype.yaml) (Phase 2). Copy
`.env.example` to `.env` for any local settings; never commit `.env`.

## Layout

```
configs/                 study configuration
docs/                    brief, specs, decision log
src/ripple/data/         stage 1: index members, prices, data gate, company text
src/ripple/events.py     stage 2: market model, abnormal returns, shock detection
src/ripple/graph/        stage 3: the company map (shortlist, LLM labels, freeze lock)
src/ripple/studies/      stage 4: pre-registered studies (feasibility, direction, volatility, ...)
src/ripple/models/       stage 5: graph Hawkes, learned models, challengers, acceptance tests
src/ripple/risk/         stage 6: forecast, money bands, portfolio, event propagation
src/ripple/live/         live adapters: quotes, news, filings, brokers
src/ripple/pipeline/     daily scan, monthly refit, app data, alerts, digest
src/ripple/ui/           chart theme, plain-language helpers
app/                     Streamlit app
graph/                   frozen LLM graph + GRAPH.lock (committed)
app_data/                app inputs + alert log (updated by the daily scan)
results/                 study tables and figures (committed)
tests/                   offline tests (small fixtures, no network)
reports/                 Quarto report
```

## Known limitations

These apply to every result:
- Survivorship bias: the constituent lists are today's members.
- yfinance data quality and availability can change.
- The LLM's prior knowledge could leak outcomes (Phase 2).
- Liquid large-cap stocks will probably show null results.

## License

MIT. See [LICENSE](LICENSE).
