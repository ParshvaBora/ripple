# Ripple

A college CS research project (finance sector): it studies how a large move in one
stock spreads to linked stocks, using a company-linkage graph.

**This is not a trading system.** It produces exposure maps and research evidence, and
never buy or sell advice.

## Status

| Phase | What | State |
|---|---|---|
| 1 | Feasibility study, run on a **PROXY** (same-industry) graph | done: all gates pass ([report](reports/feasibility.qmd)) |
| 2 | Prototype: LLM graph, real study, learned model, app | locked |

Specs: [`docs/PROJECT_BRIEF.md`](docs/PROJECT_BRIEF.md),
[`docs/FEASIBILITY_SPEC.md`](docs/FEASIBILITY_SPEC.md),
[`docs/PROTOTYPE_SPEC.md`](docs/PROTOTYPE_SPEC.md). Design choices are logged in
[`docs/DECISIONS.md`](docs/DECISIONS.md).

## Quick start

Requires Python 3.12+, [uv](https://docs.astral.sh/uv/) and, for the report,
[Quarto](https://quarto.org/).

```bash
make setup        # install pinned dependencies into .venv
make test         # run the offline test suite
make lint         # ruff check + format check
make feasibility  # run the Phase 1 studies (downloads price data)
make report       # render reports/feasibility.qmd
```

All settings live in [`configs/feasibility.yaml`](configs/feasibility.yaml). Copy
`.env.example` to `.env` for any local settings; never commit `.env`.

## Layout

```
configs/                 study configuration
docs/                    brief, specs, decision log
src/ripple/feasibility/  Phase 1 code
tests/                   offline tests (small fixtures, no network)
reports/                 Quarto report (added in Phase 1, M4)
```

## Known limitations

These apply to every result:
- Survivorship bias: the constituent lists are today's members.
- yfinance data quality and availability can change.
- The LLM's prior knowledge could leak outcomes (Phase 2).
- Liquid large-cap stocks will probably show null results.

## License

MIT. See [LICENSE](LICENSE).
