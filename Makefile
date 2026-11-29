.PHONY: setup lint test feasibility report graph graph-trial study volatility model app-data scan notify app

CONFIG ?= configs/feasibility.yaml

setup:
	uv sync --all-groups

lint:
	uv run ruff check .
	uv run ruff format --check .

test:
	uv run pytest

feasibility:
	uv run python -m ripple.feasibility --config $(CONFIG)

# Renders HTML + PDF (Typst) from the committed results/ files; needs Quarto installed.
report:
	uv run quarto render reports/feasibility.qmd
	uv run quarto render reports/results.qmd

# Loads ANTHROPIC_API_KEY from .env when present (never committed).
ENV := $(if $(wildcard .env),--env-file .env,)
GRAPH := uv run $(ENV) python -m ripple.graph

# Full LLM graph build: descriptions -> candidates -> labels (Batch API) -> freeze + lock.
graph:
	$(GRAPH) text
	$(GRAPH) shortlist
	$(GRAPH) label
	$(GRAPH) freeze

# Cost/quality check before the full run: 50 pairs via direct calls.
graph-trial:
	$(GRAPH) label --universe sp500 --limit 50 --sync

# P2 real event study on the frozen graph (refuses to run if graph/ no longer matches the lock).
study:
	uv run python -m ripple.study --config configs/prototype.yaml

# Pre-registered volatility spillover test (docs/DECISIONS.md).
volatility:
	uv run python -m ripple.study.volatility --config configs/prototype.yaml

# P3 learned model, walk-forward by year (same events as P2; graph lock checked).
model:
	uv run python -m ripple.model --config configs/prototype.yaml

# P4 Exposure Monitor. app-data rebuilds evidence + simulated alerts from history;
# scan is the daily job (also run by .github/workflows/monitor.yml).
app-data:
	uv run python -m ripple.monitor build
	uv run python -m ripple.monitor backfill

scan:
	uv run $(ENV) python -m ripple.monitor scan

# Scan and send the Telegram/email digest (settings from .env or Actions secrets).
notify:
	uv run $(ENV) python -m ripple.monitor scan --notify

app:
	uv run $(ENV) streamlit run app/ripple_app.py
