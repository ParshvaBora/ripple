.PHONY: setup lint test feasibility report graph graph-trial study volatility model app-data scan notify app evaluate challengers refit sec-ciks restatement-count intraday capstone-report capstone-shots audit bot

CONFIG ?= configs/feasibility.yaml

setup:
	uv sync --all-groups

lint:
	uv run ruff check .
	uv run ruff format --check .

test:
	uv run pytest

feasibility:
	uv run python -m ripple.studies.feasibility --config $(CONFIG)

# Renders HTML + PDF (Typst) from the committed results/ files; needs Quarto installed.
report:
	uv run quarto render reports/feasibility.qmd
	uv run quarto render reports/results.qmd

# Capstone report (MIT-WPU format): .docx, plus .pdf through Pages on macOS. python-docx is
# pulled in for this run only (not a project dependency). Run capstone-shots first with the
# app running (make app) to refresh the screenshots.
capstone-report:
	uv run pytest -v --tb=no -p no:cacheprovider --junitxml=reports/capstone/data/pytest.xml tests > reports/capstone/data/pytest_output.txt || true
	uv run python reports/capstone/measure.py
	uv run --with python-docx==1.2.0 python reports/capstone/build.py --figures

capstone-shots:
	uv run python reports/capstone/screenshots.py http://localhost:8501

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
	uv run python -m ripple.studies --config configs/prototype.yaml

# Pre-registered volatility spillover test (docs/DECISIONS.md).
volatility:
	uv run python -m ripple.studies.volatility --config configs/prototype.yaml

# P3 learned model, walk-forward by year (same events as P2; graph lock checked).
model:
	uv run python -m ripple.models --config configs/prototype.yaml

# P4 Exposure Monitor. app-data rebuilds evidence + simulated alerts from history;
# scan is the daily job (also run by .github/workflows/monitor.yml).
app-data:
	uv run python -m ripple.pipeline build
	uv run python -m ripple.pipeline calibrate
	uv run python -m ripple.pipeline backfill

scan:
	uv run $(ENV) python -m ripple.pipeline scan

# Scan and send the Telegram/email digest (settings from .env or Actions secrets).
notify:
	uv run $(ENV) python -m ripple.pipeline scan --notify

app:
	uv run $(ENV) streamlit run app/ripple_app.py

# Pre-registered product acceptance tests (docs/DECISIONS.md): calibration, AUC, swing backtest.
evaluate:
	uv run python -m ripple.models.product_tests

# ML / neural-net challengers, learning curve, post-cutoff graph gain (pre-registered).
challengers:
	uv run python -m ripple.models.challengers

# Telegram bot that answers commands (needs TELEGRAM_* in .env). Ctrl-C to stop.
bot:
	uv run $(ENV) python -m ripple.pipeline.bot

# SEC EDGAR: ticker -> CIK map for the filings card (needs SEC_USER_AGENT in .env).
sec-ciks:
	uv run $(ENV) python -m ripple.live.filings ciks

# Feasibility count of 8-K Item 4.02 restatement warnings (needs SEC_USER_AGENT).
restatement-count:
	uv run $(ENV) python -m ripple.live.filings count

# Monthly refit of the live model on all data to today (also .github/workflows/refit.yml).
refit:
	uv run python -m ripple.pipeline refit

# Market-hours check (also run by .github/workflows/intraday.yml); prints, sends nothing.
intraday:
	uv run $(ENV) python -m ripple.pipeline intraday --dry-run

# Research add-on: label-free predictive-validity audit of the LLM graph (docs/DECISIONS.md).
# swap-labels calls the LLM (needs ANTHROPIC_API_KEY, under the config's spend cap).
audit:
	for m in sp500 nifty200; do \
	  uv run python -m ripple.research.graph_audit sensitivity --market $$m && \
	  uv run python -m ripple.research.graph_audit confidence --market $$m && \
	  uv run $(ENV) python -m ripple.research.graph_audit swap-labels --market $$m && \
	  uv run python -m ripple.research.graph_audit consistency --market $$m && \
	  uv run python -m ripple.research.graph_audit existence --market $$m && \
	  uv run python -m ripple.research.graph_audit refined --market $$m; done
