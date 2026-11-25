.PHONY: setup lint test feasibility report graph app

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

graph app:
	@echo "LOCKED: '$@' belongs to Phase 2 (docs/PROTOTYPE_SPEC.md)."; exit 1
