# Contributing

1. Run `make setup` and then work on a branch, not `main`.
2. Before opening a PR, run `make lint` and `make test`. CI runs both.
3. Tests must run offline: use small fixtures in `tests/`, never live downloads.
4. Don't type numbers or figures into reports by hand. They must come from code.
5. Log any non-obvious method or design choice in `docs/DECISIONS.md`.
6. Gate thresholds may only change *before* results are seen. Record every change in
   `docs/DECISIONS.md`.
7. Keep secrets out of git. Add new settings to `.env.example` with a placeholder value.
8. Don't add dependencies beyond the spec without agreeing it in an issue first.
   Pin versions in `pyproject.toml`.
