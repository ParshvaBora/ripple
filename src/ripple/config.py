"""Load and check the feasibility config."""

from pathlib import Path

import yaml

REQUIRED_KEYS = (
    "seed",
    "primary_universe",
    "data",
    "universes",
    "proxy_graph",
    "market_model",
    "events",
    "horizons",
    "planted_effect",
    "scaling",
    "null_tests",
    "gates",
)


def load_config(path: str | Path) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise ValueError(f"config {path} is missing keys: {missing}")
    if cfg["proxy_graph"].get("label") != "PROXY":
        raise ValueError("Phase 1 graph must be labelled PROXY")
    return cfg
