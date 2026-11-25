"""Freeze the LLM graph: write the edge table and a SHA-256 lock that later stages check."""

import hashlib
import json
from datetime import date
from pathlib import Path

import pandas as pd

LOCK = "GRAPH.lock"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_graph(cands: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Candidates joined with their labels (all pairs kept; 'unrelated' stays as a label)."""
    c = cands.assign(pair_id=cands["ticker_a"] + "|" + cands["ticker_b"])
    keep = ["pair_id", "relation", "direction", "expected_sign", "confidence", "reason", "model"]
    g = c.merge(labels[labels["status"] == "ok"][keep], on="pair_id", how="left")
    return g.drop(columns="pair_id")


def write_lock(gdir: Path, files: list[Path], meta: dict) -> Path:
    lock = {
        "created": date.today().isoformat(),
        **meta,
        "files": {str(f.relative_to(gdir)): sha256(f) for f in sorted(files)},
    }
    path = gdir / LOCK
    path.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")
    return path


def verify_lock(gdir: Path) -> dict:
    """Raise if any locked file is missing or changed. Call before any return analysis."""
    path = gdir / LOCK
    if not path.exists():
        raise RuntimeError(f"{path} not found: freeze the graph before running return tests")
    lock = json.loads(path.read_text())
    bad = [f for f, h in lock["files"].items() if not (gdir / f).exists() or sha256(gdir / f) != h]
    if bad:
        raise RuntimeError(f"graph files changed since freeze: {bad}")
    return lock
