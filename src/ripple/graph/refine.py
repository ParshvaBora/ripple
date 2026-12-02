"""Text-only refinement of the frozen LLM graph: drop links the LLM does not stand by.

Each linked pair was asked a second time with Firm A and Firm B swapped (same model, prompt
and schema; `python -m ripple.research.graph_audit swap-labels`). A link whose swapped answer
is `unrelated` is treated as unrelated. Research only: the
control tests (docs/DECISIONS.md, C1-C5) did not show a significant gain, and the filter was
chosen after seeing price-based results, so the app does not use it.
"""

from pathlib import Path

import pandas as pd


def swap_check_path(gdir: Path, u: str) -> Path:
    return Path(gdir) / f"swap_check_{u}.csv"


def swap_stable(g: pd.DataFrame, gdir: Path, u: str) -> pd.DataFrame:
    """Mark links whose order-swapped label is `unrelated` as unrelated (no-op if no check)."""
    p = swap_check_path(gdir, u)
    if not p.exists():
        return g
    sw = pd.read_csv(p)
    drop = set(
        zip(
            sw.loc[sw["relation_swapped"] == "unrelated", "ticker_a"],
            sw.loc[sw["relation_swapped"] == "unrelated", "ticker_b"],
            strict=True,
        )
    )
    g = g.copy()
    hit = [(a, b) in drop for a, b in zip(g["ticker_a"], g["ticker_b"], strict=True)]
    g.loc[hit, "relation"] = "unrelated"
    return g
