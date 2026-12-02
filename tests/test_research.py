"""Predictive-validity audit helpers and the text-only graph refinement."""

import numpy as np
import pandas as pd

from ripple.graph import refine
from ripple.research.graph_audit import rewire, scramble_types, size_matched


def _graph(n=40, seed=0):
    rng = np.random.default_rng(seed)
    firms = [f"F{i}" for i in range(30)]
    rows = []
    while len(rows) < n:
        a, b = rng.choice(firms, 2, replace=False)
        rows.append(
            {
                "ticker_a": a,
                "ticker_b": b,
                "relation": rng.choice(["peer", "competitor"]),
                "confidence": "medium",
                "direction": "none",
            }
        )
    return pd.DataFrame(rows)


def _degrees(g):
    return pd.concat([g["ticker_a"], g["ticker_b"]]).value_counts().sort_index()


def test_rewire_keeps_degrees_and_layer_sizes_but_changes_edges():
    g = _graph()
    r = rewire(g, 1.0, np.random.default_rng(1))
    for rel in ("peer", "competitor"):  # swaps happen within a relation layer
        pd.testing.assert_series_equal(
            _degrees(g[g.relation == rel]), _degrees(r[r.relation == rel])
        )
    assert (g[["ticker_a", "ticker_b"]].to_numpy() != r[["ticker_a", "ticker_b"]].to_numpy()).any()
    assert (r["ticker_a"] != r["ticker_b"]).all()
    pd.testing.assert_frame_equal(rewire(g, 0.0, np.random.default_rng(1)), g)


def test_scramble_and_size_match():
    g = _graph()
    s = scramble_types(g, np.random.default_rng(2))
    assert s["relation"].value_counts().equals(g["relation"].value_counts())
    a, b = size_matched(g.iloc[:10], g.iloc[10:], np.random.default_rng(3))
    assert len(a) == len(b) == 10


def test_swap_stable_marks_only_links_the_llm_dropped(tmp_path):
    g = pd.DataFrame(
        {
            "ticker_a": ["A", "C", "E"],
            "ticker_b": ["B", "D", "F"],
            "relation": ["peer", "competitor", "peer"],
        }
    )
    pd.DataFrame(
        {"ticker_a": ["A", "C"], "ticker_b": ["B", "D"], "relation_swapped": ["unrelated", "peer"]}
    ).to_csv(refine.swap_check_path(tmp_path, "x"), index=False)
    out = refine.swap_stable(g, tmp_path, "x")
    assert out["relation"].tolist() == ["unrelated", "competitor", "peer"]
    assert refine.swap_stable(g, tmp_path, "missing").equals(g)  # no check file: unchanged
