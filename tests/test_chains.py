"""Offline tests for the chain-reaction study."""

import numpy as np
import pandas as pd

from ripple.studies import chains


def test_hops_are_shortest_graph_distances_up_to_three():
    e = pd.DataFrame({"ticker_a": ["A", "B", "C", "D", "A"], "ticker_b": ["B", "C", "D", "E", "C"]})
    d = chains.hops(chains.adjacency(e), "A")
    assert d == {"A": 0, "B": 1, "C": 1, "D": 2, "E": 3}


def test_baseline_is_mean_of_days_minus60_to_minus11():
    s = pd.DataFrame({"X": np.arange(100, dtype=float)})
    b = chains.baseline(s)
    assert b[80, 0] == np.mean(np.arange(20, 70))  # t=80 -> days 20..69
