"""Offline tests for the P2 study (synthetic data only)."""

import numpy as np
import pandas as pd
import pytest

from ripple.feasibility import power
from ripple.study import graphs, stats


def test_rule_a_sign_and_unrelated_dropped():
    g = pd.DataFrame(
        {
            "ticker_a": ["A", "A", "B"],
            "ticker_b": ["B", "C", "C"],
            "relation": ["competitor", "unrelated", "peer"],
            "confidence": ["high"] * 3,
            "expected_sign": [-1, 1, 0],
        }
    )
    e = graphs.llm_graph(g, {"A", "B", "C"})
    assert list(e["mult"]) == [-1, 1]  # -1 only where the LLM said -1; 0 -> +1
    assert len(graphs.rejected_graph(g, {"A", "B", "C"})) == 1


def test_influence_se_matches_phase1_balanced_hit_rate():
    rng = np.random.default_rng(0)
    pos = np.sort(rng.integers(0, 300, 4000))
    pred = rng.choice([-1.0, 1.0], 4000, p=[0.3, 0.7])
    hit = (rng.random(4000) < 0.52).astype(float)
    H1, se1 = power.balanced_hit_rate(hit, pred, power.cluster_starts(pos))
    H2, infl = stats.hit_influence(hit, pred)
    assert H2 == pytest.approx(H1)
    assert stats.clustered_se(infl, pos) == pytest.approx(se1, rel=1e-6)


def test_build_pairs_predicts_sign_times_mult_and_joins_year():
    ar = pd.DataFrame(np.full((30, 3), 0.01), columns=["A", "B", "C"])
    ar["C"] = -0.01
    lookup = power.CarLookup(ar)
    ev = pd.DataFrame(
        {"pos": [5], "ticker": ["A"], "sign": [1.0], "date": pd.to_datetime(["2020-03-02"])}
    )
    d = graphs.directed(
        pd.DataFrame({"ticker_a": ["A", "A"], "ticker_b": ["B", "C"], "mult": [1, -1]})
    )
    p = stats.build_pairs(ev, d, lookup, {"h5": [1, 5]})
    assert dict(zip(p["peer"], p["pred"], strict=True)) == {"B": 1, "C": -1}
    assert stats.graph_test(pd.concat([p, p.assign(pos=6)]), "car_h5")["hit_rate"] == 1.0
    dy = d.assign(year=[2020, 2019, 2020, 2019])  # only A->B applies to a 2020 A event
    assert len(stats.build_pairs(ev, dy, lookup, {"h5": [1, 5]})) == 1


def test_paired_diff_of_a_graph_with_itself_is_zero():
    rng = np.random.default_rng(1)
    p = pd.DataFrame(
        {
            "pos": np.sort(rng.integers(0, 50, 500)),
            "pred": rng.choice([-1.0, 1.0], 500),
            "car": rng.normal(0, 0.02, 500),
        }
    )
    d = stats.paired_diff(p, p, "car")
    assert d["diff_hit_pp"] == 0 and d["diff_hit_se_pp"] == pytest.approx(0, abs=1e-12)


def test_comove_graph_uses_only_the_previous_year():
    rng = np.random.default_rng(2)
    idx = pd.bdate_range("2019-01-01", "2020-12-31")
    x = rng.normal(size=(len(idx), 4))
    y19 = idx.year == 2019
    x[y19, 1] = x[y19, 0] + 0.1 * rng.normal(size=y19.sum())  # A~B only in 2019
    x[~y19, 3] = x[~y19, 2] + 0.1 * rng.normal(size=(~y19).sum())  # C~D only in 2020
    ar = pd.DataFrame(x, index=idx, columns=list("ABCD"))
    e = graphs.comove_graph(ar, [2020], n=1, min_obs=100)
    assert (e["ticker_a"].iloc[0], e["ticker_b"].iloc[0]) == ("A", "B")


def test_shuffle_keeps_degrees_and_embedding_graph_drops_same_firm():
    edges = pd.DataFrame({"ticker_a": ["A", "A", "B"], "ticker_b": ["B", "C", "D"], "mult": 1})
    nodes = np.array(list("ABCDE"))
    s = graphs.shuffle_nodes(edges, nodes, np.random.default_rng(3))

    def deg(e):
        return sorted(pd.concat([e["ticker_a"], e["ticker_b"]]).value_counts())

    assert deg(s) == deg(edges)
    emb = np.array([[1, 0], [1, 0], [0.8, 0.6]], float)
    e = graphs.embedding_graph(emb, np.array(["GOOG", "GOOGL", "MSFT"]), n=3)
    assert ("GOOG", "GOOGL") not in set(zip(e["ticker_a"], e["ticker_b"], strict=True))


def test_volatility_excess_is_positive_only_after_the_shock():
    from ripple.study import volatility

    T = 120
    sar = pd.DataFrame(np.full((T, 2), 1.0), columns=["A", "B"])
    sar.loc[81:85, "B"] = 3.0  # B moves 3x more than usual on days 1-5 after the shock
    vlook = power.CarLookup(sar.abs())
    ev = pd.DataFrame(
        {"pos": [80], "ticker": ["A"], "sign": [1.0], "date": pd.to_datetime(["2020-06-01"])}
    )
    edges = pd.DataFrame({"ticker_a": ["A"], "ticker_b": ["B"], "mult": [1]})
    p = volatility.vol_pairs(ev, edges, vlook)
    assert p["x_v5"].iloc[0] == pytest.approx(2.0)  # mean 3 vs baseline 1
    assert p["x_v20"].iloc[0] == pytest.approx(0.5)  # (5*3 + 15*1)/20 - 1
