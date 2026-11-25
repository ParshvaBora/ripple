"""Offline tests for the Exposure Monitor (synthetic data only)."""

import numpy as np
import pandas as pd
import pytest

from ripple.monitor import alerts, appdata, evidence


def _history(seed=0):
    """Two relations; link (A,B) truly reacts more than the others."""
    rng = np.random.default_rng(seed)
    rows = []
    for year in (2017, 2018, 2019, 2020):
        for src, peer, rel, mu in [
            ("A", "B", "peer", 0.5),
            ("A", "C", "peer", 0.0),
            ("D", "E", "peer", 0.0),
            ("F", "G", "competitor", 0.1),
        ]:
            for _ in range(30):
                rows.append(
                    {
                        "src": src,
                        "peer": peer,
                        "relation": rel,
                        "year": year,
                        "x": mu + rng.normal(0, 0.5),
                        "base_abs": 0.75,
                        "same_dir": float(rng.random() < 0.5),
                    }
                )
    return pd.DataFrame(rows)


def test_shrinkage_sits_between_own_record_and_relation_prior():
    pairs, rels = evidence.fit(_history())
    p = pairs.set_index(["src", "peer"])
    prior = rels.set_index("relation").at["peer", "prior"]
    ab = p.loc[("A", "B")]
    assert prior < ab["shrunk"] <= ab["raw_mean"]  # pulled toward the prior, not past it
    assert 0 < ab["weight_own"] <= 1


def test_walk_forward_uses_only_earlier_years_and_finds_the_strong_link():
    h = _history()
    wf = evidence.walk_forward(h, first_year=2018)
    assert list(wf["test_year"]) == [2018, 2019, 2020]
    assert (wf["skill_shrunk_pct"] > 0).all()  # the link's own record helps


def test_unseen_link_falls_back_to_relation_prior():
    pairs, rels = evidence.fit(_history())
    rows = pd.DataFrame({"src": ["X"], "peer": ["Y"], "relation": ["competitor"], "x": [0.0]})
    p = evidence.predict(rows, pairs, rels)
    assert p["pred_shrunk"].iloc[0] == pytest.approx(
        rels.set_index("relation").at["competitor", "prior"]
    )


def test_alert_excess_score_and_unlinked_control():
    idx = pd.bdate_range("2026-01-01", periods=100)
    abs_sar = pd.DataFrame(1.0, index=idx, columns=list("ABCD"))
    abs_sar.iloc[71:76, 1] = 2.0  # B moves twice as much on days 1-5 after day 70
    shocks = pd.DataFrame({"date": [idx[70]], "src": ["A"], "sar": [3.5]})
    llm = pd.DataFrame(
        {
            "src": ["A"],
            "peer": ["B"],
            "relation": ["peer"],
            "confidence": ["high"],
            "reason": ["r"],
            "expected_sign": [1],
        }
    )
    pairs = pd.DataFrame(
        {"src": ["A"], "peer": ["B"], "shrunk": [0.1], "post_sd": [0.05], "n": [10]}
    )
    rels = pd.DataFrame({"relation": ["peer"], "prior": [0.05], "base_abs_sar": [0.75]})
    a = alerts.make_alerts(shocks, llm, pairs, rels, set("ABCD"), "sp500", "live")
    assert a.at[0, "control"] in {"C", "D"}  # never the shocked firm or a linked firm
    s = alerts.score(a, abs_sar)
    assert bool(s.at[0, "scored"]) and s.at[0, "realised_excess"] == pytest.approx(1.0)
    assert s.at[0, "control_excess"] == pytest.approx(0.0)
    early = alerts.score(a, abs_sar.iloc[:73])  # window not complete yet -> stays unscored
    assert not bool(early.at[0, "scored"])


def test_merge_log_keeps_existing_outcomes_and_scorecard_sign():
    base = dict(
        universe="u",
        source="live",
        src="A",
        sar=3,
        relation="peer",
        confidence="high",
        reason="r",
        expected_excess=0.1,
        expected_pct=13,
        post_sd=0.1,
        n_history=5,
        control="C",
    )
    old = pd.DataFrame(
        [
            {
                **base,
                "date": "2026-01-02",
                "peer": "B",
                "realised_excess": 0.4,
                "control_excess": 0.0,
                "scored": True,
            }
        ]
    )
    new = pd.DataFrame(
        [
            {
                **base,
                "date": "2026-01-02",
                "peer": "B",
                "realised_excess": np.nan,
                "control_excess": np.nan,
                "scored": False,
            },
            {
                **base,
                "date": "2026-01-05",
                "peer": "D",
                "realised_excess": 0.2,
                "control_excess": 0.1,
                "scored": True,
            },
        ]
    )
    log = alerts.merge_log(old, new)
    assert len(log) == 2 and log.loc[log["peer"] == "B", "realised_excess"].iloc[0] == 0.4
    sc = appdata.scorecard(log).iloc[0]
    assert sc["diff"] == pytest.approx(0.25) and sc["share_beat_control"] == 1.0
