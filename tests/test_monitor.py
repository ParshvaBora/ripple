"""Offline tests for the Exposure Monitor (synthetic data only)."""

import numpy as np
import pandas as pd
import pytest

from ripple.pipeline import alerts, appdata
from ripple.risk import evidence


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


def test_news_keeps_only_headlines_that_name_the_firm():
    from ripple.live import news

    items = [
        {
            "content": {
                "title": "Nvidia stock rises on dip-buying",
                "pubDate": "2026-11-20T10:00:00Z",
            }
        },
        {
            "content": {
                "title": "Apollo Hospitals Q1 results beat",
                "pubDate": "2026-11-20T09:00:00Z",
                "provider": {"displayName": "X"},
                "canonicalUrl": {"url": "u"},
            }
        },
        {"content": {"title": "HPQ explodes after earnings", "pubDate": "2026-11-26T06:00:00Z"}},
    ]
    p = news.pick(
        items, "2026-11-20", "APOLLOHOSP.NS", ["Apollo Hospitals Enterprise", "Apollo Hospitals"]
    )
    assert list(p["title"]) == ["Apollo Hospitals Q1 results beat"] and bool(p["in_window"].iloc[0])
    q = news.pick(items, "2026-11-25", "HPQ", ["HP Inc."])
    assert list(q["title"]) == ["HPQ explodes after earnings"]
    assert news.pick(items, "2026-11-25", "MSFT", ["Microsoft"]).empty


def test_digest_and_watchlist_filter(monkeypatch):
    from ripple.pipeline import notify

    new = pd.DataFrame(
        {
            "universe": "sp500",
            "date": "2026-11-25",
            "src": ["HPQ", "HPQ", "BG"],
            "peer": ["DELL", "HPE", "ADM"],
            "sar": [4.0, 4.0, 3.1],
            "relation": ["competitor", "peer", "competitor"],
            "expected_pct": [15.0, 12.0, 22.0],
        }
    )
    text = notify.digest(new, pd.DataFrame(), {"HPQ": "HP Inc.", "DELL": "Dell"})
    assert (
        "HPQ" in text
        and "DELL Dell: competitor" in text
        and "% movement" not in text  # per-link % withdrawn (acceptance test T5)
        and "not investment" in text
    )
    monkeypatch.setenv("RIPPLE_WATCHLIST", "dell")
    assert set(notify.select(new, notify.watchlist())["src"]) == {"HPQ"}
    assert notify.digest(new.iloc[0:0], pd.DataFrame(), {}) is None
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    assert notify.send_telegram("x") == "telegram: not configured"


def test_scored_live_alerts_feed_the_daily_refit():
    idx = pd.bdate_range("2026-01-01", periods=100)
    abs_sar = pd.DataFrame(1.0, index=idx, columns=list("ABC"))
    ar = pd.DataFrame(0.001, index=idx, columns=list("ABC"))
    log = pd.DataFrame(
        {
            "universe": "u",
            "source": ["live", "simulated"],
            "date": [str(idx[70].date())] * 2,
            "src": "A",
            "peer": "B",
            "sar": 3.2,
            "relation": "peer",
            "control": "C",
            "realised_excess": np.nan,
            "control_excess": np.nan,
            "scored": False,
        }
    )
    s = alerts.score(log, abs_sar, ar=ar)
    assert (s["same_dir"] == 1.0).all() and (s["base_abs"] == 1.0).all()
    h = alerts.live_history(s, after="2026-01-01")
    assert len(h) == 1 and h["x"].iloc[0] == pytest.approx(0.0)  # simulated rows excluded
    assert alerts.live_history(s, after=str(idx[70].date())).empty  # already in history


def test_google_news_rss_is_parsed_and_quote_pages_dropped(monkeypatch):
    from ripple.live import news

    rss = b"""<rss><channel>
      <item><title>Tata Steel to buy APL Apollo stake - Reuters</title><link>https://r</link>
        <pubDate>Mon, 23 Nov 2026 12:01:12 GMT</pubDate><source>Reuters</source></item>
      <item><title>APL Apollo Share Price - Live NSE - Upstox</title><link>https://u</link>
        <pubDate>Mon, 23 Nov 2026 13:00:00 GMT</pubDate><source>Upstox</source></item>
    </channel></rss>"""

    class R:
        content = rss

        def raise_for_status(self):
            pass

    seen = {}
    monkeypatch.setattr(news.requests, "get", lambda url, **kw: seen.setdefault("url", url) and R())
    items = news.google_items("APL Apollo", "2026-11-23", india=True)
    assert [i["content"]["title"] for i in items] == ["Tata Steel to buy APL Apollo stake"]
    assert "after%3A2026-11-22" in seen["url"] and "gl=IN" in seen["url"]
    p = news.pick(items, "2026-11-23", "APLAPOLLO.NS", ["APL Apollo Tubes", "APL Apollo"])
    assert p["publisher"].iloc[0] == "Reuters" and bool(p["in_window"].iloc[0])
