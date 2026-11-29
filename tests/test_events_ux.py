"""Offline tests: broker import, plain-language moves, event propagation, live news feed."""

import hashlib

import numpy as np
import pandas as pd

from ripple.monitor import brokers, news, notify, plain, propagation


def test_broker_rows_become_ns_tickers_with_values_and_kite_checksum(monkeypatch):
    rows = [
        {"tradingsymbol": "TATASTEEL", "quantity": 10, "t1_quantity": 5, "last_price": 150.0},
        {"trading_symbol": "XYZ-BE", "quantity": 2, "last_price": 10.0},
        {"tradingsymbol": "ZERO", "quantity": 0, "last_price": 99.0},
    ]
    h = brokers.to_holdings(rows, "zerodha")
    assert dict(zip(h["ticker"], h["value"], strict=True)) == {
        "TATASTEEL.NS": 2250.0,
        "XYZ.NS": 20.0,
    }
    sent = {}

    class R:
        def raise_for_status(self):
            pass

        def json(self):
            return {"data": {"access_token": "tok"}}

    def post(url, data, headers, timeout):
        sent.update(data)
        return R()

    monkeypatch.setattr(brokers.requests, "post", post)
    assert brokers.kite_session("k", "s", "rt") == "tok"
    assert sent["checksum"] == hashlib.sha256(b"krts").hexdigest()
    assert "state=upstox" in brokers.upstox_login_url("id", "http://localhost:8501/")


def test_plain_language_rarity():
    h = pd.Series(np.r_[np.full(999, 0.01), 0.08])
    every, n = plain.rarity_days(h, 0.08)
    assert (every, n) == (1000.0, 1000)
    assert plain.rarity_text(every, n) == "its biggest move in 4 years"
    assert plain.rarity_text(252.0, 1000) == "about once a year"
    assert plain.rarity_text(63.0, 1000) == "about once every 3 months"
    assert plain.describe(h, -0.062).startswith("down 6.2% vs the market")
    assert (
        plain.money(250000, "nifty200") == "₹2.50 lakh" and plain.money(1234, "sp500") == "$1,234"
    )


def test_event_propagation_status_exposure_and_fades():
    idx = pd.bdate_range("2026-01-01", periods=40)
    rng = np.random.default_rng(0)
    ar = pd.DataFrame(rng.normal(0, 0.001, (40, 3)), index=idx, columns=["A", "B", "C"])
    t0 = 35
    ar.iloc[t0, 0] = -0.08  # A shocked
    ar.iloc[t0 + 1, 1] = -0.05  # B reacts the next day, same way; C stays quiet
    links = pd.DataFrame(
        {
            "src": ["A", "A"],
            "peer": ["B", "C"],
            "relation": ["competitor", "supply_chain"],
            "confidence": ["high", "low"],
            "reason": ["r", "s"],
            "expected_pct": [12.0, 4.0],
        }
    )
    sd = pd.Series({"A": 1.0, "B": 1.0, "C": 1.0})
    params = {"channels": ["self", "competitor", "supplier_to_customer"], "b": [0.5, 0.5, 0.9]}
    f = propagation.fade_days(params)
    assert round(f["competitor"], 2) == 3.32 and f["supply_chain"] > f["competitor"]
    ev = propagation.event("A", idx[t0], ar, links, sd, f)
    st = dict(zip(ev["linked"]["peer"], ev["linked"]["status"], strict=True))
    assert st == {"B": "moved with it", "C": "not yet"}
    assert ev["ar_pct"] == -8.0 and ev["days_since"] == 4 and "biggest move" in ev["rarity"]
    assert propagation.event("A", idx[-1] + pd.Timedelta(days=3), ar, links, sd) is None
    book = pd.DataFrame({"ticker": ["C", "Z"], "value": [1000.0, 5.0]})
    ex = propagation.exposure(ev["linked"], "A", book)
    assert list(ex["ticker"]) == ["C"] and ex["role"].iloc[0] == "linked"
    usual, now = propagation.swing(1000.0, 1.0, 12.0)
    assert round(usual, 2) == 22.36 and round(now / usual, 2) == 1.12
    p = ev["path"]
    assert round(p.loc[(p["ticker"] == "A") & (p["day"] == 0), "moved_pct"].iloc[0], 6) == -8.0


def test_live_feed_keeps_only_recent_relevant_headlines(monkeypatch):
    now = pd.Timestamp.now(tz="UTC")

    def item(title, ago_h):
        return {
            "content": {
                "title": title,
                "pubDate": (now - pd.Timedelta(hours=ago_h)).isoformat(),
                "provider": {"displayName": "P"},
                "canonicalUrl": {"url": "http://x"},
            }
        }

    def fake_google(q, india):
        return [
            item("Tata Steel shares slump on weak Europe outlook", 2),
            item("Tata Steel share price today live", 1),  # junk
            item("Sensex closes flat", 3),  # does not name the firm
            item("Tata Steel old story", 24 * 10),  # too old
        ]

    monkeypatch.setattr(news, "_google", fake_google)
    f = news.latest(["TATASTEEL.NS"], {"TATASTEEL.NS": "Tata Steel Ltd."})
    assert list(f["title"]) == ["Tata Steel shares slump on weak Europe outlook"]


def test_digests_use_plain_moves_not_sigmas():
    new = pd.DataFrame(
        {
            "universe": "nifty200",
            "date": "2026-11-23",
            "src": ["TATASTEEL.NS"],
            "peer": ["JSWSTEEL.NS"],
            "sar": [-4.3],
            "relation": ["competitor"],
            "expected_pct": [15.0],
            "move": ["down 6.6% vs the market, its biggest move in 2 years"],
        }
    )
    text = notify.digest(new, pd.DataFrame(), {})
    assert "down 6.6% vs the market" in text and "σ" not in text
    assert "σ" not in notify.digest(new.drop(columns="move"), pd.DataFrame(), {})
