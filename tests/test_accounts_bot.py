"""Saved accounts, the Telegram bot and the app's login states (offline)."""

import json
import types
from pathlib import Path

import pandas as pd
import pytest

from ripple.live import userstore
from ripple.pipeline import bot, notify

APP = Path(__file__).resolve().parents[1] / "app" / "ripple_app.py"


def test_userstore_round_trip_hides_the_address(tmp_path, monkeypatch):
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    k = userstore.key_of(" Some.One@Example.com ")
    assert k == userstore.key_of("some.one@example.com") and "example" not in k
    assert userstore.load(k, tmp_path) == {}
    doc = {"holdings": [{"ticker": "NVDA", "value": 1.0}], "levels": {"NVDA": [{"price": 5}]}}
    userstore.save(k, doc, tmp_path)
    assert userstore.load(k, tmp_path) == doc
    userstore.delete(k, tmp_path)
    assert userstore.load(k, tmp_path) == {}


def test_userstore_uses_supabase_when_set(monkeypatch, tmp_path):
    monkeypatch.setenv("SUPABASE_URL", "https://x.test/")
    monkeypatch.setenv("SUPABASE_KEY", "k")
    calls = []

    def fake(method, url, params=None, headers=None, timeout=None, json=None):
        calls.append((method, url, params, json))
        return types.SimpleNamespace(
            raise_for_status=lambda: None, json=lambda: [{"doc": {"a": 1}}]
        )

    monkeypatch.setattr(userstore.requests, "request", fake)
    userstore.save("u", {"a": 1}, tmp_path)
    assert userstore.load("u", tmp_path) == {"a": 1}
    assert calls[0] == (
        "POST",
        "https://x.test/rest/v1/user_docs",
        None,
        {"key": "u", "doc": {"a": 1}},
    )
    assert calls[1][2]["key"] == "eq.u" and not list(tmp_path.iterdir())


@pytest.fixture(scope="module")
def world():
    return bot.World("NVDA:30000, TATASTEEL:200000")


def test_bot_answers_from_the_holdings(world):
    text, buttons = bot.answer(world, "/risk")
    assert "NVDA" in text and "TATASTEEL" in text and buttons
    assert world.find("nvidia") == "NVDA" and world.find("tatasteel") == "TATASTEEL.NS"
    assert "★ yours" not in bot.answer(world, "/links TATASTEEL")[0].split("\n")[0]
    assert "don't know" in bot.answer(world, "/links zzzz")[0]
    assert "number of hours" in bot.answer(world, "/mute soon")[0]
    assert "RIPPLE_PORTFOLIO" in bot.risk_text(bot.World(""))


def test_bot_commands_are_all_handled(world, monkeypatch):
    monkeypatch.setattr(bot, "news_text", lambda w, t: "n")
    monkeypatch.setattr(bot, "today_text", lambda w: "t")
    monkeypatch.setattr(bot, "results_text", lambda w: "r")
    monkeypatch.setattr(bot, "stock_text", lambda w, t: "s")
    monkeypatch.setattr(bot, "mute", lambda h: "m")
    for c in bot.COMMANDS:
        arg = " NVDA" if c in ("stock", "links") else ""
        text, _ = bot.answer(world, f"/{c}{arg}")
        assert text != bot.help_text() or c == "help", c


def test_bot_ignores_strangers(monkeypatch, world):
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "1")
    sent = []
    ups = [
        {"update_id": 7, "message": {"chat": {"id": 99}, "text": "/risk"}},
        {"update_id": 8, "message": {"chat": {"id": 1}, "text": "/help"}},
    ]
    monkeypatch.setattr(bot, "api", lambda m, **kw: ups if m == "getUpdates" else {})
    monkeypatch.setattr(notify, "send_telegram", lambda t, b=None: sent.append(t))
    assert bot.step(lambda: world, None, 0) == 9
    assert sent == [bot.help_text()]


def test_telegram_errors_never_show_the_token(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "SECRET")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "1")
    bad = types.SimpleNamespace(ok=False, status_code=401)
    monkeypatch.setattr(bot.requests, "post", lambda *a, **k: bad)
    for f in (lambda: bot.api("getMe"), lambda: notify.send_telegram("x")):
        with pytest.raises(RuntimeError) as err:
            f()
        assert "SECRET" not in str(err.value)


def test_email_has_plain_and_html_parts():
    h = notify.email_html("<b>Hi</b>\nthere", "Subject & more")
    assert "Subject &amp; more" in h and "Hi</b><br>there" in h and notify.APP_URL in h


def _app(monkeypatch, tmp_path, hosted=True, page="home", demo=True):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("RIPPLE_HOSTED", "1" if hosted else "0")
    for k in ("TELEGRAM_BOT_TOKEN", "RIPPLE_PORTFOLIO", "SUPABASE_URL"):
        monkeypatch.delenv(k, raising=False)
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.query_params["page"] = page
    if demo:
        at.query_params["demo"] = "1"
    return at


def test_guest_never_sees_sign_out(monkeypatch, tmp_path):
    at = _app(monkeypatch, tmp_path, page="about").run()
    assert not at.exception
    labels = [b.label for b in at.button]
    assert "Sign out" not in labels and "Use my own portfolio" in labels


def test_start_over_goes_back_to_the_first_screen(monkeypatch, tmp_path):
    at = _app(monkeypatch, tmp_path, page="about").run()
    next(b for b in at.button if b.label == "Use my own portfolio").click().run()
    assert not at.exception and "book_df" not in at.session_state


def test_guest_price_lines_do_not_touch_disk(monkeypatch, tmp_path):
    doc = json.dumps({"x": 1})  # a hosted guest has no key, so nothing may be written
    root = APP.parents[1] / "data" / "private" / "users"
    before = sorted(root.iterdir()) if root.exists() else []
    at = _app(monkeypatch, tmp_path, page="about").run()
    assert not at.exception and doc
    assert (sorted(root.iterdir()) if root.exists() else []) == before


def test_own_price_lines_are_drawn():
    from ripple.ui import charts

    s = pd.Series([10.0, 11.0, 10.5], index=pd.date_range("2026-01-01", periods=3))
    spec = charts.price_area(s, 10.0, False, None, [{"price": 10.8, "note": "target"}]).to_json()
    far = charts.price_area(s, 10.0, False, None, [{"price": 9999, "note": "moon"}]).to_json()
    assert "target 10.80" in spec and "moon" not in far
