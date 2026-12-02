"""Telegram bot that answers commands.

    make bot                                  long polling: replies in about a second
    python -m ripple.pipeline.bot --once      answer what is waiting, then stop (cron)

The hosted app also runs it in the background while the app is awake (start_background).
Only TELEGRAM_CHAT_ID gets answers; every other chat is ignored. Reads the same files as
the app; the holdings come from RIPPLE_PORTFOLIO.
"""

import argparse
import html
import json
import os
import threading
import time
from pathlib import Path

import pandas as pd
import requests

from ripple.live import earnings, news, quotes, userstore
from ripple.pipeline import appdata, notify
from ripple.risk import portfolio
from ripple.ui import plain

ROOT = Path(__file__).resolve().parents[3]
MARKETS = ["sp500", "nifty200"]
COMMANDS = {
    "risk": "Your portfolio's risk right now",
    "today": "Live moves of your holdings",
    "shocks": "Latest shocks, yours first",
    "stock": "One stock: /stock NVDA",
    "links": "Who a stock is linked to: /links NVDA",
    "news": "Headlines: /news NVDA (or your holdings)",
    "results": "Results dates coming up",
    "mute": "Pause session alerts: /mute 4 (hours)",
    "help": "List of commands",
}
MENU = [
    [("📊 Risk", "risk"), ("📈 Today", "today")],
    [("⚡ Shocks", "shocks"), ("📅 Results", "results")],
]
STATE = "telegram-bot"  # userstore document: mute time
USERS = ROOT / "data" / "private" / "users"
e = html.escape


# ---------------- data ----------------
class World:
    """The app's files plus the holdings; rebuilt every few minutes."""

    def __init__(self, holdings: str | None = None):
        d = {m: appdata.load(m, ROOT / "app_data", ROOT / "graph") for m in MARKETS}
        self.risk = pd.concat([d[m]["risk"].assign(market=m) for m in MARKETS], ignore_index=True)
        self.links = pd.concat([d[m]["links"] for m in MARKETS], ignore_index=True)
        self.alerts = pd.concat([d[m]["alerts"] for m in MARKETS], ignore_index=True)
        self.names = {t: n for m in MARKETS for t, n in d[m]["firms"]["name"].items()}
        raw = holdings if holdings is not None else os.environ.get("RIPPLE_PORTFOLIO", "")
        self.t, self.totals = pd.DataFrame(), {}
        if raw.strip():
            calib, rets = {}, {}
            for m in MARKETS:
                base = ROOT / "app_data" / m
                calib[m] = json.loads((base / "bands.json").read_text())
                rets[m] = pd.read_parquet(base / "returns.parquet")
            since = (pd.Timestamp(self.risk["as_of"].max()) - pd.Timedelta(days=7)).date()
            self.t, _ = portfolio.book(
                portfolio.read(raw), self.risk, self.alerts, since.isoformat(), calib
            )
            self.totals = portfolio.book_totals(self.t, rets, calib)

    @property
    def own(self) -> list[str]:
        return list(self.t["ticker"]) if len(self.t) else []

    def find(self, text: str) -> str | None:
        """NVDA, TATASTEEL or a company name -> ticker."""
        q = text.strip().upper()
        if not q:
            return None
        for c in (q, q + ".NS"):
            if c in self.names:
                return c
        hit = [t for t, n in self.names.items() if q in str(n).upper()]
        return min(hit, key=lambda t: len(str(self.names[t]))) if hit else None


# ---------------- answers (text, buttons) ----------------
def _short(t: str) -> str:
    return t.removesuffix(".NS")


def _need_book() -> str:
    return (
        "I don't know your holdings yet. Add the secret <b>RIPPLE_PORTFOLIO</b> "
        "(for example <code>NVDA:30000, TATASTEEL:200000</code>)."
    )


def risk_text(w: World) -> str:
    if not w.own:
        return _need_book()
    out = ["<b>Your risk</b>"]
    for mk, f in w.totals.items():
        out.append(
            f"{'🇮🇳' if mk == 'nifty200' else '🇺🇸'} {plain.money(f['gross'], mk)} · bad week "
            f"(1 in 20) -{plain.money(abs(f['bad_week']), mk)}"
        )
    icon = {"in path": "🔴", "watch": "🟠", "normal": "🟢"}
    for r in w.t.itertuples():
        why = f" · {e(r.direct_shocks)} shocked" if r.direct_shocks else ""
        out.append(
            f"{icon[r.status]} <b>{e(_short(r.ticker))}</b> {100 * r.p_1d:.0f}% chance of a big "
            f"move tomorrow{why}"
        )
    return "\n".join(out)


def today_text(w: World) -> str:
    if not w.own:
        return _need_book()
    b = quotes.board(w.own).set_index("ticker")
    sd = w.risk.set_index("ticker")["sigma_pct"]
    out = ["<b>Your holdings today</b> (delayed ~15 min)"]
    for t, r in b.sort_values("change_pct", key=lambda s: -s.abs()).iterrows():
        big = abs(r["change_pct"]) >= 2 * sd.get(t, float("inf"))
        out.append(
            f"{'▲' if r['change_pct'] >= 0 else '▼'} <b>{e(_short(t))}</b> "
            f"{r['change_pct']:+.1f}%{' ⚠️ big move' if big else ''}"
        )
    return "\n".join(out)


def shocks_text(w: World, n: int = 8) -> str:
    a = w.alerts[w.alerts["source"] == "live"]
    if a.empty:
        return "No live shocks logged yet."
    own = set(w.own)
    g = a.groupby(["date", "src"])["peer"].apply(lambda p: sorted(set(p) & own)).reset_index()
    g["mine"] = g["peer"].map(len) + g["src"].isin(own)
    g = g.sort_values(["date", "mine"], ascending=False).head(n)
    out = ["<b>Latest shocks</b>"]
    for r in g.itertuples():
        hit = f" → your {', '.join(_short(x) for x in r.peer)}" if r.peer else ""
        out.append(
            f"⚡ {pd.Timestamp(r.date):%d %b} <b>{e(_short(r.src))}</b> "
            f"{e(str(w.names.get(r.src, '')))}{e(hit)}"
        )
    return "\n".join(out)


def stock_text(w: World, t: str) -> str:
    out = [f"<b>{e(_short(t))}</b> {e(str(w.names.get(t, '')))}"]
    try:
        q = quotes.board([t]).iloc[0]
        c = "₹" if t.endswith(".NS") else "$"
        out.append(f"{c}{q['price']:,.2f}  ({q['change_pct']:+.1f}% today)")
    except Exception:
        out.append("Price not available right now.")
    r = w.risk[w.risk["ticker"] == t]
    if len(r):
        r = r.iloc[0]
        out.append(
            f"Big move tomorrow: <b>{100 * r['p_1d']:.0f}%</b> (usual {100 * r['p_usual']:.0f}%)\n"
            f"Normal day: ±{r['sigma_pct']:.1f}%"
        )
    return "\n".join(out)


def links_text(w: World, t: str) -> str:
    lk = w.links[w.links["src"] == t].sort_values("expected_pct", ascending=False)
    lk = lk.drop_duplicates("peer").head(8)
    if lk.empty:
        return f"No linked firms for {e(_short(t))}."
    out = [f"<b>Linked to {e(_short(t))}</b>"]
    for r in lk.itertuples():
        star = " ★ yours" if r.peer in w.own else ""
        out.append(
            f"• <b>{e(_short(r.peer))}</b> ({e(r.relation.replace('_', ' '))}){star}\n"
            f"  {e(str(r.reason))}"
        )
    return "\n".join(out)


def news_text(w: World, t: str | None) -> str:
    ts = [t] if t else w.own
    if not ts:
        return _need_book()
    f = news.latest(ts, w.names).head(6)
    if f.empty:
        return "No headlines in the last 3 days."
    return "<b>News</b>\n" + "\n".join(
        f'• {e(_short(r.ticker))}: <a href="{e(r.url)}">{e(r.title)}</a>' for r in f.itertuples()
    )


def results_text(w: World) -> str:
    if not w.own:
        return _need_book()
    near = w.links[w.links["peer"].isin(w.own)]
    near = near.sort_values("expected_pct", ascending=False).groupby("peer").head(6)
    dates = earnings.upcoming(sorted(set(w.own) | set(near["src"])))
    rd = earnings.radar(w.own, near, dates, pd.Timestamp.today())
    if rd.empty:
        return "No results dates in the next 30 days."
    return "<b>Results coming up</b>\n" + "\n".join(
        f"📅 {r.date:%a %d %b} <b>{e(_short(r.reports))}</b> → your {e(_short(r.holding))}"
        for r in rd.head(8).itertuples()
    )


def help_text() -> str:
    return "<b>TheButterflyEffect</b>\n" + "\n".join(f"/{c} - {e(d)}" for c, d in COMMANDS.items())


def mute(hours: float) -> str:
    until = time.time() + 3600 * hours
    userstore.save(STATE, {"mute_until": until if hours > 0 else 0}, USERS)
    return f"🔕 Alerts paused for {hours:g} hours." if hours > 0 else "🔔 Alerts are on."


def muted() -> bool:
    try:
        return userstore.load(STATE, USERS).get("mute_until", 0) > time.time()
    except Exception:  # storage down: better one alert too many than a missed one
        return False


def answer(w: World, text: str) -> tuple[str, list]:
    """Reply and buttons for one message. Buttons carry the next command."""
    word, _, rest = text.strip().partition(" ")
    cmd = word.lstrip("/").split("@")[0].lower()
    rest = rest.strip()
    if cmd in ("start", "help", "menu"):
        return help_text(), MENU
    simple = {"risk": risk_text, "today": today_text, "shocks": shocks_text}
    if cmd in simple:
        return simple[cmd](w), MENU
    if cmd == "results":
        return results_text(w), MENU
    if cmd == "mute":
        try:
            return mute(min(max(float(rest or 4), 0), 168)), []
        except ValueError:
            return "Use a number of hours, for example /mute 4", []
    if cmd == "news" and not rest:
        return news_text(w, None), MENU
    known = cmd in ("stock", "links", "news")
    t = w.find(rest if known else text.lstrip("/"))  # a bare "NVDA" works too
    if t is None:
        return f"I don't know that one. Try /{cmd} NVDA" if known else help_text(), MENU
    s = _short(t)
    if cmd == "links":
        return links_text(w, t), [[("📈 Stock", f"stock {t}"), ("📰 News", f"news {t}")]]
    if cmd == "news":
        return news_text(w, t), [[("📈 Stock", f"stock {t}"), ("🔗 Links", f"links {t}")]]
    return stock_text(w, t), [
        [(f"🔗 {s} links", f"links {t}"), ("📰 News", f"news {t}")],
        [("🔄 Refresh", f"stock {t}"), ("📊 My risk", "risk")],
    ]


# ---------------- Telegram ----------------
def api(method: str, **kw):
    tok = os.environ["TELEGRAM_BOT_TOKEN"]
    r = requests.post(f"https://api.telegram.org/bot{tok}/{method}", json=kw, timeout=40)
    if r.status_code == 409:
        raise Busy  # another copy of the bot is already listening
    if not r.ok:  # never raise_for_status: its message contains the token
        raise RuntimeError(f"telegram {method}: {r.status_code}")
    return r.json()["result"]


class Busy(Exception):
    pass


def step(world, offset: int | None, wait: int) -> int | None:
    """Fetch what is waiting, answer it, return the next offset."""
    chat = str(os.environ["TELEGRAM_CHAT_ID"])
    allowed = ["message", "callback_query"]
    for u in api("getUpdates", offset=offset, timeout=wait, allowed_updates=allowed):
        offset = u["update_id"] + 1
        cb = u.get("callback_query")
        m = cb["message"] if cb else u.get("message", {})
        text = cb["data"] if cb else m.get("text", "")
        if str(m.get("chat", {}).get("id")) != chat or not text:
            continue  # private bot: strangers get no answer
        if cb:
            api("answerCallbackQuery", callback_query_id=cb["id"])
        api("sendChatAction", chat_id=chat, action="typing")
        try:
            reply, buttons = answer(world(), text)
        except Exception as ex:
            reply, buttons = f"That did not work just now ({type(ex).__name__}).", MENU
        notify.send_telegram(reply, buttons)
    return offset


def run(once: bool = False) -> None:
    api(
        "setMyCommands",
        commands=[{"command": c, "description": d} for c, d in COMMANDS.items()],
    )
    cache: dict = {"at": 0.0, "w": None}

    def world() -> World:
        if time.time() - cache["at"] > 600:
            cache.update(at=time.time(), w=World())
        return cache["w"]

    offset = None
    while True:
        try:
            offset = step(world, offset, 0 if once else 25)
            if once:  # tell Telegram these are done
                if offset is not None:
                    api("getUpdates", offset=offset, timeout=0)
                return
        except Busy:
            if once:
                print("bot: another copy is already answering")
                return
            time.sleep(60)
        except (requests.RequestException, RuntimeError) as ex:
            print(f"bot: {type(ex).__name__}; retrying")
            if once:
                return
            time.sleep(15)


def start_background() -> bool:
    """Run inside the hosted app (Telegram needs no open port). False when not set up."""
    if not (os.environ.get("TELEGRAM_BOT_TOKEN") and os.environ.get("TELEGRAM_CHAT_ID")):
        return False
    threading.Thread(target=run, daemon=True, name="telegram-bot").start()
    return True


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--once", action="store_true", help="answer waiting messages, then stop")
    p.add_argument("--try", dest="text", help="print the answer to one command, send nothing")
    a = p.parse_args()
    if a.text:
        print(answer(World(), a.text)[0])
    elif not (os.environ.get("TELEGRAM_BOT_TOKEN") and os.environ.get("TELEGRAM_CHAT_ID")):
        print("bot: set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID first (docs/SETUP.md)")
    else:
        run(a.once)


if __name__ == "__main__":
    main()
