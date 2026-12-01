"""Deliver a short digest of new shocks and exposed linked firms by Telegram and/or email.

Configured only through environment variables (GitHub Actions secrets in production):
  TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID            - Telegram Bot API
  SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASSWORD, EMAIL_TO  - email over SMTP (TLS)
  RIPPLE_WATCHLIST  (optional) comma-separated tickers: only shocks touching them
Missing settings -> that channel is skipped. Nothing is sent when there is nothing new.
"""

import html
import os
import smtplib
from email.message import EmailMessage

import pandas as pd
import requests

from ripple.monitor import plain

UNAME = {"sp500": "S&P 500", "nifty200": "Nifty 200"}
DISCLAIMER = (
    "Analytics only, not investment advice. Ripple sizes risk; it does not predict direction."
)


def watchlist() -> set[str]:
    raw = os.environ.get("RIPPLE_WATCHLIST", "")
    return {t.strip().upper() for t in raw.replace(" ", ",").split(",") if t.strip()}


def select(new: pd.DataFrame, wl: set[str]) -> pd.DataFrame:
    if new.empty or not wl:
        return new
    base = {t.split(".")[0] for t in wl}
    hit = new["src"].str.split(".").str[0].isin(base) | new["peer"].str.split(".").str[0].isin(base)
    return new[hit]


def _move(r) -> str:
    """Plain-language move from the scan ('down 6.2% vs the market, ...')."""
    m = r.get("move", "") if hasattr(r, "get") else getattr(r, "move", "")
    if isinstance(m, str) and m:
        return m
    return f"large {'rise' if r['sar'] > 0 else 'fall'} vs the market"


def digest(new: pd.DataFrame, news: pd.DataFrame, names: dict, top: int = 5) -> str | None:
    """Plain-text digest (HTML-escaped, Telegram 'HTML' parse mode safe)."""
    if new.empty:
        return None
    lines = ["<b>Ripple: new shocks</b>"]
    for (u, day, src), g in new.groupby(["universe", "date", "src"], sort=False):
        nm = html.escape(names.get(src, src))
        lines.append(
            f"\n<b>{html.escape(src)}</b> {nm} ({UNAME.get(u, u)}, {day}): "
            f"{html.escape(_move(g.iloc[0]))}"
        )
        n = news[(news["date"].astype(str) == day) & (news["src"] == src)] if len(news) else news
        for r in n.head(2).itertuples():
            tag = "" if r.in_window else " (latest story, not dated to the shock)"
            lines.append(
                f'  📰 <a href="{html.escape(r.url)}">{html.escape(r.title)}</a>'
                f" ({html.escape(r.publisher)}){tag}"
            )
        g = g.sort_values("expected_pct", ascending=False)
        for r in g.head(top).itertuples():
            lines.append(
                f"  → {html.escape(r.peer)} {html.escape(names.get(r.peer, ''))}: "
                f"{str(r.relation).replace('_', ' ')}"
            )
        if len(g) > top:
            lines.append(f"  … and {len(g) - top} more linked firms")
    lines.append(f"\n<i>{DISCLAIMER}</i>")
    return "\n".join(lines)


def portfolio_digest(
    t: pd.DataFrame,
    summary: dict,
    new: pd.DataFrame,
    news: pd.DataFrame,
    names: dict,
    totals: dict | None = None,
    top_other: int = 3,
) -> str | None:
    """Book-first digest: holdings in the ripple's path (why, how big, money at risk),
    then a few other new shocks. None when nothing in the book is elevated and nothing
    is new."""
    hot = t[t["status"] != "normal"] if len(t) else t
    if hot.empty and new.empty:
        return None
    e = html.escape
    lines = ["<b>Ripple: your book</b>"]
    if len(t):
        lines.append(
            f"{summary['in_path']} in the ripple's path, {summary['watch']} to watch, of "
            f"{summary['covered']} holdings covered."
        )
    for mk, f in (totals or {}).items():
        lines.append(
            f"{'India' if mk == 'nifty200' else 'US'} book: typical week "
            f"±{plain.money(f['typical'], mk)}; bad week (1 in 20) could lose "
            f"{plain.money(f['bad_week'], mk)}."
        )
    for r in hot.itertuples():
        lines.append(
            f"\n<b>{e(r.ticker)}</b> {e(str(r.name))}: <b>{r.status}</b>, "
            f"{100 * r.p_1d:.0f}% chance of a big move tomorrow (more than "
            f"±{2 * r.daily_move_pct:.1f}% vs the market; "
            f"usually {100 * r.p_1d / r.multiple:.0f}%), "
            f"{100 * r.p_5d:.0f}% within 5 days"
        )
        if r.direct_shocks:
            lines.append(
                f"  linked to today's shock in {e(r.direct_shocks)} "
                f"({e(r.direct_relation)}): {e(r.direct_reason)}"
            )
        if r.drivers:
            lines.append(f"  driven by: {e(r.drivers)}")
        wid = f" (widened {r.widened_pct:.0f}% for the linked shock)" if r.widened_pct > 0 else ""
        lines.append(
            f"  money: typical week ±{e(r.typical_txt)}, bad week (1 in 20) could lose "
            f"{e(r.bad_week_txt)}{wid}"
        )
        if r.trim_pct >= 5:
            lines.append(
                f"  swinging more than usual: trim ~{r.trim_pct:.0f}% to bring it back to "
                "its usual risk"
            )
    if len(new):
        own = set(t["ticker"]) if len(t) else set()
        other = new[~new["src"].isin(own)].drop_duplicates(["date", "src"])
        other = other.reindex(other["sar"].abs().sort_values(ascending=False).index).head(top_other)
        if len(other):
            lines.append("\n<b>Other new shocks</b>")
            for r in other.itertuples():
                lines.append(f"  {e(r.src)} {e(names.get(r.src, ''))}: {e(_move(r._asdict()))}")
    lines.append(f"\n<i>{DISCLAIMER} Trim is a risk-sizing suggestion, not advice.</i>")
    return "\n".join(lines)


def send_telegram(text: str) -> str:
    tok, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not (tok and chat):
        return "telegram: not configured"
    for i in range(0, len(text), 3900):  # Telegram limit is 4096 characters per message
        r = requests.post(
            f"https://api.telegram.org/bot{tok}/sendMessage",
            json={
                "chat_id": chat,
                "text": text[i : i + 3900],
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
            timeout=30,
        )
        r.raise_for_status()
    return "telegram: sent"


def send_email(text: str, subject: str) -> str:
    env = {k: os.environ.get(k) for k in ("SMTP_HOST", "SMTP_USER", "SMTP_PASSWORD", "EMAIL_TO")}
    if not all(env.values()):
        return "email: not configured"
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = subject, env["SMTP_USER"], env["EMAIL_TO"]
    plain = text.replace("<b>", "").replace("</b>", "").replace("<i>", "").replace("</i>", "")
    msg.set_content(html.unescape(plain))
    msg.add_alternative("<pre style='font-family:inherit'>" + text + "</pre>", subtype="html")
    with smtplib.SMTP(env["SMTP_HOST"], int(os.environ.get("SMTP_PORT", "587")), timeout=30) as s:
        s.starttls()
        s.login(env["SMTP_USER"], env["SMTP_PASSWORD"])
        s.send_message(msg)
    return "email: sent"


def deliver(
    new: pd.DataFrame,
    news: pd.DataFrame,
    names: dict,
    dry_run: bool = False,
    text: str | None = None,
):
    if text is None:
        new = select(new, watchlist())
        text = digest(new, news, names)
    if text is None:
        return ["nothing new to send"]
    if dry_run:
        print(text)
        return ["dry run: printed only"]
    subject = (
        f"Ripple: {new['src'].nunique()} new shocks, {new['date'].max()}"
        if len(new)
        else "Ripple: your book's ripple risk"
    )
    return [send_telegram(text), send_email(text, subject)]
