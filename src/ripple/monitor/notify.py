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

UNAME = {"sp500": "S&P 500", "nifty200": "Nifty 200"}
DISCLAIMER = "Analytics only, not investment advice. Expected movement is size, not direction."


def watchlist() -> set[str]:
    raw = os.environ.get("RIPPLE_WATCHLIST", "")
    return {t.strip().upper() for t in raw.replace(" ", ",").split(",") if t.strip()}


def select(new: pd.DataFrame, wl: set[str]) -> pd.DataFrame:
    if new.empty or not wl:
        return new
    base = {t.split(".")[0] for t in wl}
    hit = new["src"].str.split(".").str[0].isin(base) | new["peer"].str.split(".").str[0].isin(base)
    return new[hit]


def digest(new: pd.DataFrame, news: pd.DataFrame, names: dict, top: int = 5) -> str | None:
    """Plain-text digest (HTML-escaped, Telegram 'HTML' parse mode safe)."""
    if new.empty:
        return None
    lines = ["<b>Ripple: new shocks</b>"]
    for (u, day, src), g in new.groupby(["universe", "date", "src"], sort=False):
        sar = g["sar"].iloc[0]
        nm = html.escape(names.get(src, src))
        lines.append(
            f"\n<b>{html.escape(src)}</b> {nm} ({UNAME.get(u, u)}, {day}): "
            f"{'up' if sar > 0 else 'down'} {abs(sar):.1f}σ"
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
                f"{r.relation}, {r.expected_pct:+.0f}% movement vs normal"
            )
        if len(g) > top:
            lines.append(f"  … and {len(g) - top} more linked firms")
    lines.append(f"\n<i>{DISCLAIMER}</i>")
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


def deliver(new: pd.DataFrame, news: pd.DataFrame, names: dict, dry_run: bool = False):
    new = select(new, watchlist())
    text = digest(new, news, names)
    if text is None:
        return ["nothing new to send"]
    if dry_run:
        print(text)
        return ["dry run: printed only"]
    day = new["date"].max()
    return [
        send_telegram(text),
        send_email(text, f"Ripple: {new['src'].nunique()} new shocks, {day}"),
    ]
