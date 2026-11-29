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


def portfolio_digest(
    t: pd.DataFrame,
    summary: dict,
    chains: pd.DataFrame,
    new: pd.DataFrame,
    news: pd.DataFrame,
    names: dict,
    top_other: int = 3,
    max_chains: int = 5,
) -> str | None:
    """Book-first digest: holdings in the ripple's path, live chain updates, then a few
    other new shocks. None when nothing in the book is elevated and nothing is new."""
    hot = t[t["status"] != "normal"] if len(t) else t
    if hot.empty and new.empty:
        return None
    e = html.escape
    lines = ["<b>Ripple: your book</b>"]
    if len(t):
        lines.append(
            f"{summary['in_path']} in the ripple's path, {summary['watch']} to watch, of "
            f"{summary['covered']} holdings covered. Book: about "
            f"{summary['book_extra_move_pct']:+.1f}% extra movement expected this week."
        )
    for r in hot.itertuples():
        lines.append(
            f"\n<b>{e(r.ticker)}</b> {e(str(r.name))}: <b>{r.status}</b>, "
            f"{r.multiple:.1f}x its usual chance of a big move tomorrow "
            f"({100 * r.p_1d:.0f}%), {100 * r.p_5d:.0f}% over 5 days"
        )
        if r.direct_shocks:
            lines.append(
                f"  linked to today's shock in {e(r.direct_shocks)} "
                f"({e(r.direct_relation)}): {e(r.direct_reason)}"
            )
        if r.drivers:
            lines.append(f"  driven by: {e(r.drivers)}")
        if r.extra_move_pct > 0:
            lines.append(
                f"  daily move ±{r.daily_move_pct:.1f}% → ±{r.daily_move_week_pct:.1f}% "
                f"this week; to keep risk flat, trim ~{r.trim_pct:.0f}%"
            )
    c = chains[chains["hop1_reacted"].astype(bool)] if len(chains) else chains
    if len(c):
        own = set(t["ticker"]) if len(t) else set()
        # chains that reach one of your holdings first, at most `max_chains` lines
        c = c.assign(mine=c["hop2"].isin(own)).sort_values("mine", ascending=False)
        lines.append("\n<b>Ripple updates</b>")
        for k, ((day, src, h1), g) in enumerate(c.groupby(["date", "src", "hop1"], sort=False)):
            if k == max_chains:
                break
            g = g.dropna(subset=["hop2"]).drop_duplicates("hop2")
            g = g.sort_values("hop2_multiple", ascending=False)
            nxt = [
                f"<b>{e(x)}</b> ({m:.1f}x)" if x in own else f"{e(x)} ({m:.1f}x)"
                for x, m in zip(g["hop2"], g["hop2_multiple"], strict=True)
            ][:4]
            lines.append(
                f"  {e(src)} ({day}) → {e(h1)} reacted "
                f"({c.loc[c['hop1'] == h1, 'hop1_max_sar'].iloc[0]:+.1f}σ)"
                + (f" → next hop (risk vs usual): {', '.join(nxt)}" if nxt else "")
            )
    if len(new):
        own = set(t["ticker"]) if len(t) else set()
        other = new[~new["src"].isin(own)].drop_duplicates(["date", "src"])
        other = other.reindex(other["sar"].abs().sort_values(ascending=False).index).head(top_other)
        if len(other):
            lines.append("\n<b>Other new shocks</b>")
            for r in other.itertuples():
                lines.append(
                    f"  {e(r.src)} {e(names.get(r.src, ''))}: "
                    f"{'up' if r.sar > 0 else 'down'} {abs(r.sar):.1f}σ"
                )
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
