"""Ripple Exposure Monitor - `make app` (streamlit run app/ripple_app.py).

Reads committed files (graph/, app_data/, results/prototype/), live headlines (Google
News, Yahoo) and, if you connect one, your Zerodha or Upstox holdings (read-only).
Analytics only, not investment advice.
"""

import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network

from ripple.monitor import appdata, brokers, news, plain, portfolio, propagation, risk

ROOT = Path(__file__).resolve().parents[1]
MARKETS = ["sp500", "nifty200"]
INDEX = {"sp500": "^GSPC", "nifty200": "^NSEI"}
RES = ROOT / "results" / "prototype"
SAVED_BOOK = ROOT / "data" / "private" / "holdings.csv"  # gitignored (data/)
DISCLAIMER = (
    "Analytics only, not investment advice. Ripple shows which firms are linked and how "
    "much more than usual linked firms have moved after past shocks. It does not predict "
    "price direction."
)
PAGES = [
    "My ripple risk",
    "News",
    "Event ripple",
    "Today's shocks",
    "Ripple map",
    "Scorecard",
    "Evidence & method",
]
st.set_page_config(page_title="Ripple Exposure Monitor", layout="wide")


# ---------------- data ----------------
@st.cache_data
def load(u: str) -> dict:
    d = appdata.load(u, ROOT / "app_data", ROOT / "graph")
    d.pop("ar_path")
    return d


@st.cache_data
def load_ar(u: str) -> pd.DataFrame:
    """Long history (build) extended with the latest scan's recent moves."""
    ar = pd.read_parquet(ROOT / "app_data" / u / "ar.parquet")
    f = ROOT / "app_data" / u / "recent_moves.parquet"
    if f.exists():
        rec = pd.read_parquet(f).pivot(index="date", columns="ticker", values="ar")
        ar = rec.combine_first(ar).sort_index()
    return ar


@st.cache_data
def recent(u: str) -> pd.DataFrame:
    f = ROOT / "app_data" / u / "recent_moves.parquet"
    return pd.read_parquet(f) if f.exists() else pd.DataFrame()


@st.cache_data
def fades(u: str) -> dict:
    f = ROOT / "app_data" / u / "hawkes.json"
    return propagation.fade_days(risk.load(f)) if f.exists() else {}


@st.cache_data(ttl=900, show_spinner="Fetching headlines…")
def feed(tickers: tuple[str, ...]) -> pd.DataFrame:
    return news.latest(list(tickers), NAMES)


@st.cache_data(ttl=300, show_spinner="Fetching delayed prices…")
def live(tickers: tuple[str, ...], index: str) -> pd.DataFrame:
    return propagation.live_moves(list(tickers), index)


DATA = {m: load(m) for m in MARKETS}
NAMES = {t: n for m in MARKETS for t, n in DATA[m]["firms"]["name"].items()}
SIGMA = pd.concat(
    [DATA[m]["risk"].set_index("ticker")["sigma_pct"] for m in MARKETS if len(DATA[m]["risk"])]
)


def name(t) -> str:
    return NAMES.get(t, t)


def label(t) -> str:
    return f"{t.removesuffix('.NS')} · {name(t)}"


def pct(x) -> str:
    return "n/a" if pd.isna(x) else f"{x:+.1f}%"


def move_of(t: str, day=None) -> str:
    """Plain-language move for a stock on a day (default: its latest stored day)."""
    r = recent(plain.market_of(t))
    if r.empty:
        return ""
    r = r[r["ticker"] == t]
    if day is not None:
        r = r[r["date"] == pd.Timestamp(day)]
    return plain.phrase(r.iloc[-1]) if len(r) else ""


def open_event(ticker: str, day) -> None:
    """Button callback: jump to the propagation view for this stock and day."""
    st.session_state["event_ticker"] = ticker
    st.session_state["event_date"] = pd.Timestamp(day).date()
    st.session_state["page"] = "Event ripple"


def trading_day_of(local: pd.Timestamp, india: bool):
    """A headline after the close can only move prices the next session."""
    close = (15, 30) if india else (16, 0)
    after = (local.hour, local.minute) >= close
    return (local + pd.Timedelta(days=1)).date() if after else local.date()


# ---------------- holdings: broker login callbacks, saved file, manual ----------------
def save_book(h: pd.DataFrame, source: str) -> None:
    SAVED_BOOK.parent.mkdir(parents=True, exist_ok=True)
    h.to_csv(SAVED_BOOK, index=False)
    st.session_state["book_df"] = h[["ticker", "value"]]
    st.session_state["book_msg"] = f"Imported {len(h)} holdings from {source}."


qp = st.query_params
try:
    if "request_token" in qp and brokers.configured()["zerodha"]:
        key, sec = os.environ["KITE_API_KEY"], os.environ["KITE_API_SECRET"]
        tok = brokers.kite_session(key, sec, qp["request_token"])
        save_book(brokers.to_holdings(brokers.kite_holdings(key, tok), "zerodha"), "Zerodha")
        st.query_params.clear()
    elif qp.get("state") == "upstox" and "code" in qp and brokers.configured()["upstox"]:
        cid, sec = os.environ["UPSTOX_API_KEY"], os.environ["UPSTOX_API_SECRET"]
        uri = os.environ.get("UPSTOX_REDIRECT_URI", "http://localhost:8501/")
        tok = brokers.upstox_session(qp["code"], cid, sec, uri)
        save_book(brokers.to_holdings(brokers.upstox_holdings(tok), "upstox"), "Upstox")
        st.query_params.clear()
except Exception as e:  # show the broker's error, keep the app usable
    st.session_state["book_msg"] = f"Broker import failed: {e}"
    st.query_params.clear()

if "book_df" not in st.session_state:
    if SAVED_BOOK.exists():
        st.session_state["book_df"] = pd.read_csv(SAVED_BOOK)[["ticker", "value"]]
    else:
        st.session_state["book_df"] = portfolio.read(
            os.environ.get(
                "RIPPLE_PORTFOLIO",
                "AMD:20000, NVDA:30000, DELL:15000, TATASTEEL:200000, JSWSTEEL:150000",
            )
        )

ALL_RISK = pd.concat(
    [DATA[m]["risk"].assign(market=m) for m in MARKETS if len(DATA[m]["risk"])], ignore_index=True
)
ALL_ALERTS = pd.concat([DATA[m]["alerts"] for m in MARKETS], ignore_index=True)
AS_OF = ALL_RISK["as_of"].max() if len(ALL_RISK) else None


def my_book() -> tuple[pd.DataFrame, dict]:
    if ALL_RISK.empty:
        return pd.DataFrame(), {}
    since = (pd.Timestamp(AS_OF) - pd.Timedelta(days=7)).date().isoformat()
    return portfolio.book(st.session_state["book_df"], ALL_RISK, ALL_ALERTS, since)


# ---------------- sidebar ----------------
page = st.sidebar.radio("Page", PAGES, key="page")
u = st.sidebar.selectbox(
    "Market (map, shocks, scorecard)",
    MARKETS,
    format_func={"sp500": "S&P 500 (US)", "nifty200": "Nifty 200 + mid/small caps (India)"}.get,
)
d = DATA[u]
if AS_OF:
    st.sidebar.caption(f"Data to the close on {AS_OF}; refreshed after every close.")
st.sidebar.info(DISCLAIMER)
alerts = d["alerts"]


# ---------------- pages ----------------
if page == "My ripple risk":
    st.title("My ripple risk")
    st.caption(
        "Which of your holdings are in the path of recent shocks, how much bigger their "
        "moves are likely to be, and what that means in money."
    )
    with st.expander("Your holdings", expanded="book_msg" in st.session_state):
        if "book_msg" in st.session_state:
            st.info(st.session_state.pop("book_msg"))
        cfg = brokers.configured()
        c1, c2 = st.columns(2)
        if cfg["zerodha"]:
            c1.link_button(
                "Import from Zerodha", brokers.kite_login_url(os.environ["KITE_API_KEY"])
            )
        else:
            c1.caption("Zerodha: set KITE_API_KEY and KITE_API_SECRET in .env to enable.")
        if cfg["upstox"]:
            c2.link_button(
                "Import from Upstox",
                brokers.upstox_login_url(
                    os.environ["UPSTOX_API_KEY"],
                    os.environ.get("UPSTOX_REDIRECT_URI", "http://localhost:8501/"),
                ),
            )
        else:
            c2.caption("Upstox: set UPSTOX_API_KEY and UPSTOX_API_SECRET in .env to enable.")
        st.caption(
            "Read-only: Ripple only reads your holdings; it cannot place orders. The list "
            "is kept on this computer (data/private/, never committed)."
        )
        cur = ", ".join(
            f"{t.removesuffix('.NS')}:{v:.0f}"
            for t, v in st.session_state["book_df"][["ticker", "value"]].itertuples(index=False)
        )
        raw = st.text_area("Or type them (TICKER:VALUE, comma separated; US stocks too)", cur)
        if raw != cur:
            st.session_state["book_df"] = portfolio.read(raw)
            st.rerun()

    t, summ = my_book()
    if not summ:
        st.warning("No risk file yet: run `make scan`.")
        st.stop()
    c1, c2, c3 = st.columns(3)
    c1.metric("Holdings covered", f"{summ['covered']}/{summ['holdings']}")
    c2.metric("In the ripple's path", summ.get("in_path", 0))
    c3.metric("To watch", summ.get("watch", 0))
    if summ["not_covered"]:
        st.caption("Not covered: " + ", ".join(summ["not_covered"]))
    if len(t):
        for mk in MARKETS:
            tm = t[t["market"] == mk]
            if tm.empty:
                continue
            usual, now = tm["swing_usual"].sum(), tm["swing_now"].sum()
            st.markdown(
                f"**{'India' if mk == 'nifty200' else 'US'} holdings:** typical 5-day swing "
                f"{plain.money(usual, mk)} usually, **{plain.money(now, mk)} this week** "
                f"(sum over holdings, ignores how they offset each other)."
            )
        st.dataframe(
            pd.DataFrame(
                {
                    "holding": [label(x) for x in t["ticker"]],
                    "status": t["status"],
                    "chance of a big move tomorrow": [
                        f"{100 * p:.0f}% (usually {100 * p / m:.0f}%)"
                        for p, m in zip(t["p_1d"], t["multiple"], strict=True)
                    ],
                    "big move means": [f"more than ±{2 * s:.1f}%" for s in t["daily_move_pct"]],
                    "within 5 days": [f"{100 * p:.0f}%" for p in t["p_5d"]],
                    "5-day swing: usual → now": [
                        f"{a} → {b}"
                        for a, b in zip(t["swing_usual_txt"], t["swing_now_txt"], strict=True)
                    ],
                    "trim to keep risk flat": [
                        f"{x:.0f}%" if x > 0 else "-" for x in t["trim_pct"]
                    ],
                    "why": [
                        (f"{ds} shocked ({rel}): {rs} " if ds else "")
                        + (f"| recent moves in: {dr}" if dr else "")
                        for ds, rel, rs, dr in zip(
                            t["direct_shocks"],
                            t["direct_relation"],
                            t["direct_reason"],
                            t["drivers"].fillna(""),
                            strict=True,
                        )
                    ],
                }
            ),
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            f"As of the close on {AS_OF}. 'Big move' = more than twice the stock's normal "
            "daily move beyond the market. 5-day swing = one typical 5-day move of the "
            "position. Trim appears only when a direct link was shocked: it is a "
            "conditional guide (see Evidence & method), not advice."
        )
        hot = t[t["direct_shocks"] != ""]
        for r in hot.itertuples():
            src = r.direct_shocks.split(", ")[0]
            mk = plain.market_of(src)
            ev = DATA[mk]["alerts"]
            ev = ev[(ev["src"] == src) & (ev["peer"] == r.ticker)].sort_values("date")
            if len(ev):
                st.button(
                    f"See the ripple: {src.removesuffix('.NS')} → {r.ticker.removesuffix('.NS')}",
                    key=f"ev_{r.ticker}",
                    on_click=open_event,
                    args=(src, ev["date"].iloc[-1]),
                )
    sc = appdata.scorecard(ALL_ALERTS)
    live_sc = sc[sc["source"] == "live"] if len(sc) else sc
    st.subheader("Live track record")
    if live_sc.empty:
        n_live = int((ALL_ALERTS["source"] == "live").sum())
        st.caption(
            f"{n_live} live alerts logged; each is checked 5 trading days after its shock. "
            "Results appear here as they mature (the simulated record is on Scorecard)."
        )
    else:
        r = live_sc.iloc[0]
        st.metric(
            "Alerted firms that moved more than a random firm",
            f"{100 * r['share_beat_control']:.0f}%",
            f"{int(r['n_alerts'])} live alerts checked, from {int(r['n_shock_days'])} shock days",
            delta_color="off",
        )
        if r["n_shock_days"] < 10:
            st.caption(
                "Too early to judge: alerts from the same shock day move together, so a "
                "handful of shock days says little either way. 50% = no better than chance."
            )

elif page == "News":
    st.title("News")
    st.caption(
        "Latest headlines for your holdings, the firms linked to them and the latest "
        "shocks. Click a headline to read it at the source; 'See the ripple' shows what "
        "that stock's move is doing to the firms linked to it."
    )
    t, _ = my_book()
    own = list(t["ticker"]) if len(t) else []
    links = pd.concat([DATA[m]["links"] for m in MARKETS], ignore_index=True)
    linked = (
        links[links["src"].isin(own) & ~links["peer"].isin(own)]
        .sort_values("expected_pct", ascending=False)
        .groupby("src")
        .head(4)
    )
    shocked = []
    for m in MARKETS:
        r = recent(m)
        if len(r):
            last = r[r["date"] == r["date"].max()]
            shocked += list(last.loc[last["every"] >= 63, "ticker"])  # rarer than ~once a quarter
    scope = st.radio(
        "Show", ["My book and its links", "Today's big movers", "One stock"], horizontal=True
    )
    if scope == "My book and its links":
        tickers = own + [p for p in linked["peer"] if p not in own]
    elif scope == "Today's big movers":
        tickers = shocked[:40]
    else:
        tickers = [
            st.selectbox(
                "Stock", sorted(NAMES), format_func=label, index=None, placeholder="Search"
            )
        ]
        tickers = [x for x in tickers if x]
    role = {x: "your holding" for x in own}
    for r in linked.itertuples():
        role.setdefault(r.peer, f"linked to {r.src.removesuffix('.NS')} ({r.relation})")
    c1, c2 = st.columns([4, 1])
    if c2.button("Refresh"):
        feed.clear()
    f = feed(tuple(tickers)) if tickers else pd.DataFrame()
    c1.caption(
        f"{len(f)} headlines from the last 3 days for {len(tickers)} stocks · refreshed "
        "every 15 minutes"
    )
    if f.empty:
        st.info("No recent headlines found for these stocks.")
    for k, r in enumerate(f.itertuples()):
        local = r.published.tz_convert("Asia/Kolkata" if r.ticker.endswith(".NS") else "US/Eastern")
        a, b, c = st.columns([1.3, 6, 1.4])
        tz = "IST" if r.ticker.endswith(".NS") else "ET"
        a.markdown(f"**{r.ticker.removesuffix('.NS')}**  \n{local:%d %b %H:%M} {tz}")
        tag = role.get(r.ticker, "big mover" if r.ticker in shocked else "")
        mv = move_of(r.ticker)
        b.markdown(
            f"[{r.title}]({r.url})  \n{r.publisher}"
            + (f" · *{tag}*" if tag else "")
            + (f" · last close: {mv}" if mv else "")
        )
        c.button(
            "See the ripple",
            key=f"n{k}",
            on_click=open_event,
            args=(r.ticker, trading_day_of(local, r.ticker.endswith(".NS"))),
        )

elif page == "Event ripple":
    st.title("Event ripple")
    st.caption(
        "Pick a stock and a day (or arrive here from a headline): how that move is "
        "spreading to the firms linked to it, and which of your holdings are exposed."
    )
    firms = sorted(NAMES)
    if "event_ticker" not in st.session_state and len(alerts):  # latest shock
        last = alerts.sort_values("date").iloc[-1]
        st.session_state["event_ticker"] = last["src"]
        st.session_state["event_date"] = pd.Timestamp(last["date"]).date()
    default = st.session_state.get("event_ticker", firms[0])
    c1, c2 = st.columns([3, 1])
    tk = c1.selectbox(
        "Stock", firms, index=firms.index(default) if default in firms else 0, format_func=label
    )
    day = c2.date_input("Day", st.session_state.get("event_date") or pd.Timestamp(AS_OF).date())
    st.session_state["event_ticker"], st.session_state["event_date"] = tk, day
    mk = plain.market_of(tk)
    ar = load_ar(mk)
    links = DATA[mk]["links"]
    t, _ = my_book()
    book = t[["ticker", "value", "market"]] if len(t) else pd.DataFrame()
    ev = propagation.event(tk, day, ar, links, SIGMA, fades(mk))

    if ev is None:  # after the last close: live, delayed prices
        lk = links[links["src"] == tk].drop_duplicates("peer")
        st.subheader(f"{name(tk)}: live (prices delayed ~15 minutes)")
        try:
            lv = live(tuple([tk, *lk["peer"]]), INDEX[mk]).set_index("ticker")
        except Exception as e:
            st.error(f"Could not fetch live prices: {e}")
            st.stop()
        s0 = lv.at[tk, "vs_index_pct"]
        if pd.Timestamp(lv["as_of"].iloc[0]).date() < day:
            st.info(
                f"The market has not traded since this news (latest session "
                f"{lv['as_of'].iloc[0]}): its effect shows from the next session. Below is "
                "the latest session, as a baseline."
            )
        st.markdown(
            f"**{name(tk)}** is {plain.move_text(s0)} in the session of {lv['as_of'].iloc[0]}."
        )
        rows = []
        for r in lk.itertuples():
            x = lv["vs_index_pct"].get(r.peer)
            sd = SIGMA.get(r.peer)
            z = abs(x) / sd if sd and pd.notna(x) else float("nan")
            rows.append(
                {
                    "linked firm": label(r.peer),
                    "relation": r.relation,
                    "today vs the market": pct(x),
                    "status": "moving" if z >= 2 else "not yet",
                    "usual extra movement after a shock (5 days)": pct(r.expected_pct),
                    "in your book": plain.money(book.set_index("ticker")["value"].get(r.peer), mk)
                    if len(book) and r.peer in set(book["ticker"])
                    else "",
                    "why linked (LLM)": r.reason,
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.caption("Market-relative moves here assume the stock moves one-for-one with the index.")
        st.stop()

    st.subheader(f"{name(tk)} on {ev['date']}")
    st.markdown(f"**{plain.move_text(ev['ar_pct'])}**, {ev['rarity']}.")
    nw = DATA[mk]["news"]
    nw = nw[(nw["src"] == tk) & (nw["date"].astype(str) == ev["date"])] if len(nw) else nw
    if len(nw):
        for r in nw.itertuples():
            st.markdown(f"- [{r.title}]({r.url}) — {r.publisher}")
    lnk = ev["linked"]
    ex = propagation.exposure(lnk, tk, book)
    if len(ex):
        st.markdown(
            f"### Your exposure: {plain.money(ex['value'].sum(), mk)} in {len(ex)} holdings"
        )
        exl = ex.merge(lnk, left_on="ticker", right_on="peer", how="left")
        for r in exl.itertuples():
            sd = SIGMA.get(r.ticker, float("nan"))
            us, nowv = propagation.swing(
                r.value, sd, 0 if pd.isna(r.expected_pct) else r.expected_pct
            )
            st.markdown(
                f"- **{label(r.ticker)}** ({r.role}"
                + (f", {r.relation}" if isinstance(r.relation, str) else "")
                + f"): {plain.money(r.value, mk)}; typical 5-day swing {plain.money(us, mk)} → "
                f"**{plain.money(nowv, mk)}**"
                + (
                    f"; status: **{r.status}**, moved {pct(r.moved_pct)} so far"
                    if isinstance(r.status, str)
                    else ""
                )
            )
    else:
        st.caption("None of your holdings is this stock or directly linked to it.")
    if lnk.empty:
        st.info("No linked firms in the map for this stock.")
        st.stop()
    n_not = int((lnk["status"] == "not yet").sum())
    st.markdown(
        f"### {len(lnk)} linked firms · day {ev['days_since']} of 5 · "
        f"{int(lnk['status'].str.startswith('moved').sum())} have moved, {n_not} not yet"
    )
    own = set(book["ticker"]) if len(book) else set()
    st.dataframe(
        pd.DataFrame(
            {
                "linked firm": [("★ " if p in own else "") + label(p) for p in lnk["peer"]],
                "status": lnk["status"],
                "moved since (vs market)": [pct(x) for x in lnk["moved_pct"]],
                "usual extra movement (5 days)": [pct(x) for x in lnk["expected_pct"]],
                "effect fades within": [
                    f"~{x:.0f} days" if pd.notna(x) else "" for x in lnk["fades_in_days"]
                ],
                "relation": lnk["relation"],
                "why linked (LLM)": lnk["reason"],
            }
        ),
        hide_index=True,
        use_container_width=True,
    )
    p = ev["path"]
    top = [tk, *[x for x in lnk["peer"] if x in own], *lnk["peer"].head(8)]
    p = p[p["ticker"].isin(top)].assign(
        who=lambda x: x["ticker"].map(
            lambda y: (
                "stock in the news" if y == tk else ("your holding" if y in own else "linked firm")
            )
        ),
        name=lambda x: x["ticker"].map(label),
    )
    chart = (
        alt.Chart(p)
        .mark_line(point=True)
        .encode(
            x=alt.X("day:Q", title="trading days after the event (0 = event day)"),
            y=alt.Y("moved_pct:Q", title="move vs the market since the day before (%)"),
            detail="ticker:N",
            color=alt.Color(
                "who:N",
                scale=alt.Scale(
                    domain=["stock in the news", "your holding", "linked firm"],
                    range=["#0b0b0b", "#e34948", "#b5b3ad"],
                ),
                title=None,
            ),
            strokeWidth=alt.condition(alt.datum.who == "linked firm", alt.value(1.2), alt.value(3)),
            tooltip=["name", "day", alt.Tooltip("moved_pct", title="moved %", format=".1f")],
        )
    )
    st.altair_chart(chart, use_container_width=True)
    st.caption(
        "'Moved' = at least one day since the event at least twice the firm's normal daily "
        "move. Usual extra movement = how much bigger (either direction) this link's moves "
        "have been in the 5 days after past shocks. Fades within = days until 90% of the "
        "effect is gone for this kind of link (fitted model). Direction is not predictable."
    )

elif page == "Today's shocks":
    st.title("Today's shocks")
    live_a = alerts[alerts["source"] == "live"] if not alerts.empty else alerts
    if live_a.empty:
        st.warning("No live alerts yet. Showing the most recent simulated alerts.")
        live_a = alerts
    days = sorted(live_a["date"].unique())
    recent_a = live_a[live_a["date"] >= days[-min(5, len(days))]]
    st.caption(
        "A shock is an unusually large move for that stock beyond what the market did, on "
        "a day when the market as a whole was calm. Last 5 shock days."
    )
    g = recent_a.groupby(["date", "src"]).agg(links=("peer", "size")).reset_index()
    g = g.sort_values("date", ascending=False)
    for r in g.itertuples():
        a, b, c = st.columns([1.2, 6, 1.4])
        a.markdown(f"**{r.date}**")
        nw = d["news"]
        nw = nw[(nw["src"] == r.src) & (nw["date"].astype(str) == r.date)] if len(nw) else nw
        head = f"  \n[{nw['title'].iloc[0]}]({nw['url'].iloc[0]})" if len(nw) else ""
        b.markdown(
            f"**{label(r.src)}**: {move_of(r.src, r.date) or 'large move'} · "
            f"{r.links} linked firms{head}"
        )
        c.button(
            "See the ripple", key=f"s_{r.date}_{r.src}", on_click=open_event, args=(r.src, r.date)
        )

elif page == "Ripple map":
    st.title("Ripple map")
    firms = sorted(d["links"]["src"].unique())
    default = alerts["src"].iloc[-1] if not alerts.empty else firms[0]
    f = st.selectbox(
        "Company", firms, index=firms.index(default) if default in firms else 0, format_func=label
    )
    lk = d["links"][d["links"]["src"] == f].sort_values("expected_pct", ascending=False)
    net = Network(height="520px", width="100%", bgcolor="#ffffff", font_color="#0b0b0b")
    net.add_node(f, label=f, title=name(f), color="#0b0b0b", size=28)
    width = {"low": 1, "medium": 3, "high": 6}
    for r in lk.itertuples():
        col = appdata.RELATION_COLOR.get(r.relation, "#8a8985")
        tip = (
            f"{name(r.peer)}\n{r.relation} ({r.confidence} confidence)\n"
            f"usual extra movement after a shock: {pct(r.expected_pct)}\n{r.reason}"
        )
        net.add_node(r.peer, label=r.peer, title=tip, color=col, size=14)
        net.add_edge(f, r.peer, color=col, width=width.get(r.confidence, 2), title=r.relation)
    components.html(net.generate_html(), height=540)
    st.caption(
        "Colour = relation (blue peer, orange competitor, green supply chain, yellow "
        "complementary, pink substitute); line width = LLM confidence. Hover a node."
    )
    st.dataframe(
        pd.DataFrame(
            {
                "linked firm": [label(p) for p in lk["peer"]],
                "relation": lk["relation"],
                "confidence": lk["confidence"],
                "usual extra movement (5 days)": [pct(x) for x in lk["expected_pct"]],
                "past shocks seen": lk["n"].fillna(0).astype(int),
                "why linked (LLM)": lk["reason"],
            }
        ),
        hide_index=True,
        use_container_width=True,
    )

elif page == "Scorecard":
    st.title("Scorecard: are the alerts right?")
    st.caption(
        "Every alert is checked 5 trading days later: did the linked firm move more than "
        "usual? Each alert is compared with a random unlinked firm on the same days. "
        "'simulated' = alerts replayed from 2026-07-01 using only evidence available "
        "before that date (after the LLM's training cutoff); 'live' = the daily scan."
    )
    sc = appdata.scorecard(alerts)
    if sc.empty:
        st.info("No checked alerts yet.")
    else:
        st.dataframe(
            pd.DataFrame(
                {
                    "source": sc["source"],
                    "alerts checked": sc["n_alerts"],
                    "shock days": sc["n_shock_days"],
                    "alerted firm moved more than a random firm": [
                        f"{100 * x:.0f}% of the time" for x in sc["share_beat_control"]
                    ],
                    "difference in movement (95% CI)": [
                        f"{r.diff:+.3f} ({r.diff - 1.96 * r.diff_se:+.3f} to "
                        f"{r.diff + 1.96 * r.diff_se:+.3f})"
                        for r in sc.itertuples()
                    ],
                }
            ),
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            "Difference is in units of each firm's normal daily move; above zero means "
            "alerted firms moved more than unlinked firms."
        )
    st.subheader("Does the evidence get sharper with more history?")
    ev_path = RES / "p4_evidence_eval.csv"
    if ev_path.exists():
        e = pd.read_csv(ev_path)
        e = e[e["universe"] == u]
        long = e.melt(
            id_vars="test_year",
            value_vars=["skill_relation_pct", "skill_shrunk_pct"],
            var_name="estimate",
            value_name="skill",
        )
        long["estimate"] = long["estimate"].map(
            {"skill_relation_pct": "relation-type average", "skill_shrunk_pct": "per-link, shrunk"}
        )
        ch = (
            alt.Chart(long)
            .mark_line(point=True, strokeWidth=2)
            .encode(
                x=alt.X("test_year:O", title="test year (fitted on all earlier years)"),
                y=alt.Y("skill:Q", title="% lower error than the overall average"),
                color=alt.Color("estimate:N", scale=alt.Scale(range=["#8a8985", "#2a78d6"])),
                tooltip=["test_year", "estimate", alt.Tooltip("skill", format=".2f")],
            )
        )
        zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#52514e").encode(y="y:Q")
        st.altair_chart(ch + zero, use_container_width=True)
        st.caption(
            "Above zero = the link's own record helps predict its next reaction. Per-link "
            "estimates are pulled toward their relation-type average until enough past "
            "shocks accumulate (empirical-Bayes shrinkage)."
        )

else:
    st.title("Evidence & method")
    r = pd.read_csv(RES / "results.csv")
    r = r[(r["universe"] == u) & (r["sample"] == "all") & (r["horizon"] == "h5")]
    v = pd.read_csv(RES / "vol_random_summary.csv").set_index("universe").loc[u]
    m = pd.read_csv(RES / "p3_metrics.csv")
    m = m[m["universe"] == u].set_index("model")
    llm = r.set_index("graph").loc["LLM"]
    st.markdown(f"""
**What Ripple does.** An LLM read anonymised business descriptions of every pair of
similar companies and labelled how they are linked (competitor, supply chain, peer, ...),
with a one-line reason. The link map was frozen before any price data was examined.

**A shock** is a move of at least 3 standard deviations beyond what the market explains,
on a day that was not market-wide. In the app this is shown as the move vs the market (%)
and how rare it is for that stock.

**Direction: not predictable.** After a shock, linked firms moved the same way
{100 * llm["hit_rate"]:.1f}% of the time (50% = chance), average {llm["car_bps"]:+.1f} bps
over 5 days. A learned model did no better (out-of-sample AUC
{m.at["logistic", "auc"]:.3f} logistic, {m.at["lightgbm", "auc"]:.3f} LightGBM; 0.5 = chance).

**Movement size: yes (pre-registered test, passed).** Linked firms' excess |abnormal
return| over days 1-5 was {v["llm_mean"]:.3f}, against {v["random_lo"]:.3f} to
{v["random_hi"]:.3f} for randomly shuffled links (permutation p = {v["p_value"]:.3f}).

**How to use it.** As a risk map: which of your holdings are exposed to a shock, why, and
how much extra movement that kind of link has historically brought. Not as a buy/sell
signal.

**Sizing.** Used on every stock every day, the ripple forecast does not beat a standard
volatility model (pre-registered test, failed). The "trim" on *My ripple risk* applies
only to holdings linked to a fresh shock, where the extra movement is measured; treat it
as a conditional guide, not a portfolio-wide rule.

**Limitations.** Survivorship (today's index members only); Yahoo Finance data; business
descriptions are from 2026 (look-ahead for older events); the LLM may recognise firms
from product names; effects are small and averages hide large variation. Live prices on
*Event ripple* are delayed and assume each stock moves one-for-one with the index.
""")
    st.caption(
        "All numbers above are read from results/prototype/, produced by `make study`, "
        "`make volatility` and `make model`."
    )

st.caption(DISCLAIMER)
