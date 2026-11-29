"""Ripple Exposure Monitor - `make app` (streamlit run app/ripple_app.py).

Reads only committed files (graph/, app_data/, results/prototype/). Analytics only,
not investment advice.
"""

import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network

from ripple.monitor import appdata, portfolio

ROOT = Path(__file__).resolve().parents[1]
MARKETS = ["sp500", "nifty200"]
RES = ROOT / "results" / "prototype"
DISCLAIMER = (
    "Analytics only, not investment advice. Ripple shows which firms are linked and how "
    "linked firms have behaved after past shocks. It does not predict price direction."
)
st.set_page_config(page_title="Ripple Exposure Monitor", layout="wide")


@st.cache_data
def load(u: str) -> dict:
    d = appdata.load(u, ROOT / "app_data", ROOT / "graph")
    d.pop("ar_path")
    return d


@st.cache_data
def load_ar(u: str) -> pd.DataFrame:
    return pd.read_parquet(ROOT / "app_data" / u / "ar.parquet")


def name(d, t) -> str:
    return d["firms"]["name"].get(t, t)


def pct(x) -> str:
    return "n/a" if pd.isna(x) else f"{x:+.1f}%"


# ---------------- sidebar ----------------
u = st.sidebar.selectbox(
    "Market",
    ["sp500", "nifty200"],
    format_func={"sp500": "S&P 500 (US)", "nifty200": "Nifty 200 (India)"}.get,
)
page = st.sidebar.radio(
    "Page",
    [
        "My ripple risk",
        "Today's shocks",
        "Ripple map",
        "My portfolio",
        "Event replay",
        "Scorecard",
        "Evidence & method",
    ],
)
d = load(u)
s = d["status"]
if s:
    st.sidebar.caption(
        f"Last scan: {s['scanned_at']} · data to {s['last_trading_day']} · "
        f"{s['shocks_in_window']} shocks in the last 5 trading days"
    )
st.sidebar.info(DISCLAIMER)
alerts = d["alerts"]


def shock_table(a: pd.DataFrame) -> pd.DataFrame:
    t = a.groupby(["date", "src"]).agg(sar=("sar", "first"), links=("peer", "size")).reset_index()
    t["firm"] = [name(d, x) for x in t["src"]]
    t["move"] = ["up" if x > 0 else "down" for x in t["sar"]]
    t["size (σ)"] = t["sar"].abs().round(1)
    return t.sort_values(["date", "size (σ)"], ascending=[False, False])


def alert_view(a: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "linked firm": [f"{p} · {name(d, p)}" for p in a["peer"]],
            "relation": a["relation"],
            "expected movement vs normal": [pct(x) for x in a["expected_pct"]],
            "past shocks seen": a["n_history"],
            "why linked (LLM)": a["reason"],
        }
    )


# ---------------- pages ----------------
if page == "My ripple risk":
    st.title("My ripple risk")
    st.caption(
        "Your holdings against today's shocks: chance of a large move (|SAR| >= 2) tomorrow "
        "and over 5 days from the typed graph Hawkes model, which links are driving it, and "
        "a risk-flat sizing suggestion from the validated 5-day extra-movement evidence."
    )
    default_book = os.environ.get(
        "RIPPLE_PORTFOLIO", "AMD:20000, NVDA:30000, DELL:15000, TATASTEEL:200000, JSWSTEEL:150000"
    )
    raw = st.text_area(
        "Holdings (TICKER:VALUE, comma separated; Indian tickers without .NS ok)",
        st.session_state.get("book", default_book),
    )
    st.session_state["book"] = raw
    all_risk = pd.concat([load(m)["risk"].assign(market=m) for m in MARKETS], ignore_index=True)
    all_alerts = pd.concat([load(m)["alerts"] for m in MARKETS], ignore_index=True)
    if all_risk.empty:
        st.warning("No risk file yet: run `make scan`.")
        st.stop()
    as_of = all_risk["as_of"].max()
    since = (pd.Timestamp(as_of) - pd.Timedelta(days=7)).date().isoformat()
    t, summ = portfolio.book(portfolio.read(raw), all_risk, all_alerts, since)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Holdings covered", f"{summ['covered']}/{summ['holdings']}")
    c2.metric("In the ripple's path", summ.get("in_path", 0))
    c3.metric("To watch", summ.get("watch", 0))
    c4.metric("Book: extra movement this week", f"{summ.get('book_extra_move_pct', 0):+.1f}%")
    if summ["not_covered"]:
        st.caption("Not covered: " + ", ".join(summ["not_covered"]))
    st.caption(f"Risk as of the close on {as_of}; refreshed after each close.")
    if len(t):
        st.dataframe(
            pd.DataFrame(
                {
                    "holding": [f"{x} · {y}" for x, y in zip(t["ticker"], t["name"], strict=True)],
                    "status": t["status"],
                    "risk tomorrow vs usual": [
                        f"{m:.1f}x ({100 * p:.0f}%)"
                        for m, p in zip(t["multiple"], t["p_1d"], strict=True)
                    ],
                    "chance over 5 days": [f"{100 * p:.0f}%" for p in t["p_5d"]],
                    "daily move: usual -> this week": [
                        f"±{a:.1f}% -> ±{b:.1f}%"
                        for a, b in zip(t["daily_move_pct"], t["daily_move_week_pct"], strict=True)
                    ],
                    "trim to keep risk flat": [
                        f"{x:.0f}%" if x > 0 else "-" for x in t["trim_pct"]
                    ],
                    "why": [
                        (f"{ds} shocked ({rel}): {rs} " if ds else "")
                        + (f"| drivers: {dr}" if dr else "")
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
        chains = pd.concat([load(m)["chains"] for m in MARKETS], ignore_index=True)
        mine = portfolio.chains_for(chains, set(t["ticker"])) if len(chains) else chains
        mine = mine[mine["hop1_reacted"].astype(bool)] if len(mine) else mine
        if len(mine):
            st.subheader("Ripple updates touching your book")
            own = set(t["ticker"])
            for (day, src, h1), g in list(mine.groupby(["date", "src", "hop1"], sort=False))[:8]:
                g = g.dropna(subset=["hop2"]).drop_duplicates("hop2")
                g = g.sort_values("hop2_multiple", ascending=False).head(5)
                nxt = ", ".join(f"**{x}**" if x in own else x for x in g["hop2"]) or "-"
                st.markdown(
                    f"- {src} ({day}) → **{h1} reacted** "
                    f"({g['hop1_max_sar'].iloc[0] if len(g) else 0:+.1f}σ) → next: {nxt}"
                )
    sc = appdata.scorecard(all_alerts)
    live = sc[sc["source"] == "live"] if len(sc) else sc
    st.subheader("Live track record")
    if live.empty:
        n_live = int((all_alerts["source"] == "live").sum())
        st.caption(
            f"{n_live} live alerts logged; each is scored 5 trading days after its "
            "shock. Scores appear here as they mature (simulated record on Scorecard)."
        )
    else:
        r = live.iloc[0]
        st.metric(
            "Alerted firms vs random firms (excess movement)",
            f"{r['diff']:+.3f}",
            f"{int(r['n_alerts'])} live alerts scored",
        )

elif page == "Today's shocks":
    st.title("Today's shocks")
    live = alerts[alerts["source"] == "live"] if not alerts.empty else alerts
    if live.empty:
        st.warning("No live alerts yet. Showing the most recent simulated alerts.")
        live = alerts
    last = live["date"].max()
    recent = live[live["date"] >= sorted(live["date"].unique())[-min(5, live["date"].nunique())]]
    st.caption(
        "A shock is a move of at least 3 standard deviations beyond what the market explains, "
        "on a day that was not market-wide. Most recent shock day: " + str(last)
    )
    t = shock_table(recent)
    st.dataframe(
        t[["date", "src", "firm", "move", "size (σ)", "links"]],
        hide_index=True,
        use_container_width=True,
    )
    pick = st.selectbox("Show linked firms for", [f"{r.date} · {r.src}" for r in t.itertuples()])
    if pick:
        dt, src = pick.split(" · ")
        a = recent[(recent["date"] == dt) & (recent["src"] == src)].sort_values(
            "expected_pct", ascending=False
        )
        nw = d["news"]
        nw = nw[(nw["date"].astype(str) == dt) & (nw["src"] == src)] if len(nw) else nw
        st.subheader(f"Why did {name(d, src)} move?")
        if nw.empty:
            st.caption(
                "No headline naming this firm was found (headlines are collected for "
                "live shocks only)."
            )
        for r in nw.itertuples():
            when = "" if r.in_window else " · latest story, not dated to the shock"
            st.markdown(f"- [{r.title}]({r.url}) — {r.publisher}, {r.published} UTC{when}")
        st.subheader(f"{name(d, src)}: {len(a)} linked firms")
        st.caption(
            "Expected movement = how much more than usual the linked firm has tended to "
            "move (either way) in the 5 days after shocks like this. Direction is not "
            "predictable."
        )
        st.dataframe(alert_view(a), hide_index=True, use_container_width=True)

elif page == "Ripple map":
    st.title("Ripple map")
    firms = sorted(d["links"]["src"].unique())
    default = alerts["src"].iloc[-1] if not alerts.empty else firms[0]
    f = st.selectbox(
        "Company",
        firms,
        index=firms.index(default) if default in firms else 0,
        format_func=lambda t: f"{t} · {name(d, t)}",
    )
    lk = d["links"][d["links"]["src"] == f].sort_values("expected_pct", ascending=False)
    net = Network(height="520px", width="100%", bgcolor="#ffffff", font_color="#0b0b0b")
    net.add_node(f, label=f, title=name(d, f), color="#0b0b0b", size=28)
    width = {"low": 1, "medium": 3, "high": 6}
    for r in lk.itertuples():
        col = appdata.RELATION_COLOR.get(r.relation, "#8a8985")
        tip = (
            f"{name(d, r.peer)}\n{r.relation} ({r.confidence} confidence)\n"
            f"expected movement vs normal: {pct(r.expected_pct)}\n{r.reason}"
        )
        net.add_node(r.peer, label=r.peer, title=tip, color=col, size=14)
        net.add_edge(f, r.peer, color=col, width=width.get(r.confidence, 2), title=r.relation)
    show2 = st.checkbox("Show the next hop (firms linked to these), sized by today's risk")
    rk = d["risk"].set_index("ticker") if len(d["risk"]) else pd.DataFrame()
    if show2:
        seen = {f, *lk["peer"]}
        for p_ in lk["peer"]:
            for q in d["links"].loc[d["links"]["src"] == p_, "peer"]:
                if q in seen:
                    continue
                seen.add(q)
                m = float(rk.at[q, "multiple"]) if q in rk.index else 1.0
                net.add_node(
                    q,
                    label=q,
                    title=f"{name(d, q)}\nrisk tomorrow: {m:.1f}x usual",
                    color="#d9d8d4" if m < 1.2 else "#e34948",
                    size=6 + 6 * min(m, 3),
                )
                net.add_edge(p_, q, color="#d9d8d4", width=1)
    components.html(net.generate_html(), height=540)
    st.caption(
        "Colour = relation (blue peer, orange competitor, green supply chain, yellow "
        "complementary, pink substitute); line width = LLM confidence. Hover a node."
    )
    st.dataframe(
        pd.DataFrame(
            {
                "linked firm": [f"{p} · {name(d, p)}" for p in lk["peer"]],
                "relation": lk["relation"],
                "confidence": lk["confidence"],
                "expected movement vs normal": [pct(x) for x in lk["expected_pct"]],
                "past shocks seen": lk["n"].fillna(0).astype(int),
                "why linked (LLM)": lk["reason"],
            }
        ),
        hide_index=True,
        use_container_width=True,
    )

elif page == "My portfolio":
    st.title("My portfolio")
    example = ", ".join(d["links"]["src"].drop_duplicates().head(6))
    raw = st.text_area("Your tickers (comma or space separated)", example)
    holdings = [x.strip().upper() for x in raw.replace(",", " ").split() if x.strip()]
    if u == "nifty200":
        holdings = [h if h.endswith(".NS") else h + ".NS" for h in holdings]
    unknown = [h for h in holdings if h not in d["firms"].index]
    if unknown:
        st.caption("Not in this universe: " + ", ".join(unknown))
    dates = sorted(alerts["date"].unique()) if not alerts.empty else []
    n = st.slider("Look back (shock days)", 1, 20, 5)
    since = dates[-n] if len(dates) >= n else (dates[0] if dates else "")
    ex = appdata.exposure(alerts, holdings, since)
    c1, c2, c3 = st.columns(3)
    c1.metric("Holdings tracked", len(holdings) - len(unknown))
    c2.metric(
        "Holdings linked to a recent shock", ex.loc[ex["role"] != "was shocked", "peer"].nunique()
    )
    c3.metric("Holdings shocked themselves", ex.loc[ex["role"] == "was shocked", "src"].nunique())
    if ex.empty:
        st.success("None of your holdings is linked to a shock in this window.")
    else:
        st.dataframe(
            pd.DataFrame(
                {
                    "date": ex["date"],
                    "source": ex["source"],
                    "shocked firm": [f"{x} · {name(d, x)}" for x in ex["src"]],
                    "your exposure": ex["role"],
                    "linked firm": [f"{x} · {name(d, x)}" for x in ex["peer"]],
                    "relation": ex["relation"],
                    "expected movement vs normal": [pct(x) for x in ex["expected_pct"]],
                    "why linked (LLM)": ex["reason"],
                }
            ),
            hide_index=True,
            use_container_width=True,
        )

elif page == "Event replay":
    st.title("Event replay")
    ev = d["events"]
    f = st.selectbox(
        "Company", sorted(ev["ticker"].unique()), format_func=lambda t: f"{t} · {name(d, t)}"
    )
    e = ev[ev["ticker"] == f].sort_values("date", ascending=False)
    when = st.selectbox(
        "Shock",
        e["date"].dt.strftime("%Y-%m-%d"),
        format_func=lambda x: (
            f"{x}  ({e.set_index(e['date'].dt.strftime('%Y-%m-%d')).at[x, 'sar']:+.1f}σ)"
        ),
    )
    sar = float(e.set_index(e["date"].dt.strftime("%Y-%m-%d")).at[when, "sar"])
    peers = d["links"].loc[d["links"]["src"] == f, "peer"].tolist()
    w = appdata.replay(load_ar(u), f, when, peers, 1.0 if sar > 0 else -1.0)
    w["group"] = ["shocked firm" if t == f else "linked firm" for t in w["ticker"]]
    mean = w[w["group"] == "linked firm"].groupby("day", as_index=False)["cum_signed_ar_pct"].mean()
    base = (
        alt.Chart(w[w["group"] == "linked firm"])
        .mark_line(strokeWidth=1, opacity=0.35, color="#8a8985")
        .encode(
            x=alt.X("day:Q", title="trading days after the shock"),
            y=alt.Y(
                "cum_signed_ar_pct:Q", title="cumulative abnormal return in shock direction (%)"
            ),
            detail="ticker:N",
            tooltip=["ticker", "day", alt.Tooltip("cum_signed_ar_pct", format=".2f")],
        )
    )
    avg = (
        alt.Chart(mean)
        .mark_line(strokeWidth=3, color="#2a78d6")
        .encode(
            x="day:Q",
            y="cum_signed_ar_pct:Q",
            tooltip=[
                "day",
                alt.Tooltip("cum_signed_ar_pct", title="linked-firm average", format=".2f"),
            ],
        )
    )
    rule = alt.Chart(pd.DataFrame({"day": [0]})).mark_rule(color="#52514e").encode(x="day:Q")
    st.altair_chart(base + avg + rule, use_container_width=True)
    st.caption(
        f"Grey lines: each of {len(peers)} linked firms. Blue: their average. Day 0: "
        f"{name(d, f)} moved {sar:+.1f}σ. Values are relative to day -1."
    )

elif page == "Scorecard":
    st.title("Scorecard: are the alerts right?")
    st.caption(
        "Every alert is scored 5 trading days later: did the linked firm move more than "
        "usual? Each alert is compared with a random unlinked firm on the same days. "
        "'simulated' = alerts replayed from 2026-07-01 using only evidence available "
        "before that date (after the LLM's training cutoff); 'live' = the daily scan."
    )
    sc = appdata.scorecard(alerts)
    if sc.empty:
        st.info("No scored alerts yet.")
    else:
        view = sc.assign(
            **{
                "difference (95% CI)": [
                    f"{r.diff:+.3f} ({r.diff - 1.96 * r.diff_se:+.3f} to "
                    f"{r.diff + 1.96 * r.diff_se:+.3f})"
                    for r in sc.itertuples()
                ]
            }
        )
        st.dataframe(
            view[
                [
                    "source",
                    "n_alerts",
                    "n_shock_days",
                    "alerted_excess",
                    "control_excess",
                    "difference (95% CI)",
                    "share_beat_control",
                ]
            ].round(3),
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            "Units: standard deviations of the firm's normal daily abnormal move. "
            "A positive difference means alerted firms moved more than unlinked firms."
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
            "Above zero = the link's own record helps predict its next reaction. "
            "Per-link estimates are pulled toward their relation-type average until "
            "enough past shocks accumulate (empirical-Bayes shrinkage)."
        )
    cal = appdata.calibration(alerts)
    if not cal.empty:
        st.subheader("Expected vs realised (by fifth of expected movement)")
        st.dataframe(cal.round(3), hide_index=True, use_container_width=True)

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

**Direction: not predictable.** After a 3σ shock, linked firms moved the same way
{100 * llm["hit_rate"]:.1f}% of the time (50% = chance), average {llm["car_bps"]:+.1f} bps
over 5 days. A learned model did no better (out-of-sample AUC
{m.at["logistic", "auc"]:.3f} logistic, {m.at["lightgbm", "auc"]:.3f} LightGBM; 0.5 = chance).

**Movement size: yes (pre-registered test, passed).** Linked firms' excess |abnormal
return| over days 1-5 was {v["llm_mean"]:.3f}, against {v["random_lo"]:.3f} to
{v["random_hi"]:.3f} for randomly shuffled links (permutation p = {v["p_value"]:.3f}).

**How to use it.** As a risk map: which of your holdings are exposed to today's shocks,
why, and how much extra movement that kind of link has historically brought. Not as a
buy/sell signal.

**Sizing.** Used on every stock every day, the ripple forecast does not beat a standard
volatility model (pre-registered test, failed: the graph adds nothing to everyday variance
forecasts). The "trim" shown on *My ripple risk* applies only to holdings linked to a fresh
shock, where the extra movement is measured; treat it as a conditional guide, not a
portfolio-wide rule.

**Limitations.** Survivorship (today's index members only); Yahoo Finance data; business
descriptions are from 2026 (look-ahead for older events); the LLM may recognise firms
from product names; effects are small and averages hide large variation.
""")
    st.caption(
        "All numbers above are read from results/prototype/, produced by `make study`, "
        "`make volatility` and `make model`."
    )

st.caption(DISCLAIMER)
