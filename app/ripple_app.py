"""TheButterflyEffect - `make app` (streamlit run app/ripple_app.py).

Reads committed files (graph/, app_data/, results/prototype/), live headlines (Google
News, Yahoo) and, once you connect, your Upstox holdings (read-only). Look:
app/theme.css + .streamlit/config.toml; charts: ripple.ui.charts. Setting up the
broker logins: docs/SETUP.md. Analytics only, not investment advice.
"""

import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
from pyvis.network import Network

# Hosted (Streamlit Community Cloud) installs app/requirements.txt, not this project, so put
# src/ on the path; locally `uv run` has already installed it and this is a no-op.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ripple.live import brokers, earnings, filings, news, quotes, userstore
from ripple.pipeline import appdata, bot
from ripple.risk import bands, portfolio, propagation
from ripple.risk import forecast as risk
from ripple.ui import charts, plain

ROOT = Path(__file__).resolve().parents[1]
MARKETS = ["sp500", "nifty200"]
MARKET_NAME = {"sp500": "US", "nifty200": "India"}
INDEX = {"sp500": "^GSPC", "nifty200": "^NSEI"}
RES = ROOT / "results" / "prototype"
PRIVATE = ROOT / "data" / "private"  # gitignored (data/)
SAVED_BOOK, USERS = PRIVATE / "holdings.csv", PRIVATE / "users"
# Shared server (Streamlit Cloud mounts the repo at /mount/src): never save to its disk
# except per signed-in account.
HOSTED = os.environ.get("RIPPLE_HOSTED") == "1" or Path("/mount/src").exists()
SAMPLE = "AMD:20000, NVDA:30000, DELL:15000, TATASTEEL:200000, JSWSTEEL:150000"
BRAND = "TheButterflyEffect"
BRAND_HTML = '<div class="r-brand">The<b>Butterfly</b>Effect<span>.</span></div>'
DISCLAIMER = "Analytics only, not investment advice. It sizes risk, not price direction."
PAGES = {
    "home": ":material/space_dashboard: My risk",
    "book": ":material/account_balance_wallet: My portfolio",
    "stocks": ":material/candlestick_chart: Stocks",
    "news": ":material/newspaper: News",
    "event": ":material/waves: Event ripple",
    "shocks": ":material/bolt: Today's shocks",
}  # the proof pages live behind the small "About & evidence" link, not in the menu
ABOUT_LINKS = {"about", "map", "score", "method"}  # old bookmarks still open it
STATUS_PILL = {"in path": "red", "watch": "amber", "normal": ""}
st.set_page_config(
    page_title=BRAND,
    page_icon=":material/waves:",
    layout="wide",
    initial_sidebar_state="auto",  # open on a computer, closed on a phone
)
st.html(f"<style>{(ROOT / 'app' / 'theme.css').read_text()}</style>")
ss = st.session_state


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


@st.cache_data
def calibration() -> tuple[dict, dict]:
    """bands.json and recent daily returns per market (money figures)."""
    calib, rets = {}, {}
    for m in MARKETS:
        f = ROOT / "app_data" / m / "bands.json"
        if f.exists():
            calib[m] = json.loads(f.read_text())
        f = ROOT / "app_data" / m / "returns.parquet"
        if f.exists():
            rets[m] = pd.read_parquet(f)
    return calib, rets


@st.cache_data
def tests_table() -> pd.DataFrame:
    f = RES / "product_tests.csv"
    return pd.read_csv(f) if f.exists() else pd.DataFrame()


@st.cache_data(ttl=12 * 3600, show_spinner="Checking results dates…")
def results_dates(tickers: tuple[str, ...]) -> pd.DataFrame:
    return earnings.upcoming(list(tickers))


@st.cache_data(ttl=900, show_spinner="Fetching headlines…")
def feed(tickers: tuple[str, ...]) -> pd.DataFrame:
    return news.latest(list(tickers), NAMES)


@st.cache_data(ttl=300, show_spinner="Fetching delayed prices…")
def live(tickers: tuple[str, ...], index: str) -> pd.DataFrame:
    return propagation.live_moves(list(tickers), index)


@st.cache_data(ttl=60, show_spinner=False)
def board(tickers: tuple[str, ...]) -> pd.DataFrame:
    return quotes.board(list(tickers))


@st.cache_data(ttl=60, show_spinner=False)
def price_history(ticker: str, rng: str) -> pd.Series:
    return quotes.history(ticker, rng)


@st.cache_data(ttl=3600, show_spinner=False)
def ohlc(ticker: str) -> pd.DataFrame:
    return quotes.ohlc_1y(ticker)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def key_stats(ticker: str) -> dict:
    return quotes.key_stats(ticker)


@st.cache_data(ttl=3 * 3600, show_spinner=False)
def sec_filings(cik: int) -> pd.DataFrame:
    return filings.recent(cik)


SEC_CIK = filings.load_ciks()


DATA = {m: load(m) for m in MARKETS}
NAMES = {t: n for m in MARKETS for t, n in DATA[m]["firms"]["name"].items()}
SIGMA = pd.concat(
    [DATA[m]["risk"].set_index("ticker")["sigma_pct"] for m in MARKETS if len(DATA[m]["risk"])]
)
CALIB, RETS = calibration()
LINKS = pd.concat([DATA[m]["links"] for m in MARKETS], ignore_index=True)
ALL_RISK = pd.concat(
    [DATA[m]["risk"].assign(market=m) for m in MARKETS if len(DATA[m]["risk"])], ignore_index=True
)
ALL_ALERTS = pd.concat([DATA[m]["alerts"] for m in MARKETS], ignore_index=True)
AS_OF = ALL_RISK["as_of"].max() if len(ALL_RISK) else None


@st.cache_resource
def telegram_bot() -> bool:
    """One background bot per server, only where TELEGRAM_* secrets are set (hosted app)."""
    return bot.start_background() if HOSTED else False


telegram_bot()


# ---------------- small helpers ----------------
def vol_of(t: str) -> float:
    """Current daily volatility of the real return (%), falling back to the normal move."""
    r = DATA[plain.market_of(t)]["risk"].set_index("ticker")
    if t in r.index and "vol_pct" in r and pd.notna(r.at[t, "vol_pct"]):
        return float(r.at[t, "vol_pct"])
    return float(SIGMA.get(t, float("nan")))


def money_figs(t: str, value: float, exposed: bool) -> dict:
    mk = plain.market_of(t)
    cb = CALIB.get(mk, portfolio.NORMAL)
    w = cb.get("exposed", {}).get("factor", 1.0) if exposed else 1.0
    return bands.figures(abs(value), vol_of(t) / 100 * w, cb["stock"])


def strength_of(t: str, x) -> str:
    return portfolio.strength(ALL_ALERTS, plain.market_of(t), x)


def name(t) -> str:
    return NAMES.get(t, t)


def short(t) -> str:
    return t.removesuffix(".NS")


def label(t) -> str:
    return f"{short(t)} · {name(t)}"


def md(text) -> str:
    """Plain text made safe inside Markdown: '$' would start a formula (two of them in a
    headline swallowed the link), brackets and * _ ` ~ would break links or add styling."""
    s = str(text).replace("<", "&lt;").replace(">", "&gt;")
    for c in "\\[]*_`$~":
        s = s.replace(c, "\\" + c)
    return s


def link(text, url) -> str:
    u = str(url).strip().replace(" ", "%20").replace("(", "%28").replace(")", "%29")
    return f"[{md(text)}]({u})" if u.startswith("http") else md(text)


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


def html(s: str) -> None:
    st.markdown(s, unsafe_allow_html=True)


def pill(text: str, cls: str = "") -> str:
    return f'<span class="r-pill {cls}">{text}</span>'


def tile(lab: str, value) -> str:
    return f'<div class="r-tile"><p class="r-label">{lab}</p><div class="r-mid">{value}</div></div>'


def big(value: str, top: int = 8) -> str:
    return f'<div class="r-big" style="margin-top:{top}px">{value}</div>'


def title(icon: str, text: str) -> None:
    st.markdown(f"##### :material/{icon}: {text}")


def header(h: str, sub: str = "", right: str = "") -> None:
    a, b = st.columns([3, 1.3], vertical_alignment="bottom")
    a.markdown(
        f'<p class="r-greet">{h}</p>' + (f'<p class="r-sub">{sub}</p>' if sub else ""),
        unsafe_allow_html=True,
    )
    if right:
        b.markdown(
            f'<div style="text-align:right;margin-bottom:6px">{right}</div>', unsafe_allow_html=True
        )


def fit_network(page: str) -> str:
    """pyvis page that fits its box: drop the empty heading that pushed the graph down,
    stop the physics once laid out (nodes kept drifting out of view) and re-fit on resize."""
    page = re.sub(r"<center>\s*<h1>\s*</h1>\s*</center>", "", page)
    page = page.replace("1px solid lightgray", "none").replace("height: 520px", "height: 530px")
    return page.replace(
        "</body>",
        "<style>body{margin:0;overflow:hidden}.card{border:none!important}</style><script>"
        'network.once("stabilizationIterationsDone",function(){'
        "network.setOptions({physics:false});network.fit({animation:false});});"
        'window.addEventListener("resize",function(){network.fit({animation:false});});'
        "</script></body>",
    )


def as_of_pill() -> str:
    return pill(f"Data to the close on {pd.Timestamp(AS_OF):%d %b %Y}", "white") if AS_OF else ""


def open_event(ticker: str, day) -> None:
    """Button callback: jump to the propagation view for this stock and day."""
    ss["event_ticker"] = ticker
    ss["event_date"] = pd.Timestamp(day).date()
    ss["page"] = "event"


def open_about() -> None:
    ss["page"] = None


def trading_day_of(local: pd.Timestamp, india: bool):
    """A headline after the close can only move prices the next session."""
    close = (15, 30) if india else (16, 0)
    after = (local.hour, local.minute) >= close
    return (local + pd.Timedelta(days=1)).date() if after else local.date()


# ---------------- accounts: Google sign-in (st.login) decides where a list is saved -------
def auth_ready() -> bool:
    """True when an OIDC login (e.g. Google) is configured in .streamlit/secrets.toml or the
    host's Secrets box: [auth] redirect_uri, cookie_secret, client_id, client_secret,
    server_metadata_url."""
    try:
        a = dict(st.secrets.get("auth", {}))
    except Exception:  # no secrets file at all
        return False
    need = ("redirect_uri", "cookie_secret", "client_id", "client_secret", "server_metadata_url")
    return all(a.get(k) and "PASTE_" not in str(a[k]) for k in need)  # template not filled


AUTH = auth_ready()


def account() -> str | None:
    """The signed-in account's e-mail, or None."""
    if not AUTH:
        return None
    try:
        return st.user.email if st.user.is_logged_in else None
    except Exception:  # identity cookie unreadable: treat as signed out
        return None


def on_this_computer() -> bool:
    """Opened at localhost on the machine running the app (not a shared server)."""
    try:
        host = (st.context.headers.get("Host") or "").rsplit(":", 1)[0]
    except Exception:
        host = ""
    return not HOSTED and host in ("localhost", "127.0.0.1", "[::1]")


def user_key() -> str | None:
    """Where this visitor's data is saved: their account, else this computer when run
    locally, else nowhere (it lives only in this browser tab)."""
    who = account()
    if who:
        return userstore.key_of(who)
    return "this-computer" if on_this_computer() else None


def remember() -> None:
    """Save holdings, watchlist and price lines for this visitor."""
    key = user_key()
    if not key or ss.get("signed_in") == "sample":
        return
    h = ss.get("book_df")
    doc = {
        "holdings": h.to_dict("records") if h is not None else [],
        "source": ss.get("signed_in"),
        "user": ss.get("user", ""),
        "watch_extra": ss.get("watch_extra", []),
        "watch_hidden": ss.get("watch_hidden", []),
        "levels": ss.get("levels", {}),
    }
    try:
        userstore.save(key, doc, USERS)
    except Exception:  # storage down or read-only: keep it in the session
        st.toast("Could not save just now; your changes last for this visit.")


def restore() -> None:
    """Returning visitor: bring back what they saved."""
    key = user_key()
    if not key:
        return
    try:
        doc = userstore.load(key, USERS)
    except Exception:
        ss["book_msg"] = "Could not reach your saved data just now. Try again in a minute."
        return
    if not doc and key == "this-computer" and SAVED_BOOK.exists():  # older save format
        doc = {"holdings": pd.read_csv(SAVED_BOOK).to_dict("records"), "source": "a saved list"}
    for k in ("watch_extra", "watch_hidden", "levels"):
        if k in doc:
            ss[k] = doc[k]
    if doc.get("holdings"):
        ss["book_df"] = pd.DataFrame(doc["holdings"])[["ticker", "value"]]
        ss["signed_in"], ss["user"] = doc.get("source") or "a saved list", doc.get("user", "")
    elif key == "this-computer" and os.environ.get("RIPPLE_PORTFOLIO"):
        ss["book_df"] = portfolio.read(os.environ["RIPPLE_PORTFOLIO"])
        ss["signed_in"], ss["user"] = ".env", ""


# ---------------- sign-in: broker login, file, typed or sample holdings ----------------
def sign_in(h: pd.DataFrame, source: str, user: str = "", skipped=()) -> None:
    ss["book_df"] = h[["ticker", "value"]].reset_index(drop=True)
    ss["signed_in"], ss["user"] = source, user
    remember()
    msg = f"{len(h)} holdings and open positions loaded from {source}."
    if skipped:
        msg += " Not covered: " + ", ".join(skipped) + "."
    ss["book_msg"] = msg


def leave() -> None:
    """Forget this visit. Google users are signed out (their saved data stays in their
    account); locally the saved copy on this computer is deleted too."""
    if account():
        ss["logout"] = True
    elif on_this_computer():
        userstore.delete("this-computer", USERS)
        SAVED_BOOK.unlink(missing_ok=True)
    for k in ("book_df", "signed_in", "user", "watch_extra", "watch_hidden", "levels"):
        ss.pop(k, None)
    ss["restored"] = True  # do not load it straight back


def own_book() -> None:
    """From the sample back to the visitor's own saved list, or the first screen."""
    for k in ("book_df", "signed_in", "user"):
        ss.pop(k, None)
    restore()


def delete_data() -> None:
    """Delete everything saved for this visitor, then start over."""
    key = user_key()
    if key:
        userstore.delete(key, USERS)
    for k in ("book_df", "signed_in", "user", "watch_extra", "watch_hidden", "levels"):
        ss.pop(k, None)


if ss.pop("logout", False):
    st.logout()


qp = st.query_params
if qp.get("page") == "privacy":  # public privacy notice (linked from Google's consent screen)
    st.markdown(
        f"## {BRAND} - privacy notice\n"
        "- **Google sign-in** gives us your name and e-mail address. They are used only to "
        "keep your holdings, watchlist and price lines under your account, filed under a "
        "one-way hash of your e-mail.\n"
        "- **Without signing in**, nothing you enter is saved on the server.\n"
        "- **Upstox import** is read-only; access tokens stay in memory and are never stored.\n"
        "- No ads, no tracking, and your data is never sold or shared. Prices, news and "
        "filings come from public sources (Yahoo Finance, Google News, SEC EDGAR).\n"
        "- **Delete everything:** My portfolio → Delete my saved data.\n"
        "- Saved data can be lost if the free host restarts.\n"
        "- Questions: open an issue at https://github.com/ParshvaBora/ripple/issues.\n\n"
        "A student research project. Analytics only, not investment advice."
    )
    st.stop()
if qp.get("page") in PAGES:  # deep link, e.g. ?page=stocks (bookmarks, report screenshots)
    ss["page"] = qp["page"]
    del st.query_params["page"]
elif qp.get("page") in ABOUT_LINKS:
    ss["page"] = None
    del st.query_params["page"]
if not ss.get("restored"):  # once per visit
    ss["restored"] = True
    if qp.get("demo") != "1":
        restore()
if qp.get("demo") == "1" and "signed_in" not in ss:  # ?demo=1 opens with the sample book
    sign_in(portfolio.read(SAMPLE), "sample")
    del st.query_params["demo"]
try:
    if qp.get("state") == "upstox" and "code" in qp and brokers.configured()["upstox"]:
        cid, sec = os.environ["UPSTOX_API_KEY"], os.environ["UPSTOX_API_SECRET"]
        uri = os.environ.get("UPSTOX_REDIRECT_URI", "http://localhost:8501/")
        s = brokers.upstox_session(qp["code"], cid, sec, uri, full=True)
        h, skipped = brokers.upstox_book(s["access_token"])
        sign_in(h, "Upstox", s.get("user_name", ""), skipped)
        st.query_params.clear()
except Exception as e:  # show the broker's error, keep the app usable
    ss["book_msg"] = f"Broker sign-in failed: {e}"
    st.query_params.clear()


def proof_numbers() -> list[tuple[str, str]]:
    """Two headline checks for the welcome page, read from the acceptance tests."""
    q = tests_table()
    if q.empty:
        return []
    q = q[q["universe"] == "nifty200"].set_index("test")
    out = []
    k = "T3' stock, real 5-day return: bad week"
    if k in q.index:
        out.append(
            (
                f"{q.at[k, 'exceed_pct']:.1f}%",
                "of weeks lost more than our bad-week figure (we promise 5%)",
            )
        )
    k = "T1 big move tomorrow"
    if k in q.index:
        out.append(
            (
                f"{q.at[k, 'ece_pp']:.1f} pts",
                "average gap between the chance we show and what happened",
            )
        )
    return out


def welcome() -> None:
    html(
        "<style>section[data-testid='stSidebar'],"
        "[data-testid='stSidebarCollapsedControl']{display:none}</style>"
    )
    if "book_msg" in ss:
        st.warning(ss.pop("book_msg"))
    left, right = st.columns([1.05, 1], gap="medium")
    with left:
        with st.container(key="dark_hero"):
            html(BRAND_HTML)
            html(
                '<p class="r-greet" style="color:#f1f1ec">See which of your stocks a shock '
                "elsewhere will hit, and what a bad week could cost you.</p>"
            )
            st.markdown(
                "- Which of **your** holdings a shock reaches, and why\n"
                "- What a typical and a bad week could cost you\n"
                "- Live alerts, news and results dates of linked firms"
            )
            html(
                pill("Read-only", "lime")
                + pill("Tested out of sample", "lime")
                + pill("Not advice", "white")
            )
        nums = proof_numbers()
        if nums:
            with st.container(key="lime_proof"):
                cols = st.columns(len(nums))
                for c, (v, txt) in zip(cols, nums, strict=True):
                    c.markdown(
                        f'<div class="r-mid">{v}</div><p class="r-label" style="color:#2e3a24">'
                        f"{txt} (India, 2019-2026)</p>",
                        unsafe_allow_html=True,
                    )
    with right, st.container(key="card_connect"):
        who = account()
        if AUTH and not who:
            st.markdown("### Sign in to save your portfolio")
            st.button(
                "Continue with Google",
                on_click=st.login,
                type="primary",
                icon=":material/account_circle:",
                key="google_login",
                width="stretch",
            )
            st.caption("Keeps your holdings, watchlist and price lines for next time.")
            st.markdown("#### Or continue as a guest")
        elif who:
            a, b = st.columns([3, 1], vertical_alignment="center")
            a.markdown(pill(f"Signed in as {who}", "lime"), unsafe_allow_html=True)
            b.button("Sign out", on_click=leave, key="welcome_out", width="stretch")
            st.markdown("### Last step: add your portfolio")
        else:
            st.markdown("### Add your portfolio")
        if brokers.configured()["upstox"]:
            st.link_button(
                "Connect Upstox",
                brokers.upstox_login_url(
                    os.environ["UPSTOX_API_KEY"],
                    os.environ.get("UPSTOX_REDIRECT_URI", "http://localhost:8501/"),
                ),
                icon=":material/link:",
                width="stretch",
            )
            st.caption("Read-only: it can never trade, and we never see your password.")
        st.markdown("**Or bring your holdings another way**")
        t1, t2, t3 = st.tabs(["Upload a file", "Type them", "Try a sample"])
        with t1:
            up = st.file_uploader(
                "Holdings CSV from your broker or a spreadsheet (symbol + value)",
                type=["csv"],
            )
            if up is not None:
                try:
                    h, skipped = brokers.from_export(up.getvalue())
                    if h.empty:
                        st.error("No holdings found in that file.")
                    else:
                        sign_in(h, "a file", skipped=skipped)
                        st.rerun()
                except ValueError as e:
                    st.error(f"Could not read that file: {e}.")
        with t2:
            cur = ss.get("book_df")
            default = (
                ", ".join(f"{short(t)}:{v:.0f}" for t, v in cur.itertuples(index=False))
                if cur is not None and len(cur)
                else ""
            )
            raw = st.text_area(
                "TICKER:VALUE, comma separated (US stocks too; negative = short)",
                default,
                placeholder="TATASTEEL:200000, JSWSTEEL:150000, NVDA:30000",
            )
            if st.button("Continue", type="primary", key="typed_go", disabled=not raw.strip()):
                sign_in(portfolio.read(raw), "a typed list")
                st.rerun()
        with t3:
            st.caption("A small mixed book: " + SAMPLE.replace(":", " ").replace(",", " ·"))
            if st.button("Explore with the sample book", type="primary", key="sample_go"):
                sign_in(portfolio.read(SAMPLE), "sample")
                st.rerun()
        st.caption(
            "Saved to your account; only you can see it."
            if account()
            else "Saved on this computer only."
            if user_key()
            else "Guests: nothing is saved; it disappears when you close this tab."
        )


if not ss.get("signed_in"):
    welcome()
    st.stop()


def my_book() -> tuple[pd.DataFrame, dict]:
    if ALL_RISK.empty:
        return pd.DataFrame(), {}
    since = (pd.Timestamp(AS_OF) - pd.Timedelta(days=7)).date().isoformat()
    return portfolio.book(ss["book_df"], ALL_RISK, ALL_ALERTS, since, CALIB)


# ---------------- sidebar ----------------
with st.sidebar:
    html(BRAND_HTML)
    page = (
        st.radio(
            "Menu", list(PAGES), format_func=PAGES.get, key="page", label_visibility="collapsed"
        )
        or "about"
    )
    st.write("")
    me = account()
    if me:
        html(
            f'<p class="r-side-note">Signed in as<br><b>{st.user.get("name") or me}</b><br>{me}</p>'
        )
        st.button("Sign out", on_click=leave, width="stretch", icon=":material/logout:")
    elif AUTH:
        html('<p class="r-side-note"><b>Guest</b> · nothing is saved</p>')
        st.button(
            "Sign in with Google",
            on_click=st.login,
            type="primary",
            width="stretch",
            icon=":material/account_circle:",
            help="Guest holdings do not carry over: add them again after signing in.",
        )
    if ss["signed_in"] == "sample":
        html('<p class="r-side-note">Showing the sample portfolio</p>')
        st.button(
            "Use my own portfolio",
            on_click=own_book,
            width="stretch",
            icon=":material/restart_alt:",
        )
    elif not me:
        st.button("Start over", on_click=leave, width="stretch", icon=":material/restart_alt:")
    if AS_OF:
        html(f'<p class="r-side-note">Data to the close on {AS_OF}</p>')
    html(f'<p class="r-side-note">{DISCLAIMER}</p>')


def market_pick(key: str) -> str:
    """Market switch for the pages that show one market at a time (default: where most of
    the visitor's holdings are)."""
    own = [plain.market_of(x) for x in my_book()[0].get("ticker", [])]
    return st.segmented_control(
        "Market",
        MARKETS,
        format_func={"sp500": "US", "nifty200": "India"}.get,
        default=max(MARKETS, key=own.count),
        required=True,
        key=key,
        label_visibility="collapsed",
    )


def part_of_day() -> str:
    h = datetime.now().hour
    return "morning" if h < 12 else "afternoon" if h < 17 else "evening"


# ---------------- pages ----------------
if page == "home":
    t, summ = my_book()
    first = (ss.get("user") or (st.user.get("name") if account() else "") or "").split(" ")[0]
    if not summ:
        header(f"Good {part_of_day()}")
        st.warning("No risk file yet: run `make scan`.")
        st.stop()
    n_path, n_watch = summ.get("in_path", 0), summ.get("watch", 0)
    header(
        f"Good {part_of_day()}{', ' + first if first else ''}",
        f"{n_path} of your {summ['covered']} covered holdings "
        f"{'is' if n_path == 1 else 'are'} in the path of recent shocks and {n_watch} "
        f"{'is' if n_watch == 1 else 'are'} worth watching."
        + (f" Not covered: {', '.join(summ['not_covered'])}." if summ["not_covered"] else ""),
        as_of_pill(),
    )
    if "book_msg" in ss:
        st.toast(ss.pop("book_msg"), icon=":material/check_circle:")
    if t.empty:
        st.info("None of your holdings is covered yet (S&P 500 and Nifty 200 + mid/small caps).")
        st.stop()
    t = t.assign(
        holding=[
            short(x) + (" (short)" if v < 0 else "")
            for x, v in zip(t["ticker"], t["value"], strict=True)
        ],
        p_usual=t["p_1d"] / t["multiple"],
    )
    totals = portfolio.book_totals(t, RETS, CALIB)
    mks = list(totals)

    # row 1: the book's money at risk | how many holdings are in the path
    c1, c2 = st.columns([1.55, 1], gap="small")
    with c1, st.container(key="card_book", height="stretch"):
        mk = (
            st.segmented_control(
                "Book",
                mks,
                format_func=lambda m: f"{MARKET_NAME[m]} book",
                default=mks[0],
                required=True,
                key="book_mk",
                label_visibility="collapsed",
            )
            if len(mks) > 1
            else mks[0]
        )
        f = totals[mk]
        together = f["bad_week"] >= 0.97 * f["sum_bad_week"]
        html('<p class="r-label">A bad week (1 in 20) could lose</p>')
        html(f'<div class="r-big">{plain.money(f["bad_week"], mk)}</div>')
        html(
            pill(f"typical week ±{plain.money(f['typical'], mk)}", "lime")
            + pill(f"book {plain.money(f['gross'], mk)}", "ghost")
            + pill("holdings move together" if together else "holdings partly offset", "ghost")
        )
    with c2, st.container(key="lime_path", height="stretch"):
        html(pill("IN THE RIPPLE'S PATH", "deep"))
        html(
            f'<div class="r-big" style="margin-top:10px">{n_path}<span class="r-sub" '
            f'style="font-size:1.2rem;color:#2e3a24"> of {summ["covered"]} holdings</span></div>'
        )
        n_trim = int((t["trim_pct"] >= 5).sum())
        a, b = st.columns(2)
        a.markdown(
            tile("To watch", n_watch),
            unsafe_allow_html=True,
        )
        b.markdown(
            f'<div class="r-tile"><p class="r-label">Riskier than usual</p>'
            f'<div class="r-mid">{n_trim}</div></div>',
            unsafe_allow_html=True,
        )
        hot = t[t["direct_shocks"] != ""]
        if len(hot):
            r = hot.iloc[0]
            st.caption(
                f"{short(r['ticker'])}: {r['direct_shocks']} shocked "
                f"({r['direct_relation'].replace('_', ' ')})"
            )

    # row 2: where the risk sits | chance of a big move | results coming up
    c1, c2, c3 = st.columns([1, 1.15, 1.1], gap="small")
    with c1, st.container(key="card_donut", height="stretch"):
        title("donut_large", f"Where the risk sits · {MARKET_NAME[mk]}")
        tm = t[t["market"] == mk]
        st.altair_chart(
            charts.risk_donut(tm, plain.money(tm["bad_week"].sum(), mk)),
            width="stretch",
            theme=None,
        )
        share = tm.loc[tm["status"] == "in path", "bad_week"].sum() / tm["bad_week"].sum()
        rows = "".join(
            f'<div class="r-row"><span><span class="r-dot" style="background:'
            f'{charts.STATUS[r.status]}"></span>{r.holding}</span><b>{r.bad_week_txt}</b></div>'
            for r in tm.sort_values("bad_week", ascending=False).head(4).itertuples()
        )
        html(rows)
        st.caption(f"{100 * share:.0f}% of this bad-week risk sits in holdings in the path.")
    with c2, st.container(key="card_chance", height="stretch"):
        title("bolt", "Chance of a big move tomorrow")
        st.altair_chart(charts.chance_bars(t), width="stretch", theme=None)
        st.caption("Bar = tomorrow, black tick = usual. Big = over 2× a normal day.")
    with c3, st.container(key="card_results", height="stretch"):
        title("event", "Results coming up")
        own = list(t["ticker"])
        near = LINKS[LINKS["peer"].isin(own)]
        watch = tuple(sorted(set(own) | set(near["src"])))
        rd = earnings.radar(own, near, results_dates(watch), pd.Timestamp.today())
        if rd.empty:
            st.caption("No results dates in the next 30 days for your holdings or their links.")
        else:
            html(
                "".join(
                    '<div class="r-row"><span>'
                    + pill(r.date.strftime("%a %d %b"), "lime" if r.days_away <= 7 else "ghost")
                    + f"<b>{short(r.reports)}</b> reports<br><span class='r-sub'>your "
                    f"{short(r.holding)} · {r.how}</span></span><span class='r-sub'>"
                    f"{r.days_away}d</span></div>"
                    for r in rd.head(6).itertuples()
                )
            )

    # row 3: open the ripples that touch the book
    btns = []
    for r in t[t["direct_shocks"] != ""].itertuples():
        src = r.direct_shocks.split(", ")[0]
        ev = DATA[plain.market_of(src)]["alerts"]
        ev = ev[(ev["src"] == src) & (ev["peer"] == r.ticker)].sort_values("date")
        if len(ev):
            btns.append((src, r.ticker, ev["date"].iloc[-1]))
    if btns:
        cols = st.columns(min(4, len(btns)))
        for k, (src, tk, day) in enumerate(btns):
            cols[k % len(cols)].button(
                f"See the ripple: {short(src)} → {short(tk)}",
                key=f"ev_{tk}",
                on_click=open_event,
                args=(src, day),
                icon=":material/waves:",
            )

    # row 4: shock calendar (GitHub-style)
    with st.container(key="card_calendar"):
        title("calendar_month", "Shocks that touched your book")
        touch = set(own) | set(near["src"])
        ev = pd.concat(
            [DATA[m]["events"][["date", "ticker"]] for m in MARKETS]
            + [
                ALL_ALERTS[["date", "src"]]
                .rename(columns={"src": "ticker"})
                .assign(date=lambda x: pd.to_datetime(x["date"]))
            ],
            ignore_index=True,
        ).drop_duplicates()
        end = pd.Timestamp(AS_OF)
        hits = ev[ev["ticker"].isin(touch) & (ev["date"] > end - pd.Timedelta(days=365))]
        a, b = st.columns([1, 3.4], vertical_alignment="center")
        if len(hits):
            per = hits.groupby("date")["ticker"].apply(list)
            busiest = per.map(len).idxmax()
            last = hits["date"].max()
            a.markdown(
                f'<p class="r-label">Last 12 months</p><div class="r-stat">{len(hits)}</div>'
                f'<p class="r-sub">shocks on your holdings or their links, on '
                f"{hits['date'].nunique()} days</p>"
                f'<p class="r-label" style="margin-top:14px">Busiest day</p>'
                f'<div class="r-stat">{len(per[busiest])}</div><p class="r-sub">'
                f"{busiest:%d %b %Y}</p>"
                f'<p class="r-label" style="margin-top:14px">Latest</p>'
                f"<p><b>{', '.join(short(x) for x in per[last][:3])}</b> · {last:%d %b}</p>",
                unsafe_allow_html=True,
            )
        else:
            a.caption("No shocks on your holdings or their links in the last 12 months.")
        b.altair_chart(charts.shock_calendar(hits["date"], end), width="stretch", theme=None)

elif page == "book":
    me = account()
    header(
        "My portfolio",
        "Sample portfolio. Your edits make it yours."
        if ss["signed_in"] == "sample"
        else "Saved to your account."
        if me
        else "Saved on this computer."
        if user_key()
        else "Guest: sign in with Google to keep it.",
        as_of_pill(),
    )
    if "book_msg" in ss:
        st.toast(ss.pop("book_msg"), icon=":material/check_circle:")
    t, summ = my_book()
    if len(t):
        t = t.assign(p_usual=t["p_1d"] / t["multiple"])
        totals = portfolio.book_totals(t, RETS, CALIB)
        try:
            with st.spinner("Getting today's prices…"):
                day = board(tuple(t["ticker"])).set_index("ticker")["change_pct"]
        except Exception:  # Yahoo down: the page still works
            day = pd.Series(dtype=float)
        t["today_pct"] = t["ticker"].map(day)
        t["today"] = t["value"] * t["today_pct"] / 100
        for k, (mk, f) in enumerate(totals.items()):  # one strip per market (no FX mixing)
            tm = t[t["market"] == mk]
            with st.container(key=f"{'dark' if k == 0 else 'card'}_total_{mk}"):
                cols = st.columns(5, vertical_alignment="center")
                gain = tm["today"].sum(min_count=1)
                for c, (lab, v) in zip(
                    cols,
                    [
                        (f"{MARKET_NAME[mk]} portfolio", plain.money(f["gross"], mk)),
                        (
                            "Today (prices delayed)",
                            ("+" if gain >= 0 else "-") + plain.money(abs(gain), mk)
                            if pd.notna(gain)
                            else "n/a",
                        ),
                        ("Typical week", "±" + plain.money(f["typical"], mk)),
                        ("Bad week (1 in 20)", "-" + plain.money(abs(f["bad_week"]), mk)),
                        (
                            "Holdings",
                            f"{len(tm)} · {int((tm['status'] == 'in path').sum())} in a path",
                        ),
                    ],
                    strict=True,
                ):
                    c.markdown(
                        f'<p class="r-label">{lab}</p>'
                        f'<div class="r-mid" style="margin-bottom:14px">{v}</div>',
                        unsafe_allow_html=True,
                    )
        with st.container(key="card_mine"):
            title("account_balance_wallet", "Holdings")
            rows = ""
            for r in t.sort_values("value", key=abs, ascending=False).itertuples():
                ch = (
                    pill(pct(r.today_pct), "up" if r.today_pct >= 0 else "down")
                    if pd.notna(r.today_pct)
                    else ""
                )
                stat = pill(r.status, STATUS_PILL[r.status]) if r.status != "normal" else ""
                rows += (
                    f'<div class="r-row"><span><b>{short(r.ticker)}</b> '
                    f'<span class="r-sub">{name(r.ticker)}</span> {stat}<br>'
                    f'<span class="r-sub">{100 * abs(r.weight):.0f}% of the '
                    f"{MARKET_NAME[r.market]} portfolio · bad week {r.bad_week_txt}</span></span>"
                    f"<span><b>{plain.money(r.value, r.market)}</b> {ch}</span></div>"
                )
            html(rows)
    if summ.get("not_covered"):
        st.caption("Not covered: " + ", ".join(summ["not_covered"]))
    if len(t):
        with st.container(key="card_bookmap"):
            title("hub", "How your holdings are linked")
            near = LINKS[LINKS["src"].isin(t["ticker"])].sort_values(
                "expected_pct", ascending=False
            )
            inside = near[near["peer"].isin(t["ticker"])]
            near = pd.concat([inside, near.groupby("src").head(4)]).drop_duplicates(["src", "peer"])
            font = {"face": "Urbanist", "color": charts.INK, "size": 14}
            net = Network(height="520px", width="100%", bgcolor=charts.CARD, font_color=charts.INK)
            for r in t.itertuples():
                net.add_node(
                    r.ticker,
                    label=short(r.ticker),
                    title=f"{name(r.ticker)} ({r.status})",
                    color=charts.STATUS[r.status],
                    size=26,
                    font=font | {"size": 17},
                )
            for r in near.itertuples():
                if r.peer not in net.get_nodes():
                    net.add_node(
                        r.peer,
                        label=short(r.peer),
                        title=name(r.peer),
                        color=charts.MUTED,
                        size=11,
                        font=font,
                    )
                net.add_edge(
                    r.src,
                    r.peer,
                    color=charts.RELATION.get(r.relation, charts.MUTED),
                    title=r.relation.replace("_", " ") + ": " + r.reason,
                )
            st.iframe(fit_network(net.generate_html()), height=540)
            st.caption("Big = yours, small = closest linked firms. Hover a line for the reason.")
        with st.container(key="card_table"):
            title("table_rows", "Risk of each holding")
            st.dataframe(
                pd.DataFrame(
                    {
                        "holding": [
                            label(x) + (" (short)" if v < 0 else "")
                            for x, v in zip(t["ticker"], t["value"], strict=True)
                        ],
                        "status": t["status"],
                        "chance tomorrow": [
                            f"{100 * p:.0f}% (usually {100 * q:.0f}%)"
                            for p, q in zip(t["p_1d"], t["p_usual"], strict=True)
                        ],
                        "big move means": [f"more than ±{2 * s:.1f}%" for s in t["daily_move_pct"]],
                        "within 5 days": [f"{100 * p:.0f}%" for p in t["p_5d"]],
                        "typical week": ["±" + x for x in t["typical_txt"]],
                        "bad week could lose": [
                            x + (f" (+{w:.0f}% linked shock)" if w > 0 else "")
                            for x, w in zip(t["bad_week_txt"], t["widened_pct"], strict=True)
                        ],
                        "trim to usual risk": [
                            f"{x:.0f}%" if x >= 5 else "-" for x in t["trim_pct"]
                        ],
                        "why": [
                            "; ".join(
                                x
                                for x in (
                                    f"{ds} shocked ({rel.replace('_', ' ')}"
                                    + (f", {stg}" if stg else "")
                                    + f"): {rs}"
                                    if ds
                                    else "",
                                    f"recent moves in: {dr}" if dr else "",
                                )
                                if x
                            )
                            for ds, rel, stg, rs, dr in zip(
                                t["direct_shocks"],
                                t["direct_relation"],
                                t["direct_strength"],
                                t["direct_reason"],
                                t["drivers"].fillna(""),
                                strict=True,
                            )
                        ],
                    }
                ),
                hide_index=True,
                width="stretch",
            )
            st.caption(
                "Typical week: 2 weeks in 3 stay inside it. Bad week: 1 week in 20 is worse. "
                "Trim: the cut that brings a holding back to its usual risk."
            )
        with st.container(key="card_past"):
            title("history", "Past alerts on your holdings")
            mine = ALL_ALERTS[
                ALL_ALERTS["peer"].isin(t["ticker"]) & ALL_ALERTS["scored"].astype(bool)
            ]
            mine = mine.sort_values("date", ascending=False)
            if mine.empty:
                st.caption("No checked alerts on your holdings yet.")
            else:
                beat = (mine["realised_excess"] > mine["control_excess"]).mean()
                st.caption(
                    f"After {len(mine)} past alerts, your holding moved more than a random firm "
                    f"{100 * beat:.0f}% of the time (50% = chance)."
                )
                st.dataframe(
                    pd.DataFrame(
                        {
                            "date": mine["date"],
                            "shocked": [label(x) for x in mine["src"]],
                            "your holding": [label(x) for x in mine["peer"]],
                            "link": mine["relation"].str.replace("_", " "),
                            "moved more than a random firm?": [
                                "yes" if a > c else "no"
                                for a, c in zip(
                                    mine["realised_excess"], mine["control_excess"], strict=True
                                )
                            ],
                            "record": mine["source"],
                        }
                    ).head(30),
                    hide_index=True,
                    width="stretch",
                    height=280,
                )
    with st.container(key="card_edit"):
        title("edit", "Edit or replace")
        e1, e2, e3 = st.tabs(["Edit holdings", "Upload or Upstox", "Delete my data"])
        with e1:
            ed = st.data_editor(
                ss["book_df"],
                num_rows="dynamic",
                hide_index=True,
                width="stretch",
                key="book_editor",
                column_config={
                    "ticker": st.column_config.TextColumn("Ticker", required=True),
                    "value": st.column_config.NumberColumn("Value now", required=True),
                },
            )
            if st.button("Save changes", type="primary", icon=":material/save:", key="book_save"):
                ed = ed.dropna().assign(
                    ticker=lambda x: x["ticker"].astype(str).str.strip().str.upper()
                )
                ed = ed[ed["ticker"] != ""]
                if ed.empty:
                    st.error("Keep at least one holding.")
                else:
                    src = ss["signed_in"]
                    sign_in(ed, "a typed list" if src == "sample" else src, ss.get("user", ""))
                    ss.pop("book_editor", None)
                    st.rerun()
        with e2:
            if brokers.configured()["upstox"]:
                st.link_button(
                    "Connect Upstox",
                    brokers.upstox_login_url(
                        os.environ["UPSTOX_API_KEY"],
                        os.environ.get("UPSTOX_REDIRECT_URI", "http://localhost:8501/"),
                    ),
                    icon=":material/link:",
                )
            up = st.file_uploader("Holdings CSV (replaces this list)", type=["csv"], key="book_up")
            if up is not None and st.button("Replace with this file", key="book_up_go"):
                try:
                    h, skipped = brokers.from_export(up.getvalue())
                    sign_in(h, "a file", skipped=skipped)
                    st.rerun()
                except ValueError as e:
                    st.error(f"Could not read that file: {e}.")
        with e3:
            st.caption("Deletes the saved holdings, watchlist and price lines. Cannot be undone.")
            sure = st.checkbox("Yes, delete them", key="del_sure")
            st.button("Delete my saved data", on_click=delete_data, disabled=not sure)

elif page == "stocks":
    header(
        "Stocks",
        "Live prices for your holdings and their linked firms (delayed ~15 minutes).",
        as_of_pill(),
    )
    t, _ = my_book()
    own = list(t["ticker"]) if len(t) else []
    extra = ss.setdefault("watch_extra", [])  # stocks you added
    hidden = ss.setdefault("watch_hidden", [])  # holdings you took off the list (not the book)
    anchors = list(dict.fromkeys([x for x in own if x not in hidden] + extra))
    # Each of your stocks, then the firms most likely to pass a shock to it (strongest
    # links first). A firm linked to two of your stocks is listed under the first.
    ranked = LINKS.sort_values("expected_pct", ascending=False).drop_duplicates(["src", "peer"])
    rows, role, parent = [], {}, {}
    for a in anchors:
        role[a] = "your holding" if a in own else "added by you"
        rows.append((a, role[a], False))
        for r in ranked[ranked["src"] == a].head(3).itertuples():
            if r.peer not in anchors and r.peer not in role:
                role[r.peer] = r.relation.replace("_", " ")  # listed under its stock
                parent[r.peer] = a
                rows.append((r.peer, role[r.peer], True))
    watch = [x for x, _, _ in rows]

    def keep(x: str) -> None:
        if x in hidden:
            hidden.remove(x)
        elif x not in own and x not in extra:
            extra.append(x)
        ss["stock_sel"] = x
        remember()

    def add_stock() -> None:  # search box callback
        if ss.get("stock_add"):
            keep(ss["stock_add"])
            ss["stock_add"] = None

    def drop_stock(x: str) -> None:
        if x in own:
            hidden.append(x)  # off the list only; the book is unchanged
        elif x in extra:
            extra.remove(x)
        ss.pop("stock_sel", None)
        remember()

    def add_level() -> None:
        if ss.get("lvl_price"):
            ss.setdefault("levels", {}).setdefault(ss["stock_sel"], []).append(
                {"price": float(ss["lvl_price"]), "note": ss.get("lvl_note", "").strip()}
            )
            ss["lvl_price"], ss["lvl_note"] = None, ""
            remember()

    def drop_level(x: str, i: int) -> None:
        ss["levels"][x].pop(i)
        remember()

    def cur(t: str) -> str:
        return "₹" if t.endswith(".NS") else "$"

    def change_pill(x: float) -> str:
        return pill(pct(x), "up" if x >= 0 else "down") if pd.notna(x) else ""

    # Chart first (left; on top on a phone), the watchlist beside it.
    main, side = st.columns([2.2, 1], gap="small")
    wl = side.container(key="card_watch", height="stretch")
    with wl:
        title("list", "Watchlist")
        st.selectbox(
            "Add a stock",
            sorted(NAMES),
            index=None,
            format_func=label,
            placeholder="Search a company to add it",
            label_visibility="collapsed",
            key="stock_add",
            on_change=add_stock,
        )
        st.caption("↳ = firms most likely to pass it a shock. Click a row for its chart.")
    if not watch:
        with wl:
            st.info("Add a stock above to start, or sign in with your holdings.")
        with main, st.container(key="card_stock"):
            st.markdown("### Nothing on your watchlist yet")
            st.caption("Add a stock on the right; its live chart and move size show here.")
        st.stop()
    if ss.get("stock_sel") not in watch:
        ss["stock_sel"] = watch[0]

    @st.fragment(run_every="60s")
    def watch_list() -> None:
        try:
            b = board(tuple(watch))
        except Exception as e:  # Yahoo down or rate-limited: keep the app usable
            st.error(f"Could not fetch prices: {e}")
            return
        b = b.set_index("ticker").reindex(watch)
        b = b[b["price"].notna()].reset_index()
        child = {x: c for x, _, c in rows}
        view = pd.DataFrame(
            {
                "stock": [("↳ " if child[x] else "") + short(x) for x in b["ticker"]],
                "change": [pct(x) for x in b["change_pct"]],
                "link": [role[x].replace("your holding", "yours") for x in b["ticker"]],
            }
        )
        sty = view.style.map(
            lambda v: (
                f"color: {charts.UP if v.startswith('+') else charts.DOWN}; font-weight: 600"
                if isinstance(v, str) and v[:1] in "+-"
                else ""
            ),
            subset=["change"],
        ).map(lambda v: "font-weight: 700" if not v.startswith("↳") else "", subset=["stock"])
        ev = st.dataframe(
            sty,
            hide_index=True,
            width="stretch",
            height=min(36 * len(view) + 40, 760),
            on_select="rerun",
            selection_mode="single-row",
            key=f"watch_df_{len(watch)}",  # list changed: selection starts fresh
        )
        if ev.selection.rows:
            pick = b["ticker"].iloc[ev.selection.rows[0]]
            if pick != ss.get("watch_pick"):  # a new click (not a kept selection)
                ss["watch_pick"] = pick
                if pick != ss["stock_sel"]:  # the chart and everything below follow it
                    ss["stock_sel"] = pick
                    st.rerun(scope="app")
        st.caption(
            "If a linked firm (↳) moves hard and your stock has not yet, that is a ripple to watch."
        )

    with wl:
        watch_list()

    @st.fragment(run_every="60s")
    def stocks_view() -> None:
        try:
            b = board(tuple(watch))
        except Exception as e:  # Yahoo down or rate-limited: keep the app usable
            st.error(f"Could not fetch prices: {e}")
            return
        tk = ss["stock_sel"]
        row = b.set_index("ticker").loc[tk] if tk in set(b["ticker"]) else None
        with st.container(key="card_stock", height="stretch"):
            p1, p2 = st.columns([4, 1], vertical_alignment="center")
            on_list = tk in anchors
            if p2.button(
                "Remove" if on_list else "Watch",
                icon=f":material/{'remove' if on_list else 'add'}:",
                help=f"{'Take it off' if on_list else 'Add it to'} your watchlist",
                key="wl_toggle",
                width="stretch",
            ):
                if on_list:
                    drop_stock(tk)
                else:
                    keep(tk)
                st.rerun(scope="app")
            p1.markdown(
                pill(short(tk), "lime")
                + pill(MARKET_NAME[plain.market_of(tk)], "ghost")
                + (
                    pill(
                        role[tk] + (f" of {short(parent[tk])}" if tk in parent else ""),
                        "deep" if role[tk] == "your holding" else "ghost",
                    )
                    if tk in role
                    else ""
                ),
                unsafe_allow_html=True,
            )
            st.markdown(f"### {name(tk)}")
            if row is None:
                st.caption("No price for this stock right now.")
                return
            html(
                big(f"{cur(tk)}{row['price']:,.2f}", 2)
                + change_pill(row["change_pct"])
                + f'<span class="r-sub"> vs previous close · as of '
                f"{pd.Timestamp(row['as_of']):%d %b %H:%M}</span>"
            )
            rng = st.segmented_control(
                "Range",
                list(quotes.RANGES),
                default="1D",
                required=True,
                key="stock_rng",
                label_visibility="collapsed",
            )
            s = price_history(tk, rng)
            v = vol_of(tk) / 100
            q = CALIB.get(plain.market_of(tk), portfolio.NORMAL)["stock"]
            wk = v * 5**0.5
            size = (
                {"day": v, "typical": q["q68"] * wk, "bad": -q["q05"] * wk} if pd.notna(v) else None
            )
            if len(s) > 1:
                base = (
                    row["prev_close"] if rng == "1D" and pd.notna(row["prev_close"]) else s.iloc[0]
                )
                st.altair_chart(
                    charts.price_area(
                        s,
                        float(base),
                        rng in ("1D", "5D"),
                        size if rng != "5D" else None,
                        ss.get("levels", {}).get(tk, []),
                    ),
                    width="stretch",
                    theme=None,
                )
                ch = 100 * (s.iloc[-1] / base - 1)
                st.caption(
                    f"{rng}: {pct(ch)} · dashed grey line = "
                    + ("previous close" if rng == "1D" else "price at the start of the range")
                )
            if size:
                today = row["change_pct"]
                mult = abs(today) / (100 * v) if pd.notna(today) and v else float("nan")
                held = t.set_index("ticker")["value"].get(tk) if len(t) else None
                mk = plain.market_of(tk)
                money = (
                    f" On your {plain.money(abs(held), mk)}: typical week "
                    f"±{plain.money(abs(held) * size['typical'], mk)}, bad week "
                    f"{plain.money(-abs(held) * size['bad'], mk)}."
                    if held
                    else ""
                )
                html(
                    '<div class="r-tile" style="background:#f4f8ec;margin:4px 0 10px">'
                    f"<b>Size of the move.</b> Today {pct(today)}"
                    + (f" = <b>{mult:.1f}×</b> a normal day" if pd.notna(mult) else "")
                    + f" (normal day ±{100 * v:.1f}%; 2× = a big move). "
                    f"Next week: typical ±{100 * size['typical']:.1f}%, bad week "
                    f"-{100 * size['bad']:.1f}% (1 week in 20).{money}</div>"
                )
            try:
                k = quotes.stats(ohlc(tk))
                day = price_history(tk, "1D")  # Yahoo's daily bar for today often lags
                if len(day) and day.index[-1].date() == pd.Timestamp(row["as_of"]).date():
                    k |= {"open": day.iloc[0], "high": day.max(), "low": day.min()}
                cols = st.columns(6)
                for c, (lab, v) in zip(
                    cols,
                    [
                        ("Open", k["open"]),
                        ("High", k["high"]),
                        ("Low", k["low"]),
                        ("Prev close", row["prev_close"]),
                        ("52-wk low", k["low_52w"]),
                        ("52-wk high", k["high_52w"]),
                    ],
                    strict=True,
                ):
                    c.markdown(
                        f'<p class="r-label">{lab}</p><b>{cur(tk)}{v:,.2f}</b>',
                        unsafe_allow_html=True,
                    )
            except Exception:
                pass
        lk = (
            LINKS[LINKS["src"] == tk]
            .sort_values("expected_pct", ascending=False)
            .drop_duplicates("peer")
            .head(6)
        )
        c1, c2 = st.columns([1.2, 1], gap="small")
        with c1, st.container(key="card_stocklinks", height="stretch"):
            title("hub", f"Linked to {short(tk)}, today")
            if lk.empty:
                st.caption("No linked firms in the map for this stock.")
            else:
                try:
                    lb = board(tuple(lk["peer"])).set_index("ticker")
                except Exception:
                    lb = pd.DataFrame(columns=["change_pct"])
                html(
                    "".join(
                        f'<div class="r-row"><span><b>{short(r.peer)}</b> '
                        f'<span class="r-sub">{name(r.peer)} · {r.relation.replace("_", " ")}'
                        f"{' · yours' if r.peer in own else ''}</span></span>"
                        f"{change_pill(lb['change_pct'].get(r.peer, float('nan')))}</div>"
                        for r in lk.itertuples()
                    )
                )
            if st.button("See the ripple from this stock", icon=":material/waves:", key="stk_ev"):
                open_event(tk, pd.Timestamp.today())
                st.rerun(scope="app")
        with c2, st.container(key="card_stocknews", height="stretch"):
            title("newspaper", "Latest headlines")
            try:
                f = feed((tk,)).head(5)
            except Exception:
                f = pd.DataFrame()
            if f.empty:
                st.caption("No headlines in the last 3 days.")
            for r in f.itertuples():
                st.markdown(
                    f"{link(r.title, r.url)}  \n<span class='r-sub'>{md(r.publisher)}</span>",
                    unsafe_allow_html=True,
                )

    with main:
        stocks_view()

    tk = ss["stock_sel"]
    with main, st.container(key="card_levels"):
        title("flag", f"My price lines · {short(tk)}")
        a, b, c = st.columns([1.2, 2, 1], vertical_alignment="bottom")
        a.number_input("Price", min_value=0.0, value=None, key="lvl_price", placeholder="0.00")
        b.text_input("Note", key="lvl_note", placeholder="e.g. support, target", max_chars=40)
        c.button("Add line", on_click=add_level, icon=":material/add:", width="stretch")
        for i, lv in enumerate(ss.get("levels", {}).get(tk, [])):
            x, y = st.columns([5, 1], vertical_alignment="center")
            x.markdown(
                pill(f"{cur(tk)}{lv['price']:,.2f}", "deep") + md(lv["note"]),
                unsafe_allow_html=True,
            )
            y.button("Remove", key=f"lv_{tk}_{i}", on_click=drop_level, args=(tk, i))
        st.caption(
            "Drawn on the price chart. Not saved while you use the sample portfolio."
            if ss["signed_in"] == "sample"
            else "Drawn on the price chart and saved to your account."
            if account()
            else "Drawn on the price chart and saved on this computer."
            if user_key()
            else "Drawn on the price chart. Sign in with Google to keep them."
        )

    # Below the self-refreshing part, so the pro chart keeps your drawings between refreshes.
    tk = ss["stock_sel"]
    with st.container(key="card_prochart"):
        title("candlestick_chart", f"Pro chart · {short(tk)}")
        st.iframe(quotes.tv_widget(quotes.tv_symbol(tk)), height=580)
        st.caption(
            "Trend lines and indicators from TradingView. Its drawings last for this visit only "
            "(TradingView's limit); use My price lines above for ones that stay."
        )
    s1, s2 = st.columns([1, 1.15], gap="small")
    with s1, st.container(key="card_summary", height="stretch"):
        title("insights", "Summary")
        try:
            b1 = board((tk,)).iloc[0]
            perf = quotes.performance(
                ohlc(tk)["Close"],
                price_history(tk, "5Y"),
                b1["price"],
                pd.Timestamp(b1["as_of"]).date(),
            )
        except Exception:  # Yahoo down: show what we have
            perf = {}
        if perf:
            html(
                "".join(
                    f'<span style="display:inline-block;margin:0 14px 8px 0">'
                    f'<span class="r-label">{k}</span><br>'
                    + (pill(pct(v), "up" if v >= 0 else "down") if pd.notna(v) else "–")
                    + "</span>"
                    for k, v in perf.items()
                )
            )
            st.caption("Change including dividends (total return), up to the latest price.")
        rk = ALL_RISK[ALL_RISK["ticker"] == tk]
        if len(rk):
            r0 = rk.iloc[0]
            html(
                f'<div class="r-row"><span>Chance of a big move tomorrow</span><b>'
                f"{100 * r0['p_1d']:.0f}% <span class='r-sub'>(usual "
                f"{100 * r0['p_usual']:.0f}%)</span></b></div>"
            )
        k = key_stats(tk)
        c = cur(tk)
        facts = [
            ("Market cap", f"{c}{k['marketCap'] / 1e9:,.1f} bn" if "marketCap" in k else None),
            ("P/E (trailing)", f"{k['trailingPE']:.1f}" if "trailingPE" in k else None),
            ("Dividend yield", f"{k['dividendYield']:.2f}%" if "dividendYield" in k else None),
            ("Beta", f"{k['beta']:.2f}" if "beta" in k else None),
            ("Sector", " · ".join(x for x in (k.get("sector"), k.get("industry")) if x) or None),
            ("Employees", f"{k['fullTimeEmployees']:,}" if "fullTimeEmployees" in k else None),
        ]
        html("".join(f'<div class="r-row"><span>{a}</span><b>{v}</b></div>' for a, v in facts if v))
        if k.get("website"):
            st.markdown(link(k["website"], k["website"]))
        st.caption("Company facts from Yahoo Finance.")
    with s2, st.container(key="card_filings", height="stretch"):
        title("description", "Filings")
        if tk.endswith(".NS"):
            st.markdown(
                "Indian exchanges have no open filings feed, so these open the official "
                "pages for this company:"
            )
            html(
                "".join(
                    f'<div class="r-row"><a href="{u}" target="_blank">{lab}</a></div>'
                    for lab, u in filings.india_links(tk).items()
                )
            )
        else:
            cik = SEC_CIK.get(tk)
            try:
                fl = sec_filings(cik) if cik else pd.DataFrame()
            except Exception:  # EDGAR down or throttled
                fl = pd.DataFrame()
            if not cik:
                st.caption(
                    "Filings list not set up yet: run `make sec-ciks` once (docs/SETUP.md). "
                    "The link below opens EDGAR meanwhile."
                )
            elif fl.empty:
                st.caption("Could not load filings from SEC EDGAR right now.")
            flag_pill = {"red": pill("warning", "red"), "amber": pill("watch", "amber")}
            html(
                "".join(
                    f'<div class="r-row"><span><a href="{r.url}" target="_blank">'
                    f"<b>{r.form}</b></a> <span class='r-sub'>{r.what}</span> "
                    f"{flag_pill.get(r.flag, '')}</span>"
                    f"<span class='r-sub'>{pd.Timestamp(r.date):%d %b %Y}</span></div>"
                    for r in fl.head(10).itertuples()
                )
            )
            q = cik or tk.replace(".", "-")
            st.markdown(f"[All filings on SEC EDGAR]({filings.all_filings_url(q)})")
            st.caption(
                "From SEC EDGAR. Warning = a restatement notice (8-K Item 4.02), a late-filing "
                "notice, a delisting notice or default; watch = auditor change, impairment or "
                "an amended report."
            )

elif page == "news":
    header(
        "News",
        "Headlines for your holdings, their linked firms and the latest shocks.",
        as_of_pill(),
    )
    t, _ = my_book()
    own = list(t["ticker"]) if len(t) else []
    linked = (
        LINKS[LINKS["src"].isin(own) & ~LINKS["peer"].isin(own)]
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
    with st.container(key="card_newsbar"):
        a, b, c = st.columns([3, 2.2, 0.8], vertical_alignment="bottom")
        scope = a.segmented_control(
            "Show",
            ["My book and its links", "Today's big movers", "One stock"],
            default="My book and its links",
            required=True,
            label_visibility="collapsed",
        )
        if scope == "My book and its links":
            tickers = own + [p for p in linked["peer"] if p not in own]
        elif scope == "Today's big movers":
            tickers = shocked[:40]
        else:
            one = b.selectbox(
                "Stock", sorted(NAMES), format_func=label, index=None, placeholder="Search a stock"
            )
            tickers = [one] if one else []
        if c.button("Refresh", icon=":material/refresh:"):
            feed.clear()
    role = {x: "your holding" for x in own}
    for r in linked.itertuples():
        role.setdefault(r.peer, f"linked to {short(r.src)} ({r.relation.replace('_', ' ')})")
    f = feed(tuple(tickers)) if tickers else pd.DataFrame()
    st.caption(
        f"{len(f)} headlines from the last 3 days for {len(tickers)} stocks · refreshed every "
        "15 minutes"
    )
    if f.empty:
        st.info("No recent headlines found for these stocks.")
    for k, r in enumerate(f.itertuples()):
        india = r.ticker.endswith(".NS")
        local = r.published.tz_convert("Asia/Kolkata" if india else "US/Eastern")
        tag = role.get(r.ticker, "big mover" if r.ticker in shocked else "")
        mv = move_of(r.ticker)
        with st.container(key=f"row_news{k}"):
            a, b, c = st.columns([1.1, 6, 1.4], vertical_alignment="center")
            a.markdown(
                pill(short(r.ticker), "lime" if tag == "your holding" else "")
                + f'<br><span class="r-sub">{local:%d %b %H:%M} {"IST" if india else "ET"}</span>',
                unsafe_allow_html=True,
            )
            b.markdown(
                f"**{link(r.title, r.url)}**  \n{md(r.publisher)}"
                + (f" · *{tag}*" if tag else "")
                + (f" · last close: {mv}" if mv else "")
            )
            c.button(
                "See the ripple",
                key=f"n{k}",
                on_click=open_event,
                args=(r.ticker, trading_day_of(local, india)),
                width="stretch",
            )

elif page == "event":
    header(
        "Event ripple",
        "Where a stock's move is spreading, and which of your holdings are exposed.",
        as_of_pill(),
    )
    firms = sorted(NAMES)
    if "event_ticker" not in ss and len(ALL_ALERTS):  # latest shock
        last = ALL_ALERTS.sort_values("date").iloc[-1]
        ss["event_ticker"] = last["src"]
        ss["event_date"] = pd.Timestamp(last["date"]).date()
    default = ss.get("event_ticker", firms[0])
    with st.container(key="card_pick"):
        c1, c2 = st.columns([3, 1])
        tk = c1.selectbox(
            "Stock", firms, index=firms.index(default) if default in firms else 0, format_func=label
        )
        day = c2.date_input("Day", ss.get("event_date") or pd.Timestamp(AS_OF).date())
    ss["event_ticker"], ss["event_date"] = tk, day
    mk = plain.market_of(tk)
    links = DATA[mk]["links"]
    t, _ = my_book()
    book = t[["ticker", "value", "market"]] if len(t) else pd.DataFrame()
    own = set(book["ticker"]) if len(book) else set()
    ev = propagation.event(tk, day, load_ar(mk), links, SIGMA, fades(mk))

    if ev is None:  # after the last close: live, delayed prices
        lk = links[links["src"] == tk].drop_duplicates("peer")
        try:
            lv = live(tuple([tk, *lk["peer"]]), INDEX[mk]).set_index("ticker")
        except Exception as e:
            st.error(f"Could not fetch live prices: {e}")
            st.stop()
        s0 = lv.at[tk, "vs_index_pct"]
        with st.container(key="dark_live_event"):
            html(pill("LIVE · PRICES DELAYED ~15 MIN", "lime"))
            html(f'<div class="r-big" style="margin-top:8px">{pct(s0)}</div>')
            st.markdown(
                f"**{name(tk)}** is {plain.move_text(s0)} in the session of {lv['as_of'].iloc[0]}."
            )
        sd0 = SIGMA.get(tk)
        if pd.notna(s0) and sd0 and abs(s0) < 2 * sd0:
            st.info(
                f"{short(tk)}'s move is normal-sized ({abs(s0) / sd0:.1f}× a normal day; 2× counts "
                "as a big move), so nothing big is spreading right now."
            )
        elif pd.Timestamp(lv["as_of"].iloc[0]).date() < day:
            st.info(
                f"The market has not traded since then (latest session "
                f"{lv['as_of'].iloc[0]}): any effect shows from the next session. Below is the "
                "latest session, as a baseline."
            )
        rows = []
        for r in lk.itertuples():
            x = lv["vs_index_pct"].get(r.peer)
            sd = SIGMA.get(r.peer)
            z = abs(x) / sd if sd and pd.notna(x) else float("nan")
            rows.append(
                {
                    "linked firm": ("★ " if r.peer in own else "") + label(r.peer),
                    "relation": r.relation.replace("_", " "),
                    "today vs the market": pct(x),
                    "status": "moving" if z >= 2 else "not yet",
                    "link strength": strength_of(r.peer, r.expected_pct) or "-",
                    "in your book": plain.money(book.set_index("ticker")["value"].get(r.peer), mk)
                    if r.peer in own
                    else "",
                    "why linked (LLM)": r.reason,
                }
            )
        with st.container(key="card_live_table"):
            title("hub", f"{len(rows)} linked firms right now")
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.stop()

    lnk = ev["linked"]
    moved = int(lnk["status"].str.startswith("moved").sum())
    not_yet = int((lnk["status"] == "not yet").sum())
    calm = len(lnk) - moved - not_yet
    c1, c2 = st.columns([1.5, 1], gap="small")
    with c1, st.container(key="card_event", height="stretch"):
        html(pill(ev["rarity"], "lime") + pill(f"{ev['date']}", "ghost"))
        html(f'<div class="r-big" style="margin-top:8px">{pct(ev["ar_pct"])}</div>')
        st.markdown(f"**{name(tk)}** was {plain.move_text(ev['ar_pct'])}.")
        nw = DATA[mk]["news"]
        nw = nw[(nw["src"] == tk) & (nw["date"].astype(str) == ev["date"])] if len(nw) else nw
        for r in nw.itertuples():
            st.markdown(f"- {link(r.title, r.url)} · {md(r.publisher)}")
    with c2, st.container(key="lime_spread", height="stretch"):
        html(pill(f"DAY {ev['days_since']} OF 5", "deep"))
        html(
            f'<div class="r-big" style="margin-top:8px">{len(lnk)}<span class="r-sub" '
            'style="font-size:1.2rem;color:#2e3a24"> linked firms</span></div>'
        )
        a, b = st.columns(2)
        a.markdown(
            tile("Have moved", moved),
            unsafe_allow_html=True,
        )
        b.markdown(
            tile("Not yet", not_yet),
            unsafe_allow_html=True,
        )
    ex = propagation.exposure(lnk, tk, book)
    with st.container(key="card_exposure"):
        if len(ex):
            title(
                "account_balance_wallet",
                f"Your exposure: {plain.money(ex['value'].sum(), mk)} in {len(ex)} holdings",
            )
            exl = ex.merge(lnk, left_on="ticker", right_on="peer", how="left")
            rows = ""
            for r in exl.itertuples():
                f = money_figs(r.ticker, r.value, exposed=r.role == "linked")
                st_txt = (
                    pill(
                        f"{r.status} · {pct(r.moved_pct)}",
                        "red" if str(r.status).startswith("moved") else "amber",
                    )
                    if isinstance(r.status, str)
                    else ""
                )
                rel_txt = ", " + r.relation.replace("_", " ") if isinstance(r.relation, str) else ""
                bad_txt = "bad week " + plain.money(f["bad_week"], mk)
                rows += (
                    f'<div class="r-row"><span><b>{label(r.ticker)}</b><br><span class="r-sub">'
                    f"{r.role}{rel_txt}"
                    f" · {plain.money(r.value, mk)} · typical week ±{plain.money(f['typical'], mk)}"
                    f"</span></span><span>{st_txt}{pill(bad_txt, 'ghost')}"
                    "</span></div>"
                )
            html(rows)
        else:
            title("account_balance_wallet", "Your exposure")
            st.caption("None of your holdings is this stock or directly linked to it.")
    if lnk.empty:
        st.info("No linked firms in the map for this stock.")
        st.stop()
    c1, c2 = st.columns([1.6, 1], gap="small")
    with c1, st.container(key="card_lines", height="stretch"):
        title("show_chart", "How the move spread")
        p = ev["path"]
        top = [tk, *[x for x in lnk["peer"] if x in own], *lnk["peer"].head(8)]
        p = p[p["ticker"].isin(top)].assign(
            who=lambda x: x["ticker"].map(
                lambda y: (
                    "stock in the news"
                    if y == tk
                    else ("your holding" if y in own else "linked firm")
                )
            ),
            name=lambda x: x["ticker"].map(label),
        )
        st.altair_chart(charts.ripple_lines(p), width="stretch", theme=None)
    with c2, st.container(key="card_strip", height="stretch"):
        title("donut_small", "Where the linked firms are")
        st.altair_chart(
            charts.status_strip({"moved": moved, "not yet": not_yet, "stayed calm": calm}),
            width="stretch",
            theme=None,
        )
        st.caption("Moved = a day at least 2× its normal size, up or down.")
    with st.container(key="card_linked"):
        title("hub", "Linked firms")
        st.dataframe(
            pd.DataFrame(
                {
                    "linked firm": [("★ " if p in own else "") + label(p) for p in lnk["peer"]],
                    "status": lnk["status"],
                    "moved since (vs market)": [pct(x) for x in lnk["moved_pct"]],
                    "link strength": [
                        strength_of(p, x) or "-"
                        for p, x in zip(lnk["peer"], lnk["expected_pct"], strict=True)
                    ],
                    "effect fades within": [
                        f"~{x:.0f} days" if pd.notna(x) else "" for x in lnk["fades_in_days"]
                    ],
                    "relation": lnk["relation"].str.replace("_", " "),
                    "why linked (LLM)": lnk["reason"],
                }
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption("★ = yours. Link strength: from past reactions (reliable for US stocks only).")

elif page == "shocks":
    header(
        "Today's shocks",
        "Unusually large moves the market does not explain. Last 5 shock days.",
        as_of_pill(),
    )
    d = DATA[market_pick("mk_shocks")]
    alerts = d["alerts"]
    live_a = alerts[alerts["source"] == "live"] if not alerts.empty else alerts
    if live_a.empty:
        st.warning("No live alerts yet. Showing the most recent simulated alerts.")
        live_a = alerts
    days = sorted(live_a["date"].unique())
    recent_a = live_a[live_a["date"] >= days[-min(5, len(days))]]
    own = set(my_book()[0].get("ticker", []))
    g = recent_a.groupby(["date", "src"]).agg(
        links=("peer", "size"), mine=("peer", lambda x: sorted(set(x) & own))
    )
    for k, r in enumerate(g.reset_index().sort_values("date", ascending=False).itertuples()):
        nw = d["news"]
        nw = nw[(nw["src"] == r.src) & (nw["date"].astype(str) == r.date)] if len(nw) else nw
        with st.container(key=f"row_shock{k}"):
            a, b, c = st.columns([1.1, 6, 1.4], vertical_alignment="center")
            a.markdown(
                pill(pd.Timestamp(r.date).strftime("%d %b"), "lime")
                + f'<br><span class="r-sub">{pd.Timestamp(r.date):%a}</span>',
                unsafe_allow_html=True,
            )
            b.markdown(
                f"**{label(r.src)}** · {move_of(r.src, r.date) or 'large move'}  \n"
                f"{r.links} linked firms"
                + (f" · **touches your {', '.join(short(x) for x in r.mine)}**" if r.mine else "")
                + (f" · {link(nw['title'].iloc[0], nw['url'].iloc[0])}" if len(nw) else "")
            )
            c.button(
                "See the ripple",
                key=f"s_{r.date}_{r.src}",
                on_click=open_event,
                args=(r.src, r.date),
                width="stretch",
            )

else:
    header("About & evidence", "How it works and how it was tested. The same for everyone.")
    u = market_pick("mk_about")
    d = DATA[u]
    alerts = d["alerts"]
    tab_how, tab_score, tab_map, tab_paper = st.tabs(
        ["How it works", "Scorecard", "Full link map", "Research paper"]
    )
    with tab_how:
        r = pd.read_csv(RES / "results.csv")
        r = r[(r["universe"] == u) & (r["sample"] == "all") & (r["horizon"] == "h5")]
        v = pd.read_csv(RES / "vol_random_summary.csv").set_index("universe").loc[u]
        m = pd.read_csv(RES / "p3_metrics.csv")
        m = m[m["universe"] == u].set_index("model")
        llm = r.set_index("graph").loc["LLM"]
        c1, c2 = st.columns(2, gap="small")
        with c1, st.container(key="card_what", height="stretch"):
            title("lightbulb", "What it does")
            st.markdown(
                "An LLM read anonymised business descriptions of every pair of similar companies "
                "and labelled how they are linked (competitor, supply chain, peer, ...), with a "
                "one-line reason. The link map was frozen before any price data was examined.\n\n"
                "**A shock** is a move of at least 3 standard deviations beyond what the market "
                "explains, on a day that was not market-wide.\n\n"
                "**How to use it:** to see which holdings a shock reaches and what a bad week "
                "could cost. Not as a buy/sell signal."
            )
        with c2, st.container(key="lime_found", height="stretch"):
            title("science", "What we found")
            st.markdown(
                f"**Direction: not predictable.** After a shock, linked firms moved the same way "
                f"{100 * llm['hit_rate']:.1f}% of the time (50% = chance), average "
                f"{llm['car_bps']:+.1f} bps over 5 days. A learned model did no better "
                f"(out-of-sample AUC {m.at['logistic', 'auc']:.3f} logistic, "
                f"{m.at['lightgbm', 'auc']:.3f} LightGBM; 0.5 = chance).\n\n"
                f"**Movement size: yes (pre-registered, passed).** Linked firms' excess |abnormal "
                f"return| over days 1-5 was {v['llm_mean']:.3f}, against {v['random_lo']:.3f} to "
                f"{v['random_hi']:.3f} for randomly shuffled links (permutation p = "
                f"{v['p_value']:.3f})."
            )
        q = tests_table()
        if len(q):
            q = q[q["universe"] == u].set_index("test")

            def row(k):
                return q.loc[k] if k in q.index else None

            t1, t2 = row("T1 big move tomorrow"), row("T2 big move within 5 days (v2)")
            ts, tb = (
                row("T3' stock, real 5-day return: typical week"),
                row("T3' stock, real 5-day return: bad week"),
            )
            bs, bb = (
                row("T6 book of 10 stocks: typical week"),
                row("T6 book of 10 stocks: bad week"),
            )
            e7, w7 = (
                row("T7 weeks after a linked shock: bad week"),
                row("T7 weeks after a linked shock: typical week"),
            )
            lines = []
            if t1 is not None:
                lines.append(
                    f"- **Chance of a big move tomorrow:** said {100 * t1['mean_forecast']:.1f}%, "
                    f"happened {100 * t1['event_rate']:.1f}%; off by {t1['ece_pp']:.2f} "
                    f"points across the range (pass: under 0.5). Ranks risky days with AUC "
                    f"{t1['auc']:.3f} (0.5 = chance; {t1['auc_no_graph']:.3f} without the map)."
                )
            if t2 is not None:
                lines.append(
                    f"- **Within 5 days:** said {100 * t2['mean_forecast']:.1f}%, happened "
                    f"{100 * t2['event_rate']:.1f}%; off by {t2['ece_pp']:.2f} points (pass: under "
                    "1.0), after a recalibration fitted on earlier years only."
                )
            if ts is not None:
                lines.append(
                    f"- **Typical week / bad week (a stock):** left the typical range in "
                    f"{ts['exceed_pct']:.1f}% of weeks (target 31.7%); lost more than the bad-week "
                    f"figure in {tb['exceed_pct']:.1f}% (target 5%); "
                    f"{tb['units_reject_kupiec_pct']:.0f}% of stocks fail the standard Kupiec test "
                    "(pass: at most 10%)."
                )
            if bs is not None:
                lines.append(
                    f"- **Your whole book (random 10-stock books):** {bs['exceed_pct']:.1f}% and "
                    f"{bb['exceed_pct']:.1f}% (targets 31.7% and 5%)."
                )
            if e7 is not None:
                lines.append(
                    f"- **Weeks right after a linked firm's shock:** bad-week figure exceeded in "
                    f"{e7['exceed_pct']:.1f}% of those weeks vs {e7['exceed_other_pct']:.1f}% "
                    f"otherwise; each week once (z = {w7['z_clustered_by_week']:.1f}, needs "
                    "> 2) "
                    + (
                        "the difference is real, so those holdings get a wider range."
                        if w7["z_clustered_by_week"] > 2
                        else "that could be chance, so a shocked link is shown as context and "
                        "does not change the money figures."
                    )
                )
            with st.container(key="card_tests"):
                title(
                    "fact_check",
                    "Is every number on this site right? (out-of-sample acceptance tests)",
                )
                st.markdown("\n".join(lines))
                st.caption(
                    "Walk-forward 2019-2026: every model and quantile is fitted on earlier years "
                    "only. Tests and pass rules were written down before running "
                    "(docs/DECISIONS.md); `make evaluate` reproduces them."
                )
        with st.container(key="card_limits"):
            title("warning", "Limitations")
            st.markdown(
                "Today's index members only; Yahoo data, delayed; company descriptions are from "
                "2026, so older events carry some look-ahead; effects are small averages."
            )
    with tab_score:
        sc = appdata.scorecard(alerts)
        if len(sc):
            cols = st.columns(len(sc), gap="small")
            for c, r in zip(cols, sc.itertuples(), strict=True):
                with (
                    c,
                    st.container(key=f"{'lime' if r.source == 'live' else 'card'}_sc_{r.source}"),
                ):
                    html(pill(f"{r.source.upper()} ALERTS", "deep" if r.source == "live" else ""))
                    html(big(f"{100 * r.share_beat_control:.0f}%"))
                    st.markdown(
                        f"moved more than a random unlinked firm · {r.n_alerts} alerts, "
                        f"{r.n_shock_days} shock days · "
                        f"difference {r.diff:+.3f} "
                        f"(95% CI {r.diff - 1.96 * r.diff_se:+.3f} to "
                        f"{r.diff + 1.96 * r.diff_se:+.3f})"
                    )
            st.caption(
                "Simulated = replayed from 2026-07-01 on earlier evidence only; live = the daily "
                "scan. 50% = chance."
            )
        rel = RES / "product_reliability.csv"
        q = tests_table()
        c1, c2 = st.columns(2, gap="small")
        if rel.exists():
            rr = pd.read_csv(rel)
            rr = rr[
                (rr["universe"] == u)
                & rr["test"].isin(["T1 big move tomorrow", "T2 big move within 5 days (v2)"])
            ]
            rr = rr.assign(
                forecast=rr["test"].map(
                    {
                        "T1 big move tomorrow": "tomorrow",
                        "T2 big move within 5 days (v2)": "within 5 days",
                    }
                )
            )
            with c1, st.container(key="card_reliability", height="stretch"):
                title("target", "Chance of a big move: said vs happened")
                st.altair_chart(charts.reliability(rr), width="stretch", theme=None)
                st.caption(
                    "Each dot = a tenth of all forecasts. On the dashed line = exactly right."
                )
        if len(q):
            qq = q[q["universe"] == u].set_index("test")
            figs = {
                "a stock: typical week": "T3' stock, real 5-day return: typical week",
                "a stock: bad week": "T3' stock, real 5-day return: bad week",
                "a 10-stock book: typical week": "T6 book of 10 stocks: typical week",
                "a 10-stock book: bad week": "T6 book of 10 stocks: bad week",
            }
            b = pd.DataFrame(
                [
                    {
                        "figure": k,
                        "exceed_pct": qq.at[v, "exceed_pct"],
                        "target_pct": qq.at[v, "nominal_pct"],
                    }
                    for k, v in figs.items()
                    if v in qq.index
                ]
            )
            with c2, st.container(key="card_breach", height="stretch"):
                title("shield", "Money figures: exceeded vs promised")
                if len(b):
                    st.altair_chart(charts.breach_bars(b), width="stretch", theme=None)
                st.caption(
                    "Bar = share of weeks the real move went past the figure; black tick = what we "
                    "promise (typical range left about 1 week in 3, bad week lost 1 in 20)."
                )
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
                {
                    "skill_relation_pct": "relation-type average",
                    "skill_shrunk_pct": "per-link, shrunk",
                }
            )
            with st.container(key="card_skill"):
                title("trending_up", "Does a link's own record get sharper with more history?")
                st.altair_chart(charts.skill_lines(long), width="stretch", theme=None)
                st.caption(
                    "Above zero = the link's own record helps predict its next reaction. Per-link "
                    "estimates are pulled toward their relation-type average until enough past "
                    "shocks accumulate."
                )
        with st.container(key="dark_live"):
            sc = appdata.scorecard(ALL_ALERTS)
            live_sc = sc[sc["source"] == "live"] if len(sc) else sc
            html(pill("LIVE TRACK RECORD", "lime"))
            if live_sc.empty:
                n_live = int((ALL_ALERTS["source"] == "live").sum())
                html(f'<div class="r-big" style="margin-top:10px">{n_live}</div>')
                st.markdown(
                    "live alerts logged; each is checked 5 trading days after its shock. Results "
                    "appear here as they mature."
                )
            else:
                r = live_sc.iloc[0]
                html(big(f"{100 * r['share_beat_control']:.0f}%", 10))
                st.markdown(
                    f"of alerted firms moved more than a random firm · {int(r['n_alerts'])} live "
                    f"alerts from {int(r['n_shock_days'])} shock days"
                )
                if r["n_shock_days"] < 10:
                    st.markdown("Too early to judge (50% = chance): few shock days so far.")
    with tab_map:
        firms = sorted(d["links"]["src"].unique())
        default = alerts["src"].iloc[-1] if not alerts.empty else firms[0]
        with st.container(key="card_mappick"):
            f = st.selectbox(
                "Company",
                firms,
                index=firms.index(default) if default in firms else 0,
                format_func=label,
            )
        lk = d["links"][d["links"]["src"] == f].sort_values("expected_pct", ascending=False)
        font = {"face": "Urbanist", "color": charts.INK, "size": 14}
        net = Network(height="520px", width="100%", bgcolor=charts.CARD, font_color=charts.INK)
        net.add_node(
            f, label=short(f), title=name(f), color=charts.DEEP, size=30, font=font | {"size": 18}
        )
        width = {"low": 1, "medium": 3, "high": 6}
        for r in lk.itertuples():
            col = charts.RELATION.get(r.relation, charts.MUTED)
            stg = strength_of(r.peer, r.expected_pct)
            tip = (
                f"{name(r.peer)}\n{r.relation} ({r.confidence} confidence)\n"
                + (f"{stg}\n" if stg else "")
                + r.reason
            )
            net.add_node(r.peer, label=short(r.peer), title=tip, color=col, size=15, font=font)
            net.add_edge(f, r.peer, color=col, width=width.get(r.confidence, 2), title=r.relation)
        c1, c2 = st.columns([2.2, 1], gap="small")
        with c1, st.container(key="card_net", height="stretch"):
            st.iframe(fit_network(net.generate_html()), height=540)
        with c2, st.container(key="card_legend", height="stretch"):
            title("palette", f"{len(lk)} links")
            counts = lk["relation"].value_counts()
            html(
                "".join(
                    f'<div class="r-row"><span><span class="r-dot" style="background:{c}"></span>'
                    f"{rel.replace('_', ' ')}</span><b>{int(counts.get(rel, 0))}</b></div>"
                    for rel, c in charts.RELATION.items()
                )
            )
            st.caption(
                "Colour = relation; line width = the LLM's confidence. Hover a node for the reason."
            )
        with st.container(key="card_maptable"):
            st.dataframe(
                pd.DataFrame(
                    {
                        "linked firm": [label(p) for p in lk["peer"]],
                        "relation": lk["relation"].str.replace("_", " "),
                        "confidence": lk["confidence"],
                        "link strength": [
                            strength_of(p, x) or "-"
                            for p, x in zip(lk["peer"], lk["expected_pct"], strict=True)
                        ],
                        "past shocks seen": lk["n"].fillna(0).astype(int),
                        "why linked (LLM)": lk["reason"],
                    }
                ),
                hide_index=True,
                width="stretch",
            )
    with tab_paper, st.container(key="card_paper"):
        title("article", "Research paper (student draft, not peer reviewed)")
        st.markdown(
            "**Is an LLM-built company graph any good?** We test it without labels: a good "
            "graph should help predict which firms make big moves next."
        )
        pdf = ROOT / "docs" / "paper" / "TheButterflyEffect_paper.pdf"
        if pdf.exists():
            st.download_button(
                "Download the paper (PDF)",
                pdf.read_bytes(),
                file_name=pdf.name,
                mime="application/pdf",
                icon=":material/download:",
                type="primary",
            )
        st.markdown(
            "[Code on GitHub](https://github.com/ParshvaBora/ripple) · "
            "[Decision log](https://github.com/ParshvaBora/ripple/blob/main/docs/DECISIONS.md) · "
            "[Privacy](?page=privacy)"
        )

if page != "about":  # the proof pages, out of the way
    st.button("About & evidence", type="tertiary", key="to_about", on_click=open_about)
