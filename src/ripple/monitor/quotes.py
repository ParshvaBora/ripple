"""Live stock view: delayed quotes, intraday sparklines and price history (Yahoo via
yfinance, ~15 minutes delayed; no key needed). Pure helpers are separate from the
downloads so they can be tested offline.
"""

import numpy as np
import pandas as pd

# range label -> (yfinance period, bar interval)
RANGES = {
    "1D": ("1d", "5m"),
    "5D": ("5d", "30m"),
    "1M": ("1mo", "1d"),
    "6M": ("6mo", "1d"),
    "1Y": ("1y", "1d"),
    "5Y": ("5y", "1wk"),
}


def _close(df: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    c = df["Close"] if "Close" in df else df
    if isinstance(c, pd.Series):
        c = c.to_frame(tickers[0])
    return c


def exchange_tz(ticker: str) -> str:
    return (
        "Asia/Kolkata"
        if ticker.endswith((".NS", ".BO")) or ticker == "^NSEI"
        else "America/New_York"
    )


def summarise(intraday: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """Per ticker: last price, change vs the previous session's close (%), today's
    intraday path (sparkline) and the time of the last bar. Each ticker uses its own
    session (US and Indian bars do not line up)."""
    rows = []
    for t in daily.columns:
        d = daily[t].dropna()
        i = intraday[t].dropna() if t in intraday else pd.Series(dtype=float)
        if d.empty:
            continue
        if len(i):
            if i.index.tz is not None:  # a mixed US/India download shares one clock
                i = i.tz_convert(exchange_tz(t))
            day = i.index[-1].date()
            prev = d[d.index.date < day]
            price, spark, at = float(i.iloc[-1]), i.to_list(), i.index[-1]
        else:  # no bars today yet: show the last close against the one before
            prev, price, spark, at = d.iloc[:-1], float(d.iloc[-1]), [], d.index[-1]
        base = float(prev.iloc[-1]) if len(prev) else np.nan
        rows.append(
            {
                "ticker": t,
                "price": price,
                "change_pct": 100 * (price / base - 1) if base else np.nan,
                "prev_close": base,
                "spark": [base, *spark] if spark and pd.notna(base) else spark,
                "as_of": at,
            }
        )
    return pd.DataFrame(rows)


def stats(daily_1y: pd.DataFrame) -> dict:
    """Open / high / low of the last session and the 52-week range, from daily OHLCV."""
    d = daily_1y.dropna(subset=["Close"])
    last = d.iloc[-1]
    return {
        "open": float(last["Open"]),
        "high": float(last["High"]),
        "low": float(last["Low"]),
        "volume": float(last["Volume"]),
        "low_52w": float(d["Low"].min()),
        "high_52w": float(d["High"].max()),
    }


def board(tickers: list[str]) -> pd.DataFrame:
    """Download and summarise a watchlist (two batched requests)."""
    import yfinance as yf

    kw = dict(progress=False, auto_adjust=True, threads=True)
    intraday = _close(yf.download(tickers, period="1d", interval="5m", **kw), tickers)
    daily = _close(yf.download(tickers, period="10d", interval="1d", **kw), tickers)
    return summarise(intraday, daily)


def history(ticker: str, rng: str) -> pd.Series:
    import yfinance as yf

    period, interval = RANGES[rng]
    df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=True)
    return _close(df, [ticker])[ticker].dropna()


def ohlc_1y(ticker: str) -> pd.DataFrame:
    import yfinance as yf

    df = yf.download(ticker, period="1y", interval="1d", progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df = df.xs(ticker, axis=1, level=1)
    return df


def performance(
    daily: pd.Series, weekly: pd.Series | None = None, last: float | None = None, day=None
) -> dict[str, float]:
    """Change (%) over standard windows, TradingView-style strip. `daily` = about a year of
    daily closes (dividend-adjusted, so this is total return); `weekly` = 5 years of weekly
    closes (for 5Y); `last`/`day` = the live price and its session date, used as the end
    point (Yahoo's daily bar for the current session often arrives late or empty)."""
    d = daily.dropna()
    if day is not None:
        d = d[d.index.date < day]
    if d.empty:
        return {}
    last = float(d.iloc[-1]) if last is None else float(last)
    now = d.index[-1]

    def since(s: pd.Series, start) -> float:
        s = s[s.index >= start]
        return 100 * (last / float(s.iloc[0]) - 1) if len(s) else np.nan

    out = {
        "5D": 100 * (last / float(d.iloc[-5]) - 1) if len(d) >= 5 else np.nan,
        "1M": since(d, now - pd.DateOffset(months=1)),
        "6M": since(d, now - pd.DateOffset(months=6)),
        "YTD": since(d, pd.Timestamp(now.year, 1, 1, tz=now.tz)),
        "1Y": 100 * (last / float(d.iloc[0]) - 1),
    }
    if weekly is not None and len(weekly.dropna()):
        out["5Y"] = 100 * (last / float(weekly.dropna().iloc[0]) - 1)
    return out


def key_stats(ticker: str) -> dict:
    """A few company facts from Yahoo (market cap, P/E, dividend yield, beta, sector...).
    Missing fields are left out; network errors give {}."""
    import yfinance as yf

    try:
        info = yf.Ticker(ticker).info or {}
    except Exception:  # throttling / network: the summary just shows less
        return {}
    keep = [
        "marketCap",
        "trailingPE",
        "dividendYield",
        "beta",
        "sector",
        "industry",
        "fullTimeEmployees",
        "website",
        "currency",
    ]
    return {k: info[k] for k in keep if info.get(k) not in (None, "", "Infinity")}


def tv_symbol(ticker: str) -> str:
    """Our ticker -> TradingView symbol. TradingView does not license NSE data to embedded
    widgets ("only available on TradingView"), so Indian stocks use their BSE listing
    (end-of-day data in the widget). US tickers as is (BRK-B -> BRK.B)."""
    clean = "".join(ch for ch in ticker.upper() if ch.isalnum() or ch in ".-&")
    if clean.endswith(".NS"):
        return "BSE:" + clean.removesuffix(".NS").replace("&", "_").replace("-", "_")
    return clean.replace("-", ".")


def tv_widget(symbol: str, height: int = 560) -> str:
    """TradingView Advanced Chart widget (free embed: drawing tools, indicators,
    intervals, compare). `symbol` comes from tv_symbol (letters, digits, : . _ only)."""
    import json

    cfg = {
        "autosize": True,
        "symbol": symbol,
        "interval": "D",
        "timezone": "exchange",
        "theme": "light",
        "style": "1",
        "locale": "en",
        "allow_symbol_change": True,
        "hide_side_toolbar": False,
        "withdateranges": True,
        "details": True,
        "calendar": False,
        "support_host": "https://www.tradingview.com",
    }
    return (
        "<style>html,body{height:100%;margin:0}</style>"  # widget sizes to 100% of body
        f'<div class="tradingview-widget-container" style="height:{height}px;width:100%">'
        '<div class="tradingview-widget-container__widget" style="height:100%;width:100%">'
        '</div><script type="text/javascript" '
        'src="https://s3.tradingview.com/external-embedding/embed-widget-advanced-chart.js" '
        f"async>{json.dumps(cfg)}</script></div>"
    )
