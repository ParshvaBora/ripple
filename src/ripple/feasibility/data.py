"""Constituent lists and daily price download (yfinance), cached as parquet."""

from io import StringIO
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

USER_AGENT = "Mozilla/5.0 (ripple-research; academic project)"
BATCH_SIZE = 100


def _get(url: str) -> str:
    resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
    resp.raise_for_status()
    return resp.text


def parse_nifty200(csv_text: str, suffix: str) -> pd.DataFrame:
    raw = pd.read_csv(StringIO(csv_text))
    return pd.DataFrame(
        {
            "ticker": raw["Symbol"].str.strip() + suffix,
            "name": raw["Company Name"].str.strip(),
            "sector": raw["Industry"].str.strip(),
            "industry": raw["Industry"].str.strip(),
        }
    )


def parse_sp500(html: str, suffix: str) -> pd.DataFrame:
    raw = pd.read_html(StringIO(html), attrs={"id": "constituents"})[0]
    return pd.DataFrame(
        {
            # Yahoo uses '-' where the index list uses '.', e.g. BRK.B -> BRK-B
            "ticker": raw["Symbol"].str.strip().str.replace(".", "-", regex=False) + suffix,
            "name": raw["Security"].str.strip(),
            "sector": raw["GICS Sector"].str.strip(),
            "industry": raw["GICS Sub-Industry"].str.strip(),
        }
    )


PARSERS = {"nifty200": parse_nifty200, "sp500": parse_sp500}


def fetch_constituents(universe: str, ucfg: dict) -> pd.DataFrame:
    text = _get(ucfg["constituents_url"])
    df = PARSERS[universe](text, ucfg["ticker_suffix"])
    return df.drop_duplicates("ticker").reset_index(drop=True)


def _download(tickers: list[str], start: str, end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        threads=True,
        group_by="column",
    )
    close = data["Close"].reindex(columns=tickers)
    volume = data["Volume"].reindex(columns=tickers)
    return close, volume


def download_prices(tickers: list[str], start: str, end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Wide (date x ticker) adjusted close and volume. Failed tickers are retried once."""
    closes, volumes = [], []
    for i in range(0, len(tickers), BATCH_SIZE):
        c, v = _download(tickers[i : i + BATCH_SIZE], start, end)
        closes.append(c)
        volumes.append(v)
    close = pd.concat(closes, axis=1)
    volume = pd.concat(volumes, axis=1)

    failed = [t for t in tickers if close[t].isna().all()]
    if failed:
        c, v = _download(failed, start, end)
        close[failed] = c.reindex(close.index)
        volume[failed] = v.reindex(volume.index)

    close.index = pd.to_datetime(close.index).tz_localize(None)
    volume.index = close.index
    return close.sort_index(), volume.sort_index()


def load_or_download(universe: str, ucfg: dict, dcfg: dict, refresh: bool = False) -> dict:
    """Return constituents, close, volume (including the market index column)."""
    cache = Path(dcfg["cache_dir"]) / universe
    paths = {k: cache / f"{k}.parquet" for k in ("constituents", "close", "volume")}
    if not refresh and all(p.exists() for p in paths.values()):
        return {k: pd.read_parquet(p) for k, p in paths.items()}

    cache.mkdir(parents=True, exist_ok=True)
    cons = fetch_constituents(universe, ucfg)
    tickers = cons["ticker"].tolist() + [ucfg["market_index"]]
    close, volume = download_prices(tickers, dcfg["start"], dcfg["end"])
    out = {"constituents": cons, "close": close, "volume": volume}
    for k, df in out.items():
        df.to_parquet(paths[k])
    return out
