"""Volatility trade in Indian stock options (pre-registered in docs/DECISIONS.md).

`python -m ripple.study.options download` caches the NSE F&O bhavcopy days needed;
`python -m ripple.study.options run` runs the straddle test. After a 3σ shock, buy an
at-the-money straddle on each LLM-linked firm (and, as a control, on a random unlinked
firm) at the day-1 close, sell at the day-5 close; compare, net of costs.
"""

import hashlib
import io
import sys
import time
import zipfile
from math import erf, exp, log, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml
from scipy.optimize import brentq

from ripple.feasibility.config import load_config
from ripple.graph import freeze
from ripple.study import graphs, stats
from ripple.study.__main__ import build_graphs, prepare

H = {"User-Agent": "Mozilla/5.0 (Macintosh) AppleWebKit/537.36 Chrome/131 Safari/537.36"}
CACHE = Path("data/raw_prototype/nse_fo")
START = "2019-01-01"
R = 0.065  # risk-free rate for implied volatility (pre-registered)
COLS = ["symbol", "expiry", "strike", "type", "open", "close", "settle", "volume"]


# ---------------- data ----------------
def _udiff(d: pd.Timestamp) -> pd.DataFrame:
    url = f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
    r = requests.get(url, headers=H, timeout=60)
    r.raise_for_status()
    z = zipfile.ZipFile(io.BytesIO(r.content))
    df = pd.read_csv(z.open(z.namelist()[0]))
    df = df[df["FinInstrmTp"] == "STO"]
    return pd.DataFrame(
        {
            "symbol": df["TckrSymb"],
            "expiry": pd.to_datetime(df["XpryDt"]),
            "strike": df["StrkPric"].astype(float),
            "type": df["OptnTp"],
            "open": df["OpnPric"],
            "close": df["ClsPric"],
            "settle": df["SttlmPric"],
            "volume": df["TtlTradgVol"],
        }
    )


def _old(d: pd.Timestamp) -> pd.DataFrame:
    m = d.strftime("%b").upper()
    url = (
        f"https://nsearchives.nseindia.com/content/historical/DERIVATIVES/{d:%Y}/{m}/"
        f"fo{d:%d}{m}{d:%Y}bhav.csv.zip"
    )
    r = requests.get(url, headers=H, timeout=60)
    r.raise_for_status()
    z = zipfile.ZipFile(io.BytesIO(r.content))
    df = pd.read_csv(z.open(z.namelist()[0]))
    df = df[df["INSTRUMENT"] == "OPTSTK"]
    return pd.DataFrame(
        {
            "symbol": df["SYMBOL"],
            "expiry": pd.to_datetime(df["EXPIRY_DT"], format="%d-%b-%Y"),
            "strike": df["STRIKE_PR"].astype(float),
            "type": df["OPTION_TYP"],
            "open": df["OPEN"],
            "close": df["CLOSE"],
            "settle": df["SETTLE_PR"],
            "volume": df["CONTRACTS"],
        }
    )


def day(d: pd.Timestamp, download: bool = False) -> pd.DataFrame | None:
    """Stock options for one trading day (cached parquet); None if unavailable."""
    p = CACHE / f"{d:%Y%m%d}.parquet"
    if p.exists():
        return pd.read_parquet(p)
    if not download:
        return None
    for f in (_udiff, _old):
        try:
            df = f(d)[COLS]
            CACHE.mkdir(parents=True, exist_ok=True)
            df.to_parquet(p)
            return df
        except Exception:  # missing file for this format/day: try the other format
            continue
    return None


# ---------------- pricing ----------------
def _ncdf(x):
    return 0.5 * (1 + erf(x / sqrt(2)))


def straddle_price(S, K, T, sigma, r=R):
    if T <= 0 or sigma <= 0:
        return abs(S - K)
    d1 = (log(S / K) + (r + sigma**2 / 2) * T) / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)
    call = S * _ncdf(d1) - K * exp(-r * T) * _ncdf(d2)
    put = K * exp(-r * T) * _ncdf(-d2) - S * _ncdf(-d1)
    return call + put


def implied_vol(price, call, put, K, T, r=R):
    """Implied volatility of an ATM straddle; the underlying is backed out from
    put-call parity (S = C - P + K e^{-rT}), so no separate spot price is needed."""
    S = call - put + K * exp(-r * T)
    if S <= 0 or T <= 0:
        return np.nan
    f = lambda s: straddle_price(S, K, T, s) - price  # noqa: E731
    try:
        return brentq(f, 1e-4, 5.0)
    except ValueError:
        return np.nan


# ---------------- contract choice ----------------
def atm(df: pd.DataFrame, sym: str, after: pd.Timestamp):
    """Nearest expiry after `after`; ATM strike = |call - put| smallest among strikes
    where both legs traded. Returns (expiry, strike, call, put) or None."""
    s = df[(df["symbol"] == sym) & (df["expiry"] > after)]
    if s.empty:
        return None
    s = s[s["expiry"] == s["expiry"].min()]
    c = s[(s["type"] == "CE") & (s["volume"] > 0)].set_index("strike")
    p = s[(s["type"] == "PE") & (s["volume"] > 0)].set_index("strike")
    k = c.index.intersection(p.index)
    if k.empty:
        return None
    gap = (c.loc[k, "close"] - p.loc[k, "close"]).abs()
    K = gap.idxmin()
    return s["expiry"].iloc[0], K, float(c.at[K, "close"]), float(p.at[K, "close"]), c, p


def leg_price(df, sym, expiry, K, typ, field="close"):
    """Exit price: close if the option traded that day, else settlement (flagged)."""
    r = df[
        (df["symbol"] == sym) & (df["expiry"] == expiry) & (df["strike"] == K) & (df["type"] == typ)
    ]
    if r.empty:
        return np.nan, False
    r = r.iloc[0]
    if r["volume"] > 0:
        return float(r[field]), True
    return float(r["settle"]), False


def straddle_trade(d1, d5, sym, entry="close"):
    """Return of an ATM straddle bought on day 1 and sold on day 5 (dicts of frames)."""
    a = atm(d1, sym, after=d5.attrs["date"])
    if a is None:
        return None
    expiry, K, call, put, c, p = a
    if entry == "open":
        call, put = float(c.at[K, "open"]), float(p.at[K, "open"])
    if call + put <= 0:
        return None
    xc, tc = leg_price(d5, sym, expiry, K, "CE")
    xp, tp = leg_price(d5, sym, expiry, K, "PE")
    if np.isnan(xc) or np.isnan(xp):
        return None
    T = (expiry - d1.attrs["date"]).days / 365
    return {
        "ret": (xc + xp) / (call + put) - 1,
        "exit_traded": bool(tc and tp),
        "iv_entry": implied_vol(call + put, call, put, K, T),
        "expiry": expiry,
        "strike": K,
    }


def atm_iv(df, sym, after) -> float:
    a = atm(df, sym, after)
    if a is None:
        return np.nan
    expiry, K, call, put = a[:4]
    T = (expiry - df.attrs["date"]).days / 365
    return implied_vol(call + put, call, put, K, T)


def control(key: str, pool: list[str]) -> str | None:
    if not pool:
        return None
    return pool[int(hashlib.sha256(key.encode()).hexdigest()[:12], 16) % len(pool)]


# ---------------- study ----------------
def needed_days(ev: pd.DataFrame, cal: pd.DatetimeIndex) -> list[pd.Timestamp]:
    out = set()
    for pos in ev["pos"]:
        for k in (-1, 1, 5):
            if 0 <= pos + k < len(cal):
                out.add(cal[pos + k])
    return sorted(out)


def setup(cfg, fcfg):
    u = "nifty200"
    prep = prepare(cfg, fcfg, u)
    ev = prep["ev"][prep["ev"]["date"] >= START].reset_index(drop=True)
    llm = build_graphs(cfg, prep, u)["LLM"]
    return prep, ev, graphs.directed(llm), prep["mm"]["sar"].index


def download(cfg, fcfg, pause=0.4):
    prep, ev, d, cal = setup(cfg, fcfg)
    days = needed_days(ev, cal)
    print(f"{len(ev)} events from {START}; {len(days)} trading days of NSE files needed")
    got = 0
    for i, t in enumerate(days):
        cached = (CACHE / f"{t:%Y%m%d}.parquet").exists()
        got += day(t, download=True) is not None
        if not cached:
            time.sleep(pause)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(days)} days, {got} available")
    print(f"done: {got}/{len(days)} days available")


def run(cfg, fcfg, out: Path):
    prep, ev, d, cal = setup(cfg, fcfg)
    cache: dict = {}

    def get(t):
        if t not in cache:
            df = day(t)
            if df is not None:
                df.attrs["date"] = t
            cache[t] = df
        return cache[t]

    rows = []
    for e in ev.itertuples():
        if e.pos + 5 >= len(cal) or e.pos < 1:
            continue
        t_m1, t1, t5 = cal[e.pos - 1], cal[e.pos + 1], cal[e.pos + 5]
        f_m1, f1, f5 = get(t_m1), get(t1), get(t5)
        if f1 is None or f5 is None:
            continue
        src = e.ticker.removesuffix(".NS")
        peers = [p.removesuffix(".NS") for p in d.loc[d["src"] == e.ticker, "peer"]]
        listed = set(f1["symbol"].unique())
        pool = sorted(listed - {src} - set(peers))
        for peer in peers:
            if peer not in listed:
                continue
            ctl = control(f"{t1.date()}|{src}|{peer}", pool)
            row = {
                "event_id": e.Index,
                "pos": e.pos,
                "date": e.date,
                "src": src,
                "peer": peer,
                "control": ctl,
            }
            for tag, sym in (("linked", peer), ("control", ctl)):
                tr = straddle_trade(f1, f5, sym) if sym else None
                tro = straddle_trade(f1, f5, sym, entry="open") if sym else None
                row[f"{tag}_ret"] = tr["ret"] if tr else np.nan
                row[f"{tag}_ret_open"] = tro["ret"] if tro else np.nan
                row[f"{tag}_exit_traded"] = tr["exit_traded"] if tr else np.nan
                row[f"{tag}_iv_d1"] = tr["iv_entry"] if tr else np.nan
                row[f"{tag}_iv_dm1"] = (
                    atm_iv(f_m1, sym, t5) if (sym and f_m1 is not None) else np.nan
                )
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out / "options_trades.csv", index=False)
    return df


def summarise(df: pd.DataFrame, costs=(0.01, 0.02, 0.03)) -> pd.DataFrame:
    """Mean returns with date-clustered SEs. Primary: relative value at 2% per side."""
    both = df.dropna(subset=["linked_ret", "control_ret"]).sort_values("pos")
    pos = both["pos"].to_numpy()

    def test(name, x, cost=np.nan):
        m, infl = stats.mean_influence(np.asarray(x, float))
        se = stats.clustered_se(infl, pos)
        return {
            "test": name,
            "cost_per_side": cost,
            "mean": m,
            "se": se,
            "t": m / se,
            "p_one_sided": float(1 - 0.5 * (1 + erf((m / se) / sqrt(2)))),
            "n_rows": len(x),
            "n_events": both["event_id"].nunique(),
        }

    rows = []
    for c in costs:
        rt = 2 * c
        rows.append(
            test(
                "relative value (long linked, short control), net",
                both["linked_ret"] - both["control_ret"] - 2 * rt,
                c,
            )
        )
        rows.append(test("long linked straddle, net", both["linked_ret"] - rt, c))
    rows.append(test("relative value, gross (no costs)", both["linked_ret"] - both["control_ret"]))
    rows.append(test("long linked straddle, gross", both["linked_ret"]))
    rows.append(test("long control straddle, gross", both["control_ret"]))
    o = both.dropna(subset=["linked_ret_open", "control_ret_open"])
    pos_o = o["pos"].to_numpy()
    m, infl = stats.mean_influence((o["linked_ret_open"] - o["control_ret_open"]).to_numpy())
    se = stats.clustered_se(infl, pos_o)
    rows.append(
        {
            "test": "relative value, gross, entry at day-1 open",
            "mean": m,
            "se": se,
            "t": m / se,
            "n_rows": len(o),
            "n_events": o["event_id"].nunique(),
        }
    )
    iv = both.dropna(subset=["linked_iv_d1", "linked_iv_dm1", "control_iv_d1", "control_iv_dm1"])
    pos_i = iv["pos"].to_numpy()
    for tag in ("linked", "control"):
        x = (iv[f"{tag}_iv_d1"] - iv[f"{tag}_iv_dm1"]).to_numpy()
        m, infl = stats.mean_influence(x)
        se = stats.clustered_se(infl, pos_i)
        rows.append(
            {
                "test": f"ATM implied vol change day -1 -> day 1, {tag}",
                "mean": m,
                "se": se,
                "t": m / se,
                "n_rows": len(iv),
            }
        )
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    step = (argv or sys.argv[1:] or ["run"])[0]
    with open("configs/prototype.yaml") as f:
        cfg = yaml.safe_load(f)
    freeze.verify_lock(Path(cfg["graph"]["dir"]))
    fcfg = load_config(cfg["study"]["feasibility_config"])
    out = Path(cfg["study"]["results_dir"])
    if step == "download":
        download(cfg, fcfg)
        return 0
    df = run(cfg, fcfg, out)
    s = summarise(df)
    s.to_csv(out / "options_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(
        f"{len(df)} rows; linked priced {df['linked_ret'].notna().sum()}, "
        f"control priced {df['control_ret'].notna().sum()}"
    )
    print(s.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
