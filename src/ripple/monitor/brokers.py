"""Read-only holdings import from Zerodha (Kite Connect) and Upstox.

Both are free for personal use and use a browser login that redirects back to the app:
  Zerodha  https://kite.trade/docs/connect/v3/user/      -> ?request_token=...
  Upstox   https://upstox.com/developer/api-documentation/authentication/  -> ?code=...&state=upstox
Holdings and open positions are read: equity positions (incl. intraday) and stock
futures count at their notional value, signed (short = negative); options, index,
commodity and currency contracts are listed as not covered (an option's exposure needs
its delta). Access tokens are kept in memory only (Zerodha's expires at 6 AM next day; Upstox's must
be regenerated daily). Only the holdings and positions endpoints are called; nothing can be traded.

Settings (.env, never committed): KITE_API_KEY, KITE_API_SECRET, UPSTOX_API_KEY,
UPSTOX_API_SECRET, UPSTOX_REDIRECT_URI (must match the URL registered with Upstox).
"""

import csv
import hashlib
import io
import os
import re
import urllib.parse

import pandas as pd
import requests

KITE = "https://api.kite.trade"
UPSTOX = "https://api.upstox.com/v2"
TIMEOUT = 20


def configured() -> dict[str, bool]:
    e = os.environ.get
    return {
        "zerodha": bool(e("KITE_API_KEY") and e("KITE_API_SECRET")),
        "upstox": bool(e("UPSTOX_API_KEY") and e("UPSTOX_API_SECRET")),
    }


# ---------------- Zerodha ----------------
def kite_login_url(api_key: str) -> str:
    return f"https://kite.zerodha.com/connect/login?v=3&api_key={urllib.parse.quote(api_key)}"


def kite_session(api_key: str, api_secret: str, request_token: str, full: bool = False):
    """Exchange the one-time request_token for an access token (full=True: the whole
    session, which also carries user_name)."""
    checksum = hashlib.sha256((api_key + request_token + api_secret).encode()).hexdigest()
    r = requests.post(
        f"{KITE}/session/token",
        data={"api_key": api_key, "request_token": request_token, "checksum": checksum},
        headers={"X-Kite-Version": "3"},
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    return r.json()["data"] if full else r.json()["data"]["access_token"]


def kite_holdings(api_key: str, access_token: str) -> list[dict]:
    r = requests.get(
        f"{KITE}/portfolio/holdings",
        headers={"X-Kite-Version": "3", "Authorization": f"token {api_key}:{access_token}"},
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    return r.json()["data"]


def kite_positions(api_key: str, access_token: str) -> list[dict]:
    r = requests.get(
        f"{KITE}/portfolio/positions",
        headers={"X-Kite-Version": "3", "Authorization": f"token {api_key}:{access_token}"},
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    return r.json()["data"]["net"]


# ---------------- Upstox ----------------
def upstox_login_url(client_id: str, redirect_uri: str) -> str:
    q = urllib.parse.urlencode(
        {
            "response_type": "code",
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "state": "upstox",
        }
    )
    return f"{UPSTOX}/login/authorization/dialog?{q}"


def upstox_session(
    code: str, client_id: str, client_secret: str, redirect_uri: str, full: bool = False
):
    r = requests.post(
        f"{UPSTOX}/login/authorization/token",
        data={
            "code": code,
            "client_id": client_id,
            "client_secret": client_secret,
            "redirect_uri": redirect_uri,
            "grant_type": "authorization_code",
        },
        headers={"accept": "application/json"},
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    return r.json() if full else r.json()["access_token"]


def upstox_holdings(access_token: str) -> list[dict]:
    r = requests.get(
        f"{UPSTOX}/portfolio/long-term-holdings",
        headers={"Accept": "application/json", "Authorization": f"Bearer {access_token}"},
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    return r.json()["data"]


def upstox_positions(access_token: str) -> list[dict]:
    r = requests.get(
        f"{UPSTOX}/portfolio/short-term-positions",
        headers={"Accept": "application/json", "Authorization": f"Bearer {access_token}"},
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    return r.json()["data"]


# ---------------- common ----------------
FUT = re.compile(r"^([A-Z0-9&-]+?)\d{2}[A-Z]{3}FUT$")  # e.g. TATASTEEL26DECFUT
INDEX = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50", "SENSEX", "BANKEX"}


def underlying(r: dict) -> tuple[str | None, str]:
    """(NSE stock symbol or None, reason when not covered) for a position row."""
    sym = (r.get("tradingsymbol") or r.get("trading_symbol") or "").upper()
    ex = (r.get("exchange") or "NSE").upper()
    if ex in ("NSE", "BSE"):
        return sym.split("-")[0], ""
    if ex in ("NFO", "BFO"):
        m = FUT.match(sym)
        if not m:
            return None, f"{sym} (option: exposure needs its delta)"
        if m.group(1) in INDEX:
            return None, f"{sym} (index future)"
        return m.group(1), ""
    return None, f"{sym} ({ex} contract)"


def positions_to_rows(rows: list[dict]) -> tuple[list[dict], list[str]]:
    """Open positions -> holding-like rows (signed quantity) and the ones not covered."""
    out, skipped = [], []
    for r in rows:
        qty = float(r.get("quantity") or 0) * float(r.get("multiplier") or 1)
        if qty == 0:
            continue
        sym, why = underlying(r)
        if sym is None:
            skipped.append(why)
            continue
        out.append({"tradingsymbol": sym, "quantity": qty, "last_price": r.get("last_price")})
    return out, skipped


def to_holdings(rows: list[dict], broker: str) -> pd.DataFrame:
    """Broker rows -> ticker (Yahoo style, .NS), value (INR at last price; negative for
    a short), quantity. Settled + T1 (bought, not yet delivered) shares both count."""
    out = []
    for r in rows:
        sym = r.get("tradingsymbol") or r.get("trading_symbol") or ""
        sym = sym.split("-")[0].strip().upper()  # e.g. "XYZ-BE" (trade-for-trade series)
        qty = float(r.get("quantity") or 0) + float(r.get("t1_quantity") or 0)
        price = float(r.get("last_price") or r.get("close_price") or 0)
        if sym and qty != 0:
            out.append({"ticker": f"{sym}.NS", "value": qty * price, "quantity": qty})
    df = pd.DataFrame(out, columns=["ticker", "value", "quantity"])
    return df.groupby("ticker", as_index=False).sum().assign(broker=broker)


def kite_book(api_key: str, access_token: str) -> tuple[pd.DataFrame, list[str]]:
    pos, skipped = positions_to_rows(kite_positions(api_key, access_token))
    return to_holdings(kite_holdings(api_key, access_token) + pos, "zerodha"), skipped


def upstox_book(access_token: str) -> tuple[pd.DataFrame, list[str]]:
    pos, skipped = positions_to_rows(upstox_positions(access_token))
    return to_holdings(upstox_holdings(access_token) + pos, "upstox"), skipped


# ---------------- holdings file (any broker's CSV export) ----------------
SYMBOL_COLS = ("symbol", "instrument", "tradingsymbol", "trading symbol", "scrip", "ticker")
VALUE_COLS = ("cur. val", "current value", "market value", "present value", "value")
QTY_COLS = ("quantity available", "qty.", "quantity", "qty", "net qty")
PRICE_COLS = ("ltp", "last price", "previous closing price", "close price", "closing price")


def _pick(cols: list[str], wanted: tuple[str, ...]) -> str | None:
    low = {c: c.strip().lower() for c in cols}
    for w in wanted:  # exact names first, in order of preference
        for c, lc in low.items():
            if lc == w:
                return c
    for w in wanted:
        for c, lc in low.items():
            if w in lc and "avg" not in lc and "invested" not in lc:
                return c
    return None


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(r"[,₹$\s]", "", regex=True), errors="coerce")


def from_export(raw: bytes) -> tuple[pd.DataFrame, list[str]]:
    """A holdings CSV downloaded from Kite, Console, Upstox or a spreadsheet -> ticker,
    value. Finds the header row (exports often start with account details), the symbol
    column and either a current-value column or quantity x last price."""
    rows = list(csv.reader(io.StringIO(raw.decode("utf-8-sig", errors="replace"))))
    width = max((len(r) for r in rows), default=0)
    grid = pd.DataFrame([r + [None] * (width - len(r)) for r in rows], dtype=object)
    head = next(
        (i for i, row in grid.iterrows() if _pick([str(x) for x in row.dropna()], SYMBOL_COLS)),
        None,
    )
    if head is None:
        raise ValueError("no symbol / instrument column found")
    df = grid.iloc[head + 1 :].set_axis([str(x) for x in grid.iloc[head]], axis=1)
    sym = _pick(list(df.columns), SYMBOL_COLS)
    val = _pick(list(df.columns), VALUE_COLS)
    if val is not None:
        value = _num(df[val])
    else:
        q, p = _pick(list(df.columns), QTY_COLS), _pick(list(df.columns), PRICE_COLS)
        if q is None or p is None:
            raise ValueError("need a current value column, or quantity and last price")
        value = _num(df[q]) * _num(df[p])
    out = pd.DataFrame(
        {
            "ticker": df[sym].astype(str).str.strip().str.upper().str.split("-").str[0],
            "value": value,
        }
    )
    ok = out["ticker"].str.fullmatch(r"[A-Z0-9&.]+") & out["value"].notna() & (out["value"] != 0)
    skipped = sorted(set(out.loc[~ok & out["ticker"].ne("NAN"), "ticker"]) - {""})
    out = out[ok].groupby("ticker", as_index=False)["value"].sum()
    return out, skipped
