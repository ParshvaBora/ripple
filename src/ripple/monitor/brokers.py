"""Read-only holdings import from Zerodha (Kite Connect) and Upstox.

Both are free for personal use and use a browser login that redirects back to the app:
  Zerodha  https://kite.trade/docs/connect/v3/user/      -> ?request_token=...
  Upstox   https://upstox.com/developer/api-documentation/authentication/  -> ?code=...&state=upstox
Access tokens are kept in memory only (Zerodha's expires at 6 AM next day; Upstox's must
be regenerated daily). Only the holdings endpoints are called; nothing can be traded.

Settings (.env, never committed): KITE_API_KEY, KITE_API_SECRET, UPSTOX_API_KEY,
UPSTOX_API_SECRET, UPSTOX_REDIRECT_URI (must match the URL registered with Upstox).
"""

import hashlib
import os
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


def kite_session(api_key: str, api_secret: str, request_token: str) -> str:
    """Exchange the one-time request_token for an access token."""
    checksum = hashlib.sha256((api_key + request_token + api_secret).encode()).hexdigest()
    r = requests.post(
        f"{KITE}/session/token",
        data={"api_key": api_key, "request_token": request_token, "checksum": checksum},
        headers={"X-Kite-Version": "3"},
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    return r.json()["data"]["access_token"]


def kite_holdings(api_key: str, access_token: str) -> list[dict]:
    r = requests.get(
        f"{KITE}/portfolio/holdings",
        headers={"X-Kite-Version": "3", "Authorization": f"token {api_key}:{access_token}"},
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    return r.json()["data"]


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


def upstox_session(code: str, client_id: str, client_secret: str, redirect_uri: str) -> str:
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
    return r.json()["access_token"]


def upstox_holdings(access_token: str) -> list[dict]:
    r = requests.get(
        f"{UPSTOX}/portfolio/long-term-holdings",
        headers={"Accept": "application/json", "Authorization": f"Bearer {access_token}"},
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    return r.json()["data"]


# ---------------- common ----------------
def to_holdings(rows: list[dict], broker: str) -> pd.DataFrame:
    """Broker rows -> ticker (Yahoo style, .NS), value (INR at last price), quantity.
    Settled + T1 (bought, not yet delivered) shares both count."""
    out = []
    for r in rows:
        sym = r.get("tradingsymbol") or r.get("trading_symbol") or ""
        sym = sym.split("-")[0].strip().upper()  # e.g. "XYZ-BE" (trade-for-trade series)
        qty = float(r.get("quantity") or 0) + float(r.get("t1_quantity") or 0)
        price = float(r.get("last_price") or r.get("close_price") or 0)
        if sym and qty > 0:
            out.append({"ticker": f"{sym}.NS", "value": qty * price, "quantity": qty})
    df = pd.DataFrame(out, columns=["ticker", "value", "quantity"])
    return df.groupby("ticker", as_index=False).sum().assign(broker=broker)
