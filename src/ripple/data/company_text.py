"""Company descriptions (yfinance business summaries) and name masking."""

import re
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

_SUFFIX = re.compile(
    r"(,?\s+(inc|incorporated|corp|corporation|co|company|ltd|limited|plc|holdings?|group|"
    r"n\.?v|s\.?a|l\.?p|llc|ag|se))+\.?$",
    re.IGNORECASE,
)


def universe_tickers(cfg: dict, universe: str) -> pd.DataFrame:
    """Phase 1 G1-passing tickers with name and sector."""
    src = cfg["universe_source"]
    cov = pd.read_csv(src["coverage"].format(universe=universe))
    cons = pd.read_csv(src["constituents"].format(universe=universe))
    keep = cov.loc[cov["passes_g1"], "ticker"]
    return cons[cons["ticker"].isin(keep)][["ticker", "name", "sector", "industry"]].reset_index(
        drop=True
    )


def fetch_descriptions(tickers: pd.DataFrame, out: Path, pause: float = 0.2) -> pd.DataFrame:
    """Fetch longBusinessSummary per ticker; resumes from an existing `out` file."""
    done = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["ticker"])
    rows = done.to_dict("records")
    todo = tickers[~tickers["ticker"].isin(done["ticker"])]
    for i, r in enumerate(todo.itertuples(index=False)):
        desc, long_name = "", ""
        for attempt in range(2):
            try:
                info = yf.Ticker(r.ticker).info
                desc = (info.get("longBusinessSummary") or "").strip()
                long_name = info.get("longName") or ""
                break
            except Exception:  # yfinance raises many types on throttling / missing data
                time.sleep(2 * (attempt + 1))
        rows.append(
            {
                "ticker": r.ticker,
                "name": r.name,
                "long_name": long_name,
                "sector": r.sector,
                "industry": r.industry,
                "description": desc,
            }
        )
        if (i + 1) % 50 == 0:
            pd.DataFrame(rows).to_csv(out, index=False)
            print(f"  {len(rows)}/{len(tickers)} descriptions")
        time.sleep(pause)
    df = pd.DataFrame(rows)
    df["description"] = df["description"].fillna("")
    df.to_csv(out, index=False)
    return df


def name_variants(*names: str) -> list[str]:
    out = set()
    for n in names:
        if not isinstance(n, str) or not n.strip():
            continue
        n = re.sub(r"^the\s+", "", n.strip(), flags=re.IGNORECASE)
        out.add(n)
        stem = _SUFFIX.sub("", n).strip(" ,.")
        if len(stem) >= 3:
            out.add(stem)
    return sorted(out, key=len, reverse=True)  # longest first


def mask_names(text: str, variants: list[str], ticker: str, label: str) -> str:
    """Replace the firm's own name/ticker with `label` (e.g. 'Firm A')."""
    for v in variants:
        text = re.sub(rf"(?i)(?<!\w)(the\s+)?{re.escape(v)}(?!\w)", label, text)
    base = ticker.split(".")[0]
    if len(base) >= 3:
        text = re.sub(rf"\b{re.escape(base)}\b", label, text)
    return text
