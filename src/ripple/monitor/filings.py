"""Company filings for the stock summary, and filing red flags.

US firms: SEC EDGAR (free, no key; `data.sec.gov` submissions JSON). Each filing is shown
with a plain-words label and a direct link; 8-K items that often come before or with a
restatement are flagged. Indian firms: NSE / BSE have no open filings API, so the summary
links to the official announcement pages instead.

SEC asks automated clients to identify themselves with a contact e-mail. www.sec.gov
(ticker file, full-text search) refuses requests without one, so the offline steps below
need SEC_USER_AGENT (e.g. "Ripple yourname@yourdomain") in .env. The app itself only calls
data.sec.gov and reads the ticker -> CIK map from app_data/sec_cik.csv (built once by
`python -m ripple.monitor.filings ciks`).

`python -m ripple.monitor.filings count` counts 8-K Item 4.02 restatement warnings across
all SEC filers and in the S&P 500 (feasibility check for a restatement-risk model).
"""

import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests

SEC = "https://data.sec.gov"
UA = {"User-Agent": os.environ.get("SEC_USER_AGENT") or "Ripple research app (student project)"}

# 8-K items in plain words (SEC Form 8-K General Instructions). 9.01 = exhibits, skipped.
ITEMS = {
    "1.01": "Material agreement signed",
    "1.02": "Material agreement ended",
    "1.03": "Bankruptcy or receivership",
    "1.05": "Cybersecurity incident",
    "2.01": "Acquisition or sale of assets completed",
    "2.02": "Results of operations",
    "2.03": "New debt or obligation",
    "2.04": "Debt acceleration triggered",
    "2.05": "Restructuring / exit costs",
    "2.06": "Material impairment",
    "3.01": "Delisting notice or listing-rule failure",
    "3.02": "Unregistered share sale",
    "3.03": "Change to shareholder rights",
    "4.01": "Auditor changed",
    "4.02": "Past financial statements can no longer be relied on (restatement)",
    "5.01": "Change in control",
    "5.02": "Director or officer change",
    "5.03": "Bylaws / fiscal year changed",
    "5.07": "Shareholder vote results",
    "7.01": "Investor presentation / Reg FD",
    "8.01": "Other events",
}
FORMS = {
    "10-K": "Annual report",
    "10-K/A": "Annual report amended",
    "10-Q": "Quarterly report",
    "10-Q/A": "Quarterly report amended",
    "NT 10-K": "Annual report will be late",
    "NT 10-Q": "Quarterly report will be late",
    "DEF 14A": "Proxy statement (AGM)",
    "20-F": "Annual report (foreign issuer)",
    "6-K": "Foreign issuer report",
    "8-K": "Current report",
    "8-K/A": "Current report amended",
}
# Warning signs: a restatement itself, late filings, amended reports, auditor change,
# going-concern-type distress items. Red = restatement or late filing; amber = the rest.
RED_ITEMS = {"4.02", "1.03", "2.04", "3.01"}
AMBER_ITEMS = {"4.01", "2.06"}
RED_FORMS = {"NT 10-K", "NT 10-Q"}
AMBER_FORMS = {"10-K/A", "10-Q/A"}


def _get(url: str) -> requests.Response:
    r = requests.get(url, headers=UA, timeout=20)
    r.raise_for_status()
    return r


def cik_map() -> dict[str, int]:
    """Ticker -> CIK from SEC's ticker file (class shares use '-' as in our tickers)."""
    j = _get("https://www.sec.gov/files/company_tickers.json").json()
    out = {}
    for v in j.values():
        t = v["ticker"].upper()
        out[t] = int(v["cik_str"])
        out.setdefault(t.replace(".", "-"), int(v["cik_str"]))
    return out


def label(form: str, items: str) -> tuple[str, str]:
    """(plain-words description, flag: 'red' | 'amber' | '')."""
    its = [i for i in (items or "").split(",") if i and i != "9.01"]
    if form.startswith("8-K") and its:
        desc = "; ".join(ITEMS.get(i, f"Item {i}") for i in its)
    else:
        desc = FORMS.get(form, form)
    if set(its) & RED_ITEMS or form in RED_FORMS:
        return desc, "red"
    if set(its) & AMBER_ITEMS or form in AMBER_FORMS:
        return desc, "amber"
    return desc, ""


def recent(cik: int, n: int = 12, since_days: int = 400) -> pd.DataFrame:
    """Latest reports and 8-Ks (insider Form 4s and other noise left out), newest first."""
    f = _get(f"{SEC}/submissions/CIK{cik:010d}.json").json()["filings"]["recent"]
    df = pd.DataFrame(f)[["accessionNumber", "filingDate", "form", "items", "primaryDocument"]]
    df = df[df["form"].isin(FORMS)]
    df = df[
        pd.to_datetime(df["filingDate"]) >= pd.Timestamp.today() - pd.Timedelta(days=since_days)
    ]
    rows = []
    for r in df.itertuples(index=False):
        desc, flag = label(r.form, r.items)
        acc = r.accessionNumber.replace("-", "")
        rows.append(
            {
                "date": r.filingDate,
                "form": r.form,
                "what": desc,
                "flag": flag,
                "url": f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{r.primaryDocument}",
            }
        )
    out = pd.DataFrame(rows, columns=["date", "form", "what", "flag", "url"])
    # keep every flagged filing in the window, then fill with the latest others
    flagged = out[out["flag"] != ""]
    return (
        pd.concat([flagged, out[out["flag"] == ""]])
        .head(max(n, len(flagged)))
        .sort_values("date", ascending=False)
    )


def all_filings_url(cik: int | str) -> str:
    return f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={cik}&type=&dateb=&owner=include&count=40"


def india_links(ticker: str) -> dict[str, str]:
    """Official filing pages for an NSE-listed firm (no open API to read them from)."""
    s = ticker.removesuffix(".NS")
    q = requests.utils.quote(s)
    return {
        "NSE announcements": "https://www.nseindia.com/companies-listing/corporate-filings-"
        f"announcements?symbol={q}",
        "NSE annual reports": "https://www.nseindia.com/companies-listing/corporate-filings-"
        f"annual-reports?symbol={q}",
        "Financial results (NSE)": "https://www.nseindia.com/companies-listing/corporate-"
        f"filings-financial-results?symbol={q}",
        "Annual reports and concalls (Screener)": f"https://www.screener.in/company/{q}/#documents",
    }


# ---------------- feasibility: how many restatement warnings are there? ----------------
def item402(start: str = "2016-01-01", end: str | None = None, pause: float = 0.4):
    """Every 8-K / 8-K/A with Item 4.02 (non-reliance on past financial statements) from
    EDGAR full-text search, one row per filing."""
    end = end or pd.Timestamp.today().date().isoformat()
    rows, frm = [], 0
    while True:
        url = (
            "https://efts.sec.gov/LATEST/search-index?q=%22Item%204.02%22&forms=8-K"
            f"&dateRange=custom&startdt={start}&enddt={end}&from={frm}"
        )
        for attempt in range(5):
            j = _get(url).json()
            if "hits" in j:
                break
            time.sleep(2 + 2 * attempt)  # throttled: back off
        hits = j["hits"]["hits"]
        if not hits:
            break
        for h in hits:
            s = h["_source"]
            rows.append(
                {
                    "accession": h["_id"].split(":")[0],
                    "cik": int(s["ciks"][0]),
                    "date": s.get("file_date"),
                    "form": s.get("form") or s.get("root_form"),
                    "items": ",".join(s.get("items") or []),
                    "name": (s.get("display_names") or [""])[0],
                }
            )
        frm += len(hits)
        time.sleep(pause)
    df = pd.DataFrame(rows).drop_duplicates("accession")
    return df[df["items"].str.contains("4.02", regex=False)].reset_index(drop=True)


def count(out_dir: Path) -> pd.DataFrame:
    df = item402()
    df["year"] = df["date"].str[:4]
    cmap = cik_map()
    sp = pd.read_csv("results/feasibility/constituents_sp500.csv")
    sp_ciks = {cmap.get(t) for t in sp["ticker"]} - {None}
    df["in_sp500"] = df["cik"].isin(sp_ciks)
    by = (
        df.groupby("year")
        .agg(
            filings=("accession", "size"),
            firms=("cik", "nunique"),
            sp500_filings=("in_sp500", "sum"),
            sp500_firms=("cik", lambda c: c[df.loc[c.index, "in_sp500"]].nunique()),
        )
        .reset_index()
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "item402_filings.csv", index=False)
    by.to_csv(out_dir / "item402_by_year.csv", index=False)
    print(by.to_string(index=False))
    print(
        f"total {len(df)} filings from {df['cik'].nunique()} firms; S&P 500: "
        f"{int(df['in_sp500'].sum())} filings from {df.loc[df['in_sp500'], 'cik'].nunique()} "
        f"firms ({len(sp_ciks)} of {len(sp)} constituents matched to a CIK)"
    )
    return by


def build_ciks(path: Path = Path("app_data/sec_cik.csv")) -> pd.DataFrame:
    """Ticker -> CIK for every US firm in the monitor (one request; needs SEC_USER_AGENT)."""
    cmap = cik_map()
    firms = pd.read_csv("app_data/sp500/firms.csv")["ticker"]
    df = pd.DataFrame({"ticker": firms, "cik": [cmap.get(t) for t in firms]}).dropna()
    df["cik"] = df["cik"].astype(int)
    df.to_csv(path, index=False)
    print(f"{len(df)} of {len(firms)} US firms matched to a CIK -> {path}")
    return df


def load_ciks(path: Path = Path("app_data/sec_cik.csv")) -> dict[str, int]:
    return pd.read_csv(path).set_index("ticker")["cik"].to_dict() if path.exists() else {}


if __name__ == "__main__":
    step = sys.argv[1:2]
    if step == ["count"]:
        count(Path("results/restatement"))
    elif step == ["ciks"]:
        build_ciks()
    else:
        print(__doc__)
