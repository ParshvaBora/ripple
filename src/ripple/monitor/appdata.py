"""Data logic behind the Streamlit app (kept here so it is testable offline)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ripple.study import stats

RELATION_COLOR = {  # same hues as ripple.monitor.charts.RELATION (colour-blind checked)
    "competitor": "#E0603F",
    "peer": "#3F6FC6",
    "supply_chain": "#4F8A1E",
    "substitute": "#C2589A",
    "complementary": "#A87A08",
}


def _csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() and path.stat().st_size > 1 else pd.DataFrame()


def load(u: str, app_dir="app_data", graph_dir="graph") -> dict:
    d = Path(app_dir) / u
    gfiles = [Path(graph_dir) / f"llm_graph_{u}.csv"]
    if u == "nifty200":  # the monitor also covers the Indian mid/small caps
        gfiles.append(Path(graph_dir) / "llm_graph_niftyext.csv")
    g = pd.concat([pd.read_csv(f) for f in gfiles if f.exists()], ignore_index=True)
    g = g[g["relation"] != "unrelated"]
    cols = ["relation", "confidence", "reason", "expected_sign"]
    links = pd.concat(
        [
            g[cols].assign(src=g["ticker_a"].to_numpy(), peer=g["ticker_b"].to_numpy()),
            g[cols].assign(src=g["ticker_b"].to_numpy(), peer=g["ticker_a"].to_numpy()),
        ],
        ignore_index=True,
    )
    pairs = pd.read_csv(d / "pair_evidence.csv")
    rels = pd.read_csv(d / "relation_evidence.csv")
    links = links.merge(
        pairs[["src", "peer", "shrunk", "n", "post_sd", "same_dir_share"]],
        on=["src", "peer"],
        how="left",
    )
    links = links.merge(rels[["relation", "prior", "base_abs_sar"]], on="relation", how="left")
    links["expected_pct"] = 100 * links["shrunk"].fillna(links["prior"]) / links["base_abs_sar"]
    status = d / "scan_status.json"
    alerts_path = Path(app_dir) / f"alerts_{u}.csv"
    news_path = Path(app_dir) / f"news_{u}.csv"
    return {
        "firms": pd.read_csv(d / "firms.csv").set_index("ticker"),
        "links": links,
        "relations": rels,
        "events": pd.read_csv(d / "events.csv", parse_dates=["date"]),
        "alerts": pd.read_csv(alerts_path) if alerts_path.exists() else pd.DataFrame(),
        "news": pd.read_csv(news_path) if news_path.exists() else pd.DataFrame(),
        "status": json.loads(status.read_text()) if status.exists() else {},
        "ar_path": d / "ar.parquet",
        "risk": _csv(d / "risk_today.csv"),
        "chains": _csv(d / "chains_today.csv"),
    }


def scorecard(alerts: pd.DataFrame) -> pd.DataFrame:
    """Per source (live / simulated): alerted peers vs random controls on the same days.
    diff > 0 means the alerted firms really did move more than unlinked firms."""
    rows = []
    s = alerts[alerts["scored"].astype(bool)].dropna(subset=["realised_excess", "control_excess"])
    for src, g in s.groupby("source"):
        g = g.sort_values("date")
        pos = pd.factorize(g["date"])[0]
        d = (g["realised_excess"] - g["control_excess"]).to_numpy()
        m, infl = stats.mean_influence(d)
        se = stats.clustered_se(infl, pos) if len(g) > 2 else np.nan
        rows.append(
            {
                "source": src,
                "n_alerts": len(g),
                "n_shock_days": g["date"].nunique(),
                "alerted_excess": g["realised_excess"].mean(),
                "control_excess": g["control_excess"].mean(),
                "diff": m,
                "diff_se": se,
                "share_beat_control": float((d > 0).mean()),
                "expected_excess": g["expected_excess"].mean(),
            }
        )
    return pd.DataFrame(rows)


def calibration(alerts: pd.DataFrame, bins: int = 5) -> pd.DataFrame:
    s = alerts[alerts["scored"].astype(bool)].dropna(subset=["realised_excess"])
    if len(s) < bins * 10:
        return pd.DataFrame()
    q = pd.qcut(s["expected_excess"], bins, labels=False, duplicates="drop")
    return (
        s.groupby([s["source"], q])
        .agg(
            expected=("expected_excess", "mean"),
            realised=("realised_excess", "mean"),
            n=("realised_excess", "size"),
        )
        .reset_index()
        .rename(columns={"expected_excess": "bin"})
    )


def exposure(alerts: pd.DataFrame, holdings: list[str], since: str) -> pd.DataFrame:
    """Alerts on or after `since` where a holding is the linked firm (or was shocked)."""
    if alerts.empty:
        return alerts
    a = alerts[alerts["date"] >= since]
    hit = a["peer"].isin(holdings) | a["src"].isin(holdings)
    out = a[hit].copy()
    out["role"] = np.where(out["peer"].isin(holdings), "linked to a shocked firm", "was shocked")
    return out.sort_values(["date", "expected_pct"], ascending=[False, False])


def replay(
    ar: pd.DataFrame, ticker: str, when, peers: list[str], sign: float, pre: int = 5, post: int = 20
) -> pd.DataFrame:
    """Cumulative abnormal return (in the shock's direction, %) for each peer, days
    -pre..post around a past shock. Long format for charting."""
    t = ar.index.get_loc(pd.Timestamp(when))
    lo, hi = max(t - pre, 0), min(t + post, len(ar) - 1)
    cols = [c for c in [ticker, *peers] if c in ar]
    w = ar.iloc[lo : hi + 1][cols].fillna(0.0) * sign * 100
    w = w.cumsum() - w.cumsum().iloc[t - lo - 1] if t - lo >= 1 else w.cumsum()
    w["day"] = np.arange(lo - t, hi - t + 1)
    return w.melt(id_vars="day", var_name="ticker", value_name="cum_signed_ar_pct")
