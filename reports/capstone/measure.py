"""Measurements for the capstone report's performance chapter (written to data/).

1. Run time of the ripple-risk forecast (typed graph Hawkes, `risk.forecast`) as the number
   of firms N and of days T grow, on the frozen S&P 500 graph with simulated |SAR| (the
   run time depends on the array sizes, not on the values).
2. Headless render time of every app page with the sample book (Streamlit AppTest).

    uv run python reports/capstone/measure.py
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd

from ripple.models import hawkes as hk
from ripple.risk import forecast as risk

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent / "data"


def best_of(f, k=3) -> float:
    t = []
    for _ in range(k):
        s = time.perf_counter()
        f()
        t.append(time.perf_counter() - s)
    return min(t)


def forecast_timing() -> pd.DataFrame:
    graph = pd.read_csv(ROOT / "graph" / "llm_graph_sp500.csv")
    params = risk.load(ROOT / "app_data" / "sp500" / "hawkes.json")
    firms = sorted(set(graph["ticker_a"]) | set(graph["ticker_b"]))
    rng = np.random.default_rng(0)
    rows = []
    for n, t in [(n, 750) for n in (100, 200, 300, 400, len(firms))] + [
        (len(firms), t) for t in (250, 500, 1000, 1500)
    ]:
        cols = firms[:n]
        sar = pd.DataFrame(rng.standard_normal((t, n)), columns=cols)
        W = hk.layer_matrices(graph, cols)
        sec = best_of(lambda sar=sar, W=W: risk.forecast(sar, W, params))
        rows.append({"firms": n, "days": t, "seconds": sec})
        print(rows[-1])
    return pd.DataFrame(rows)


def page_timing() -> pd.DataFrame:
    from streamlit.testing.v1 import AppTest

    pages = ["home", "stocks", "news", "event", "shocks", "map", "score", "method"]
    rows = []
    for p in pages:
        at = AppTest.from_file(str(ROOT / "app" / "ripple_app.py"), default_timeout=120)
        at.query_params["demo"] = "1"
        at.query_params["page"] = p
        s = time.perf_counter()
        at.run()
        sec = time.perf_counter() - s
        rows.append({"page": p, "seconds": sec, "exceptions": len(at.exception)})
        print(rows[-1])
    return pd.DataFrame(rows)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    forecast_timing().to_csv(OUT / "forecast_timing.csv", index=False)
    page_timing().to_csv(OUT / "page_timing.csv", index=False)
