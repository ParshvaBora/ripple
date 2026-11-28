"""Historical link-shock outcomes for the LLM graph (inputs to the evidence model)."""

import pandas as pd

from ripple.feasibility import power
from ripple.study import graphs, stats
from ripple.study.volatility import BASE, vol_pairs


def history_rows(prep: dict, llm: pd.DataFrame) -> pd.DataFrame:
    """One row per (source event, linked peer): excess volatility x over days 1-5, the
    peer's baseline mean |SAR|, and whether the peer's CAR[1,5] had the shock's sign."""
    ev = prep["ev"]
    vlook = power.CarLookup(prep["mm"]["sar"].abs())
    v = vol_pairs(ev, llm, vlook)
    d = stats.build_pairs(ev, graphs.directed(llm), prep["lookup"], {"h5": [1, 5]})
    d["same_dir"] = (d["car_h5"] * d["sign"] > 0).astype(float)
    v = v.merge(d[["event_id", "peer", "same_dir"]], on=["event_id", "peer"])
    v["x"] = v["x_v5"]
    v["base_abs"] = v["car_base"] / (BASE[1] - BASE[0] + 1)
    v["year"] = v["date"].dt.year
    cols = ["event_id", "pos", "date", "year", "src", "peer", "relation", "confidence"]
    return v[cols + ["sign", "x", "base_abs", "same_dir"]]
