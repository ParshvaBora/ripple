"""Exploratory coverage analysis: where is the spillover strongest?

`python -m ripple.study.niche`. Splits the LLM graph's (event, linked firm) pairs by the
liquidity of the linked firm and of the shocked firm (Phase 1 median daily traded value,
terciles within each market), and by the shocked firm's sector; and traces the excess
movement day by day. Exploratory (not pre-registered): used to choose where to extend
coverage, not as evidence on its own.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ripple.feasibility import power
from ripple.feasibility.config import load_config
from ripple.graph import freeze
from ripple.study import graphs, stats
from ripple.study.__main__ import build_graphs, prepare
from ripple.study.volatility import mean_test, vol_pairs

TERCILE = ["low", "mid", "high"]


def liquidity(cfg: dict, u: str) -> pd.Series:
    cov = pd.read_csv(cfg["universe_source"]["coverage"].format(universe=u))
    return cov.set_index("ticker")["median_traded_value"]


def tests(p: pd.DataFrame) -> dict:
    d = stats.graph_test(p, "car_h5")
    v = mean_test(p, "x_v5")
    return {
        "hit_rate": d.get("hit_rate"),
        "hit_z": d.get("hit_z"),
        "car_bps": d.get("car_bps"),
        "car_t": d.get("car_t"),
        "vol_excess": v["mean_excess"],
        "vol_t": v["t"],
        "n_pairs": len(p),
        "n_events": p["event_id"].nunique(),
    }


def run(cfg, fcfg, u) -> dict:
    prep = prepare(cfg, fcfg, u)
    ev, llm = prep["ev"], build_graphs(cfg, prep, u)["LLM"]
    vlook = power.CarLookup(prep["mm"]["sar"].abs())
    v = vol_pairs(ev, llm, vlook)
    d = stats.build_pairs(ev, graphs.directed(llm), prep["lookup"], {"h5": [1, 5]})
    p = v.merge(d[["event_id", "peer", "car_h5"]], on=["event_id", "peer"])
    p = p.sort_values("pos", kind="stable").reset_index(drop=True)

    liq = liquidity(cfg, u)
    terc = pd.qcut(liq.rank(method="first"), 3, labels=TERCILE)
    p["peer_liquidity"] = terc.reindex(p["peer"]).to_numpy()
    p["src_liquidity"] = terc.reindex(p["src"]).to_numpy()
    p["src_sector"] = prep["firms"].set_index("ticker")["sector"].reindex(p["src"]).to_numpy()

    rows = []
    for by in ("peer_liquidity", "src_liquidity", "src_sector"):
        for g, q in p.groupby(by, observed=True):
            if q["event_id"].nunique() >= 30:
                rows.append({"universe": u, "by": by, "group": g} | tests(q))
    rows.append({"universe": u, "by": "all", "group": "all"} | tests(p))

    # excess |SAR| on each day after the shock (decay of the effect)
    S = vlook.A
    t, j = p["pos"].to_numpy(), vlook.col[p["peer"]].to_numpy()
    base = p["car_base"].to_numpy() / 50
    decay = []
    for k in range(1, 21):
        x = S[t + k, j] - base
        x = x[~np.isnan(x)]
        decay.append(
            {"universe": u, "day": k, "excess": x.mean(), "se": x.std(ddof=1) / np.sqrt(len(x))}
        )
    return {"groups": rows, "decay": decay}


def main(argv=None) -> int:
    with open("configs/prototype.yaml") as f:
        cfg = yaml.safe_load(f)
    freeze.verify_lock(Path(cfg["graph"]["dir"]))
    fcfg = load_config(cfg["study"]["feasibility_config"])
    parts = [run(cfg, fcfg, u) for u in cfg["universes"]]
    out = Path(cfg["study"]["results_dir"])
    for k in ("groups", "decay"):
        pd.DataFrame([r for pt in parts for r in pt[k]]).to_csv(out / f"niche_{k}.csv", index=False)
    g = pd.DataFrame([r for pt in parts for r in pt["groups"]])
    pd.set_option("display.width", 220)
    print(g.round(4).to_string(index=False))
    dcy = pd.DataFrame([r for pt in parts for r in pt["decay"]])
    print(dcy.pivot(index="day", columns="universe", values="excess").round(4).T.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
