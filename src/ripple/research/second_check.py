"""C6 and C7: a second, model-free check of link groups, and where the LLM contradicts itself."""

from math import erf, sqrt
from pathlib import Path

import pandas as pd
import yaml

from ripple.config import load_config
from ripple.research.graph_audit import OUT
from ripple.studies import graphs, power, volatility
from ripple.studies.direction import prepare


def main() -> None:
    with open("configs/prototype.yaml") as f:
        cfg = yaml.safe_load(f)
    fcfg = load_config(cfg["study"]["feasibility_config"])
    rows, desc, trans = [], [], []
    for u in ("sp500", "nifty200"):
        prep = prepare(cfg, fcfg, u)
        look = power.CarLookup(prep["mm"]["sar"].abs())
        raw = pd.read_csv(Path(cfg["graph"]["dir"]) / f"llm_graph_{u}.csv")
        m = raw[raw["relation"] != "unrelated"].merge(
            pd.read_csv(OUT / f"swap_labels_{u}.csv")[["ticker_a", "ticker_b", "relation_swapped"]],
            on=["ticker_a", "ticker_b"],
        )
        m["kept"] = m["relation_swapped"] != "unrelated"
        g = graphs.llm_graph(m, set(prep["have"]))
        g = g.merge(m[["ticker_a", "ticker_b", "kept"]], on=["ticker_a", "ticker_b"])
        p = volatility.vol_pairs(prep["ev"], g, look)

        def add(test, a, b, na, nb, u=u):
            d = volatility.mean_diff(a, b, "x_v5")
            x, y = volatility.mean_test(a, "x_v5"), volatility.mean_test(b, "x_v5")
            pv = 1 - 0.5 * (1 + erf(d["t"] / sqrt(2)))
            rows.append(
                {
                    "universe": u,
                    "test": test,
                    "a": na,
                    "b": nb,
                    "mean_a": x["mean_excess"],
                    "t_a": x["t"],
                    "mean_b": y["mean_excess"],
                    "t_b": y["t"],
                    **d,
                    "p_one_sided": pv,
                    "n_a": len(a),
                    "n_b": len(b),
                }
            )

        add("kept vs withdrawn", p[p["kept"]], p[~p["kept"]], "kept", "withdrawn")
        for c in ("medium", "high"):
            q = p[p["confidence"] == c]
            if (~q["kept"]).sum() > 50:
                add(
                    f"kept vs withdrawn, {c} only", q[q["kept"]], q[~q["kept"]], "kept", "withdrawn"
                )
        add(
            "high vs medium",
            p[p["confidence"] == "high"],
            p[p["confidence"] == "medium"],
            "high",
            "medium",
        )
        for col in ("confidence", "relation"):
            for v, q in m.groupby(col):
                desc.append(
                    {
                        "universe": u,
                        "by": col,
                        "value": v,
                        "links": len(q),
                        "withdrawn": 1 - q["kept"].mean(),
                        "same_type": (q["relation"] == q["relation_swapped"]).mean(),
                    }
                )
        for k, q in m.groupby(
            pd.qcut(m["cosine"], 4, labels=["q1", "q2", "q3", "q4"]), observed=True
        ):
            desc.append(
                {
                    "universe": u,
                    "by": "similarity",
                    "value": k,
                    "links": len(q),
                    "withdrawn": 1 - q["kept"].mean(),
                    "same_type": (q["relation"] == q["relation_swapped"]).mean(),
                }
            )
        t = pd.crosstab(m["relation"], m["relation_swapped"]).stack().rename("n").reset_index()
        trans.append(t.assign(universe=u))
    pd.DataFrame(rows).to_csv(OUT / "second_check.csv", index=False)
    pd.DataFrame(desc).to_csv(OUT / "swap_breakdown.csv", index=False)
    pd.concat(trans).to_csv(OUT / "swap_transitions.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string())
    print(pd.DataFrame(desc).round(3).to_string())


if __name__ == "__main__":
    main()
