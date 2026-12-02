"""Predictive-validity audit of an LLM-built relation graph (pre-registered in DECISIONS.md).

PVS(G) = walk-forward log-likelihood gain per firm-day of the typed graph Hawkes model with
graph G over the same model without a graph. No labels are used: the "ground truth" is
whether the graph helps predict which firms make big moves in years it was not fitted on.

    python -m ripple.research.graph_audit sensitivity --market sp500   # E1 + E2
    python -m ripple.research.graph_audit confidence --market sp500    # E3
    python -m ripple.research.graph_audit consistency --market sp500   # E4 (needs swap labels)
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ripple.config import load_config
from ripple.graph import freeze
from ripple.models import hawkes as hk

OUT = Path("results/research")
FIRST_YEAR = 2019


class Audit:
    """Holds one market's events and the no-graph baseline, so each graph costs one fit."""

    def __init__(self, u: str):
        from ripple.studies.direction import prepare

        with open("configs/prototype.yaml") as f:
            cfg = yaml.safe_load(f)
        freeze.verify_lock(Path(cfg["graph"]["dir"]))  # audit only the frozen graph
        fcfg = load_config(cfg["study"]["feasibility_config"])
        prep = prepare(cfg, fcfg, u)
        sar = prep["mm"]["sar"]
        sar = sar[sar.index >= sar.dropna(how="all").index[0]]
        self.u, self.firms = u, list(sar.columns)
        self.N, self.valid = hk.events(sar)
        self.dates = sar.index
        self.years = sar.index.year.to_numpy()
        g = pd.read_csv(Path(cfg["graph"]["dir"]) / f"llm_graph_{u}.csv")
        self.graph = g[
            (g["relation"] != "unrelated")
            & g["ticker_a"].isin(self.firms)
            & g["ticker_b"].isin(self.firms)
        ].reset_index(drop=True)
        self.base, _, _ = hk.walk_forward(self.N, self.valid, self.years, {}, FIRST_YEAR)

    def pvs(self, g: pd.DataFrame) -> dict:
        t0 = time.time()
        W = hk.layer_matrices(g, self.firms, typed=True)
        ll, _, _ = hk.walk_forward(self.N, self.valid, self.years, W, FIRST_YEAR)
        r = hk.gain_test(ll, self.base)
        return {
            "pvs": r["gain_per_firm_day"],
            "t": r["t"],
            "edges": len(g),
            "secs": time.time() - t0,
        }


def rewire(g: pd.DataFrame, p: float, rng) -> pd.DataFrame:
    """Degree-preserving double-edge swaps on a fraction p of each relation's edges."""
    g = g.copy()
    for _, idx in g.groupby("relation").groups.items():
        idx = rng.permutation(np.asarray(idx))
        k = int(round(p * len(idx))) // 2 * 2
        for i, j in zip(idx[:k:2], idx[1:k:2], strict=True):
            a, b = g.at[i, "ticker_a"], g.at[i, "ticker_b"]
            c, d = g.at[j, "ticker_a"], g.at[j, "ticker_b"]
            if len({a, b, c, d}) == 4:  # no self-loops
                g.at[i, "ticker_b"], g.at[j, "ticker_b"] = d, b
    return g


def scramble_types(g: pd.DataFrame, rng) -> pd.DataFrame:
    g = g.copy()
    g["relation"] = rng.permutation(g["relation"].to_numpy())
    return g


def size_matched(a: pd.DataFrame, b: pd.DataFrame, rng) -> tuple[pd.DataFrame, pd.DataFrame]:
    n = min(len(a), len(b))
    pick = lambda x: x.iloc[rng.choice(len(x), n, replace=False)]  # noqa: E731
    return pick(a), pick(b)


def sensitivity(A: Audit, seeds=(0, 1)) -> pd.DataFrame:
    rows = [{"test": "E1", "p": 0.0, "seed": 0} | A.pvs(A.graph)]
    print(rows[-1], flush=True)
    for p in (0.25, 0.5, 0.75, 1.0):
        for s in seeds:
            rows.append(
                {"test": "E1", "p": p, "seed": s}
                | A.pvs(rewire(A.graph, p, np.random.default_rng(s)))
            )
            print(rows[-1], flush=True)
    for s in seeds:
        rows.append(
            {"test": "E2 types scrambled", "p": np.nan, "seed": s}
            | A.pvs(scramble_types(A.graph, np.random.default_rng(100 + s)))
        )
        print(rows[-1], flush=True)
    return pd.DataFrame(rows).assign(universe=A.u)


def compare(A: Audit, a: pd.DataFrame, b: pd.DataFrame, names, test, draws=3) -> pd.DataFrame:
    rows = []
    for s in range(draws):
        x, y = size_matched(a, b, np.random.default_rng(200 + s))
        for name, g in zip(names, (x, y), strict=True):
            rows.append({"test": test, "subset": name, "seed": s} | A.pvs(g))
            print(rows[-1], flush=True)
    return pd.DataFrame(rows).assign(universe=A.u)


def confidence(A: Audit) -> pd.DataFrame:
    g = A.graph
    return compare(
        A,
        g[g["confidence"] == "high"],
        g[g["confidence"] == "medium"],
        ("high", "medium"),
        "E3 verbal confidence",
    )


def consistency_flags(A: Audit) -> pd.DataFrame:
    sw = pd.read_csv(OUT / f"swap_labels_{A.u}.csv")
    m = A.graph.merge(
        sw[["ticker_a", "ticker_b", "relation_swapped"]], on=["ticker_a", "ticker_b"], how="left"
    )
    m["consistent"] = m["relation"] == m["relation_swapped"]
    return m


def consistency(A: Audit) -> pd.DataFrame:
    m = consistency_flags(A)
    res = compare(
        A,
        m[m["consistent"]],
        m[~m["consistent"]],
        ("consistent", "inconsistent"),
        "E4 order-swap consistency",
    )
    full = {"test": "E4 refined graph", "subset": "full graph", "seed": 0} | A.pvs(A.graph)
    ref = {"test": "E4 refined graph", "subset": "consistent only", "seed": 0} | A.pvs(
        m[m["consistent"]]
    )
    extra = pd.DataFrame([full, ref]).assign(universe=A.u, share_consistent=m["consistent"].mean())
    return pd.concat([res, extra], ignore_index=True)


def existence(A: Audit) -> pd.DataFrame:
    """E4b (exploratory): links the LLM calls `unrelated` when the order is swapped vs the
    rest, size-matched."""
    m = consistency_flags(A)
    m["exists"] = m["relation_swapped"] != "unrelated"
    r = compare(
        A,
        m[m["exists"]],
        m[~m["exists"]],
        ("link kept on swap", "link dropped on swap"),
        "E4b existence consistency (exploratory)",
    )
    return r.assign(share=m["exists"].mean())


def refined(A: Audit) -> pd.DataFrame:
    """E5: the text-only swap-stable graph (what the product uses) vs the full graph."""
    from ripple.graph.refine import swap_stable

    keep = swap_stable(A.graph, OUT.parent.parent / "graph", A.u)
    keep = keep[keep["relation"] != "unrelated"]
    rows = [
        {"test": "E5 refined graph", "graph": n} | A.pvs(g)
        for n, g in (("full graph", A.graph), ("swap-stable graph", keep))
    ]
    return pd.DataFrame(rows).assign(universe=A.u)


def swap_labels(u: str) -> pd.DataFrame:
    """E4: relabel every linked pair with Firm A and Firm B swapped (same model, prompt and
    schema, separate cache). Needs ANTHROPIC_API_KEY; stays under the config's spend cap."""
    from ripple.graph import labeller

    with open("configs/prototype.yaml") as f:
        g = yaml.safe_load(f)["graph"]
    gdir = Path(g["dir"])
    lg = pd.read_csv(gdir / f"llm_graph_{u}.csv")
    lg = lg[lg["relation"] != "unrelated"]
    swapped = lg.rename(columns={"ticker_a": "ticker_b", "ticker_b": "ticker_a"})[
        ["ticker_a", "ticker_b"]
    ]
    texts = pd.read_csv(gdir / f"company_text_{u}.csv").fillna("")
    lab = labeller.label_pairs(swapped, texts, g, OUT / f"swap_labels_{u}.jsonl")
    lab[["ticker_b", "ticker_a"]] = lab["pair_id"].str.split(
        "|", expand=True
    )  # back to original order
    out = lab.rename(columns={"relation": "relation_swapped"})[
        ["ticker_a", "ticker_b", "relation_swapped", "status"]
    ]
    out.to_csv(OUT / f"swap_labels_{u}.csv", index=False)
    print(f"{u}: {len(out)} swapped labels, {(out['status'] == 'ok').mean():.1%} ok")
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument(
        "step",
        choices=["sensitivity", "confidence", "consistency", "existence", "refined", "swap-labels"],
    )
    p.add_argument("--market", default="sp500", choices=["sp500", "nifty200"])
    a = p.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.step == "swap-labels":
        swap_labels(a.market)
        return 0
    A = Audit(a.market)
    steps = {
        "sensitivity": sensitivity,
        "confidence": confidence,
        "consistency": consistency,
        "existence": existence,
        "refined": refined,
    }
    df = steps[a.step](A)
    df.to_csv(OUT / f"{a.step}_{a.market}.csv", index=False)
    print(df.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
