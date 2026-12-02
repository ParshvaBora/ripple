"""Control tests for the order-swap filter (C1-C5, registered in docs/DECISIONS.md).

python -m ripple.research.controls sp500
"""

import sys

import numpy as np
import pandas as pd

from ripple.models import hawkes as hk
from ripple.research.graph_audit import FIRST_YEAR, OUT, Audit, consistency_flags

RANK = {"low": 0, "medium": 1, "high": 2}
CUTOFF = "2026-07-01"


def main(argv=None) -> int:
    u = (argv or sys.argv[1:])[0]
    A = Audit(u)
    m = consistency_flags(A)
    keep = m["relation_swapped"] != "unrelated"
    k = int((~keep).sum())

    def ll(g):
        W = hk.layer_matrices(g, A.firms, typed=True)
        return hk.walk_forward(A.N, A.valid, A.years, W, FIRST_YEAR)[0]

    rows = []

    def add(test, name, seed, r, n):
        rows.append({"test": test, "graph": name, "seed": seed, "edges": n, **r})
        print(rows[-1], flush=True)

    full, stable = ll(m), ll(m[keep])
    add("PVS", "full", 0, hk.gain_test(full, A.base), len(m))
    add("PVS", "swap-stable", 0, hk.gain_test(stable, A.base), int(keep.sum()))
    add("C1", "swap-stable minus full", 0, hk.gain_test(stable, full), int(keep.sum()))
    for s in range(10):
        r = np.random.default_rng(300 + s)
        g = m.iloc[np.sort(r.choice(len(m), len(m) - k, replace=False))]
        add("C2", "random drop", s, hk.gain_test(ll(g), A.base), len(g))
    for s in range(5):
        r = np.random.default_rng(400 + s)
        order = np.lexsort((r.random(len(m)), m["confidence"].map(RANK).to_numpy()))
        g = m.iloc[np.sort(order[k:])]
        add("C3", "lowest-confidence drop", s, hk.gain_test(ll(g), A.base), len(g))
    d = m[~keep]
    add("C4", "dropped links", 0, hk.gain_test(ll(d), A.base), len(d))
    for s in range(10):
        r = np.random.default_rng(500 + s)
        pick = [
            m[keep & (m["confidence"] == c)].sample(n, random_state=int(r.integers(1e9)))
            for c, n in d["confidence"].value_counts().items()
        ]
        g = pd.concat(pick)
        add("C4", "kept links, same confidence mix", s, hk.gain_test(ll(g), A.base), len(g))
    post = np.asarray(A.dates >= pd.Timestamp(CUTOFF))
    for name, x in (("full", full), ("swap-stable", stable)):
        for lab, mask in (("before cutoff", ~post), ("after cutoff", post)):
            a, b = x.copy(), A.base.copy()
            a[~mask], b[~mask] = np.nan, np.nan
            add("C5 " + lab, name, 0, hk.gain_test(a, b), 0)
    pd.DataFrame(rows).assign(universe=u).to_csv(OUT / f"controls_{u}.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
