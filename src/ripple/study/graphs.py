"""Edge lists for the LLM graph and the baselines it is compared with.

Every graph is an undirected edge table (ticker_a, ticker_b, mult, ...), where `mult` is
the predicted sign of the linked firm's response relative to the source shock:
+1 = moves the same way, -1 = the opposite way (sign rule A, docs/DECISIONS.md).
Baselines predict +1 for every edge. Same-firm share-class pairs are dropped everywhere.
"""

import numpy as np
import pandas as pd


def _undirected(a, b) -> pd.DataFrame:
    a, b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
    lo = a < b
    return pd.DataFrame({"ticker_a": np.where(lo, a, b), "ticker_b": np.where(lo, b, a)})


def drop_pairs(edges: pd.DataFrame, bad: set[tuple[str, str]]) -> pd.DataFrame:
    key = list(zip(edges["ticker_a"], edges["ticker_b"], strict=True))
    return edges[[k not in bad for k in key]].reset_index(drop=True)


def llm_graph(g: pd.DataFrame, nodes: set[str]) -> pd.DataFrame:
    """Linked pairs (relation != unrelated). Rule A: -1 only where the LLM said -1."""
    e = g[(g["relation"] != "unrelated") & g["ticker_a"].isin(nodes) & g["ticker_b"].isin(nodes)]
    e = e[["ticker_a", "ticker_b", "relation", "confidence", "expected_sign"]].copy()
    e["mult"] = np.where(e["expected_sign"] == -1, -1, 1)
    return e.reset_index(drop=True)


def rejected_graph(g: pd.DataFrame, nodes: set[str]) -> pd.DataFrame:
    """Candidates the LLM labelled `unrelated`: same shortlist, LLM said no link."""
    e = g[(g["relation"] == "unrelated") & g["ticker_a"].isin(nodes) & g["ticker_b"].isin(nodes)]
    return e[["ticker_a", "ticker_b"]].assign(mult=1).reset_index(drop=True)


def industry_graph(group_of: pd.Series) -> pd.DataFrame:
    """Phase 1 PROXY graph: all pairs sharing an industry label."""
    df = pd.DataFrame({"t": group_of.index, "g": group_of.to_numpy()})
    m = df.merge(df, on="g")
    m = m[m["t_x"] < m["t_y"]]
    return _undirected(m["t_x"], m["t_y"]).assign(mult=1).reset_index(drop=True)


def top_n_pairs(score: np.ndarray, tickers: np.ndarray, n: int) -> pd.DataFrame:
    """The n highest-scoring unordered pairs of a symmetric score matrix (NaN ignored)."""
    iu = np.triu_indices(len(tickers), k=1)
    s = score[iu]
    ok = np.flatnonzero(np.isfinite(s))
    top = ok[np.argsort(-s[ok], kind="stable")[:n]]
    e = _undirected(tickers[iu[0][top]], tickers[iu[1][top]])
    return e.assign(score=s[top], mult=1)


def embedding_graph(emb: np.ndarray, tickers: np.ndarray, n: int, same_firm_cos=0.999):
    """Top-n description-similarity pairs (no LLM), matched in edge count to the LLM graph."""
    sim = emb @ emb.T
    sim[sim >= same_firm_cos] = np.nan
    return top_n_pairs(sim, tickers, n)


def comove_graph(ar: pd.DataFrame, years: list[int], n: int, min_obs: int) -> pd.DataFrame:
    """For each year Y: top-n pairs by abnormal-return correlation in year Y-1 only
    (no look-ahead). Returns edges with a `year` column (the year they apply to)."""
    tickers = ar.columns.to_numpy()
    out = []
    for y in years:
        prev = ar[ar.index.year == y - 1]
        c = prev.corr(min_periods=min_obs).to_numpy()
        out.append(top_n_pairs(c, tickers, n).assign(year=y))
    return pd.concat(out, ignore_index=True)


def shuffle_nodes(edges: pd.DataFrame, nodes: np.ndarray, rng) -> pd.DataFrame:
    """Placebo: relabel nodes by a random permutation (keeps degrees and structure)."""
    perm = pd.Series(rng.permutation(nodes), index=nodes)
    a, b = perm[edges["ticker_a"]].to_numpy(), perm[edges["ticker_b"]].to_numpy()
    return _undirected(a, b).assign(mult=edges["mult"].to_numpy())


def directed(edges: pd.DataFrame) -> pd.DataFrame:
    """Each undirected edge in both directions: src (shocked firm) -> peer (responder)."""
    keep = [c for c in edges.columns if c not in ("ticker_a", "ticker_b")]
    fwd = edges.rename(columns={"ticker_a": "src", "ticker_b": "peer"})
    bwd = edges.rename(columns={"ticker_b": "src", "ticker_a": "peer"})
    return pd.concat([fwd, bwd], ignore_index=True)[["src", "peer", *keep]]


def stats(name: str, edges: pd.DataFrame, n_nodes: int) -> dict:
    if "year" in edges:
        per_year = edges.groupby("year").size()
        n_edges = int(per_year.mean())
    else:
        n_edges = len(edges)
    return {
        "graph": name,
        "n_edges": n_edges,
        "mean_degree": round(2 * n_edges / n_nodes, 2),
        "share_negative": round(float((edges["mult"] < 0).mean()), 4),
    }
