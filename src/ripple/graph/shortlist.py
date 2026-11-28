"""Stage 1: candidate pairs from description embeddings + same-sector shortlist."""

import numpy as np
import pandas as pd


def embed(texts: list[str], model_name: str) -> np.ndarray:
    from sentence_transformers import SentenceTransformer  # heavy import, only when needed

    model = SentenceTransformer(model_name)
    return model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=True)


def candidate_pairs(
    firms: pd.DataFrame, emb: np.ndarray, k_emb: int, k_sector: int, same_firm_cos: float = 0.999
) -> pd.DataFrame:
    """Per firm: top-k_emb most similar firms overall + top-k_sector within its sector.

    Pairs are unordered and kept if either firm selects the other (symmetrised).
    `emb` rows must be L2-normalised and aligned with `firms`. Pairs with near-identical
    descriptions (cosine >= same_firm_cos, e.g. share classes GOOGL/GOOG) are the same
    company and are excluded.
    """
    sim = emb @ emb.T
    np.fill_diagonal(sim, -np.inf)
    sim[sim >= same_firm_cos] = -np.inf
    sectors = firms["sector"].to_numpy()
    picks: dict[tuple[int, int], set[str]] = {}
    for i in range(len(firms)):
        top = np.argsort(-sim[i])[:k_emb]
        same = np.flatnonzero(sectors == sectors[i])
        same = same[same != i]
        top_sec = same[np.argsort(-sim[i, same])[:k_sector]]
        for j, why in [(j, "embedding") for j in top] + [(j, "sector") for j in top_sec]:
            if not np.isfinite(sim[i, j]):  # self or same-firm pair
                continue
            picks.setdefault((min(i, j), max(i, j)), set()).add(why)
    rows = []
    t = firms["ticker"].to_numpy()
    for (i, j), why in picks.items():
        rows.append(
            {
                "ticker_a": t[i],
                "ticker_b": t[j],
                "cosine": float(sim[i, j]),
                "same_sector": bool(sectors[i] == sectors[j]),
                "source": "+".join(sorted(why)),
            }
        )
    return pd.DataFrame(rows).sort_values(["ticker_a", "ticker_b"]).reset_index(drop=True)
