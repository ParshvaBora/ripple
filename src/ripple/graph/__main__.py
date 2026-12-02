"""`python -m ripple.graph <step>`: text -> shortlist -> label -> freeze (and verify).

All outputs go to the committed `graph/` folder. The graph is built from company text
only and frozen (hashed) before any return analysis.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ripple.data import company_text as text
from ripple.graph import freeze, labeller, shortlist


def load(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Build the Ripple LLM graph")
    p.add_argument("step", choices=["text", "shortlist", "label", "freeze", "verify"])
    p.add_argument("--config", default="configs/prototype.yaml")
    p.add_argument("--universe", default=None, help="one universe (default: all)")
    p.add_argument("--limit", type=int, default=None, help="label at most N pairs (trial)")
    p.add_argument("--sync", action="store_true", help="label with direct calls, not a batch")
    a = p.parse_args(argv)
    cfg = load(a.config)
    g = cfg["graph"]
    gdir = Path(g["dir"])
    gdir.mkdir(exist_ok=True)

    if a.step == "verify":
        lock = freeze.verify_lock(gdir)
        print(f"graph OK: {len(lock['files'])} files match {freeze.LOCK} ({lock['created']})")
        return 0

    universes = [a.universe] if a.universe else cfg["universes"]
    frozen = []
    for u in universes:
        print(f"[{u}] {a.step}")
        tpath, cpath = gdir / f"company_text_{u}.csv", gdir / f"candidates_{u}.csv"
        lpath = gdir / f"labels_{u}.jsonl"
        if a.step == "text":
            df = text.fetch_descriptions(text.universe_tickers(cfg, u), tpath)
            print(f"  {(df['description'] != '').sum()}/{len(df)} firms have a description")
        elif a.step == "shortlist":
            firms = pd.read_csv(tpath).fillna({"description": ""})
            firms = firms[firms["description"] != ""].reset_index(drop=True)
            emb = shortlist.embed(
                firms["description"].str[: g["max_description_chars"]].tolist(),
                g["embedding_model"],
            )
            np.save(gdir / f"embeddings_{u}.npy", emb)
            cands = shortlist.candidate_pairs(firms, emb, g["top_k_embedding"], g["top_k_sector"])
            cands.to_csv(cpath, index=False)
            print(
                f"  {len(cands)} candidate pairs for {len(firms)} firms "
                f"({2 * len(cands) / len(firms):.1f} per firm)"
            )
        elif a.step == "label":
            labeller.label_pairs(
                pd.read_csv(cpath),
                pd.read_csv(tpath).fillna(""),
                g,
                lpath,
                limit=a.limit,
                sync=a.sync,
            )
        elif a.step == "freeze":
            cands = pd.read_csv(cpath)
            llm = g["llm"]
            model = llm["model"] if llm["provider"] == "anthropic" else llm["ollama_model"]
            lab = pd.DataFrame(labeller.load_cache(lpath, labeller.prompt_version(model)).values())
            graph = freeze.build_graph(cands, lab)
            missing = graph["relation"].isna().sum()
            if missing:
                raise SystemExit(f"  {missing} pairs have no valid label: run `label` first")
            out = gdir / f"llm_graph_{u}.csv"
            graph.to_csv(out, index=False)
            print(graph["relation"].value_counts().to_string())
            frozen += [tpath, cpath, lpath, out]
    if a.step == "freeze":
        path = freeze.write_lock(
            gdir,
            frozen,
            {
                "config": cfg["graph"],
                "prompt_version": labeller.prompt_version(cfg["graph"]["llm"]["model"]),
            },
        )
        print(f"wrote {path}; commit graph/ before any return analysis")
    return 0


if __name__ == "__main__":
    sys.exit(main())
