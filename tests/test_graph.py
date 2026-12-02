"""Offline tests for the LLM-graph pipeline (no network, no model download, no API calls)."""

import json

import numpy as np
import pandas as pd
import pytest

from ripple.data import company_text as text
from ripple.graph import freeze, labeller, shortlist


def test_name_masking_hides_both_firms():
    va = text.name_variants("Apple Inc.", "Apple Inc.")
    s = "Apple Inc. designs iPhones. Apple's chips are made by partners. AAPL trades on Nasdaq."
    out = text.mask_names(s, va, "AAPL", "Firm A")
    assert "Apple" not in out and "AAPL" not in out
    assert out.startswith("Firm A designs")
    vb = text.name_variants("Tata Consultancy Services", "Tata Consultancy Services Limited")
    out = text.mask_names("Tata Consultancy Services Limited provides IT.", vb, "TCS.NS", "Firm B")
    assert out == "Firm B provides IT."


def test_candidate_pairs_are_symmetrised_and_include_sector_peers():
    firms = pd.DataFrame({"ticker": list("ABCDE"), "sector": ["x", "x", "y", "y", "x"]})
    emb = np.array([[1, 0], [0.9, 0.1], [0, 1], [0.1, 0.9], [-1, 0]], float)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    c = shortlist.candidate_pairs(firms, emb, k_emb=1, k_sector=1)
    pairs = set(zip(c["ticker_a"], c["ticker_b"], strict=True))
    assert ("A", "B") in pairs and ("C", "D") in pairs
    # E's best match overall is not in its sector, but the sector rule adds an x-sector peer
    assert any("E" in p and ("A" in p or "B" in p) for p in pairs)
    assert (c["ticker_a"] < c["ticker_b"]).all()  # unordered, no duplicates
    assert not c.duplicated(["ticker_a", "ticker_b"]).any()


def _texts():
    return pd.DataFrame(
        {
            "ticker": ["AAA", "BBB"],
            "name": ["Alpha Corp", "Beta Ltd"],
            "long_name": ["Alpha Corporation", "Beta Limited"],
            "description": [
                "Alpha Corporation makes chips sold to Beta.",
                "Beta Limited builds phones.",
            ],
        }
    )


def test_prompt_is_anonymised():
    pairs = pd.DataFrame({"ticker_a": ["AAA"], "ticker_b": ["BBB"]})
    (p,) = labeller.build_prompts(pairs, _texts(), 1000)
    assert "Alpha" not in p and "Beta" not in p
    assert "Firm A makes chips sold to Firm B." in p


def test_parse_label_validates_schema():
    ok = json.dumps(
        {
            "relation": "supply_chain",
            "direction": "A_to_B",
            "expected_sign": 1,
            "confidence": "high",
            "reason": "A supplies chips to B.",
        }
    )
    assert labeller.parse_label(ok)["direction"] == "A_to_B"
    with pytest.raises(ValueError):
        labeller.parse_label(json.dumps({"relation": "friends"}))


def test_cache_skips_done_pairs_and_ignores_old_prompt_versions(tmp_path, monkeypatch):
    pairs = pd.DataFrame({"ticker_a": ["AAA", "AAA"], "ticker_b": ["BBB", "CCC"]})
    texts = pd.concat(
        [
            _texts(),
            pd.DataFrame(
                {
                    "ticker": ["CCC"],
                    "name": ["Gamma"],
                    "long_name": [""],
                    "description": ["Gamma sells."],
                }
            ),
        ]
    )
    gcfg = {
        "max_description_chars": 500,
        "llm": {
            "provider": "anthropic",
            "model": "m",
            "use_batch": False,
            "price_input": 1.0,
            "price_output": 1.0,
            "max_tokens": 10,
            "max_usd": 1.0,
        },
    }
    v = labeller.prompt_version("m")
    cache = tmp_path / "labels.jsonl"
    labeller.append_cache(
        cache,
        [
            {
                "pair_id": "AAA|BBB",
                "prompt_version": v,
                "model": "m",
                "status": "ok",
                "relation": "supply_chain",
                "direction": "A_to_B",
                "expected_sign": 1,
                "confidence": "high",
                "reason": "r",
            },
            {"pair_id": "AAA|CCC", "prompt_version": "old", "model": "m", "status": "ok"},
        ],
    )
    calls = []

    def fake(prompts, llm):
        calls.append(len(prompts))
        return [
            {
                "status": "ok",
                "relation": "peer",
                "direction": "none",
                "expected_sign": 1,
                "confidence": "low",
                "reason": "r",
                "input_tokens": 10,
                "output_tokens": 5,
            }
            for _ in prompts
        ]

    monkeypatch.setattr(labeller, "label_anthropic_sync", fake)
    lab = labeller.label_pairs(pairs, texts, gcfg, cache)
    assert calls == [1]  # only AAA|CCC (old prompt version) is re-labelled
    assert set(lab["relation"]) == {"supply_chain", "peer"}


def test_freeze_lock_detects_changes(tmp_path):
    f = tmp_path / "llm_graph_x.csv"
    f.write_text("a,b\n1,2\n")
    freeze.write_lock(tmp_path, [f], {"prompt_version": "v"})
    assert freeze.verify_lock(tmp_path)["files"] == {"llm_graph_x.csv": freeze.sha256(f)}
    f.write_text("a,b\n1,3\n")
    with pytest.raises(RuntimeError, match="changed"):
        freeze.verify_lock(tmp_path)


def test_build_graph_keeps_every_candidate():
    cands = pd.DataFrame({"ticker_a": ["A", "A"], "ticker_b": ["B", "C"], "cosine": [0.9, 0.5]})
    labels = pd.DataFrame(
        {
            "pair_id": ["A|B", "A|C"],
            "status": ["ok", "ok"],
            "relation": ["competitor", "unrelated"],
            "direction": ["none"] * 2,
            "expected_sign": [-1, 0],
            "confidence": ["high", "low"],
            "reason": ["r", "r"],
            "model": ["m", "m"],
        }
    )
    g = freeze.build_graph(cands, labels)
    assert len(g) == 2 and g["relation"].notna().all()


def test_share_classes_of_the_same_firm_are_excluded():
    firms = pd.DataFrame({"ticker": ["GOOG", "GOOGL", "MSFT"], "sector": ["x", "x", "x"]})
    emb = np.array([[1, 0], [1, 0], [0.8, 0.6]], float)
    c = shortlist.candidate_pairs(firms, emb, k_emb=2, k_sector=2)
    assert ("GOOG", "GOOGL") not in set(zip(c["ticker_a"], c["ticker_b"], strict=True))


def test_budget_cap_refuses_before_any_call():
    llm = {"price_input": 1.0, "price_output": 1.0, "max_tokens": 1000, "max_usd": 0.01}
    with pytest.raises(RuntimeError, match="exceeds max_usd"):
        labeller.check_budget(["x" * 3000] * 20, llm, batch=True)
    assert labeller.check_budget(["x"], {**llm, "max_usd": 1.0}, batch=True) < 1.0
