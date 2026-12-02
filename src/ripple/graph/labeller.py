"""Stage 2: LLM labels each candidate pair (structured JSON, cached, anonymised firms).

Label set follows arXiv 2604.19476 (competitor, supply_chain, complementary, substitute,
peer, unrelated). We add direction, expected sign, confidence and a one-line reason, as
the project spec requires. Providers: Anthropic (sync or Message Batches) or local Ollama.
"""

import hashlib
import json
import time
from pathlib import Path

import pandas as pd
import requests

from ripple.data.company_text import mask_names, name_variants

LABELS = ["competitor", "supply_chain", "complementary", "substitute", "peer", "unrelated"]

SCHEMA = {
    "type": "object",
    "properties": {
        "relation": {"type": "string", "enum": LABELS},
        "direction": {"type": "string", "enum": ["A_to_B", "B_to_A", "both", "none"]},
        "expected_sign": {"type": "integer", "enum": [-1, 0, 1]},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
        "reason": {"type": "string"},
    },
    "required": ["relation", "direction", "expected_sign", "confidence", "reason"],
    "additionalProperties": False,
}

SYSTEM = """You are an industry analyst. You will read short business descriptions of two \
anonymised public companies, "Firm A" and "Firm B", and classify the economic relationship \
between them. Base your answer only on the descriptions provided. Do not use any knowledge \
of stock prices, past returns, or specific market events.

Choose exactly one relation:
- competitor: they sell rival products or services to the same customers, so one firm's \
gain tends to be the other's loss.
- supply_chain: one firm is a meaningful supplier to, or customer of, the other.
- complementary: their products are used together, so demand for one raises demand for the \
other, without a direct supplier relationship.
- substitute: products from different industries that customers can switch between.
- peer: same industry and exposed to the same demand or cost drivers, but not directly \
competing for the same customers.
- unrelated: no meaningful economic link.

direction: for supply_chain, "A_to_B" means Firm A supplies Firm B, and "B_to_A" the \
reverse. Use "both" if the link runs both ways, and "none" for any other relation.
expected_sign: if one firm had large, unexpected, firm-specific news, would the other \
firm's stock most likely move the same way (1) or the opposite way (-1)? Answer 0 if it is \
unclear, or if the answer differs depending on which firm has the news.
confidence: how clearly the descriptions support your answer.
reason: one sentence of at most 25 words."""

TEMPLATE = "Firm A:\n{a}\n\nFirm B:\n{b}"


def prompt_version(model: str) -> str:
    blob = json.dumps([SYSTEM, TEMPLATE, SCHEMA, model], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def build_prompts(pairs: pd.DataFrame, texts: pd.DataFrame, max_chars: int) -> list[str]:
    t = texts.set_index("ticker")
    out = []
    for a, b in pairs[["ticker_a", "ticker_b"]].itertuples(index=False):
        va = name_variants(t.at[a, "name"], t.at[a, "long_name"])
        vb = name_variants(t.at[b, "name"], t.at[b, "long_name"])
        da, db = (str(t.at[x, "description"])[:max_chars] for x in (a, b))
        for v, tick, lab in ((va, a, "Firm A"), (vb, b, "Firm B")):
            da, db = mask_names(da, v, tick, lab), mask_names(db, v, tick, lab)
        out.append(TEMPLATE.format(a=da, b=db))
    return out


def parse_label(text: str) -> dict:
    d = json.loads(text)
    missing = [k for k in SCHEMA["required"] if k not in d]
    if missing or d["relation"] not in LABELS:
        raise ValueError(f"invalid label: {d}")
    return {k: d[k] for k in SCHEMA["required"]}


# ---------- cache ----------
def load_cache(path: Path, version: str) -> dict:
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {r["pair_id"]: r for r in rows if r["prompt_version"] == version}


def append_cache(path: Path, rows: list[dict]) -> None:
    with path.open("a") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")


def pair_id(a: str, b: str) -> str:
    return f"{a}|{b}"


# ---------- providers ----------
def _anthropic_params(llm: dict, prompt: str) -> dict:
    extra = {"thinking": {"type": llm["thinking"]}} if llm.get("thinking") else {}
    return {
        **extra,
        "model": llm["model"],
        "max_tokens": llm["max_tokens"],
        "system": SYSTEM,
        "messages": [{"role": "user", "content": prompt}],
        "output_config": {
            "effort": llm["effort"],
            "format": {"type": "json_schema", "schema": SCHEMA},
        },
    }


def _from_message(msg) -> dict:
    usage = {"input_tokens": msg.usage.input_tokens, "output_tokens": msg.usage.output_tokens}
    if msg.stop_reason == "refusal":
        return {"status": "refused", **usage}
    text = next((b.text for b in msg.content if b.type == "text"), "")
    try:
        return {"status": "ok", **parse_label(text), **usage}
    except (ValueError, json.JSONDecodeError):
        return {"status": "invalid", "raw": text[:500], **usage}


def label_anthropic_sync(prompts: list[str], llm: dict) -> list[dict]:
    import anthropic

    client = anthropic.Anthropic()
    out = []
    for p in prompts:
        out.append(_from_message(client.messages.create(**_anthropic_params(llm, p))))
        if cost_usd(out, llm, batch=False) > llm["max_usd"]:
            print(f"  STOPPED: spend passed max_usd=${llm['max_usd']:.2f} after {len(out)} pairs")
            break
    return out


def estimate_usd(prompts: list[str], llm: dict, batch: bool) -> float:
    """Upper-bound cost guess before any call: ~3 chars/token (conservative for English),
    plus max_tokens of output per request (the most a request can bill)."""
    tin = sum(len(SYSTEM) + len(p) for p in prompts) / 3
    tout = len(prompts) * llm["max_tokens"]
    c = (tin * llm["price_input"] + tout * llm["price_output"]) / 1e6
    return c * (0.5 if batch else 1.0)


def check_budget(prompts: list[str], llm: dict, batch: bool) -> float:
    est = estimate_usd(prompts, llm, batch)
    if est > llm["max_usd"]:
        raise RuntimeError(
            f"estimated worst-case cost ${est:.2f} exceeds max_usd=${llm['max_usd']:.2f}; "
            "raise max_usd in configs/prototype.yaml or use --limit"
        )
    return est


def label_anthropic_batch(prompts: list[str], llm: dict, state: Path, poll_s: int = 60):
    """Submit (or resume) one Message Batch; returns results aligned with `prompts`."""
    import anthropic
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    client = anthropic.Anthropic()
    if state.exists():
        batch_id = json.loads(state.read_text())["batch_id"]
        print(f"  resuming batch {batch_id}")
    else:
        reqs = [
            Request(
                custom_id=f"p{i}",
                params=MessageCreateParamsNonStreaming(**_anthropic_params(llm, p)),
            )
            for i, p in enumerate(prompts)
        ]
        batch_id = client.messages.batches.create(requests=reqs).id
        state.write_text(json.dumps({"batch_id": batch_id, "n": len(prompts)}))
        print(f"  submitted batch {batch_id} ({len(prompts)} requests)")
    while (b := client.messages.batches.retrieve(batch_id)).processing_status != "ended":
        print(f"  batch {b.processing_status}: {b.request_counts.processing} processing")
        time.sleep(poll_s)
    out: list[dict] = [{"status": "missing"}] * len(prompts)
    for r in client.messages.batches.results(batch_id):
        i = int(r.custom_id[1:])
        if r.result.type == "succeeded":
            out[i] = _from_message(r.result.message)
        else:
            out[i] = {"status": r.result.type}
    state.unlink()
    return out


def label_ollama(prompts: list[str], llm: dict) -> list[dict]:
    out = []
    for p in prompts:
        r = requests.post(
            f"{llm['ollama_url']}/api/chat",
            json={
                "model": llm["ollama_model"],
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}],
                "format": SCHEMA,
                "stream": False,
                "think": False,  # Qwen3: no reasoning trace; answer is the JSON only
                "options": {"temperature": 0},
            },
            timeout=300,
        )
        r.raise_for_status()
        text = r.json()["message"]["content"]
        try:
            out.append({"status": "ok", **parse_label(text)})
        except (ValueError, json.JSONDecodeError):
            out.append({"status": "invalid", "raw": text[:500]})
    return out


def cost_usd(rows: list[dict], llm: dict, batch: bool) -> float:
    tin = sum(r.get("input_tokens", 0) for r in rows)
    tout = sum(r.get("output_tokens", 0) for r in rows)
    c = (tin * llm["price_input"] + tout * llm["price_output"]) / 1e6
    return c * (0.5 if batch else 1.0)


def label_pairs(pairs, texts, gcfg, cache_path: Path, limit=None, sync=False) -> pd.DataFrame:
    """Label every uncached pair (or the first `limit`), append to the cache, return all."""
    llm = gcfg["llm"]
    model = llm["model"] if llm["provider"] == "anthropic" else llm["ollama_model"]
    version = prompt_version(model)
    cache = load_cache(cache_path, version)
    ids = [pair_id(a, b) for a, b in pairs[["ticker_a", "ticker_b"]].itertuples(index=False)]
    todo = [i for i, pid in enumerate(ids) if pid not in cache or cache[pid]["status"] != "ok"]
    n_done = len(ids) - len(todo)
    if limit is not None:
        todo = todo[:limit]
    print(f"  {n_done} cached, {len(todo)} to label with {llm['provider']}:{model}")
    if todo:
        prompts = build_prompts(pairs.iloc[todo], texts, gcfg["max_description_chars"])
        batch = llm["provider"] == "anthropic" and llm["use_batch"] and not sync
        if llm["provider"] == "anthropic":
            est = check_budget(prompts, llm, batch)
            print(f"  worst-case cost ${est:.2f} (cap ${llm['max_usd']:.2f})")
        if llm["provider"] == "ollama":
            res = label_ollama(prompts, llm)
        elif batch:
            res = label_anthropic_batch(prompts, llm, cache_path.with_suffix(".batch.json"))
        else:
            res = label_anthropic_sync(prompts, llm)
        rows = [
            {"pair_id": ids[i], "prompt_version": version, "model": model, **r}
            for i, r in zip(todo, res, strict=True)
        ]
        append_cache(cache_path, rows)
        n_ok = sum(r["status"] == "ok" for r in rows)
        print(f"  labelled {n_ok}/{len(rows)} ok; cost ≈ ${cost_usd(rows, llm, batch):.2f}")
        for r in rows:
            cache[r["pair_id"]] = r
    lab = pd.DataFrame([cache[p] for p in ids if p in cache])
    return lab
