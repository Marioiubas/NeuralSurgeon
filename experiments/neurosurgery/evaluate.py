"""Held-out evaluation for the order-extraction task: greedy generation, then
JSON validity, exact match and field-level accuracy.

    python evaluate.py MODEL SPLIT.jsonl OUT.json [--adapter DIR] [--revision REV] [--limit N] [--batch 8]

Metrics (all in [0, 1], over the rows evaluated):
  json_valid     the reply parses as a JSON object
  schema_valid   it has exactly the four keys with the right types
  exact_match    the parsed object equals the reference (item order ignored)
  customer, shipping, city   per-field accuracy
  items_exact    the item multiset (product, qty) matches exactly
  item_f1        F1 over (product, qty) pairs, averaged over rows
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

from neuralsurgeon.store import json_safe

FIELDS = ("customer", "items", "shipping", "city")


def parse(text: str) -> dict | None:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{") :]
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
    except (json.JSONDecodeError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


def _items(obj: Any) -> list[tuple[str, int]] | None:
    if not isinstance(obj, list):
        return None
    out = []
    for it in obj:
        if not isinstance(it, dict) or not isinstance(it.get("product"), str) or type(it.get("qty")) is not int:
            return None
        out.append((it["product"].strip().lower(), it["qty"]))
    return sorted(out)


def score(pred: dict | None, ref: dict) -> dict[str, float]:
    keys = ("json_valid", "schema_valid", "exact_match", "customer", "shipping", "city", "items_exact", "item_f1")
    s = dict.fromkeys(keys, 0.0)
    if pred is None:
        return s
    s["json_valid"] = 1.0
    pi, ri = _items(pred.get("items")), _items(ref["items"])
    s["schema_valid"] = float(
        set(pred) == set(FIELDS)
        and isinstance(pred.get("customer"), str)
        and pred.get("shipping") in ("standard", "express", "pickup")
        and (pred.get("city") is None or isinstance(pred.get("city"), str))
        and pi is not None
    )
    s["customer"] = float(isinstance(pred.get("customer"), str) and pred["customer"].strip() == ref["customer"])
    s["shipping"] = float(pred.get("shipping") == ref["shipping"])
    pc = pred.get("city")
    s["city"] = float("city" in pred and (pc.strip() if isinstance(pc, str) else pc) == ref["city"])
    if pi is not None:
        s["items_exact"] = float(pi == ri)
        tp = sum(min(pi.count(x), ri.count(x)) for x in set(pi))
        prec = tp / len(pi) if pi else 0.0
        rec = tp / len(ri) if ri else 0.0
        s["item_f1"] = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    s["exact_match"] = float(s["customer"] and s["shipping"] and s["city"] and s["items_exact"] and s["schema_valid"])
    return s


def load(model_id: str, adapter: str | None = None, revision: str | None = None, device: str | None = None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if dev in ("mps", "cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=dtype, use_safetensors=True, trust_remote_code=False
    )
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    return model.to(dev).eval(), tok, dev


def generate(model, tok, dev, rows: list[dict], batch: int = 8, max_new_tokens: int = 96) -> list[str]:
    import torch

    outs: list[str] = []
    for i in range(0, len(rows), batch):
        prompts = [
            tok.apply_chat_template(r["messages"][:-1], add_generation_prompt=True, tokenize=False)
            for r in rows[i : i + batch]
        ]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
    return outs


def evaluate(model, tok, dev, rows: list[dict], batch: int = 8) -> dict:
    t0 = time.perf_counter()
    texts = generate(model, tok, dev, rows, batch)
    per = [score(parse(t), r["answer"]) for t, r in zip(texts, rows)]
    keys = per[0].keys() if per else []
    metrics = {k: sum(p[k] for p in per) / len(per) for k in keys}
    # 95% Wilson interval for exact match, so small-sample differences aren't over-read
    n, p = len(per), metrics.get("exact_match", 0.0)
    z = 1.96
    if n:
        c = (p + z * z / (2 * n)) / (1 + z * z / n)
        h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        metrics["exact_match_ci95"] = [max(0.0, c - h), min(1.0, c + h)]
    return {
        "n": n,
        "metrics": metrics,
        "seconds": time.perf_counter() - t0,
        "samples": [{"output": t, "reference": r["answer"], **s} for t, r, s in zip(texts[:200], rows, per)],
    }


def read_rows(path: str, limit: int | None = None) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[:limit] if limit else rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("split")
    ap.add_argument("out")
    ap.add_argument("--adapter")
    ap.add_argument("--revision")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device")
    a = ap.parse_args()
    model, tok, dev = load(a.model, a.adapter, a.revision, a.device)
    res = evaluate(model, tok, dev, read_rows(a.split, a.limit), a.batch)
    res.update(model=a.model, revision=a.revision, adapter=a.adapter, split=a.split, device=str(dev))
    Path(a.out).write_text(json.dumps(json_safe(res), indent=1, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "samples"}, indent=1))


if __name__ == "__main__":
    main()
