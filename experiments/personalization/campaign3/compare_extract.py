"""Campaign III, WS5: structured extraction of support e-mails into JSON.

    python compare_extract.py DATA_DIR OUT.json [--threads 2] [--smoke]

Arms (protocol WS5): schema (zero-shot), catalog_prompt (all 24 SKUs in the prompt),
retrieval (top-3 catalog rows by BM25), lora (96 training e-mails, no catalog),
lora+retrieval (trained and tested with the retrieved rows). Scored with
evaluation.json_fields: every field must match exactly.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from compare_facts import BM25  # noqa: E402
from evaluation import json_fields, mcnemar, rate, wilson  # noqa: E402

from neuralsurgeon.store import json_safe  # noqa: E402

SYSTEM = (
    "You extract support requests for Northwind into JSON. Reply with only one JSON object with the keys "
    '"order" (string, like NW-12345), "sku" (string, like NWS-1234), "quantity" (integer) and '
    '"action" (one of "return", "exchange", "reorder").'
)
MAX_NEW = 48


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--revision", default="7ae557604adf67be50417f59c2c2f167def9a775")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from neuralsurgeon.tune.memcheck import check_load

    t_start = time.time()
    mem = check_load(a.model, revision=a.revision, dtype=torch.float32, device="cpu")
    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    model = AutoModelForCausalLM.from_pretrained(a.model, revision=a.revision, dtype=torch.float32).eval()
    d = json.loads((a.data / "extract.json").read_text())
    catalog, train, test = d["catalog"], d["train"], d["test"]
    actions = sorted({r["expected"]["action"] for r in train})
    if a.smoke:
        train, test = train[:16], test[:4]
    rows_txt = [f"{c['product']}: {c['sku']}" for c in catalog]
    bm = BM25(rows_txt)
    log = {
        "model": a.model,
        "revision": a.revision,
        "memcheck": mem,
        "n_test": len(test),
        "actions": actions,
        "protocol": "docs/research/CAMPAIGN_III_PROTOCOL.md#ws5",
        "arms": {},
    }

    def dump():
        a.out.write_text(json.dumps(json_safe(log), indent=1, allow_nan=False) + "\n")

    def ctx(kind, email):
        if kind == "catalog":
            return "Catalog:\n" + "\n".join(rows_txt) + "\n\n"
        if kind == "retrieval":
            return "Catalog rows:\n" + "\n".join(bm.top(email, 3)) + "\n\n"
        return ""

    def messages(kind, email):
        return [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": ctx(kind, email) + "E-mail: " + email},
        ]

    def text(kind, email):
        return tok.apply_chat_template(messages(kind, email), tokenize=False, add_generation_prompt=True)

    def gen(m, prompts):
        tok.padding_side = "left"
        out, ntok = [], []
        t0 = time.perf_counter()
        for i in range(0, len(prompts), 8):
            enc = tok(prompts[i : i + 8], return_tensors="pt", padding=True)
            with torch.no_grad():
                o = m.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=tok.eos_token_id)
            for row in o[:, enc.input_ids.shape[1] :]:
                ids = [t for t in row.tolist() if t != tok.eos_token_id]
                ntok.append(len(ids))
                out.append(tok.decode(ids, skip_special_tokens=True))
        return out, time.perf_counter() - t0, ntok

    def run(name, kind, m, extra=None):
        ps = [text(kind, r["email"]) for r in test]
        if isinstance(m, dict):  # generated in the LoRA child process
            out, secs, ntok = m["texts"], m["seconds"], m["ntok"]
        else:
            out, secs, ntok = gen(m, ps)
        sc = [json_fields(o, r["expected"]) for o, r in zip(out, test, strict=True)]
        ok = [s["correct"] for s in sc]
        res = {
            "correct": rate(ok),
            "correct_ci95": wilson(sum(ok), len(ok)),
            "valid_json": rate(s["valid_json"] for s in sc),
            "field_accuracy": {k: rate(s["fields"][k] for s in sc) for k in test[0]["expected"]},
            "seconds_per_query": secs / len(ps),
            "output_tokens_per_query": sum(ntok) / len(ntok),
            "prompt_tokens_per_query": sum(len(tok(p).input_ids) for p in ps) / len(ps),
            "per_item": [
                {"id": r["id"], "correct": s["correct"], "output": o} for r, s, o in zip(test, sc, out, strict=True)
            ],
        }
        log["arms"][name] = res | (extra or {})
        print(name, res["correct"], res["valid_json"], flush=True)
        dump()
        return ok

    hits = [
        any(c["sku"] in x for x in bm.top(r["email"], 3))
        for r in test
        for c in catalog
        if c["sku"] == r["expected"]["sku"]
    ]
    log["retrieval_recall_at_3"] = rate(hits)

    oks = {}
    oks["schema"] = run("schema", "none", model)
    oks["catalog_prompt"] = run("catalog_prompt", "catalog", model)
    oks["retrieval"] = run("retrieval", "retrieval", model)
    del model  # the LoRA arms load their own copy; free this one first
    gc.collect()

    from lora_child import train_and_generate

    def train_lora(kind, tag):
        rows = [
            {"messages": [*messages(kind, r["email"]), {"role": "assistant", "content": json.dumps(r["expected"])}]}
            for r in train
        ]
        r = train_and_generate(
            {
                "model": a.model,
                "revision": a.revision,
                "threads": a.threads,
                "rows": rows,
                "run": f"lora-extract-{tag}",
                "lora": {
                    "r": 8,
                    "alpha": 16,
                    "lr": 2e-4,
                    "epochs": 3,
                    "batch_size": 2,
                    "grad_accum": 4,
                    "eval_fraction": 0.1,
                    "seed": 0,
                },
                "runs_dir": str(a.out.parent / "runs"),
                "prompts": {"test": [text(kind, x["email"]) for x in test]},
                "mode": "chat",
                "max_new": MAX_NEW,
            }
        )
        extra = {k: r[k] for k in ("prep_seconds", "train_loss", "eval_loss", "findings", "artifact_bytes")}
        extra["train_ok"] = r["ok"]
        return {"texts": r["gens"]["test"], "seconds": r["gen_seconds"]["test"], "ntok": r["out_tokens"]["test"]}, extra

    m, extra = train_lora("none", "plain")
    oks["lora"] = run("lora", "none", m, extra)
    m, extra = train_lora("retrieval", "retrieval")
    oks["lora+retrieval"] = run("lora+retrieval", "retrieval", m, extra)
    best_prompt = max(("schema", "catalog_prompt", "retrieval"), key=lambda k: log["arms"][k]["correct"] or 0)
    log["best_prompt_arm"] = best_prompt
    log["comparisons"] = {
        f"{k}_vs_{best_prompt}": mcnemar(oks[k], oks[best_prompt]) for k in ("lora", "lora+retrieval")
    }
    log["seconds_total"] = time.time() - t_start
    dump()


if __name__ == "__main__":
    main()
