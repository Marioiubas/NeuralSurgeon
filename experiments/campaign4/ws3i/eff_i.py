"""Campaign IV WS3i: a cleaner oracle for WS3g (amendment A17).

    python eff_i.py ARM WS3G_DATA WS3G_RAW WS3C_RAW OUT

ARM: OG (gold row alone), OA (TA's stored top 3, gold forced in third place if missing), OS (OA's
rows in an order shuffled from the item id). The 600 unambiguous WS3g items, already seen. Model,
prompt, generation and scoring are WS3g's; only the rows differ.
"""

from __future__ import annotations

import gc
import hashlib
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ws3g"))
import retrieval_g as rg  # noqa: E402

eff_f = rg.eff_f
ws2, eff, eff_b, eff_c = eff_f.ws2, eff_f.eff, eff_f.eff_b, eff_f.eff_c
PRODUCER = "campaign4-ws3i-runner"
PROTOCOL = "CAMPAIGN_IV_PROTOCOL.md A17"
ARMS = ("OG", "OA", "OS")


def oracle_rows(arm: str, item_id: str, ta: list[str], gold: str) -> list[str]:
    if arm == "OG":
        return [gold]
    rows = list(ta) if gold in ta else [*ta[:-1], gold]
    if arm == "OS":
        seed = int(hashlib.sha256(f"ws3i:{item_id}".encode()).hexdigest()[:16], 16)
        random.Random(seed).shuffle(rows)
    return rows


def main() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    arm = sys.argv[1]
    data, g_raw, ws3c_raw, out = (Path(x) for x in sys.argv[2:6])
    if arm not in ARMS:
        raise SystemExit(f"unknown arm {arm}")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(ws2.THREADS)
    d = ws2.load(data)
    rows = [r for r in ws2.test_rows(d) if r.get("ptype") != "ambiguous"]
    ta_items = {i["id"]: i["rows"] for i in json.loads((g_raw / "TA.json").read_text())["items"]}
    picked = {}
    for r in rows:
        sku = r["expected"][d["businesses"][r["business"]]["keys"]["sku"]]
        gold = next(f"{c['product']}: {c['sku']}" for c in d["catalogs"][r["business"]] if c["sku"] == sku)
        picked[(r["business"], r["email"])] = oracle_rows(arm, r["id"], ta_items[r["id"]], gold)
    cfg = {
        "retriever": f"oracle {arm}",
        "row": "product: sku",
        "from": {"file": "ws3g/raw/TA.json", "sha256": ws2.sha_file(g_raw / "TA.json")},
    }
    retr = rg.Fixed(d, picked, cfg)
    model_id, revision = eff.LARGE
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    t_setup = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.float32).eval()
    from peft import PeftModel

    adir, trec = eff_c.verified_large_adapter(ws3c_raw, 0)
    model = PeftModel.from_pretrained(model, str(adir)).eval().merge_and_unload().eval()
    params = {"r": trec["lora"]["r"], "alpha": trec["lora"]["alpha"], "seed": 0, "train_data": trec["train_data"]}
    model = eff_b.apply_scheme(model, "bf16")
    gc.collect()
    setup_s = time.perf_counter() - t_setup
    base, runtime = eff.base_identity(tok, model_id, revision, eff_b.SCHEMES["bf16"])
    ops = [("adapter", trec["artifacts"], params), ws2.prompt_op(ws2.template_spec(d, "retrieval", 0)), retr.op(d)]
    ident = ws2.identity(f"ws3i-{arm}", base, runtime, ops)
    ps = [
        tok.apply_chat_template(ws2.messages(d, r, "retrieval", 0, retr), tokenize=False, add_generation_prompt=True)
        for r in rows
    ]
    raw, gen_s, ntok = ws2.chat_generate(model, tok, ps)
    items = eff.score(rows, raw)
    for it, r in zip(items, rows, strict=True):
        it["rows"] = picked[(r["business"], r["email"])]
        for k in ("ptype", "kind", "lang", "term"):
            it[k] = r.get(k)
    rec = {
        "arm": arm,
        "protocol": PROTOCOL,
        "producer": PRODUCER,
        "scheme": "bf16",
        "shots": 0,
        "items": items,
        "retrieval_config": cfg,
        "identity": ident.manifest(),
        "identity_digest": ident.digest,
        "cost": {
            "per_query_s": gen_s / len(ps),
            "gen_s": gen_s,
            "setup_s": setup_s,
            "output_tokens_per_query": sum(ntok) / len(ntok),
            "peak_rss_mb": eff.peak_mb(),
            "weight_bytes": eff_b.weight_bytes(model),
        },
    }
    (out / f"{arm}.json").write_text(json.dumps(rec, indent=1, allow_nan=False, ensure_ascii=False) + "\n")
    print(arm, len(items), "items", rec["cost"], flush=True)  # no accuracy is printed


if __name__ == "__main__":
    main()
