"""Campaign IV WS3g: bilingual, synonym-robust retrieval with an oracle baseline (amendment A15).

    python eff_g.py ARM WS3G_DATA WS3C_RAW OUT

ARM: T, TA, E, H, HR, O (retriever names, see retrieval_g.py). Every arm uses the configuration of
record: Qwen2.5-1.5B-Instruct + the WS3c seed-0 adapter, merged, bf16, zero-shot. Retrieval is
computed first, then the language model loads; the generation harness is WS3e/WS3f's.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import retrieval_g as rg  # noqa: E402

eff_f = rg.eff_f
ws2, eff, eff_b, eff_c = eff_f.ws2, eff_f.eff, eff_f.eff_b, eff_f.eff_c
PRODUCER = "campaign4-ws3g-runner"
PROTOCOL = "CAMPAIGN_IV_PROTOCOL.md A15"
ARMS = ("T", "TA", "E", "H", "HR", "O")


def main() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    arm = sys.argv[1]
    data, ws3c_raw, out = (Path(x) for x in sys.argv[2:5])
    if arm not in ARMS:
        raise SystemExit(f"unknown arm {arm}")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(ws2.THREADS)
    d = ws2.load(data)
    rows = ws2.test_rows(d)
    picked, cfg, retr_s = rg.compute(d, rows, arm)
    gc.collect()
    retr = rg.Fixed(d, picked, cfg)
    model_id, revision = eff.LARGE
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    rec: dict = {"arm": arm, "protocol": PROTOCOL, "producer": PRODUCER, "scheme": "bf16", "retriever": arm}
    t_setup = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.float32).eval()
    from peft import PeftModel

    adir, trec = eff_c.verified_large_adapter(ws3c_raw, 0)
    model = PeftModel.from_pretrained(model, str(adir)).eval().merge_and_unload().eval()
    params = {"r": trec["lora"]["r"], "alpha": trec["lora"]["alpha"], "seed": 0, "train_data": trec["train_data"]}
    ops: list = [("adapter", trec["artifacts"], params)]
    model = eff_b.apply_scheme(model, "bf16")
    gc.collect()
    setup_s = time.perf_counter() - t_setup
    base, runtime = eff.base_identity(tok, model_id, revision, eff_b.SCHEMES["bf16"])
    ops += [ws2.prompt_op(ws2.template_spec(d, "retrieval", 0)), retr.op(d)]
    ident = ws2.identity(f"ws3g-{arm}", base, runtime, ops)
    ps = [
        tok.apply_chat_template(ws2.messages(d, r, "retrieval", 0, retr), tokenize=False, add_generation_prompt=True)
        for r in rows
    ]
    rss_setup = eff.rss_mb()
    raw, gen_s, ntok = ws2.chat_generate(model, tok, ps)
    items = eff.score(rows, raw)
    for it, r in zip(items, rows, strict=True):
        gold = r["expected"][d["businesses"][r["business"]]["keys"]["sku"]]
        got = picked[(r["business"], r["email"])]
        it["rows"] = got
        it["gold_retrieved"] = None if gold is None else any(x.endswith(": " + gold) for x in got)
        for k in ("ptype", "kind", "lang", "term"):
            it[k] = r.get(k)
    rec["items"] = items
    rec["retrieval_config"] = cfg
    rec["identity"] = ident.manifest()
    rec["identity_digest"] = ident.digest
    rec["shots"] = 0
    rec["output_tokens_per_query"] = sum(ntok) / len(ntok)
    rec["cost"] = {
        "retrieval_s_per_query": retr_s,
        "per_query_s": gen_s / len(ps),
        "gen_s": gen_s,
        "setup_s": setup_s,
        "one_time_s": trec["train_s"],
        "rss_after_setup_mb": rss_setup,
        "peak_rss_mb": eff.peak_mb(),
        "weight_bytes": eff_b.weight_bytes(model),
    }
    (out / f"{arm}.json").write_text(json.dumps(rec, indent=1, allow_nan=False, ensure_ascii=False) + "\n")
    print(arm, sum(i["correct"] for i in rec["items"]), "/", len(rows), rec["cost"], flush=True)


if __name__ == "__main__":
    main()
