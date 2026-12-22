"""Campaign IV WS3h runner (amendment A16).

    python eff_h.py cal WS3G_DATA WS3G_RAW  WS3C_RAW OUT   # confidences for WS3g's stored TA outputs
    python eff_h.py N   WS3H_DATA -         WS3C_RAW OUT   # record model, TA rows, plus confidences
    python eff_h.py P   WS3H_DATA -         WS3C_RAW OUT   # N with a null instruction in the system prompt
    python eff_h.py F   WS3H_DATA -         WS3C_RAW OUT   # base 1.5B, the same instruction, 2 + 2 examples

N and cal use the configuration of record's model (1.5B + WS3c seed-0 adapter, merged, bf16).
The gates V, M, S, L and C are applied to N's outputs in analyze_h.py; nothing is trained.
"""

from __future__ import annotations

import copy
import gc
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gates  # noqa: E402

rg = gates.rg
eff_f = rg.eff_f
ws2, eff, eff_b, eff_c = eff_f.ws2, eff_f.eff, eff_f.eff_b, eff_f.eff_c
PRODUCER = "campaign4-ws3h-runner"
PROTOCOL = "CAMPAIGN_IV_PROTOCOL.md A16"
NULL_RULE = ' If the e-mail does not identify exactly one product, use null for "{sku}".'
CLEAR_SHOTS = 2


def with_null_rule(d: dict) -> dict:
    d = copy.deepcopy(d)
    for b in d["businesses"].values():
        b["system"] += NULL_RULE.format(sku=b["keys"]["sku"])
    return d


def with_unclear_shots(d: dict) -> dict:
    """Per shop: WS3's 2 examples, then its 3rd (noun only) and 4th (two families) training rows, code null."""
    d = copy.deepcopy(d)
    train = []
    for biz, b in d["businesses"].items():
        rows = [t for t in d["train"] if t["business"] == biz][: CLEAR_SHOTS + 2]
        fams = sorted({c["product"].split(" ", 1)[0] for c in d["catalogs"][biz]})
        for j, r in enumerate(rows):
            if j >= CLEAR_SHOTS:
                sku = b["keys"]["sku"]
                fam = next(c["product"] for c in d["catalogs"][biz] if c["sku"] == r["expected"][sku]).split(" ", 1)[0]
                other = next(f for f in fams if f != fam)
                new, n = re.subn(rf"\b{fam} ", "" if j == CLEAR_SHOTS else f"{fam} or {other} ", r["email"], flags=re.I)
                if n != 1:
                    raise SystemExit(f"example {r['id']}: expected one family mention, found {n}")
                r = r | {"id": f"{r['id']}-unclear", "email": new, "expected": r["expected"] | {sku: None}}
            train.append(r)
    d["train"] = train
    return d


def code_span(raw: str, key: str) -> tuple[int, int] | None:
    m = re.search(rf'"{re.escape(key)}"\s*:\s*"((?:[^"\\]|\\.)*)"', raw)
    return m.span(1) if m and m.end(1) > m.start(1) else None


def confidences(model, tok, prompts: list[str], raws: list[str], keys: list[str]) -> list[float | None]:
    """Lowest probability among the tokens overlapping the emitted code; None if no code is emitted."""
    import torch

    seqs, spans = [], []
    for p, r, k in zip(prompts, raws, keys, strict=True):
        a = tok(p, add_special_tokens=False)["input_ids"]
        enc = tok(r, add_special_tokens=False, return_offsets_mapping=True)
        sp = code_span(r, k)
        idx = [] if sp is None else [i for i, (s, e) in enumerate(enc["offset_mapping"]) if s < sp[1] and e > sp[0]]
        seqs.append(a + enc["input_ids"])
        spans.append([len(a) + i for i in idx])
    out: list[float | None] = []
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    for i in range(0, len(seqs), 8):
        b = seqs[i : i + 8]
        n = max(map(len, b))
        ids = torch.tensor([s + [pad] * (n - len(s)) for s in b])  # right padding keeps positions
        mask = torch.tensor([[1] * len(s) + [0] * (n - len(s)) for s in b])
        with torch.no_grad():
            h = model.model(input_ids=ids, attention_mask=mask).last_hidden_state
            for j, s in enumerate(b):
                pos = spans[i + j]
                if not pos:
                    out.append(None)
                    continue
                lp = torch.log_softmax(model.lm_head(h[j, [q - 1 for q in pos]]).float(), dim=-1)
                out.append(float(lp[range(len(pos)), [s[q] for q in pos]].min().exp()))
    return out


def main() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    arm = sys.argv[1]
    data, g_raw, ws3c_raw, out = (Path(x) for x in sys.argv[2:6])
    if arm not in ("cal", "N", "P", "F"):
        raise SystemExit(f"unknown arm {arm}")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(ws2.THREADS)
    d = ws2.load(data)
    shots = 0
    if arm == "F":
        d = with_unclear_shots(d)
        shots = CLEAR_SHOTS + 2
    if arm in ("P", "F"):
        d = with_null_rule(d)
    rows = ws2.test_rows(d)
    picked, cfg, retr_s = rg.compute(d, rows, "TA")
    retr = rg.Fixed(d, picked, cfg)
    model_id, revision = eff.LARGE
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    t_setup = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.float32).eval()
    ops: list = []
    if arm != "F":
        from peft import PeftModel

        adir, trec = eff_c.verified_large_adapter(ws3c_raw, 0)
        model = PeftModel.from_pretrained(model, str(adir)).eval().merge_and_unload().eval()
        params = {"r": trec["lora"]["r"], "alpha": trec["lora"]["alpha"], "seed": 0, "train_data": trec["train_data"]}
        ops.append(("adapter", trec["artifacts"], params))
    model = eff_b.apply_scheme(model, "bf16")
    gc.collect()
    setup_s = time.perf_counter() - t_setup
    base, runtime = eff.base_identity(tok, model_id, revision, eff_b.SCHEMES["bf16"])
    ops += [ws2.prompt_op(ws2.template_spec(d, "retrieval", shots)), retr.op(d)]
    ident = ws2.identity(f"ws3h-{arm}", base, runtime, ops)
    ps = [
        tok.apply_chat_template(
            ws2.messages(d, r, "retrieval", shots, retr), tokenize=False, add_generation_prompt=True
        )
        for r in rows
    ]
    keys = [d["businesses"][r["business"]]["keys"]["sku"] for r in rows]
    rec: dict = {
        "arm": arm,
        "protocol": PROTOCOL,
        "producer": PRODUCER,
        "scheme": "bf16",
        "retriever": "TA",
        "shots": shots,
    }
    cost: dict = {"retrieval_s_per_query": retr_s, "setup_s": setup_s, "rss_after_setup_mb": eff.rss_mb()}
    if arm == "cal":
        ref = json.loads((g_raw / "TA.json").read_text())
        stored = {i["id"]: i for i in ref["items"]}
        items = [{k: stored[r["id"]][k] for k in ("id", "business", "raw", "output", "correct", "rows")} for r in rows]
        if any(i["rows"] != picked[(r["business"], r["email"])] for i, r in zip(items, rows, strict=True)):
            raise SystemExit("TA rows differ from WS3g's stored rows")
        rec["source"] = {"file": "ws3g/raw/TA.json", "sha256": ws2.sha_file(g_raw / "TA.json")}
    else:
        raw, gen_s, ntok = ws2.chat_generate(model, tok, ps)
        items = eff.score(rows, raw)
        for it, r in zip(items, rows, strict=True):
            it["rows"] = picked[(r["business"], r["email"])]
        cost |= {"per_query_s": gen_s / len(ps), "gen_s": gen_s, "output_tokens_per_query": sum(ntok) / len(ntok)}
    for it, r in zip(items, rows, strict=True):
        for k in ("clear", "ptype", "kind", "lang", "term"):
            it[k] = r.get(k)
    if arm in ("cal", "N"):
        t0 = time.perf_counter()
        for it, c in zip(items, confidences(model, tok, ps, [i["raw"] for i in items], keys), strict=True):
            it["code_min_prob"] = c
        cost["scoring_s_per_query"] = (time.perf_counter() - t0) / len(rows)
    cost |= {"peak_rss_mb": eff.peak_mb(), "weight_bytes": eff_b.weight_bytes(model)}
    rec |= {
        "items": items,
        "retrieval_config": cfg,
        "identity": ident.manifest(),
        "identity_digest": ident.digest,
        "cost": cost,
    }
    (out / f"{arm}.json").write_text(json.dumps(rec, indent=1, allow_nan=False, ensure_ascii=False) + "\n")
    print(arm, len(items), "items", cost, flush=True)  # no accuracy is printed


if __name__ == "__main__":
    main()
