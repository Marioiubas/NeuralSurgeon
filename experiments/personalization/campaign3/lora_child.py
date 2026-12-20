"""Train one LoRA adapter and generate with it, in a child process.

Memory kept growing across successive `lora()` calls in one process (WS5 smoke runs were
OOM-killed on the third training despite explicit deletes), so each training runs in a
fresh spawned process that returns only text, numbers and the adapter path; the OS frees
everything when it exits. The memory guard inside `lora()` still runs, unchanged.
"""

from __future__ import annotations

import multiprocessing as mp
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent


def _child(spec: dict) -> dict:
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE.parent))
    import torch

    torch.set_num_threads(spec["threads"])
    torch.manual_seed(0)
    import weight_edit as we
    from transformers import AutoTokenizer

    from neuralsurgeon.tune import lora
    from neuralsurgeon.tune.base import load_base

    tok = AutoTokenizer.from_pretrained(spec["model"], revision=spec["revision"])
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = load_base(spec["model"], revision=spec["revision"], dtype=torch.float32, register=False)
    t0 = time.perf_counter()
    res = lora(
        base, spec["rows"], **spec["lora"], runs_dir=spec["runs_dir"], run=spec["run"], register=False, verbose=False
    )
    prep = time.perf_counter() - t0
    m = res.model.eval()
    out = {
        "prep_seconds": prep,
        "train_loss": res.train_loss,
        "eval_loss": res.eval_loss,
        "findings": res.findings,
        "adapter_dir": str(res.adapter_dir),
        "ok": res.ok,
        "gens": {},
        "gen_seconds": {},
        "out_tokens": {},
    }
    adir = Path(res.adapter_dir)
    out["artifact_bytes"] = sum(x.stat().st_size for x in adir.rglob("*") if x.is_file())
    with torch.no_grad():
        for name, ps in spec["prompts"].items():
            t1 = time.perf_counter()
            if spec["mode"] == "raw":
                texts = we.greedy(m, tok, ps, spec["max_new"], batch=8)
                ntok = None
            else:  # chat-formatted prompts, as compare_extract generates
                tok.padding_side = "left"
                texts, ntok = [], []
                for i in range(0, len(ps), 8):
                    enc = tok(ps[i : i + 8], return_tensors="pt", padding=True)
                    o = m.generate(
                        **enc, max_new_tokens=spec["max_new"], do_sample=False, pad_token_id=tok.eos_token_id
                    )
                    for row in o[:, enc.input_ids.shape[1] :]:
                        ids = [t for t in row.tolist() if t != tok.eos_token_id]
                        ntok.append(len(ids))
                        texts.append(tok.decode(ids, skip_special_tokens=True))
            out["gens"][name] = texts
            out["gen_seconds"][name] = time.perf_counter() - t1
            out["out_tokens"][name] = ntok
        if spec.get("ppl_tokens"):
            ids = we.wikitext_ids(tok, spec["ppl_tokens"])
            out["ppl"] = we.perplexity(m, ids)
    return out


def train_and_generate(spec: dict) -> dict:
    """spec: model, revision, threads, rows, lora (kwargs), runs_dir, run, prompts {name: [str]},
    mode "raw"|"chat", max_new, optional ppl_tokens. Raises if the child fails."""
    ctx = mp.get_context("spawn")
    with ctx.Pool(1) as pool:
        return pool.apply(_child, (spec,))
