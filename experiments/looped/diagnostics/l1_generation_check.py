"""Diagnostic, not part of L1: is Ouro's greedy generation in the frozen probe sound at loops > 1?"""

import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
for p in (ROOT, ROOT / "experiments/looped", ROOT / "experiments/personalization"):
    sys.path.insert(0, str(p))
import l1  # noqa: E402
import ouro  # noqa: E402
import weight_edit as we  # noqa: E402

torch.set_num_threads(4)
model, tok = ouro.load()
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
print("pad", tok.pad_token_id, tok.eos_token_id, tok.padding_side)
d = l1.l1_data()
facts = d["test"][:3]
prompts = [p for f in facts for p in [f["edit"], *f["para"]]] + [w["prompt"] for w in d["world"][:4]]
targets = [f["target"] for f in facts for _ in range(4)] + [w["target"] for w in d["world"][:4]]


@torch.no_grad()
def nocache(p, n=8):
    ids = tok(p, return_tensors="pt", add_special_tokens=False).input_ids
    for _ in range(n):
        nxt = model(ids, use_cache=False).logits[0, -1].argmax()
        ids = torch.cat([ids, nxt.view(1, 1)], 1)
    return tok.decode(ids[0, -n:], skip_special_tokens=True)


@torch.no_grad()
def single(p, n=8):
    enc = tok(p, return_tensors="pt", add_special_tokens=False)
    g = model.generate(**enc, max_new_tokens=n, do_sample=False, pad_token_id=tok.pad_token_id)
    return tok.decode(g[0, enc.input_ids.shape[1] :], skip_special_tokens=True)


out = {}
for t in (1, 4):
    ouro.set_loops(model, t)
    t0 = time.time()
    b = we.greedy(model, tok, prompts, 8)
    s = [single(p) for p in prompts]
    n = [nocache(p) for p in prompts]
    rows = [
        {
            "prompt": p,
            "target": tg,
            "batched": x,
            "single": y,
            "nocache": z,
            "hit": [we.hit(x, tg), we.hit(y, tg), we.hit(z, tg)],
        }
        for p, tg, x, y, z in zip(prompts, targets, b, s, n)
    ]
    out[t] = rows
    print(
        f"T={t} {time.time() - t0:.0f}s hits batched/single/nocache:",
        [sum(r["hit"][i] for r in rows) for i in range(3)],
        "agree single=nocache:",
        sum(r["single"] == r["nocache"] for r in rows),
        "/",
        len(rows),
    )
    for r in rows:
        print(" ", repr(r["prompt"][-40:]), "|", repr(r["batched"]), "|", repr(r["single"]), "|", repr(r["nocache"]))
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
