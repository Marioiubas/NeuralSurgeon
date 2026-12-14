"""Regenerate every test reply for the none, prompt and median steering arms (meaning audit, not pre-registered).

python meaning_audit_regenerate.py DATA_DIR OUT.json
"""

import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "experiments" / "personalization"))
import steer_concise as sc
from transformers import AutoModelForCausalLM, AutoTokenizer

S = Path(sys.argv[1])
out = Path(sys.argv[2])
M, R = "Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"
torch.set_num_threads(4)
tok = AutoTokenizer.from_pretrained(M, revision=R)
tok.padding_side = "left"
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(M, revision=R, dtype=torch.float32, use_safetensors=True).eval()
construct = sc.read(S / "construct.jsonl")
test = sc.read(S / "test.jsonl")
L, al, seed = 12, 0.5, 2
mc, nc = sc.reply_means(model, tok, construct, "concise", [L])
mv, nv = sc.reply_means(model, tok, construct, "verbose", [L])
diff = mc - mv
scale = torch.cat([nc, nv]).mean(0)
idx = random.Random(seed).sample(range(len(construct)), 48)
v = diff[idx, 0].mean(0)
v = v / v.norm()
res = {}
for name, kw in [
    ("none", {}),
    ("prompt", {"rule": sc.PROMPT_RULE}),
    ("steer+_s2", {"layer": L, "vec": al * scale[0] * v}),
]:
    texts, _, _ = sc.generate(model, tok, test, max_new=120, **kw)
    res[name] = [
        {"id": r["id"], "issue": r["issue"], "facts": r["facts"], "reply": t, **sc.measure(t, r)}
        for r, t in zip(test, texts)
    ]
    print(name, sum(x["concise_correct"] for x in res[name]), flush=True)
out.write_text(json.dumps(res, indent=1))
