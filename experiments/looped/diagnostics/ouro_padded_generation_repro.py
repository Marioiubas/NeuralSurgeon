"""Diagnostic: batched left-padded generation vs one prompt, tiny random Ouro (no download)."""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "experiments/looped"))
from test_ouro_vendored import tiny  # noqa: E402

torch.manual_seed(0)
for loops in (1, 2, 4):
    m = tiny(loops)
    m.eval()
    long = torch.randint(3, 60, (1, 9))
    short = torch.randint(3, 60, (1, 5))
    ids = torch.cat([torch.zeros(1, 4, dtype=torch.long), short], 1)
    batch = torch.cat([long, ids])
    mask = torch.cat([torch.ones(1, 9), torch.cat([torch.zeros(1, 4), torch.ones(1, 5)], 1)]).long()
    with torch.no_grad():
        g = m.generate(
            input_ids=batch, attention_mask=mask, max_new_tokens=6, do_sample=False, pad_token_id=0, use_cache=True
        )[1, 9:]
        s = m.generate(input_ids=short, max_new_tokens=6, do_sample=False, pad_token_id=0, use_cache=True)[0, 5:]
        # padded batch without cache, step by step
        b, mk = batch.clone(), mask.clone()
        out = []
        for _ in range(6):
            pos = (mk.cumsum(-1) - 1).clamp(min=0)
            nxt = m(input_ids=b, attention_mask=mk, position_ids=pos, use_cache=False).logits[:, -1].argmax(-1)
            b = torch.cat([b, nxt[:, None]], 1)
            mk = torch.cat([mk, torch.ones(2, 1, dtype=torch.long)], 1)
            out.append(int(nxt[1]))
    print(loops, "batched-cache", g.tolist(), "single", s.tolist(), "batched-nocache", out)
