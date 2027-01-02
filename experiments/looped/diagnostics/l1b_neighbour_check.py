"""Diagnostic, after the L1b run and not part of it (exploratory): what do the 22 neighbour prompts produce after R's
edit, and does the edit's target leak into them?

L1b measured neighbourhood (8 generated tokens equal to the unedited model's, exactly) near 0 at every loop count
from 2 up. This rebuilds R's edit for two of the side-effect facts with the frozen editor, at the chosen layer 8 and
the trained count, and prints each neighbour's unedited and edited text at counts 1 and 4, one prompt at a time.

.venv-ouro/bin/python experiments/looped/diagnostics/l1b_neighbour_check.py benchmarks/looped/l1b/neighbour_check.json
"""

import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
for p in (ROOT, ROOT / "experiments/looped", ROOT / "experiments/personalization"):
    sys.path.insert(0, str(p))
import l1b  # noqa: E402
from l1b import TRAINED, ouro, we  # noqa: E402

LAYER, COUNTS, FACTS = 8, (1, 4), (0, 1)

t0 = time.time()
torch.manual_seed(0)
torch.set_num_threads(4)
l1b.install()
model, tok = ouro.load(loops=TRAINED)
for p in model.parameters():
    p.requires_grad_(False)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
data = l1b.l1b_data()
neigh = data["neighbours"]
cov = we.second_moments(model, tok, [LAYER], we.COV_TOKENS)
ed = we.Editor(model, tok, data["prefixes"], cov)


def gen(prompts: list[str]) -> list[str]:
    return we.greedy(model, tok, prompts, 8)


ref = {}
for c in COUNTS:
    ouro.set_loops(model, c)
    ref[c] = gen(neigh)
ouro.set_loops(model, TRAINED)

out = {"note": "exploratory diagnostic after the run; not a registered measure", "layer": LAYER, "facts": []}
for i in FACTS:
    f = data["test"][i]
    d = ed.compute(LAYER, f, f["target"])
    ed.apply(d)
    rec = {"subject": f["subject"], "target": f["target"], "by_count": {}}
    for c in COUNTS:
        ouro.set_loops(model, c)
        edited = gen(neigh)
        rows = [
            {
                "prompt": p,
                "unedited": a,
                "edited": b,
                "equal": a.strip() == b.strip(),
                "target_in_edited": f["target"].lower() in b.lower(),
            }
            for p, a, b in zip(neigh, ref[c], edited, strict=True)
        ]
        rec["by_count"][str(c)] = {
            "equal": sum(r["equal"] for r in rows),
            "target_in_edited": sum(r["target_in_edited"] for r in rows),
            "target_in_unedited": sum(f["target"].lower() in r["unedited"].lower() for r in rows),
            "n": len(rows),
            "rows": rows,
        }
        print(f["subject"], c, {k: v for k, v in rec["by_count"][str(c)].items() if k != "rows"}, flush=True)
    ouro.set_loops(model, TRAINED)
    if not ed.revert_all():
        raise SystemExit("revert failed")
    out["facts"].append(rec)
out["seconds"] = time.time() - t0
Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + "\n")
