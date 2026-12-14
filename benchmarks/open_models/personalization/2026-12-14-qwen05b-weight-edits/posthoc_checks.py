"""Post-hoc checks for weight surgery study 2 (not pre-registered).

Recomputes each single edit at the chosen layer, confirms it matches the logged
delta digest, reruns the random control at each fact's own norm, and records
what neighbour continuations change to."""

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, sys.argv[1])
import weight_edit as we
from facts import TEST, dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from neuralsurgeon.store import json_safe

log = json.loads(Path(sys.argv[2]).read_text())
out_path = Path(sys.argv[3])
M, R = log["model"], log["revision"]
L = log["layer"]
torch.manual_seed(0)
torch.set_num_threads(4)
tok = AutoTokenizer.from_pretrained(M, revision=R)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(M, revision=R, dtype=torch.float32, use_safetensors=True).eval()
for p in model.parameters():
    p.requires_grad_(False)
d = dataset()
neigh = d["neighbours"]
test = d["test"]
cov = we.second_moments(model, tok, [L], we.COV_TOKENS)
probe = we.Probe(model, tok, d, 8192)
ed = we.Editor(model, tok, d["prefixes"], cov)
targets = [t for _, _, t, _ in TEST]
logged = {r["subject"]: r for r in log["single"]["edits"]}
out = {"layer": L, "edits": [], "random": []}
g = torch.Generator().manual_seed(0)
for f in test:
    e = ed.compute(L, f, f["target"])
    ed.apply(e)
    dig = e["delta_digest"]
    gens = we.greedy(model, tok, neigh, 8)
    changed = [(p, a, b) for p, a, b in zip(neigh, probe.ref_neigh, gens) if a.strip() != b.strip()]
    first = [c for c in changed if c[1].split()[:1] != c[2].split()[:1]]
    own = [c for c in changed if f["target"].split()[0].lower() in c[2].lower()]
    anyt = [c for c in changed if any(t.split()[0].lower() in c[2].lower() for t in targets)]
    norm = torch.outer(e["v"], e["u"]).norm()
    out["edits"].append(
        {
            "subject": f["subject"],
            "target": f["target"],
            "digest_matches_logged": dig == logged[f["subject"]]["delta_digest"],
            "delta_bytes": (e["v"].numel() + e["u"].numel()) * 4,
            "frobenius": float(norm),
            "neighbour_changed": len(changed),
            "n": len(neigh),
            "first_word_changed": len(first),
            "contains_own_target": len(own),
            "contains_any_test_target": len(anyt),
            "changed": changed,
        }
    )
    assert ed.revert_all()
    v = torch.randn(e["v"].shape, generator=g)
    u = torch.randn(e["u"].shape, generator=g)
    v, u = v / v.norm() * norm.sqrt(), u / u.norm() * norm.sqrt()
    ed.apply({"layer": L, "subject": "random", "relation": "-", "target": "-", "v": v, "u": u})
    out["random"].append(probe.side())
    assert ed.revert_all()
    print(
        f["target"],
        out["edits"][-1]["digest_matches_logged"],
        len(changed),
        len(first),
        len(own),
        len(anyt),
        out["random"][-1],
        flush=True,
    )
r = out["random"]
out["random_summary"] = {k: sum(x[k] for x in r) / len(r) for k in ("neighbourhood", "world", "ppl_change")}
out_path.write_text(json.dumps(json_safe(out), indent=1, allow_nan=False))
print("random", out["random_summary"])
