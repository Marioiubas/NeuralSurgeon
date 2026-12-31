# ruff: noqa  (as run; only reformatted and the root path made relative)
"""Where the frozen editor's time goes at 4B: every backward, optimizer step and key() call (timing only; as run, 2026-12-31)."""

import json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/track_c"))
import torch, c1

we = c1.we
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(3)
cfg = c1.SIZES["4b"]
tok = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg["revision"])
m = AutoModelForCausalLM.from_pretrained(cfg["model"], revision=cfg["revision"], dtype=torch.bfloat16).eval()
for p in m.parameters():
    p.requires_grad_(False)
we.mlp_out = lambda mm, li: c1.layers(mm)[li].mlp.down_proj
L = cfg["edit_layer"]
n = we.mlp_out(m, L).in_features
T0 = [time.time()]


def mark(what):
    t = time.time()
    print(f"{what} +{t - T0[0]:.1f}s", flush=True)
    T0[0] = t


ob = torch.Tensor.backward


def bw(self, *a, **k):
    mark("forward")
    r = ob(self, *a, **k)
    mark("backward")
    return r


torch.Tensor.backward = bw
ok = c1.Editor.key


def key(self, *a, **k):
    mark("before key")
    r = ok(self, *a, **k)
    mark("key")
    return r


c1.Editor.key = key
ed = c1.Editor(m, tok, c1.PREFIXES, {L: torch.eye(n)})
f = json.loads(c1.DATA.read_text())["test"][c1.B_FACTS]
we.STEPS = 3
for flush in (False, True):
    torch.set_flush_denormal(flush)
    print("flush_denormal", flush, flush=True)
    T0[0] = time.time()
    ed.compute(L, f, f["target"])
    mark("end")
