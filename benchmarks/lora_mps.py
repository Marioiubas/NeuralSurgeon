"""LoRA on a real model on Apple Silicon: the memory estimate against measured
memory, and the recorder's time per step against a plain loop.

    python benchmarks/lora_mps.py MODEL DTYPE BATCH SEQ STEPS OUT.json
    python benchmarks/lora_mps.py openai-community/gpt2 float32 4 64 30 gpt2.json

Rows are synthetic (prompt of SEQ words, completion of SEQ/4). Memory is
sampled after the forward and after each leaf module's backward: live
tensors (``current_allocated_memory``) and the Metal driver's total including
its cache (``driver_allocated_memory``). Recorded step time is taken between
consecutive steps of ``ns.tune.lora`` (with a sync), the plain loop's with a
sync per step; both are medians after 3 warm-up steps. The pre-flight memory
check stays on, so a job that does not fit is refused, not run.
"""

import itertools
import json
import random
import sys
import tempfile
import time

import torch
from peft import LoraConfig, get_peft_model

import neuralsurgeon as ns
from neuralsurgeon.tune import memcheck

name, dtype, B, S, steps, out = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:6]), sys.argv[6]
dev = torch.device("mps")
rnd = random.Random(0)
words = ["the", "a", "model", "customer", "order", "ticket", "refund", "shipping", "delayed", "account", "password"]
words += ["reset", "invoice", "billing", "plan"]
rows = [
    {
        "prompt": " ".join(rnd.choice(words) for _ in range(S)),
        "completion": " ".join(rnd.choice(words) for _ in range(S // 4)),
    }
    for _ in range(256)
]


def alloc():
    return torch.mps.current_allocated_memory()


def drv():
    return torch.mps.driver_allocated_memory()


base = ns.tune.load_base(name, dtype=dtype, register=False)
base.model.to(dev)
torch.mps.synchronize()
weights = alloc()
peak = {"alloc": 0, "driver": 0}


def sample(*_):
    peak["alloc"] = max(peak["alloc"], alloc())
    peak["driver"] = max(peak["driver"], drv())


leaves = [m for m in base.model.modules() if not list(m.children()) and list(m.parameters(recurse=False))]
hooks = [base.model.register_forward_hook(sample)] + [m.register_full_backward_hook(sample) for m in leaves]
marks: list[float] = []
_check = memcheck.Watchdog.check


def timed_check(self):  # called once at the start of every training step
    torch.mps.synchronize()
    marks.append(time.perf_counter())
    return _check(self)


memcheck.Watchdog.check = timed_check
cfg = dict(max_steps=steps, batch_size=B, max_length=S + S // 4 + 8, eval_fraction=0.0, lr=1e-4)
with tempfile.TemporaryDirectory() as runs:
    res = ns.tune.lora(base, rows, runs_dir=runs, device=dev, register=False, verbose=False, **cfg)
for h in hooks:
    h.remove()
memcheck.Watchdog.check = _check
est = res.memory["estimate"]
d = sorted(b - a for a, b in list(itertools.pairwise(marks))[3:])
rec_s = d[len(d) // 2]

plain = ns.tune.load_base(name, dtype=dtype, register=False)
lcfg = LoraConfig(
    r=8, lora_alpha=16, lora_dropout=0.05, target_modules=res.config["target_modules"], task_type="CAUSAL_LM"
)
pm = get_peft_model(plain.model, lcfg).to(dev)
pm.train()
params = [p for p in pm.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=1e-4)
texts = [r["prompt"] + " " + r["completion"] for r in rows]
enc = plain.tokenizer(texts, truncation=True, max_length=cfg["max_length"], padding="max_length", return_tensors="pt")
times = []
for i in range(steps):
    j = (i * B) % (len(rows) - B)
    ids, am = enc["input_ids"][j : j + B].to(dev), enc["attention_mask"][j : j + B].to(dev)
    torch.mps.synchronize()
    t = time.perf_counter()
    loss = pm(input_ids=ids, attention_mask=am, labels=ids).loss
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)
    loss.item()
    torch.mps.synchronize()
    times.append(time.perf_counter() - t)
p = sorted(times[3:])
plain_s = p[len(p) // 2]

r = {
    "model": name,
    "dtype": dtype,
    "batch": B,
    "tokens_per_row_max": cfg["max_length"],
    "steps": res.steps,
    "weights_alloc": weights,
    "peak_alloc_extra": peak["alloc"] - weights,
    "peak_driver": peak["driver"],
    "estimate_total": est["total"],
    "estimate_cache": est.get("cache", 0),
    "estimate_tokens": est["tokens"],
    "weights_plus_estimate_over_driver_peak": (weights + est["total"]) / max(1, peak["driver"]),
    "recorded_s_per_step_median": rec_s,
    "plain_s_per_step_median": plain_s,
    "recorder_overhead": rec_s / plain_s - 1,
    "stopped_reason": res.stopped_reason,
    "findings": [(f["detector"], f["severity"]) for f in res.findings if f["severity"] != "info"],
    "torch": torch.__version__,
}
with open(out, "w") as f:
    json.dump(r, f, indent=1)
print(json.dumps(r, indent=1))
