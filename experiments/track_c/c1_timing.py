"""C1 planning step: load each model, list its block layout, time one batched forward and one backward.
Timing only: no patching, no attribution, no task metric. Run once on 2026-12-30 before C1 was registered,
with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3; output in benchmarks/track_c/c1/timing.json."""

import json
import statistics
import sys
import time

import torch
from transformers import AutoModelForCausalLM

torch.set_num_threads(3)
torch.manual_seed(0)
MODELS = [
    ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775", torch.float32),
    ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", torch.float32),
    ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", torch.bfloat16),
]
out = []
for name, rev, dt in MODELS:
    t0 = time.time()
    m = AutoModelForCausalLM.from_pretrained(name, revision=rev, dtype=dt).eval()
    load = time.time() - t0
    core = m.model.language_model if hasattr(m.model, "language_model") else m.model
    layers = core.layers
    kinds = sorted({type(getattr(l, "self_attn", None) or getattr(l, "linear_attn", None)).__name__ for l in layers})
    mixer = ["self_attn.o_proj" if hasattr(l, "self_attn") else "linear_attn.out_proj" for l in layers]
    vocab = m.config.get_text_config().vocab_size
    ids = torch.randint(0, 1000, (30, 30))
    fw = []
    with torch.no_grad():
        for _ in range(3):
            t = time.time()
            m(input_ids=ids)
            fw.append(time.time() - t)
    bw = []
    for p in m.parameters():
        p.requires_grad_(False)
    for _ in range(3):
        acts = []
        h = layers[len(layers) // 2].mlp.down_proj.register_forward_hook(
            lambda mod, i, o: (o.retain_grad(), acts.append(o)) and None  # noqa: SIM223, B023 (as run)
        )
        e = m.get_input_embeddings()(ids[:1]).detach().requires_grad_(True)
        t = time.time()
        lg = m(inputs_embeds=e).logits
        lg[0, -1, 5].backward()
        bw.append(time.time() - t)
        h.remove()
    out.append(
        {
            "model": name,
            "revision": rev,
            "dtype": str(dt),
            "layers": len(layers),
            "mixer_kinds": kinds,
            "mixer_modules": sorted(set(mixer)),
            "hidden": m.config.get_text_config().hidden_size,
            "vocab": vocab,
            "load_s": round(load, 1),
            "forward_30x30_s": round(statistics.median(fw), 2),
            "forward_backward_1x30_s": round(statistics.median(bw), 2),
        }
    )
    print(json.dumps(out[-1]), flush=True)
    del m
json.dump(out, open(sys.argv[1], "w"), indent=1)  # noqa: SIM115 (as run)
