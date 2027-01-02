"""L2 timed step, before registration: Ouro-1.4B pass times on random tokens, no task, no patching, no attribution.

As C1's timed step (experiments/track_c/c1_timing.py): it loads the model and times passes, nothing else.

    .venv-ouro/bin/python experiments/looped/l2_timing.py benchmarks/looped/l2/timing.json
"""

import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ouro  # noqa: E402

THREADS, LENGTH, REPEATS = 4, 30, 2


def timed(fn) -> float:
    best = float("inf")
    for _ in range(REPEATS):
        t = time.time()
        fn()
        best = min(best, time.time() - t)
    return best


def main() -> None:
    torch.manual_seed(0)
    torch.set_num_threads(THREADS)
    t0 = time.time()
    model, _tok = ouro.load()
    for p in model.parameters():
        p.requires_grad_(False)
    out = {"threads": THREADS, "length": LENGTH, "repeats_best_of": REPEATS, "load_seconds": time.time() - t0}
    layers = model.model.layers
    out["layers"] = len(layers)
    ids = torch.randint(100, 20_000, (1, LENGTH))

    calls = {"n": 0}

    def count(m, i, o):
        calls["n"] += 1

    h = layers[0].register_forward_hook(count)
    with torch.no_grad():
        model(input_ids=ids, use_cache=False)
    h.remove()
    out["layer0_calls_per_forward"] = calls["n"]

    for loops in (1, 4):
        ouro.set_loops(model, loops)
        for rows in (1, 2, 8, LENGTH):
            batch = ids.repeat(rows, 1)
            with torch.no_grad():
                s = timed(lambda b=batch: model(input_ids=b, use_cache=False))
            out[f"forward_loops{loops}_rows{rows}"] = s
            print(loops, rows, round(s, 2), flush=True)

    ouro.set_loops(model, 4)
    acts = []

    def keep(m, i, o):
        t = o[0] if isinstance(o, tuple) else o
        t.retain_grad()
        acts.append(t)

    hooks = []
    for blk in layers:
        for mod in (blk, blk.self_attn.o_proj, blk.mlp.down_proj):
            hooks.append(mod.register_forward_hook(keep))

    def fwd_bwd():
        acts.clear()
        emb = model.get_input_embeddings()(ids).detach().requires_grad_(True)
        logits = model(inputs_embeds=emb, use_cache=False).logits
        logits[0, -1, 0].backward()

    out["forward_backward_loops4_rows1_hooked"] = timed(fwd_bwd)
    out["hooked_activations_per_pass"] = len(acts)
    for hk in hooks:
        hk.remove()
    out["peak_rss_kb"] = int(Path("/proc/self/status").read_text().split("VmHWM:")[1].split()[0])
    Path(sys.argv[1]).parent.mkdir(parents=True, exist_ok=True)
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
