"""Experiment E: inference-time activation steering, with a control.

Question: does adding a difference-of-means direction to one layer's residual
stream change one field of the model's output (shipping) more than adding a
random direction of the same norm does?

Direction: mean residual activation (last prompt token) over train prompts whose
answer is "express", minus the mean over "standard" prompts, at layer L.
Test: held-out *test* prompts whose answer is "standard"; greedy decoding with
alpha * direction added to the output of layer L at every position.
Measured: the share of outputs whose shipping becomes "express", the share
still parsing as JSON, and exact match on the other fields; the same for N
random directions scaled to the same norm. Nothing is written to the weights.

    python steering.py MODEL OUT.json --data DATA_DIR [--adapter DIR] [--revision R] [--layer L] [--alphas 0,2,4,8]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import evaluate as ev
import torch

from neuralsurgeon.store import json_safe


def layers(model):
    m = model
    for attr in ("base_model", "model"):
        while hasattr(m, attr) and not hasattr(m, "layers"):
            m = getattr(m, attr)
    if hasattr(m, "model") and hasattr(m.model, "layers"):
        m = m.model
    return m.layers


def last_token_acts(model, tok, dev, rows, layer, batch=8):
    out = []
    store = {}
    h = layers(model)[layer].register_forward_hook(
        lambda mod, i, o: store.__setitem__("h", o[0] if isinstance(o, tuple) else o)
    )
    try:
        for i in range(0, len(rows), batch):
            prompts = [
                tok.apply_chat_template(r["messages"][:-1], add_generation_prompt=True, tokenize=False)
                for r in rows[i : i + batch]
            ]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            with torch.no_grad():
                model(**enc)
            out.append(store["h"][:, -1, :].float().cpu())  # left padding: the last position is the last prompt token
    finally:
        h.remove()
    return torch.cat(out)


def steered(model, tok, dev, rows, layer, vec):
    h = None
    if vec is not None:
        v = vec.to(dev)

        def add(mod, i, o):
            if isinstance(o, tuple):
                return (o[0] + v.to(o[0].dtype), *tuple(o[1:]))
            return o + v.to(o.dtype)

        h = layers(model)[layer].register_forward_hook(add)
    try:
        texts = ev.generate(model, tok, dev, rows, batch=8)
    finally:
        if h is not None:
            h.remove()
    preds = [ev.parse(t) for t in texts]
    n = len(rows)
    flip = sum(1 for p in preds if p and p.get("shipping") == "express") / n
    valid = sum(1 for p in preds if p is not None) / n
    others = []
    for p, r in zip(preds, rows):
        s = ev.score(p, r["answer"])
        others.append(float(s["customer"] and s["city"] and s["items_exact"]))
    return {"to_express": flip, "json_valid": valid, "other_fields_exact": sum(others) / n, "examples": texts[:3]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--data", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--revision")
    ap.add_argument("--layer", type=int, default=None)
    ap.add_argument("--alphas", default="0,1,2,4,8")
    ap.add_argument("--random", type=int, default=3)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    torch.manual_seed(0)
    model, tok, dev = ev.load(a.model, a.adapter, a.revision, a.device)
    n_layers = len(layers(model))
    layer = a.layer if a.layer is not None else n_layers // 2
    train = ev.read_rows(str(Path(a.data) / "train.jsonl"))
    test = ev.read_rows(str(Path(a.data) / "test.jsonl"))
    exp = [r for r in train if r["answer"]["shipping"] == "express"][:80]
    std = [r for r in train if r["answer"]["shipping"] == "standard"][:80]
    d = last_token_acts(model, tok, dev, exp, layer).mean(0) - last_token_acts(model, tok, dev, std, layer).mean(0)
    unit = d / d.norm()
    # scale alpha in units of the typical activation norm at this layer
    typical = last_token_acts(model, tok, dev, std[:32], layer).norm(dim=1).mean().item()
    targets = [r for r in test if r["answer"]["shipping"] == "standard"]
    res = {
        "model": a.model,
        "adapter": a.adapter,
        "layer": layer,
        "layers": n_layers,
        "typical_norm": typical,
        "direction_norm": d.norm().item(),
        "n_test": len(targets),
        "rows": [],
    }
    for alpha in [float(x) for x in a.alphas.split(",")]:
        scale = alpha * typical / 10  # alpha=10 adds a vector as long as a typical activation
        row = {"alpha": alpha, "added_norm": scale}
        row["direction"] = steered(model, tok, dev, targets, layer, unit * scale if alpha else None)
        if alpha:
            rnd = []
            for k in range(a.random):
                g = torch.Generator().manual_seed(1000 + k)
                r = torch.randn(unit.shape, generator=g)
                rnd.append(steered(model, tok, dev, targets, layer, r / r.norm() * scale))
            row["random"] = {
                k: sum(x[k] for x in rnd) / len(rnd) for k in ("to_express", "json_valid", "other_fields_exact")
            }
            row["random_max_to_express"] = max(x["to_express"] for x in rnd)
        res["rows"].append(row)
        print(
            json.dumps(
                {
                    k: (v if k != "direction" else {kk: vv for kk, vv in v.items() if kk != "examples"})
                    for k, v in row.items()
                }
            )
        )
    Path(a.out).write_text(json.dumps(json_safe(res), indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
