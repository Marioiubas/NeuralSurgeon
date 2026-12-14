"""Personalization study 1: contrastive activation steering toward concise support replies.

Protocol: docs/research/ACTIVATION_STEERING_PROTOCOL.md (pre-registered).

    python steer_concise.py DATA_DIR OUT.json [--model M --revision R] [--max-new 120]

Builds directions from matched concise/verbose replies (construction split), picks
the layer and strength on the calibration split, then runs every pre-registered arm
on the test split. Nothing is written to the model's weights.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

from neuralsurgeon.store import json_safe

LAYERS = [4, 8, 12, 16, 20]
ALPHAS = [0.25, 0.5, 1.0]
PROMPT_RULE = " Keep your reply under 40 words."
MAX_WORDS = 40


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ---------------------------------------------------------------- measures


def degenerate(text: str) -> bool:
    w = text.split()
    if not w:
        return True
    grams = [tuple(w[i : i + 4]) for i in range(len(w) - 3)]
    return bool(grams) and 1 - len(set(grams)) / len(grams) > 0.3


def measure(text: str, row: dict) -> dict:
    words = len(text.split())
    facts = all(m in text for m in row["must_include"])
    deg = degenerate(text)
    return {
        "words": words,
        "facts_kept": facts,
        "degenerate": deg,
        "concise_correct": words <= MAX_WORDS and facts and not deg,
    }


def summarize(per: list[dict]) -> dict:
    n = len(per)
    out = {k: sum(p[k] for p in per) / n for k in ("facts_kept", "degenerate", "concise_correct")}
    w = [p["words"] for p in per]
    out["words_mean"] = sum(w) / n
    rng = random.Random(0)
    boots = sorted(sum(rng.choice(w) for _ in range(n)) / n for _ in range(2000))
    out["words_mean_ci95"] = [boots[49], boots[1949]]
    return out


def mcnemar(a: list[bool], b: list[bool]) -> dict:
    """Exact two-sided McNemar test on paired outcomes: does `a` succeed more often than `b`?"""
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n = only_a + only_b
    k = min(only_a, only_b)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
    return {"only_a": only_a, "only_b": only_b, "p": p}


# ---------------------------------------------------------------- model plumbing


def decoder_layers(model):
    return model.model.layers


def prompt_text(tok, row: dict, rule: str = "") -> str:
    msgs = [dict(m) for m in row["messages"]]
    if rule:
        msgs[0]["content"] += rule
    return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)


@torch.no_grad()
def reply_means(model, tok, rows: list[dict], key: str, layers: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean residual output of each layer over the reply tokens: [rows, layers, d]; and per-token norms."""
    means, norms = [], []
    for r in rows:
        prefix = prompt_text(tok, r)
        p_ids = tok(prefix, add_special_tokens=False)["input_ids"]
        ids = tok(prefix + r[key], add_special_tokens=False, return_tensors="pt")["input_ids"]
        hs = model(input_ids=ids, output_hidden_states=True).hidden_states
        span = slice(len(p_ids), ids.shape[1])
        h = torch.stack([hs[L + 1][0, span] for L in layers])  # [layers, tokens, d]
        means.append(h.mean(1))
        norms.append(h.norm(dim=-1).mean(1))
    return torch.stack(means), torch.stack(norms)


class Steer:
    """Adds a vector to one layer's output at the last prompt position and every generated position."""

    def __init__(self, model, layer: int, vec: torch.Tensor | None):
        self.vec, self.h = vec, None
        if vec is not None:
            self.h = decoder_layers(model)[layer].register_forward_hook(self._hook)

    def _hook(self, mod, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        v = self.vec.to(h.dtype)
        if h.shape[1] > 1:  # prompt pass: last position only
            h = h.clone()
            h[:, -1] += v
        else:  # one generated token
            h = h + v
        return (h, *out[1:]) if isinstance(out, tuple) else h

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.h is not None:
            self.h.remove()


@torch.no_grad()
def generate(model, tok, rows, layer=None, vec=None, rule="", max_new=120, batch=8) -> tuple[list[str], float, int]:
    texts, t0, ntok = [], time.perf_counter(), 0
    with Steer(model, layer, vec):
        for i in range(0, len(rows), batch):
            enc = tok([prompt_text(tok, r, rule) for r in rows[i : i + batch]], return_tensors="pt", padding=True,
                      add_special_tokens=False)  # fmt: skip
            out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
            gen = out[:, enc["input_ids"].shape[1] :]
            ntok += int((gen != tok.pad_token_id).sum())
            texts += tok.batch_decode(gen, skip_special_tokens=True)
    return texts, time.perf_counter() - t0, ntok


def run_arm(model, tok, rows, name, **kw) -> dict:
    texts, secs, ntok = generate(model, tok, rows, **kw)
    per = [measure(t, r) for t, r in zip(texts, rows)]
    return {
        "arm": name,
        "summary": summarize(per),
        "per_row": per,
        "seconds": secs,
        "output_tokens": ntok,
        "samples": [{"id": r["id"], "reply": t} for r, t in list(zip(rows, texts))[:4]],
    }


# ---------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--revision", default="7ae557604adf67be50417f59c2c2f167def9a775")
    ap.add_argument("--max-new", type=int, default=120)
    ap.add_argument("--smoke", action="store_true", help="tiny run to check the plumbing (not a result)")
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        a.model, revision=a.revision, dtype=torch.float32, use_safetensors=True, trust_remote_code=False
    ).eval()
    construct, calib, test = (read(a.data / f"{s}.jsonl") for s in ("construct", "calibrate", "test"))
    if a.smoke:
        global LAYERS, ALPHAS
        construct, calib, test, LAYERS, ALPHAS, a.max_new = construct[:50], calib[:4], test[:4], [8], [0.5], 24
    log = {"model": a.model, "revision": a.revision, "protocol": "docs/research/ACTIVATION_STEERING_PROTOCOL.md"}

    # directions
    t0 = time.perf_counter()
    mc, nc = reply_means(model, tok, construct, "concise", LAYERS)
    mv, nv = reply_means(model, tok, construct, "verbose", LAYERS)
    diff = mc - mv  # [pairs, layers, d]
    scale = torch.cat([nc, nv]).mean(0)  # r_L per layer
    build_s = time.perf_counter() - t0
    n = len(construct)

    def direction(seed: int, li: int, shuffle: bool = False) -> torch.Tensor:
        rng = random.Random(seed)
        idx = rng.sample(range(n), 48)
        sign = torch.tensor([rng.choice([-1.0, 1.0]) if shuffle else 1.0 for _ in idx])
        v = (diff[idx, li] * sign[:, None]).mean(0)
        return v / v.norm()

    log["construction"] = {"pairs": n, "per_direction": 48, "seconds_all_layers": build_s,
                           "scale_r_L": dict(zip(LAYERS, scale.tolist()))}  # fmt: skip

    # calibration
    calib_rows = {"none": run_arm(model, tok, calib, "none", max_new=a.max_new)}
    grid = []
    for li, L in enumerate(LAYERS):
        for al in ALPHAS:
            r = run_arm(
                model, tok, calib, f"L{L}_a{al}", layer=L, vec=al * scale[li] * direction(0, li), max_new=a.max_new
            )
            grid.append(
                {
                    "layer": L,
                    "alpha": al,
                    **{k: r["summary"][k] for k in ("concise_correct", "facts_kept", "words_mean", "degenerate")},
                }
            )
            print("calib", grid[-1], flush=True)
    best = max(grid, key=lambda g: (g["concise_correct"], -g["alpha"], -g["layer"]))
    L, al = best["layer"], best["alpha"]
    li = LAYERS.index(L)
    mag = al * scale[li]
    log["calibration"] = {"none": calib_rows["none"]["summary"], "grid": grid, "chosen": {"layer": L, "alpha": al}}
    print("chosen", best, flush=True)

    # test arms
    g = torch.Generator().manual_seed(1234)
    arms = [run_arm(model, tok, test, "none", max_new=a.max_new),
            run_arm(model, tok, test, "prompt", rule=PROMPT_RULE, max_new=a.max_new)]  # fmt: skip
    for s in (0, 1, 2):
        arms.append(run_arm(model, tok, test, f"steer+_s{s}", layer=L, vec=mag * direction(s, li), max_new=a.max_new))
    arms.append(run_arm(model, tok, test, "steer-_s0", layer=L, vec=-mag * direction(0, li), max_new=a.max_new))
    for k in range(3):
        rv = torch.randn(diff.shape[-1], generator=g)
        arms.append(run_arm(model, tok, test, f"random_{k}", layer=L, vec=mag * rv / rv.norm(), max_new=a.max_new))
    arms.append(
        run_arm(model, tok, test, "shuffled_s0", layer=L, vec=mag * direction(0, li, shuffle=True), max_new=a.max_new)
    )
    arms.append(run_arm(model, tok, test, "prompt+steer_s0", layer=L, vec=mag * direction(0, li), rule=PROMPT_RULE,
                        max_new=a.max_new))  # fmt: skip

    by = {x["arm"]: x for x in arms}
    cc = {k: [p["concise_correct"] for p in v["per_row"]] for k, v in by.items()}
    tests = {}
    for s in (0, 1, 2):
        k = f"steer+_s{s}"
        tests[k] = {"vs_none": mcnemar(cc[k], cc["none"]), "vs_prompt": mcnemar(cc[k], cc["prompt"])}
    tests["prompt+steer_s0"] = {"vs_prompt": mcnemar(cc["prompt+steer_s0"], cc["prompt"])}
    tests["prompt"] = {"vs_none": mcnemar(cc["prompt"], cc["none"])}

    share = {k: by[k]["summary"]["concise_correct"] for k in by}
    controls = max(share[k] for k in by if k.startswith(("random", "shuffled")))
    ok_seeds = [
        s
        for s in (0, 1, 2)
        if share[f"steer+_s{s}"] > share["none"]
        and tests[f"steer+_s{s}"]["vs_none"]["p"] < 0.05
        and share[f"steer+_s{s}"] > controls
        and by[f"steer+_s{s}"]["summary"]["facts_kept"] >= by["none"]["summary"]["facts_kept"] - 0.10
    ]
    med = sorted((f"steer+_s{s}" for s in (0, 1, 2)), key=lambda k: share[k])[1]
    useful = (share[med] > share["prompt"] and tests[med]["vs_prompt"]["p"] < 0.05) or (
        share["prompt+steer_s0"] > share["prompt"] and tests["prompt+steer_s0"]["vs_prompt"]["p"] < 0.05
    )
    log["test"] = {
        "n": len(test),
        "arms": {k: {kk: vv for kk, vv in v.items() if kk != "per_row"} for k, v in by.items()},
        "per_row": {k: v["per_row"] for k, v in by.items()},
        "tests": tests,
        "verdict": {
            "steering_succeeds": len(ok_seeds) >= 2,
            "seeds_meeting_rule": ok_seeds,
            "best_control_share": controls,
            "median_seed_arm": med,
            "useful_vs_prompting": useful,
        },
        "artifact_bytes_per_direction": diff.shape[-1] * 4,
    }
    a.out.write_text(json.dumps(json_safe(log), indent=1, allow_nan=False) + "\n", encoding="utf-8")
    for k, v in by.items():
        print(
            k, {kk: (round(x, 3) if isinstance(x, float) else x) for kk, x in v["summary"].items()}, round(v["seconds"])
        )
    print("verdict", log["test"]["verdict"])


if __name__ == "__main__":
    main()
