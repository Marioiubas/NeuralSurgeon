"""Campaign IV WS2b runner (amendment A2). Inference only: the WS2 adapters are reused unchanged.

    python run_b.py DATA_B WS2_RAW OUT

Arms, each on both schema variants (semantic, opaque):
  deterministic   WS2 parser (reference)
  R               retrieval, base model, zero-shot
  R+I             R with the fixed instruction sentence appended to the system prompt
  L+R-s{0,1,2}    WS2 adapters lora+retrieval-s{0,1,2}; refused unless their files match the recorded digests
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import baseline  # noqa: E402
import run  # noqa: E402

VARIANTS = ("semantic", "opaque")


def load_b(data: Path) -> dict:
    d = {p.stem: json.loads(p.read_text()) for p in data.glob("*.json") if p.stem != "manifest"}
    if run.SMOKE:
        d["items"] = d["items"][::40][:3]
    return d


def view(d: dict, variant: str, instructed: bool) -> dict:
    """A WS2-shaped dict for one schema variant, as run.messages / baseline.run expect."""
    biz = {}
    for b, spec in d["variants"][variant].items():
        s = dict(spec)
        if instructed:
            s["system"] = spec["system"] + " " + d["instruction"]
        biz[b] = s
    return {"businesses": biz, "catalogs": d["catalogs"], "train": []}


def rows(d: dict, variant: str) -> list[dict]:
    return [
        {
            "id": i["id"],
            "business": i["business"],
            "email": i["email"],
            "expected": i["expected"][variant],
            "split": variant,
        }
        for i in d["items"]
    ]


def write(out: Path, name: str, rec: dict) -> None:
    from neuralsurgeon.store import json_safe

    (out / f"{name}.json").write_text(json.dumps(json_safe(rec), indent=1, allow_nan=False, ensure_ascii=False) + "\n")
    print(name, {v: sum(i["correct"] for i in rec["items"] if i["split"] == v) for v in VARIANTS}, flush=True)


def verified_adapter(ws2_raw: Path, seed: int) -> tuple[Path, dict]:
    rec = json.loads((ws2_raw / f"lora+retrieval-s{seed}.json").read_text())
    op = next(o for o in rec["identity"]["operations"] if o["kind"] == "adapter")
    adir = ws2_raw / "runs" / f"lora-retrieval-s{seed}" / "adapter"
    got = {
        "adapter_weights": run.sha_file(adir / "adapter_model.safetensors"),
        "adapter_config": run.sha_file(adir / "adapter_config.json"),
    }
    if got != op["artifacts"]:
        raise RuntimeError(f"adapter s{seed} does not match its recorded identity: {got} != {op['artifacts']}")
    return adir, op


def main() -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    data, ws2_raw, out = (Path(x) for x in sys.argv[1:4])
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(run.THREADS)
    d = load_b(data)
    views = {(v, ins): view(d, v, ins) for v in VARIANTS for ins in (False, True)}
    retr = run.Retriever(views[("semantic", False)])

    # deterministic reference
    items, t0 = [], time.perf_counter()
    for v in VARIANTS:
        rs = rows(d, v)
        outs = baseline.run(rs, views[(v, False)])
        items += [
            {
                "id": r["id"],
                "split": v,
                "business": r["business"],
                "raw": o,
                "output": o,
                "correct": run.correct(o, r["expected"]),
            }
            for r, o in zip(rs, outs, strict=True)
        ]
    write(
        out,
        "deterministic",
        {
            "arm": "deterministic",
            "items": items,
            "code_digest": run.sha_file(HERE / "baseline.py"),
            "cost": {"eval_s": time.perf_counter() - t0},
        },
    )

    tok = AutoTokenizer.from_pretrained(run.MODEL, revision=run.REVISION)
    base_id, runtime = run.base_identity(tok)

    def generate(model, name: str, instructed: bool, extra_ops: list) -> None:
        items, secs, prompts = [], 0.0, {}
        for v in VARIANTS:
            vd = views[(v, instructed)]
            rs = rows(d, v)
            ps = [
                tok.apply_chat_template(
                    run.messages(vd, r, "retrieval", 0, retr), tokenize=False, add_generation_prompt=True
                )
                for r in rs
            ]
            raw, s, _ = run.chat_generate(model, tok, ps)
            secs += s
            prompts[v] = len(ps)
            for r, x in zip(rs, raw, strict=True):
                o = run.postprocess(x)
                items.append(
                    {
                        "id": r["id"],
                        "split": v,
                        "business": r["business"],
                        "raw": x,
                        "output": o,
                        "correct": run.correct(o, r["expected"]),
                    }
                )
        spec = {
            "systems": {
                v: {b: views[(v, instructed)]["businesses"][b]["system"] for b in d["variants"][v]} for v in VARIANTS
            },
            "context": "retrieval",
            "shots": 0,
            "postprocess": "first JSON object, canonical (sorted keys, compact)",
        }
        ident = run.identity(
            f"ws2b-{name.rsplit('-s', 1)[0]}",
            base_id,
            runtime,
            [*extra_ops, run.prompt_op(spec), run.retrieval_op(views[("semantic", False)])],
        )
        n = sum(prompts.values())
        write(
            out,
            name,
            {
                "arm": name,
                "items": items,
                "identity": ident.manifest(),
                "identity_digest": ident.digest,
                "cost": {"eval_s": secs, "per_query_s": secs / n},
            },
        )

    model = AutoModelForCausalLM.from_pretrained(run.MODEL, revision=run.REVISION, dtype=torch.float32).eval()
    generate(model, "R", False, [])
    generate(model, "R+I", True, [])
    del model
    for seed in (0, 1, 2):
        adir, op = verified_adapter(ws2_raw, seed)
        base = AutoModelForCausalLM.from_pretrained(run.MODEL, revision=run.REVISION, dtype=torch.float32)
        model = PeftModel.from_pretrained(base, str(adir)).eval()
        generate(model, f"L+R-s{seed}", False, [("adapter", op["artifacts"], op["params"])])
        del model, base


if __name__ == "__main__":
    main()
