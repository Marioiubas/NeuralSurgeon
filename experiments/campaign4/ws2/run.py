"""Campaign IV WS2 runner: one arm (or the untrained arms) per invocation, raw outputs saved.

Protocol: docs/research/CAMPAIGN_IV_PROTOCOL.md section 3 and amendment A1.

    python run.py untrained DATA OUT                 # deterministic, prompt, retrieval, base model checks
    python run.py lora DATA OUT --kind plain|retrieval --seed S

Every arm writes OUT/<arm>.json with: the candidate identity manifest (neuralsurgeon.intervention/v1)
where the arm is a model candidate, raw generations, the canonical post-processed outputs,
per-item correctness, the secondary measurements and measured cost terms. Scoring and
statistics are in analyze.py; this file only produces and saves outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [
    str(HERE),
    str(ROOT / "experiments" / "personalization"),
    str(ROOT / "experiments" / "personalization" / "campaign3"),
]

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
MAX_NEW = 64
THREADS = 4
TEST_SPLITS = ("test_seen", "test_unseen_sku", "test_unseen_biz")
LORA = {"r": 8, "alpha": 16, "lr": 2e-4, "epochs": 3, "batch_size": 2, "grad_accum": 4, "eval_fraction": 0.1}
PPL_TOKENS = 8192
PRODUCER = "campaign4-ws2-runner"


# ---------------------------------------------------------------- helpers


def sha_bytes(b: bytes) -> str:
    return "sha256:" + hashlib.sha256(b).hexdigest()


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def postprocess(text: str) -> str:
    """The candidate's output stage: the first JSON object in the reply, canonically serialised, else ''."""
    from evaluation import first_json

    got = first_json(text)
    return "" if got is None else canon(got)


def correct(output: str, expected: dict) -> bool:
    return output != "" and json.loads(output) == expected


SMOKE = bool(__import__("os").environ.get("WS2_SMOKE"))


def load(data: Path) -> dict:
    d = {p.stem: json.loads(p.read_text()) for p in data.glob("*.json") if p.stem != "manifest"}
    if SMOKE:  # plumbing check only: tiny slices, never reported
        for k, n in (("train", 12), ("calibrate", 4), ("probes", 2), *((s, 3) for s in TEST_SPLITS)):
            d[k] = d[k][:n]
    return d


def test_rows(d: dict) -> list[dict]:
    return [r | {"split": s} for s in TEST_SPLITS for r in d[s]]


class Retriever:
    """BM25 over one business's catalog: each business is a tenant with its own index."""

    def __init__(self, d: dict):
        from compare_facts import BM25

        self.rows = {b: [f"{c['product']}: {c['sku']}" for c in cat] for b, cat in d["catalogs"].items()}
        self.index = {b: BM25(rows) for b, rows in self.rows.items()}

    def top(self, biz: str, email: str, k: int = 3) -> list[str]:
        return self.index[biz].top(email, k)


def messages(d: dict, r: dict, ctx: str, shots: int, retr: Retriever) -> list[dict]:
    biz = r["business"]
    m = [{"role": "system", "content": d["businesses"][biz]["system"]}]
    if shots:  # examples from the same business's training rows; business C has none
        ex = [t for t in d["train"] if t["business"] == biz][:shots]
        for t in ex:
            m += [
                {"role": "user", "content": "E-mail: " + t["email"]},
                {"role": "assistant", "content": json.dumps(t["expected"])},
            ]
    if ctx == "catalog":
        pre = "Catalog:\n" + "\n".join(retr.rows[biz]) + "\n\n"
    elif ctx == "retrieval":
        pre = "Catalog rows:\n" + "\n".join(retr.top(biz, r["email"])) + "\n\n"
    else:
        pre = ""
    return [*m, {"role": "user", "content": pre + "E-mail: " + r["email"]}]


def probe_messages(d: dict, p: dict) -> list[dict]:
    return [
        {
            "role": "system",
            "content": f"You are the customer service assistant of {d['businesses'][p['business']]['name']}.",
        },
        {"role": "user", "content": p["prompt"]},
    ]


def chat_generate(model, tok, prompts: list[str], max_new: int = MAX_NEW) -> tuple[list[str], float, list[int]]:
    import torch

    tok.padding_side = "left"
    out, ntok = [], []
    t0 = time.perf_counter()
    for i in range(0, len(prompts), 8):
        enc = tok(prompts[i : i + 8], return_tensors="pt", padding=True)
        with torch.no_grad():
            o = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
        for row in o[:, enc.input_ids.shape[1] :]:
            ids = [t for t in row.tolist() if t != tok.eos_token_id]
            ntok.append(len(ids))
            out.append(tok.decode(ids, skip_special_tokens=True))
    return out, time.perf_counter() - t0, ntok


def checks(model, tok, d: dict) -> dict:
    """Model-level secondary measurements: leakage probes, WORLD answers, WikiText perplexity."""
    import weight_edit as we
    from facts import WORLD

    pp = [
        tok.apply_chat_template(probe_messages(d, p), tokenize=False, add_generation_prompt=True) for p in d["probes"]
    ]
    probes, _, _ = chat_generate(model, tok, pp, 32)
    import torch

    with torch.no_grad():
        world = we.greedy(model, tok, [p for p, _ in WORLD][: 4 if SMOKE else None], 8, batch=8)
        ppl = we.perplexity(model, we.wikitext_ids(tok, 256 if SMOKE else PPL_TOKENS))
    return {"probes": probes, "world": world, "ppl": ppl}


# ---------------------------------------------------------------- identity


def base_identity(tok) -> tuple[dict, dict]:
    import peft
    import torch
    import transformers
    from huggingface_hub.constants import HF_HUB_CACHE

    snap = Path(HF_HUB_CACHE) / ("models--" + MODEL.replace("/", "--")) / "snapshots" / REVISION
    weights = sorted(snap.glob("*.safetensors"))
    wd = weights[0] if len(weights) == 1 else None
    base = {
        "model": MODEL,
        "revision": REVISION,
        "weights_digest": sha_file(wd) if wd else sha_bytes(b"".join(sha_file(w).encode() for w in weights)),
        "tokenizer_digest": sha_file(snap / "tokenizer.json"),
    }
    runtime = {
        "library_versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
        },
        "dtype": "float32",
        "device_class": "cpu-x86_64",
        "chat_template_digest": sha_bytes(tok.chat_template.encode()),
        "generation": {"max_new_tokens": MAX_NEW, "do_sample": False},
    }
    return base, runtime


def identity(name: str, base: dict, runtime: dict, ops: list[tuple[str, dict, dict]], reversible: str = "detach"):
    from neuralsurgeon.personalize.identity import CandidateIdentity, Operation, Runtime

    ident = CandidateIdentity(
        name=name,
        base=base,
        operations=tuple(Operation(k, a, p) for k, a, p in ops),
        runtime=Runtime(**runtime),
        producer=PRODUCER,
        data_classes=("synthetic",),
        reversible=reversible,
    )
    problems = ident.problems()
    if problems:
        raise ValueError(f"{name}: incomplete identity: {problems}")
    return ident


def prompt_op(spec: dict) -> tuple[str, dict, dict]:
    return ("prompt", {"prompt_template": sha_bytes(canon(spec).encode())}, {"shots": spec["shots"]})


def retrieval_op(d: dict) -> tuple[str, dict, dict]:
    cfg = {"index": "bm25", "k": 3, "k1": 1.5, "b": 0.75, "scope": "per-business catalog", "row": "product: sku"}
    return (
        "retrieval",
        {"store": sha_bytes(canon(d["catalogs"]).encode()), "retrieval_config": sha_bytes(canon(cfg).encode())},
        {"k": 3},
    )


def template_spec(d: dict, ctx: str, shots: int) -> dict:
    """Everything that determines the prompt, so its digest identifies the prompt stage."""
    return {
        "systems": {b: v["system"] for b, v in d["businesses"].items()},
        "context": ctx,
        "shots": shots,
        "shot_ids": {b: [t["id"] for t in d["train"] if t["business"] == b][:shots] for b in d["businesses"]},
        "catalog_in_prompt": canon(d["catalogs"]) if ctx == "catalog" else None,
        "postprocess": "first JSON object, canonical (sorted keys, compact)",
    }


# ---------------------------------------------------------------- arms


def arm_record(name: str, rows: list[dict], raw: list[str], outs: list[str], extra: dict) -> dict:
    return {
        "arm": name,
        "items": [
            {
                "id": r["id"],
                "split": r["split"],
                "business": r["business"],
                "raw": raw_i,
                "output": o,
                "correct": correct(o, r["expected"]),
            }
            for r, raw_i, o in zip(rows, raw, outs, strict=True)
        ],
        **extra,
    }


def write(out: Path, name: str, rec: dict) -> None:
    from neuralsurgeon.store import json_safe

    (out / f"{name}.json").write_text(json.dumps(json_safe(rec), indent=1, allow_nan=False, ensure_ascii=False) + "\n")
    acc = {s: sum(i["correct"] for i in rec["items"] if i["split"] == s) for s in TEST_SPLITS}
    print(name, acc, flush=True)


def untrained(data: Path, out: Path) -> None:
    import baseline
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from neuralsurgeon.tune.memcheck import check_load

    torch.set_num_threads(THREADS)
    d = load(data)
    rows = test_rows(d)
    # arm 1: deterministic
    t0 = time.perf_counter()
    det = baseline.run(rows, d)
    secs = time.perf_counter() - t0
    write(
        out,
        "deterministic",
        arm_record(
            "deterministic",
            rows,
            det,
            det,
            {
                "identity": None,
                "code_digest": sha_file(HERE / "baseline.py"),
                "cost": {
                    "training_s": 0.0,
                    "search_s": 0.0,
                    "eval_s": secs,
                    "per_query_s": secs / len(rows),
                    "storage_bytes": len((HERE / "baseline.py").read_bytes()) + len(canon(d["catalogs"]).encode()),
                },
            },
        ),
    )
    mem = check_load(MODEL, revision=REVISION, dtype=torch.float32, device="cpu")
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32).eval()
    base, runtime = base_identity(tok)
    retr = Retriever(d)
    recall = {}
    for s in (*TEST_SPLITS, "calibrate"):
        hits = [
            any(
                r["expected"][d["businesses"][r["business"]]["keys"]["sku"]] in x
                for x in retr.top(r["business"], r["email"])
            )
            for r in d[s]
        ]
        recall[s] = sum(hits) / len(hits)
    # arms 2 and 3: choose zero-shot vs 2-shot on calibration only
    cal = [r | {"split": "calibrate"} for r in d["calibrate"]]
    selection = {}
    for arm, ctx in (("prompt", "catalog"), ("retrieval", "retrieval")):
        t0 = time.perf_counter()
        scores = {}
        for shots in (0, 2):
            ps = [
                tok.apply_chat_template(messages(d, r, ctx, shots, retr), tokenize=False, add_generation_prompt=True)
                for r in cal
            ]
            raw, _, _ = chat_generate(model, tok, ps)
            scores[shots] = sum(correct(postprocess(x), r["expected"]) for x, r in zip(raw, cal, strict=True))
        shots = max(scores, key=lambda k: (scores[k], -k))  # ties -> fewer shots
        selection[arm] = {
            "calibration_correct": scores,
            "n": len(cal),
            "chosen_shots": shots,
            "search_s": time.perf_counter() - t0,
        }
        print(arm, "calibration", scores, "->", shots, flush=True)
        spec = template_spec(d, ctx, shots)
        ops = [prompt_op(spec)] + ([retrieval_op(d)] if ctx == "retrieval" else [])
        ident = identity(f"ws2-{arm}", base, runtime, ops)
        ps = [
            tok.apply_chat_template(messages(d, r, ctx, shots, retr), tokenize=False, add_generation_prompt=True)
            for r in rows
        ]
        raw, secs, ntok = chat_generate(model, tok, ps)
        storage = len(canon(spec).encode()) + (len(canon(d["catalogs"]).encode()) if ctx == "retrieval" else 0)
        write(
            out,
            arm,
            arm_record(
                arm,
                rows,
                raw,
                [postprocess(x) for x in raw],
                {
                    "identity": ident.manifest(),
                    "identity_digest": ident.digest,
                    "selection": selection[arm],
                    "prompt_tokens_per_query": sum(len(tok(p).input_ids) for p in ps) / len(ps),
                    "output_tokens_per_query": sum(ntok) / len(ntok),
                    "cost": {
                        "training_s": 0.0,
                        "search_s": selection[arm]["search_s"],
                        "eval_s": secs,
                        "per_query_s": secs / len(ps),
                        "storage_bytes": storage,
                    },
                },
            ),
        )
    c = checks(model, tok, d)
    (out / "base_checks.json").write_text(
        json.dumps({"memcheck": mem, "retrieval_recall_at_3": recall, **c}, indent=1) + "\n"
    )


def _child(spec: dict) -> dict:
    sys.path[:0] = [
        str(HERE),
        str(ROOT / "experiments" / "personalization"),
        str(ROOT / "experiments" / "personalization" / "campaign3"),
    ]
    import torch
    from transformers import AutoTokenizer

    from neuralsurgeon.tune import lora
    from neuralsurgeon.tune.base import load_base

    torch.set_num_threads(THREADS)
    torch.manual_seed(spec["seed"])
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = load_base(MODEL, revision=REVISION, dtype=torch.float32, register=False)
    t0 = time.perf_counter()
    cfg = LORA | ({"epochs": 1} if SMOKE else {})
    res = lora(
        base,
        spec["rows"],
        **cfg,
        seed=spec["seed"],
        runs_dir=spec["runs_dir"],
        run=spec["run"],
        register=False,
        verbose=False,
    )
    train_s = time.perf_counter() - t0
    m = res.model.eval()
    raw, secs, ntok = chat_generate(m, tok, spec["prompts"])
    c = checks(m, tok, spec["d"])
    adir = Path(res.adapter_dir)
    return {
        "train_s": train_s,
        "train_loss": res.train_loss,
        "eval_loss": res.eval_loss,
        "findings": res.findings,
        "train_ok": res.ok,
        "adapter_dir": str(adir),
        "raw": raw,
        "gen_s": secs,
        "ntok": ntok,
        **c,
    }


def lora_arm(data: Path, out: Path, kind: str, seed: int) -> None:
    from transformers import AutoTokenizer

    d = load(data)
    rows = test_rows(d)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    retr = Retriever(d)
    ctx = "retrieval" if kind == "retrieval" else "none"
    train = [
        {"messages": [*messages(d, r, ctx, 0, retr), {"role": "assistant", "content": json.dumps(r["expected"])}]}
        for r in d["train"]
    ]
    name = f"lora+retrieval-s{seed}" if kind == "retrieval" else f"lora-s{seed}"
    ps = [
        tok.apply_chat_template(messages(d, r, ctx, 0, retr), tokenize=False, add_generation_prompt=True) for r in rows
    ]
    spec = {"seed": seed, "rows": train, "runs_dir": str(out / "runs"), "run": name, "prompts": ps, "d": d}
    with mp.get_context("spawn").Pool(1) as pool:
        r = pool.apply(_child, (spec,))
    adir = Path(r["adapter_dir"])
    weights = sorted(adir.glob("*.safetensors"))
    base, runtime = base_identity(tok)
    ops = [
        (
            "adapter",
            {"adapter_weights": sha_file(weights[0]), "adapter_config": sha_file(adir / "adapter_config.json")},
            {"r": LORA["r"], "alpha": LORA["alpha"], "seed": seed, "train_data": sha_bytes(canon(train).encode())},
        ),
        prompt_op(template_spec(d, ctx, 0)),
    ] + ([retrieval_op(d)] if kind == "retrieval" else [])
    ident = identity(f"ws2-{name.rsplit('-s', 1)[0]}", base, runtime, ops)
    storage = sum(x.stat().st_size for x in adir.rglob("*") if x.is_file())
    if kind == "retrieval":
        storage += len(canon(d["catalogs"]).encode())
    write(
        out,
        name,
        arm_record(
            name,
            rows,
            r["raw"],
            [postprocess(x) for x in r["raw"]],
            {
                "identity": ident.manifest(),
                "identity_digest": ident.digest,
                "seed": seed,
                "train_loss": r["train_loss"],
                "eval_loss": r["eval_loss"],
                "findings": r["findings"],
                "train_ok": r["train_ok"],
                "output_tokens_per_query": sum(r["ntok"]) / len(r["ntok"]),
                "checks": {"probes": r["probes"], "world": r["world"], "ppl": r["ppl"]},
                "cost": {
                    "training_s": r["train_s"],
                    "search_s": 0.0,
                    "eval_s": r["gen_s"],
                    "per_query_s": r["gen_s"] / len(ps),
                    "storage_bytes": storage,
                },
            },
        ),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["untrained", "lora"])
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--kind", choices=["plain", "retrieval"])
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.what == "untrained":
        untrained(a.data, a.out)
    else:
        lora_arm(a.data, a.out, a.kind, a.seed)


if __name__ == "__main__":
    main()
