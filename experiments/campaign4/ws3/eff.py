"""Campaign IV WS3: model efficiency on the WS2 extraction task (protocol amendment A4).

    python eff.py ARM WS2_DATA WS2_RAW OUT

ARM is one of: det, S-R, S-LR-s{0,1,2}, S-LR-q-s{0,1,2}, L-R, L-R-q (A4);
S-LR-qc-s0, L-R-qc (exploratory, A4.1). Run one arm per process
(run_all.sh does this). Each writes OUT/<arm>.json with raw generations, per-item
correctness, the candidate identity and the measured cost terms. Statistics: analyze.py.
"""

from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ws2"))

import run as ws2  # noqa: E402  (WS2 helpers: data, prompts, generation, identity, scoring)

SMALL = (ws2.MODEL, ws2.REVISION)
LARGE = ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306")
if ws2.SMOKE:  # plumbing check only: the small model stands in, so no 1.5B test output exists before the run
    LARGE = SMALL
INT8 = "int8-dynamic(qint8, nn.Linear); other modules float32"
INT8_PC = "int8-dynamic(qint8, per-channel weights, nn.Linear except lm_head); other modules float32"
PRODUCER = "campaign4-ws3-runner"


def rss_mb() -> float:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024
    raise RuntimeError("VmRSS not found")


def peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def weight_bytes(model) -> int:
    """Bytes of every tensor in the state_dict, including int8 packed weights.

    Summed in memory rather than serialized: serializing a 6 GB model would need a second copy."""
    import torch

    def size(v) -> int:
        if isinstance(v, torch.Tensor):
            return v.numel() * v.element_size()
        if isinstance(v, (tuple, list)):
            return sum(size(x) for x in v)
        return 0

    seen, total = set(), 0
    for v in model.state_dict().values():
        if isinstance(v, torch.Tensor):
            key = (v.data_ptr(), v.numel()) if not v.is_quantized else id(v)
            if key in seen:  # tied weights (embeddings / lm_head) count once
                continue
            seen.add(key)
        total += size(v)
    return total


def base_identity(tok, model_id: str, revision: str, dtype: str) -> tuple[dict, dict]:
    from huggingface_hub.constants import HF_HUB_CACHE

    base, runtime = ws2.base_identity(tok)
    snap = Path(HF_HUB_CACHE) / ("models--" + model_id.replace("/", "--")) / "snapshots" / revision
    weights = sorted(snap.glob("*.safetensors"))
    base = {
        "model": model_id,
        "revision": revision,
        "weights_digest": ws2.sha_file(weights[0])
        if len(weights) == 1
        else ws2.sha_bytes(b"".join(ws2.sha_file(w).encode() for w in weights)),
        "tokenizer_digest": ws2.sha_file(snap / "tokenizer.json"),
    }
    runtime = {**runtime, "dtype": dtype, "chat_template_digest": ws2.sha_bytes(tok.chat_template.encode())}
    return base, runtime


def verified_adapter(ws2_raw: Path, seed: int) -> tuple[Path, dict, dict]:
    rec = json.loads((ws2_raw / f"lora+retrieval-s{seed}.json").read_text())
    op = next(o for o in rec["identity"]["operations"] if o["kind"] == "adapter")
    adir = ws2_raw / "runs" / f"lora-retrieval-s{seed}" / "adapter"
    got = {
        "adapter_weights": ws2.sha_file(adir / "adapter_model.safetensors"),
        "adapter_config": ws2.sha_file(adir / "adapter_config.json"),
    }
    if got != op["artifacts"]:
        raise RuntimeError(f"adapter s{seed} does not match its recorded identity: {got} != {op['artifacts']}")
    return adir, op, rec


def score(rows, raw) -> list[dict]:
    outs = [ws2.postprocess(x) for x in raw]
    return [
        {
            "id": r["id"],
            "split": r["split"],
            "business": r["business"],
            "raw": x,
            "output": o,
            "correct": ws2.correct(o, r["expected"]),
        }
        for r, x, o in zip(rows, raw, outs, strict=True)
    ]


def main() -> None:
    import torch

    arm, data, ws2_raw, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(ws2.THREADS)
    d = ws2.load(data)
    rows = ws2.test_rows(d)
    rec: dict = {"arm": arm, "protocol": "CAMPAIGN_IV_PROTOCOL.md A4", "producer": PRODUCER}

    if arm == "det":
        import baseline

        t0 = time.perf_counter()
        outs = baseline.run(rows, d)
        secs = time.perf_counter() - t0
        rec["items"] = [
            {
                "id": r["id"],
                "split": r["split"],
                "business": r["business"],
                "raw": o,
                "output": o,
                "correct": ws2.correct(o, r["expected"]),
            }
            for r, o in zip(rows, outs, strict=True)
        ]
        rec["cost"] = {
            "per_query_s": secs / len(rows),
            "gen_s": secs,
            "one_time_s": 0.0,
            "rss_after_setup_mb": rss_mb(),
            "peak_rss_mb": peak_mb(),
            "weight_bytes": 0,
        }
        rec["identity"] = None
        rec["code_digest"] = ws2.sha_file(HERE.parent / "ws2" / "baseline.py")
        write(out, arm, rec)
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer

    quant = "-q" in arm  # "-q" registered in A4; "-qc" exploratory, added in A4.1
    per_channel = "-qc" in arm
    large = arm.startswith("L-")
    model_id, revision = LARGE if large else SMALL
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    retr = ws2.Retriever(d)
    t_setup = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.float32).eval()
    ops: list = []
    one_time = 0.0
    if arm.startswith("S-LR"):
        from peft import PeftModel

        seed = int(arm.rsplit("-s", 1)[1])
        adir, op, ws2rec = verified_adapter(ws2_raw, seed)
        model = PeftModel.from_pretrained(model, str(adir)).eval()
        if quant:
            model = model.merge_and_unload().eval()
        ops.append(("adapter", op["artifacts"], op["params"]))
        one_time += ws2rec["cost"]["training_s"]
        rec["ws2_reference"] = {"arm": f"lora+retrieval-s{seed}", "items": {i["id"]: i["raw"] for i in ws2rec["items"]}}
        shots = 0  # the adapters were trained on zero-shot retrieval prompts
    elif arm == "S-R":
        ws2rec = json.loads((ws2_raw / "retrieval.json").read_text())
        shots = ws2rec["selection"]["chosen_shots"]
        one_time += ws2rec["selection"]["search_s"]
        rec["ws2_reference"] = {"arm": "retrieval", "items": {i["id"]: i["raw"] for i in ws2rec["items"]}}
    elif arm == "L-R":
        cal = [r | {"split": "calibrate"} for r in d["calibrate"]]
        t0 = time.perf_counter()
        scores = {}
        for k in (0, 2):
            ps = [
                tok.apply_chat_template(
                    ws2.messages(d, r, "retrieval", k, retr), tokenize=False, add_generation_prompt=True
                )
                for r in cal
            ]
            raw, _, _ = ws2.chat_generate(model, tok, ps)
            scores[k] = sum(ws2.correct(ws2.postprocess(x), r["expected"]) for x, r in zip(raw, cal, strict=True))
        shots = max(scores, key=lambda k: (scores[k], -k))
        search_s = time.perf_counter() - t0
        one_time += search_s
        rec["selection"] = {"calibration_correct": scores, "n": len(cal), "chosen_shots": shots, "search_s": search_s}
        print("L-R calibration", scores, "->", shots, flush=True)
    elif arm in ("L-R-q", "L-R-qc"):
        lr = json.loads((out / "L-R.json").read_text())
        shots = lr["selection"]["chosen_shots"]
        one_time += lr["selection"]["search_s"]
        rec["selection"] = {"from": "L-R", "chosen_shots": shots}
    else:
        raise SystemExit(f"unknown arm {arm}")
    if per_channel:
        from torch.ao.quantization import per_channel_dynamic_qconfig

        spec_q = {
            n: per_channel_dynamic_qconfig
            for n, m in model.named_modules()
            if isinstance(m, torch.nn.Linear) and n != "lm_head"
        }
        torch.ao.quantization.quantize_dynamic(model, spec_q, dtype=torch.qint8, inplace=True)
    elif quant:
        torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
    import gc

    gc.collect()
    setup_s = time.perf_counter() - t_setup
    base, runtime = base_identity(tok, model_id, revision, INT8_PC if per_channel else INT8 if quant else "float32")
    spec = ws2.template_spec(d, "retrieval", shots)
    ops += [ws2.prompt_op(spec), ws2.retrieval_op(d)]
    ident = ws2.identity(f"ws3-{arm.rsplit('-s', 1)[0] if 'LR' in arm else arm}", base, runtime, ops)
    ps = [
        tok.apply_chat_template(
            ws2.messages(d, r, "retrieval", shots, retr), tokenize=False, add_generation_prompt=True
        )
        for r in rows
    ]
    rss_setup = rss_mb()
    raw, gen_s, ntok = ws2.chat_generate(model, tok, ps)
    rec["items"] = score(rows, raw)
    rec["identity"] = ident.manifest()
    rec["identity_digest"] = ident.digest
    rec["shots"] = shots
    rec["output_tokens_per_query"] = sum(ntok) / len(ntok)
    rec["prompt_tokens_per_query"] = sum(len(tok(p).input_ids) for p in ps) / len(ps)
    rec["cost"] = {
        "per_query_s": gen_s / len(ps),
        "gen_s": gen_s,
        "setup_s": setup_s,
        "one_time_s": one_time,
        "rss_after_setup_mb": rss_setup,
        "peak_rss_mb": peak_mb(),
        "weight_bytes": weight_bytes(model),
    }
    ref = rec.pop("ws2_reference", None)
    if ref and not quant:  # determinism check against the WS2 run of the same configuration
        same = [ref["items"][i["id"]] == i["raw"] for i in rec["items"]]
        rec["ws2_determinism"] = {"reference_arm": ref["arm"], "identical_raw": sum(same), "n": len(same)}
    write(out, arm, rec)


def write(out: Path, arm: str, rec: dict) -> None:
    (out / f"{arm}.json").write_text(json.dumps(rec, indent=1, allow_nan=False, ensure_ascii=False) + "\n")
    print(arm, sum(i["correct"] for i in rec["items"]), "/", len(rec["items"]), rec["cost"], flush=True)


if __name__ == "__main__":
    main()
