"""Campaign IV WS3b: int8 follow-up on the WS2 extraction task (protocol amendment A6).

    PYTHONPATH=<torchao 0.18.0 dir> python eff_b.py ARM WS2_DATA WS2_RAW WS3_RAW OUT

ARM: S-LR-ref-s0, S-LR-{w8,w8a8,bf16}-s{0,1,2}, L-R-ref, L-R-{w8,w8a8,bf16}.
The harness is WS3's (experiments/campaign4/ws3/eff.py): the same prompts, shots,
generation, scoring and cost measurements. The only change is the precision scheme.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ws3"))

import eff  # noqa: E402  (WS3 harness; it puts the WS2 helpers on the path)
from eff import ws2  # noqa: E402

PRODUCER = "campaign4-ws3b-runner"
SCHEMES = {
    "ref": "float32",
    "w8": "torchao Int8WeightOnlyConfig (int8 per-channel weights, float32 compute)",
    "w8a8": "torchao Int8DynamicActivationInt8WeightConfig (int8 per-token activations, int8 weights)",
    "bf16": "bfloat16",
}


def tensor_bytes(v) -> int:
    """Bytes of a tensor, looking inside tensor subclasses (torchao) at their stored tensors."""
    import torch

    if hasattr(v, "__tensor_flatten__") and type(v) is not torch.Tensor and not isinstance(v, torch.nn.Parameter):
        names, _ = v.__tensor_flatten__()
        return sum(tensor_bytes(getattr(v, n)) for n in names)
    if isinstance(v, torch.nn.Parameter) and hasattr(v.data, "__tensor_flatten__") and type(v.data) is not torch.Tensor:
        return tensor_bytes(v.data)
    return v.numel() * v.element_size()


def weight_bytes(model) -> int:
    seen, total = set(), 0
    for _, t in [*model.named_parameters(remove_duplicate=True), *model.named_buffers()]:
        if id(t) in seen:
            continue
        seen.add(id(t))
        total += tensor_bytes(t)
    return total


def apply_scheme(model, scheme: str):
    import torch

    if scheme == "ref":
        return model
    if scheme == "bf16":
        return model.to(torch.bfloat16)
    import torchao.quantization as q

    cfg = q.Int8WeightOnlyConfig() if scheme == "w8" else q.Int8DynamicActivationInt8WeightConfig()
    q.quantize_(model, cfg)
    return model


def parse(arm: str) -> tuple[bool, str, int | None]:
    large = arm.startswith("L-R")
    parts = arm.split("-")
    if large:
        return True, parts[2], None
    return False, parts[2], int(parts[3][1:])


def main() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    arm = sys.argv[1]
    data, ws2_raw, ws3_raw, out = (Path(x) for x in sys.argv[2:6])
    out.mkdir(parents=True, exist_ok=True)
    large, scheme, seed = parse(arm)
    if scheme not in SCHEMES:
        raise SystemExit(f"unknown scheme in {arm}")
    torch.set_num_threads(ws2.THREADS)
    d = ws2.load(data)
    rows = ws2.test_rows(d)
    model_id, revision = eff.LARGE if large else eff.SMALL
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    retr = ws2.Retriever(d)
    rec: dict = {"arm": arm, "protocol": "CAMPAIGN_IV_PROTOCOL.md A6", "producer": PRODUCER, "scheme": scheme}
    t_setup = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.float32).eval()
    ops: list = []
    if large:
        ws3rec = json.loads((ws3_raw / "L-R.json").read_text())
        shots, one_time, ref_arm = ws3rec["shots"], ws3rec["cost"]["one_time_s"], "L-R"
    else:
        from peft import PeftModel

        adir, op, ws2rec = eff.verified_adapter(ws2_raw, seed)
        model = PeftModel.from_pretrained(model, str(adir)).eval()
        if scheme != "ref":
            model = model.merge_and_unload().eval()
        ops.append(("adapter", op["artifacts"], op["params"]))
        shots, one_time, ref_arm = 0, ws2rec["cost"]["training_s"], f"S-LR-s{seed}"
        ws3rec = json.loads((ws3_raw / f"{ref_arm}.json").read_text())
    model = apply_scheme(model, scheme)
    gc.collect()
    setup_s = time.perf_counter() - t_setup
    import torchao

    base, runtime = eff.base_identity(tok, model_id, revision, SCHEMES[scheme])
    runtime["library_versions"] = {**runtime["library_versions"], "torchao": torchao.__version__}
    ops += [ws2.prompt_op(ws2.template_spec(d, "retrieval", shots)), ws2.retrieval_op(d)]
    ident = ws2.identity(f"ws3b-{arm.rsplit('-s', 1)[0] if seed is not None else arm}", base, runtime, ops)
    ps = [
        tok.apply_chat_template(
            ws2.messages(d, r, "retrieval", shots, retr), tokenize=False, add_generation_prompt=True
        )
        for r in rows
    ]
    rss_setup = eff.rss_mb()
    raw, gen_s, ntok = ws2.chat_generate(model, tok, ps)
    rec["items"] = eff.score(rows, raw)
    rec["identity"] = ident.manifest()
    rec["identity_digest"] = ident.digest
    rec["shots"] = shots
    rec["fp32_counterpart"] = ref_arm
    rec["output_tokens_per_query"] = sum(ntok) / len(ntok)
    rec["cost"] = {
        "per_query_s": gen_s / len(ps),
        "gen_s": gen_s,
        "setup_s": setup_s,
        "one_time_s": one_time,
        "rss_after_setup_mb": rss_setup,
        "peak_rss_mb": eff.peak_mb(),
        "weight_bytes": weight_bytes(model),
    }
    if scheme == "ref":
        ref = {i["id"]: i["raw"] for i in ws3rec["items"]}
        same = [ref[i["id"]] == i["raw"] for i in rec["items"]]
        rec["ws3_determinism"] = {"reference_arm": ref_arm, "identical_raw": sum(same), "n": len(same)}
    (out / f"{arm}.json").write_text(json.dumps(rec, indent=1, allow_nan=False, ensure_ascii=False) + "\n")
    print(arm, sum(i["correct"] for i in rec["items"]), "/", len(rows), rec["cost"], flush=True)


if __name__ == "__main__":
    main()
