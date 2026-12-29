"""Campaign IV WS3c: a 1.5B adapter and a fixed-reference decision rule (protocol amendment A11).

    python eff_c.py ARM WS2_DATA WS2_RAW WS3B_RAW OUT

ARM is one of:
  train-s{0,1,2}         train a 1.5B LoRA adapter with the WS2 recipe (writes OUT/train-s{n}.json)
  L-LR-s{0,1,2}          1.5B + that adapter (unmerged) + zero-shot retrieval, fp32
  L-LR-bf16-s{0,1,2}     the same adapter merged, then bf16
  S-LR-bf16-s0, L-R-bf16 WS3b arms re-timed in this batch (output must match WS3b byte for byte)

The harness is WS3/WS3b's (experiments/campaign4/ws3/eff.py, ws3b/eff_b.py): the same prompts,
retrieval, generation, scoring and cost measurements. Each arm runs in its own process.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ws3b"))
sys.path.insert(0, str(HERE.parent / "ws3"))

import eff  # noqa: E402  (WS3 harness; puts the WS2 helpers on the path)
import eff_b  # noqa: E402  (WS3b precision helpers; torchao is only imported inside its main)
from eff import ws2  # noqa: E402

PRODUCER = "campaign4-ws3c-runner"
PROTOCOL = "CAMPAIGN_IV_PROTOCOL.md A11"


def train_rows(d: dict) -> list[dict]:
    retr = ws2.Retriever(d)
    return [
        {
            "messages": [
                *ws2.messages(d, r, "retrieval", 0, retr),
                {"role": "assistant", "content": json.dumps(r["expected"])},
            ]
        }
        for r in d["train"]
    ]


def train(seed: int, d: dict, out: Path) -> None:
    import torch

    from neuralsurgeon.tune import lora
    from neuralsurgeon.tune.base import load_base

    model_id, revision = eff.LARGE
    torch.set_num_threads(ws2.THREADS)
    torch.manual_seed(seed)
    rows = train_rows(d)
    base = load_base(model_id, revision=revision, dtype=torch.float32, register=False)
    cfg = ws2.LORA | ({"epochs": 1} if ws2.SMOKE else {})
    t0 = time.perf_counter()
    res = lora(
        base,
        rows,
        **cfg,
        seed=seed,
        runs_dir=str(out / "runs"),
        run=f"l-lora-retrieval-s{seed}",
        register=False,
        verbose=False,
    )
    train_s = time.perf_counter() - t0
    adir = Path(res.adapter_dir)
    rec = {
        "arm": f"train-s{seed}",
        "protocol": PROTOCOL,
        "producer": PRODUCER,
        "model": model_id,
        "revision": revision,
        "seed": seed,
        "lora": cfg,
        "train_data": ws2.sha_bytes(ws2.canon(rows).encode()),
        "n_train_rows": len(rows),
        "train_s": train_s,
        "train_loss": res.train_loss,
        "eval_loss": res.eval_loss,
        "train_ok": res.ok,
        "findings": res.findings,
        "adapter_dir": str(adir.relative_to(out)),
        "artifacts": {
            "adapter_weights": ws2.sha_file(adir / "adapter_model.safetensors"),
            "adapter_config": ws2.sha_file(adir / "adapter_config.json"),
        },
        "adapter_bytes": sum(x.stat().st_size for x in adir.rglob("*") if x.is_file()),
        "peak_rss_mb": eff.peak_mb(),
    }
    (out / f"train-s{seed}.json").write_text(json.dumps(rec, indent=1, allow_nan=False) + "\n")
    print(rec["arm"], "train_s", round(train_s), "loss", res.train_loss, res.eval_loss, "ok", res.ok, flush=True)


def verified_large_adapter(out: Path, seed: int) -> tuple[Path, dict]:
    rec = json.loads((out / f"train-s{seed}.json").read_text())
    adir = out / rec["adapter_dir"]
    got = {
        "adapter_weights": ws2.sha_file(adir / "adapter_model.safetensors"),
        "adapter_config": ws2.sha_file(adir / "adapter_config.json"),
    }
    if got != rec["artifacts"]:
        raise RuntimeError(f"1.5B adapter s{seed} does not match its training record: {got} != {rec['artifacts']}")
    return adir, rec


def main() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    arm = sys.argv[1]
    data, ws2_raw, ws3b_raw, out = (Path(x) for x in sys.argv[2:6])
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(ws2.THREADS)
    d = ws2.load(data)
    if arm.startswith("train-s"):
        train(int(arm.rsplit("-s", 1)[1]), d, out)
        return

    rows = ws2.test_rows(d)
    large = arm.startswith("L-")
    scheme = "bf16" if "bf16" in arm else "ref"
    model_id, revision = eff.LARGE if large else eff.SMALL
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    retr = ws2.Retriever(d)
    rec: dict = {"arm": arm, "protocol": PROTOCOL, "producer": PRODUCER, "scheme": scheme}
    t_setup = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.float32).eval()
    ops: list = []
    ws3b_ref = None
    if arm.startswith("L-LR"):
        from peft import PeftModel

        seed = int(arm.rsplit("-s", 1)[1])
        adir, trec = verified_large_adapter(out, seed)
        model = PeftModel.from_pretrained(model, str(adir)).eval()
        if scheme != "ref":
            model = model.merge_and_unload().eval()
        ops.append(
            (
                "adapter",
                trec["artifacts"],
                {
                    "r": trec["lora"]["r"],
                    "alpha": trec["lora"]["alpha"],
                    "seed": seed,
                    "train_data": trec["train_data"],
                },
            )
        )
        shots, one_time = 0, trec["train_s"]
    elif arm == "S-LR-bf16-s0":
        from peft import PeftModel

        adir, op, ws2rec = eff.verified_adapter(ws2_raw, 0)
        model = PeftModel.from_pretrained(model, str(adir)).eval().merge_and_unload().eval()
        ops.append(("adapter", op["artifacts"], op["params"]))
        shots, one_time = 0, ws2rec["cost"]["training_s"]
        ws3b_ref = json.loads((ws3b_raw / "S-LR-bf16-s0.json").read_text())
    elif arm == "L-R-bf16":
        ws3b_ref = json.loads((ws3b_raw / "L-R-bf16.json").read_text())
        shots, one_time = ws3b_ref["shots"], ws3b_ref["cost"]["one_time_s"]
    else:
        raise SystemExit(f"unknown arm {arm}")
    model = eff_b.apply_scheme(model, scheme)
    gc.collect()
    setup_s = time.perf_counter() - t_setup
    base, runtime = eff.base_identity(tok, model_id, revision, eff_b.SCHEMES[scheme])
    ops += [ws2.prompt_op(ws2.template_spec(d, "retrieval", shots)), ws2.retrieval_op(d)]
    ident = ws2.identity(f"ws3c-{arm.rsplit('-s', 1)[0] if 'LR' in arm else arm}", base, runtime, ops)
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
    rec["output_tokens_per_query"] = sum(ntok) / len(ntok)
    rec["cost"] = {
        "per_query_s": gen_s / len(ps),
        "gen_s": gen_s,
        "setup_s": setup_s,
        "one_time_s": one_time,
        "rss_after_setup_mb": rss_setup,
        "peak_rss_mb": eff.peak_mb(),
        "weight_bytes": eff_b.weight_bytes(model),
    }
    if ws3b_ref is not None:
        ref = {i["id"]: i["raw"] for i in ws3b_ref["items"]}
        same = [ref.get(i["id"]) == i["raw"] for i in rec["items"]]
        rec["ws3b_determinism"] = {"reference_arm": ws3b_ref["arm"], "identical_raw": sum(same), "n": len(same)}
    (out / f"{arm}.json").write_text(json.dumps(rec, indent=1, allow_nan=False, ensure_ascii=False) + "\n")
    print(arm, sum(i["correct"] for i in rec["items"]), "/", len(rows), rec["cost"], flush=True)


if __name__ == "__main__":
    main()
