"""Campaign IV WS3d: fresh-item check of the 0.90 floor (protocol amendment A12).

    python eff_d.py ARM WS3D_DATA WS2_RAW WS3B_RAW WS3C_RAW OUT

ARM: L-LR-bf16-s{0,1,2}, L-R-bf16, S-LR-bf16-s0. The harness is WS3c's (eff_c.py, itself
WS3/WS3b's): the same prompts, retrieval, generation, scoring and cost measurements. 1.5B
adapters are read from WS3C_RAW and verified against their training records; outputs go to OUT.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ws3c"))

import eff_c  # noqa: E402  (puts the WS3, WS3b and WS2 helpers on the path)
from eff_c import eff, eff_b, ws2  # noqa: E402

PRODUCER = "campaign4-ws3d-runner"
PROTOCOL = "CAMPAIGN_IV_PROTOCOL.md A12"
ARMS = ("L-LR-bf16-s0", "L-LR-bf16-s1", "L-LR-bf16-s2", "L-R-bf16", "S-LR-bf16-s0")


def main() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    arm = sys.argv[1]
    data, ws2_raw, ws3b_raw, ws3c_raw, out = (Path(x) for x in sys.argv[2:7])
    if arm not in ARMS:
        raise SystemExit(f"unknown arm {arm}")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(ws2.THREADS)
    d = ws2.load(data)
    rows = ws2.test_rows(d)
    large = arm.startswith("L-")
    model_id, revision = eff.LARGE if large else eff.SMALL
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    retr = ws2.Retriever(d)
    rec: dict = {"arm": arm, "protocol": PROTOCOL, "producer": PRODUCER, "scheme": "bf16"}
    t_setup = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.float32).eval()
    ops: list = []
    from peft import PeftModel

    if arm.startswith("L-LR"):
        seed = int(arm.rsplit("-s", 1)[1])
        adir, trec = eff_c.verified_large_adapter(ws3c_raw, seed)
        model = PeftModel.from_pretrained(model, str(adir)).eval().merge_and_unload().eval()
        params = {
            "r": trec["lora"]["r"],
            "alpha": trec["lora"]["alpha"],
            "seed": seed,
            "train_data": trec["train_data"],
        }
        ops.append(("adapter", trec["artifacts"], params))
        shots, one_time = 0, trec["train_s"]
    elif arm == "S-LR-bf16-s0":
        adir, op, ws2rec = eff.verified_adapter(ws2_raw, 0)
        model = PeftModel.from_pretrained(model, str(adir)).eval().merge_and_unload().eval()
        ops.append(("adapter", op["artifacts"], op["params"]))
        shots, one_time = 0, ws2rec["cost"]["training_s"]
    else:  # L-R-bf16: WS3's selected shots
        ref = json.loads((ws3b_raw / "L-R-bf16.json").read_text())
        shots, one_time = ref["shots"], ref["cost"]["one_time_s"]
    model = eff_b.apply_scheme(model, "bf16")
    gc.collect()
    setup_s = time.perf_counter() - t_setup
    base, runtime = eff.base_identity(tok, model_id, revision, eff_b.SCHEMES["bf16"])
    ops += [ws2.prompt_op(ws2.template_spec(d, "retrieval", shots)), ws2.retrieval_op(d)]
    ident = ws2.identity(f"ws3d-{arm.rsplit('-s', 1)[0] if 'LR' in arm else arm}", base, runtime, ops)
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
    (out / f"{arm}.json").write_text(json.dumps(rec, indent=1, allow_nan=False, ensure_ascii=False) + "\n")
    print(arm, sum(i["correct"] for i in rec["items"]), "/", len(rows), rec["cost"], flush=True)


if __name__ == "__main__":
    main()
