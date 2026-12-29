"""Campaign IV WS3e: does fixing retrieval lift the configuration of record? (amendment A13)

    python eff_e.py ARM WS3E_DATA WS3B_RAW WS3C_RAW OUT

ARM: RC, RN, R8 (configuration of record = 1.5B + WS3c seed-0 adapter, merged, bf16, zero-shot,
with retrievers k3, norm-k3, k8) and PN (1.5B prompt, bf16, WS3's shots, norm-k3). The harness
is WS3d's (eff_d.py -> eff_c.py): the same prompts, generation, scoring and cost measurements.
Only the retriever differs between arms.
"""

from __future__ import annotations

import gc
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ws3c"))

import eff_c  # noqa: E402  (puts the WS3, WS3b and WS2 helpers on the path)
from eff_c import eff, eff_b, ws2  # noqa: E402

PRODUCER = "campaign4-ws3e-runner"
PROTOCOL = "CAMPAIGN_IV_PROTOCOL.md A13"
ARMS = {"RC": ("record", "k3"), "RN": ("record", "norm-k3"), "R8": ("record", "k8"), "PN": ("prompt", "norm-k3")}
RETRIEVERS = {"k3": (False, 3), "norm-k3": (True, 3), "k8": (False, 8)}


def norm_token(w: str) -> str:
    """A13's plural rule: "es" after ch/sh/s/x is dropped; otherwise a final "s" (not "ss") is."""
    if w.endswith("es") and w[:-2].endswith(("ch", "sh", "s", "x")):
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def norm_text(t: str) -> str:
    return " ".join(norm_token(w) for w in re.findall(r"[a-z0-9]+", t.lower()))


class Retriever(ws2.Retriever):
    """WS2's per-business BM25; optionally token-normalized on both sides, with a fixed k."""

    def __init__(self, d: dict, name: str):
        from compare_facts import BM25

        super().__init__(d)
        self.name = name
        self.norm, self.k = RETRIEVERS[name]
        if self.norm:
            self.back = {b: {norm_text(r): r for r in rows} for b, rows in self.rows.items()}
            for b, m in self.back.items():
                assert len(m) == len(self.rows[b]), "normalized rows must stay distinct"
            self.index = {b: BM25(list(m)) for b, m in self.back.items()}

    def top(self, biz: str, email: str, k: int | None = None) -> list[str]:
        k = self.k if k is None else k
        if not self.norm:
            return self.index[biz].top(email, k)
        return [self.back[biz][r] for r in self.index[biz].top(norm_text(email), k)]

    def op(self, d: dict) -> tuple[str, dict, dict]:
        cfg = {
            "index": "bm25",
            "k": self.k,
            "k1": 1.5,
            "b": 0.75,
            "scope": "per-business catalog",
            "row": "product: sku",
            "token_normalization": "A13 plural rule" if self.norm else None,
        }
        store = ws2.sha_bytes(ws2.canon(d["catalogs"]).encode())
        return (
            "retrieval",
            {"store": store, "retrieval_config": ws2.sha_bytes(ws2.canon(cfg).encode())},
            {"k": self.k},
        )


def main() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    arm = sys.argv[1]
    data, ws3b_raw, ws3c_raw, out = (Path(x) for x in sys.argv[2:6])
    if arm not in ARMS:
        raise SystemExit(f"unknown arm {arm}")
    kind, rname = ARMS[arm]
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(ws2.THREADS)
    d = ws2.load(data)
    rows = ws2.test_rows(d)
    model_id, revision = eff.LARGE
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    retr = Retriever(d, rname)
    rec: dict = {"arm": arm, "protocol": PROTOCOL, "producer": PRODUCER, "scheme": "bf16", "retriever": rname}
    t_setup = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.float32).eval()
    ops: list = []
    if kind == "record":
        from peft import PeftModel

        adir, trec = eff_c.verified_large_adapter(ws3c_raw, 0)
        model = PeftModel.from_pretrained(model, str(adir)).eval().merge_and_unload().eval()
        params = {"r": trec["lora"]["r"], "alpha": trec["lora"]["alpha"], "seed": 0, "train_data": trec["train_data"]}
        ops.append(("adapter", trec["artifacts"], params))
        shots, one_time = 0, trec["train_s"]
    else:  # PN: WS3's selected shots, as WS3d's L-R-bf16
        ref = json.loads((ws3b_raw / "L-R-bf16.json").read_text())
        shots, one_time = ref["shots"], ref["cost"]["one_time_s"]
    model = eff_b.apply_scheme(model, "bf16")
    gc.collect()
    setup_s = time.perf_counter() - t_setup
    base, runtime = eff.base_identity(tok, model_id, revision, eff_b.SCHEMES["bf16"])
    ops += [ws2.prompt_op(ws2.template_spec(d, "retrieval", shots)), retr.op(d)]
    ident = ws2.identity(f"ws3e-{arm}", base, runtime, ops)
    ps = [
        tok.apply_chat_template(
            ws2.messages(d, r, "retrieval", shots, retr), tokenize=False, add_generation_prompt=True
        )
        for r in rows
    ]
    rss_setup = eff.rss_mb()
    raw, gen_s, ntok = ws2.chat_generate(model, tok, ps)
    items = eff.score(rows, raw)
    for it, r in zip(items, rows, strict=True):
        gold = r["expected"][d["businesses"][r["business"]]["keys"]["sku"]]
        it["gold_retrieved"] = any(x.endswith(": " + gold) for x in retr.top(r["business"], r["email"]))
    rec["items"] = items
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
