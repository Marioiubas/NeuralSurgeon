"""Campaign IV WS3f: plural-fixed retrieval on messier synthetic text (amendment A14).

    python eff_f.py ARM WS3F_DATA WS3B_RAW WS3C_RAW OUT

ARM: RC (k3), RN (norm-k3), R8 (k8), RG (tri-k3) on the configuration of record (1.5B + WS3c
seed-0 adapter, merged, bf16, zero-shot), and PN (1.5B prompt, bf16, WS3's shots, norm-k3). The
harness is WS3e's (eff_e.py): the same prompts, generation, scoring and cost measurements; only
the retriever differs, and tri-k3 is new here.
"""

from __future__ import annotations

import gc
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ws3e"))

import eff_e  # noqa: E402
from eff_e import eff, eff_b, eff_c, ws2  # noqa: E402

PRODUCER = "campaign4-ws3f-runner"
PROTOCOL = "CAMPAIGN_IV_PROTOCOL.md A14"
ARMS = {
    "RC": ("record", "k3"),
    "RN": ("record", "norm-k3"),
    "R8": ("record", "k8"),
    "RG": ("record", "tri-k3"),
    "PN": ("prompt", "norm-k3"),
}
RETRIEVER_NAMES = (*eff_e.RETRIEVERS, "tri-k3")


def trigrams(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        t = f"#{eff_e.norm_token(w)}#"
        out += [t[i : i + 3] for i in range(len(t) - 2)]
    return out


class TriBM25:
    """WS2's BM25 formula (k1 = 1.5, b = 0.75) over character 3-gram bags."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.tf = [Counter(trigrams(d)) for d in docs]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / len(docs)
        df = Counter(g for t in self.tf for g in t)
        n = len(docs)
        self.idf = {g: math.log(1 + (n - c + 0.5) / (c + 0.5)) for g, c in df.items()}
        self.k1, self.b = k1, b

    def top(self, q: str, k: int = 3) -> list[str]:
        qs = trigrams(q)
        sc = []
        for i, t in enumerate(self.tf):
            s = 0.0
            for g in qs:
                if g in t:
                    s += (
                        self.idf[g]
                        * t[g]
                        * (self.k1 + 1)
                        / (t[g] + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
                    )
            sc.append(s)
        return [self.docs[i] for i in sorted(range(len(sc)), key=lambda i: -sc[i])[:k]]


class TriRetriever(ws2.Retriever):
    def __init__(self, d: dict):
        super().__init__(d)
        self.name, self.k = "tri-k3", 3
        self.index = {b: TriBM25(rows) for b, rows in self.rows.items()}

    def top(self, biz: str, email: str, k: int | None = None) -> list[str]:
        return self.index[biz].top(email, self.k if k is None else k)

    def op(self, d: dict) -> tuple[str, dict, dict]:
        cfg = {
            "index": "bm25-char3",
            "k": 3,
            "k1": 1.5,
            "b": 0.75,
            "scope": "per-business catalog",
            "row": "product: sku",
            "token_normalization": "A13 plural rule, then #tok# 3-grams",
        }
        store = ws2.sha_bytes(ws2.canon(d["catalogs"]).encode())
        return ("retrieval", {"store": store, "retrieval_config": ws2.sha_bytes(ws2.canon(cfg).encode())}, {"k": 3})


def make_retriever(d: dict, name: str):
    return TriRetriever(d) if name == "tri-k3" else eff_e.Retriever(d, name)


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
    retr = make_retriever(d, rname)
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
    else:  # PN: WS3's selected shots
        ref = json.loads((ws3b_raw / "L-R-bf16.json").read_text())
        shots, one_time = ref["shots"], ref["cost"]["one_time_s"]
    model = eff_b.apply_scheme(model, "bf16")
    gc.collect()
    setup_s = time.perf_counter() - t_setup
    base, runtime = eff.base_identity(tok, model_id, revision, eff_b.SCHEMES["bf16"])
    ops += [ws2.prompt_op(ws2.template_spec(d, "retrieval", shots)), retr.op(d)]
    ident = ws2.identity(f"ws3f-{arm}", base, runtime, ops)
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
        it["ptype"] = r.get("ptype")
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
