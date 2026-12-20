"""Campaign III, WS5: business facts by prompting, retrieval, LoRA and a hybrid, on the
same 50 test facts, paraphrases and held-out questions as WS4 (surgery3.py).

    python compare_facts.py DATA_DIR WS4_DIR OUT.json [--threads 2] [--smoke]

Arms: base, prompt_all (all statements in the prompt), retrieval (BM25 top 3 over
the 58 statements), lora_facts (LoRA on the 50 edit prompts; epochs chosen on the
calibration facts), hybrid (retrieval + WS4's gated memory). Updates: 10 facts
changed to their alternative value (store edited; LoRA retrained).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import weight_edit as we  # noqa: E402
from evaluation import answer_match, first_clause, norm_text, rate, wilson  # noqa: E402
from surgery3 import GEN, Gated  # noqa: E402

from neuralsurgeon.store import json_safe  # noqa: E402


def toks(t):
    return re.findall(r"[a-z0-9]+", t.lower())


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = docs
        self.tf = [Counter(toks(d)) for d in docs]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / len(docs)
        df = Counter(w for t in self.tf for w in t)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.k1, self.b = k1, b

    def top(self, q, k=3):
        qs = toks(q)
        sc = []
        for i, t in enumerate(self.tf):
            s = 0.0
            for w in qs:
                if w in t:
                    s += (
                        self.idf[w]
                        * t[w]
                        * (self.k1 + 1)
                        / (t[w] + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
                    )
            sc.append(s)
        return [self.docs[i] for i in sorted(range(len(sc)), key=lambda i: -sc[i])[:k]]


class Precomputed:
    """Generations made elsewhere (a LoRA child process), looked up by prompt."""

    def __init__(self, text: dict, sec_per_query: float):
        self.text, self.sec_per_query = text, sec_per_query


def prompts_of(f):
    return [f["edit"], *f["para"], *f["heldout"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("ws4", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--revision", default="7ae557604adf67be50417f59c2c2f167def9a775")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--first", type=int, default=50, help="use the first N test facts (replication runs use 10)")
    ap.add_argument("--no-lora", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from neuralsurgeon.tune.memcheck import check_load

    t_start = time.time()
    mem = check_load(a.model, revision=a.revision, dtype=torch.float32, device="cpu")
    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, revision=a.revision, dtype=torch.float32).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    data = json.loads((a.data / "facts.json").read_text())
    calib, test, neighbours = data["calibration"], data["test"][: a.first], data["neighbours"]
    if a.smoke:
        test, neighbours = test[:4], neighbours[:4]
    alt_n = min(10, len(test))
    pool = {}
    for f in calib + data["test"]:
        pool.setdefault(f["relation"], set()).update([f["target"], f["alt"]])
    store = [f["statement"] for f in calib + data["test"]]
    log = {
        "model": a.model,
        "revision": a.revision,
        "memcheck": mem,
        "n_facts": len(test),
        "protocol": "docs/research/CAMPAIGN_III_PROTOCOL.md#ws5",
    }

    def dump():
        a.out.write_text(json.dumps(json_safe(log), indent=1, allow_nan=False) + "\n")

    def gen(ps, m=model):
        if isinstance(m, Precomputed):  # outputs generated in a LoRA child process
            return [m.text[p] for p in ps], m.sec_per_query * len(ps)
        t0 = time.perf_counter()
        out = we.greedy(m, tok, ps, GEN, batch=8)
        return out, time.perf_counter() - t0

    def ptoks(ps):
        return sum(len(tok(p, add_special_tokens=False).input_ids) for p in ps) / len(ps)

    ref_neigh, _ = gen(neighbours)

    def score(fs, gens, targets):
        rows, k = [], 0
        for f, t in zip(fs, targets, strict=True):
            n = len(prompts_of(f))
            g = gens[k : k + n]
            k += n
            m = [answer_match(x, t, sorted(pool[f["relation"]])) for x in g]
            old = [answer_match(x, f["target"])["contains_target"] for x in g] if t != f["target"] else None
            rows.append(
                {
                    "subject": f["subject"],
                    "target": t,
                    "efficacy": m[0]["hit"],
                    "para": [x["hit"] for x in m[1:4]],
                    "heldout": [x["hit"] for x in m[4:]],
                    "contradictions": sum(bool(x["contradiction"]) for x in m),
                    "old_anywhere": any(old) if old else None,
                    "gens": g,
                }
            )
        held = [p for r in rows for p in r["heldout"]]
        qa = [p for r in rows for p in r["para"] + r["heldout"]]
        return {
            "efficacy": rate(r["efficacy"] for r in rows),
            "paraphrase": rate(p for r in rows for p in r["para"]),
            "heldout": rate(held),
            "heldout_ci95": wilson(sum(held), len(held)),
            "para_and_heldout": rate(qa),
            "para_and_heldout_n": len(qa),
            "contradicting_outputs": sum(r["contradictions"] for r in rows),
            "facts": rows,
        }

    def locality(ctx_fn, m=model):
        ps = [ctx_fn(p) + p for p in neighbours]
        g, _ = gen(ps, m)
        tg = [norm_text(f["target"]) for f in test]
        same = [norm_text(first_clause(x)) == norm_text(first_clause(y)) for x, y in zip(g, ref_neigh, strict=True)]
        leak = sum(
            any(t in norm_text(x) for t in tg) and not any(t in norm_text(y) for t in tg)
            for x, y in zip(g, ref_neigh, strict=True)
        )
        return {"neighbour_unchanged": rate(same), "neighbour_leak": leak}

    def run_arm(name, ctx_fn, m=model, targets=None, fs=None, extra=None):
        fs = fs or test
        targets = targets or [f["target"] for f in fs]
        ps = [ctx_fn(p) + p for f in fs for p in prompts_of(f)]
        g, secs = gen(ps, m)
        r = score(fs, g, targets)
        r |= {"seconds": secs, "seconds_per_query": secs / len(ps), "prompt_tokens_per_query": ptoks(ps)}
        if fs is test and targets == [f["target"] for f in test]:
            r["locality"] = locality(ctx_fn, m)
        log.setdefault("arms", {})[name] = r | (extra or {})
        print(
            name,
            {k: v for k, v in r.items() if k in ("efficacy", "paraphrase", "heldout", "seconds_per_query")},
            flush=True,
        )
        dump()
        return r

    # ---- base and prompting
    run_arm("base", lambda p: "")
    all_ctx = "".join(f"Fact: {s}\n" for s in store)
    run_arm("prompt_all", lambda p: all_ctx)
    bm = BM25(store)
    t0 = time.perf_counter()
    for _ in range(100):
        bm.top("Who leads Corvane Analytics?")
    log["retrieval_seconds_per_query"] = (time.perf_counter() - t0) / 100

    def retr(p, s=None):
        return "".join(f"Fact: {x}\n" for x in (s or bm).top(p, 3))

    run_arm("retrieval", retr)
    hits = []
    for f in test:
        for p in prompts_of(f)[1:]:
            hits.append(f["statement"] in bm.top(p, 3))
    log["retrieval_recall_at_3"] = rate(hits)

    # updates: the store is edited
    upd_store = list(store)
    for f in test[:alt_n]:
        i = store.index(f["statement"])
        upd_store[i] = f["statement"].replace(f["target"], f["alt"])
    bm_u = BM25(upd_store)
    all_u = "".join(f"Fact: {s}\n" for s in upd_store)
    alts = [f["alt"] for f in test[:alt_n]]
    log["updates"] = {
        "retrieval": dict(run_arm("retrieval_updated", lambda p: retr(p, bm_u), targets=alts, fs=test[:alt_n])),
        "prompt_all": run_arm("prompt_all_updated", lambda p: all_u, targets=alts, fs=test[:alt_n]),
    }
    for k in ("retrieval", "prompt_all"):
        rows = log["updates"][k]["facts"]
        log["updates"][k] = {
            "summary": {x: log["updates"][k][x] for x in ("efficacy", "paraphrase", "heldout")},
            "old_anywhere": sum(bool(r["old_anywhere"]) for r in rows),
        }

    # ---- hybrid: retrieval + WS4 gated memory
    sel_path = a.ws4 / "surgery.json"
    if sel_path.exists():
        sj = json.loads(sel_path.read_text())
        ch = sj["selection"]["chosen"]
        mem_entries = torch.load(a.ws4 / "artifacts" / f"single_L{ch['gated_layer']}.pt")
        g = Gated(model, ch["gated_layer"], ch["gated_tau"])
        for f in test:
            e = mem_entries[f["subject"]]
            g.set(f["subject"], e["k"], e["v"])
        with g:
            run_arm("gated_only", lambda p: "", extra={"layer": ch["gated_layer"], "tau": ch["gated_tau"]})
            run_arm("hybrid_retrieval+gated", retr, extra={"layer": ch["gated_layer"], "tau": ch["gated_tau"]})
    else:
        log["hybrid_status"] = "skipped: WS4 artifacts not found"

    # ---- LoRA on the edit prompts (the same information ROME gets)
    if not a.no_lora:
        from facts import WORLD
        from lora_child import train_and_generate

        def train(rows, epochs, tag, prompts, ppl=False):
            r = train_and_generate(
                {
                    "model": a.model,
                    "revision": a.revision,
                    "threads": a.threads,
                    "rows": rows,
                    "run": f"lora-facts-{tag}",
                    "lora": {
                        "r": 8,
                        "alpha": 16,
                        "lr": 1e-3,
                        "epochs": epochs,
                        "batch_size": 2,
                        "grad_accum": 4,
                        "eval_fraction": 0.0,
                        "seed": 0,
                    },
                    "runs_dir": str(a.out.parent / "runs"),
                    "prompts": {"all": sorted(set(prompts))},
                    "mode": "raw",
                    "max_new": GEN,
                    "ppl_tokens": 8192 if ppl else None,
                }
            )
            texts = dict(zip(sorted(set(prompts)), r["gens"]["all"], strict=True))
            return r, Precomputed(texts, r["gen_seconds"]["all"] / max(1, len(texts)))

        def rows_of(fs, targets=None):
            targets = targets or [f["target"] for f in fs]
            return [{"prompt": f["edit"], "completion": f" {t}."} for f, t in zip(fs, targets, strict=True)]

        cal = {}
        for ep in (5, 10, 20):
            ps = [p for f in calib for p in prompts_of(f)]
            res, m = train(rows_of(calib), ep, f"cal{ep}", ps)
            gg, _ = gen(ps, m)
            sc = score(calib, gg, [f["target"] for f in calib])
            cal[ep] = {
                "paraphrase": sc["paraphrase"],
                "heldout": sc["heldout"],
                "efficacy": sc["efficacy"],
                "seconds": res["prep_seconds"],
                "train_loss": res["train_loss"],
            }
            print("lora cal", ep, cal[ep], flush=True)
        ep = max(cal, key=lambda e: ((cal[e]["paraphrase"] + cal[e]["heldout"]) / 2, -e))
        log["lora_calibration"] = {"grid": cal, "chosen_epochs": ep}
        need = [p for f in test for p in prompts_of(f)] + list(neighbours) + [p for p, _ in WORLD]
        res, m = train(rows_of(test), ep, "test", need, ppl=True)
        run_arm(
            "lora_facts",
            lambda p: "",
            m=m,
            extra={
                "prep_seconds": res["prep_seconds"],
                "epochs": ep,
                "train_loss": res["train_loss"],
                "findings": res["findings"],
                "artifact_bytes": res["artifact_bytes"],
                "train_ok": res["ok"],
            },
        )
        wg, _ = gen([p for p, _ in WORLD], m)
        wb, _ = gen([p for p, _ in WORLD])
        kept = [(p, t) for (p, t), x in zip(WORLD, wb, strict=True) if answer_match(x, t)["hit"]]
        wl = [answer_match(x, t)["hit"] for (p, t), x in zip(WORLD, wg, strict=True) if (p, t) in kept]
        ids = we.wikitext_ids(tok, 8192)
        log["world_lora"] = {
            "kept": len(kept),
            "accuracy": rate(wl),
            "ppl_change": res["ppl"] / we.perplexity(model, ids) - 1,
        }
        dump()
        upd_targets = [f["alt"] if i < alt_n else f["target"] for i, f in enumerate(test)]
        res_u, mu = train(rows_of(test, upd_targets), ep, "updated", [p for f in test[:alt_n] for p in prompts_of(f)])
        r = run_arm("lora_facts_updated", lambda p: "", m=mu, targets=alts, fs=test[:alt_n])
        log["updates"]["lora_retrain"] = {
            "summary": {x: r[x] for x in ("efficacy", "paraphrase", "heldout")},
            "old_anywhere": sum(bool(x["old_anywhere"]) for x in r["facts"]),
            "retrain_seconds": res_u["prep_seconds"],
        }
    log["seconds_total"] = time.time() - t_start
    dump()


if __name__ == "__main__":
    main()
