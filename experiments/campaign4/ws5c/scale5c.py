"""Campaign IV WS5c: weight-edit scaling from 25 to 50 facts (protocol amendment A9).

    python scale5c.py OUT_DIR [--smoke]

Reuses Campaign III's editors, probe and gated memory (experiments/personalization/campaign3/
surgery3.py) unchanged, with Campaign III's selected hyperparameters (ROME layer 3, MEMIT
layers 3-5, locality-preserving ROME at layer 3, gated V0 at layer 3, tau 0.7). No selection is
done here. ROME results come from the Campaign III cache when present; the cache is keyed by all
MLP weights, layer, fact, target and constants, so cached sequential chains are exactly what the
same code computes. Edits live in memory only: the checkpoint on disk is never written, and the
base MLP digests are verified after every arm. Research only (protocol section 4).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
C3 = ROOT / "experiments" / "personalization" / "campaign3"
sys.path[:0] = [str(C3), str(C3.parent)]

import surgery3 as s3  # noqa: E402

from neuralsurgeon.store import json_safe, tensor_digest  # noqa: E402

MODEL, REVISION = "Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"
ROME_LAYER, MEMIT_LAYERS, GATED_LAYER, GATED_TAU = 3, [3, 4, 5], 3, 0.7
LOCAL_RELS = ["city", "ceo", "product", "year", "hours"]  # as in Campaign III's subject_keys call
NS = [1, 5, 10, 25, 50]
C3_OUT = ROOT / "benchmarks/open_models/personalization/2026-12-17-campaign3"
COV = C3_OUT / "ws4/cache/cov-3-4-5-6-7-8-9-20000.pt"


def hits(fact: dict) -> list[bool]:
    """Per-prompt answer-match hits in Probe.prompts order: edit, 3 paraphrases, 2 held-out."""
    return [bool(fact["efficacy"]), *map(bool, fact["para"]), *map(bool, fact["heldout"])]


def main() -> None:
    out = Path(sys.argv[1])
    smoke = "--smoke" in sys.argv
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    n_layers = model.config.num_hidden_layers
    base_w = {li: tensor_digest(s3.mlp(model, li).weight) for li in range(n_layers)}

    def weights_are_base() -> bool:
        return all(tensor_digest(s3.mlp(model, li).weight) == base_w[li] for li in range(n_layers))

    data = json.loads((C3_OUT / "data/facts.json").read_text())
    calib, test, neighbours = data["calibration"], data["test"], data["neighbours"]
    facts, ns, n_iso, ppl_tokens = test[:50], NS, 25, 8192
    cache = C3_OUT / "ws4" / "cache"
    if smoke:  # plumbing only: calibration facts, reduced steps, separate cache; no test fact is generated
        facts, ns, n_iso, ppl_tokens, neighbours = calib[:8], [1, 2, 4], 4, 512, neighbours[:4]
        s3.we.STEPS = 3
        cache = out / "smoke_cache"
        cache.mkdir(exist_ok=True)
    tenant_b = facts[n_iso : 2 * n_iso]
    log: dict = {
        "protocol": "CAMPAIGN_IV_PROTOCOL.md A9",
        "model": MODEL,
        "revision": REVISION,
        "smoke": smoke,
        "ns": ns,
        "isolation_n": n_iso,
        "hyper": {
            "rome_layer": ROME_LAYER,
            "memit_layers": MEMIT_LAYERS,
            "gated": {"layer": GATED_LAYER, "tau": GATED_TAU},
            "rome_steps": s3.we.STEPS,
            "local_weight": s3.LOCAL_WEIGHT,
            "gen_tokens": s3.GEN,
        },
        "arms": {},
    }
    out_json = out / ("smoke.json" if smoke else "scale5c.json")

    def stamp(msg):
        print(f"[{time.time() - t_start:7.0f}s] {msg}", flush=True)

    def dump():
        out_json.write_text(json.dumps(json_safe(log), indent=1, allow_nan=False) + "\n")

    cov = torch.load(COV)
    s3.Rome.cache_dir = cache
    rome = s3.Rome(model, tok, cov)
    probe = s3.Probe(model, tok, facts, neighbours, ppl_tokens)
    log["reference"] = {"ppl": probe.ref_ppl, "world_kept": len(probe.world)}
    stamp("reference done")

    def computed(ed, layer, f):
        t1 = time.time()
        d = ed.compute(layer, f, f["target"])
        return d, time.time() - t1

    # base-model values: gated entries (layer 3) and MEMIT targets (layer 5)
    t0, timing = time.time(), {"gated_values": [], "memit_values": []}
    gvals, gkeys, zvals = {}, {}, {}
    for i, f in enumerate(facts):
        d, sec = computed(rome, GATED_LAYER, f)
        gvals[f["subject"]], gkeys[f["subject"]] = d["v"], rome.key(GATED_LAYER, rome.contexts(f), f["subject"])
        timing["gated_values"].append(sec)
        d, sec = computed(rome, MEMIT_LAYERS[-1], f)
        zvals[f["subject"]] = d["v"]
        timing["memit_values"].append(sec)
        if (i + 1) % 10 == 0:
            stamp(f"base values {i + 1}/{len(facts)}")
    assert weights_are_base()
    log["base_values_seconds"] = time.time() - t0
    stamp("base values done")

    def measure(n: int) -> dict:
        fs = probe.facts_many(facts[:n])
        side = probe.side([f["target"] for f in facts[:n]], other=tenant_b if n == n_iso else None)
        r = {
            "summary": s3.summarize(fs),
            "side": {k: v for k, v in side.items() if k != "neighbour_changed_examples"},
            "hits": [hits(x) for x in fs],
            "gens": [x["gens"] for x in fs],
        }
        return r

    # ---------------- gated (hooks only)
    arm: dict = {"scaling": {}}
    g = s3.Gated(model, GATED_LAYER, GATED_TAU)
    for n in ns:
        g.entries = {}
        for f in facts[:n]:
            g.set(f["subject"], gkeys[f["subject"]], gvals[f["subject"]])
        with g:
            arm["scaling"][str(n)] = measure(n)
        stamp(f"gated N={n} {arm['scaling'][str(n)]['summary']}")
    g.entries = {}
    arm["weights_untouched"] = weights_are_base()
    log["arms"]["gated"] = arm
    dump()

    # ---------------- MEMIT batch
    arm = {"scaling": {}}
    mm = s3.Memit(model, tok, cov, MEMIT_LAYERS)
    for n in ns:
        t1 = time.time()
        dig = mm.edit(facts[:n], [zvals[f["subject"]] for f in facts[:n]])
        sec = time.time() - t1
        arm["scaling"][str(n)] = measure(n) | {"solve_seconds": sec, "delta_digests": dig}
        stamp(f"memit N={n} {arm['scaling'][str(n)]['summary']}")
        dump()
    arm["revert"] = {"digest_match": mm.revert(), "all_mlp_weights_equal_base": weights_are_base()}
    assert arm["revert"]["all_mlp_weights_equal_base"]
    log["arms"]["memit"] = arm
    dump()

    # ---------------- sequential ROME, plain and locality-preserving
    def sequential(ed, tag):
        res: dict = {"scaling": {}, "seconds_per_edit": []}
        for i, f in enumerate(facts[: ns[-1]]):
            d, sec = computed(ed, ROME_LAYER, f)
            ed.apply(d)
            res["seconds_per_edit"].append(sec)
            n = i + 1
            if n in ns:
                res["scaling"][str(n)] = measure(n)
                stamp(f"{tag} N={n} {res['scaling'][str(n)]['summary']}")
                log["arms"][tag] = res
                dump()
        res["delta_digests"] = [d["delta_digest"] for d in ed.deltas]
        res["revert"] = {"digest_match": ed.revert_all(), "all_mlp_weights_equal_base": weights_are_base()}
        assert res["revert"]["all_mlp_weights_equal_base"]
        log["arms"][tag] = res
        dump()

    sequential(s3.Rome(model, tok, cov), "rome_seq")
    lk = {ROME_LAYER: s3.subject_keys(model, tok, ROME_LAYER, s3.LOCALITY_SUBJECTS, LOCAL_RELS)}
    sequential(s3.Rome(model, tok, cov, local_keys=lk), "rome_local_seq")

    log["timing"] = {
        k: {"n": len(v), "slow_over_5s": sum(x > 5 for x in v), "seconds": sum(v)} for k, v in timing.items()
    }
    log["weights_untouched"] = weights_are_base()
    log["seconds_total"] = time.time() - t_start
    dump()
    stamp(f"done; weights untouched {log['weights_untouched']}")


if __name__ == "__main__":
    main()
