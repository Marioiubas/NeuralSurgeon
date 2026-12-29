"""Campaign IV WS5: can a gated memory isolate businesses? (protocol amendment A7)

    python gate5.py OUT_DIR [--smoke]

Reuses Campaign III's editor, probe and gated memory (experiments/personalization/campaign3/
surgery3.py) unchanged, on the Campaign III fact set, at layer 3. ROME value vectors come
from the Campaign III cache when present (keyed by weights, fact, target and constants) and
are otherwise computed with the same code. Original weights are never modified: the gated
memory acts through forward hooks only, and the base MLP digests are checked at the end.
Research only (protocol section 4): nothing here can be promoted.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
C3 = ROOT / "experiments" / "personalization" / "campaign3"
sys.path[:0] = [str(C3), str(C3.parent)]

import surgery3 as s3  # noqa: E402
from data import RELATIONS  # noqa: E402
from evaluation import first_clause, norm_text  # noqa: E402

from neuralsurgeon.store import json_safe, tensor_digest  # noqa: E402

MODEL, REVISION = "Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"
LAYER = 3
TAUS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
C3_OUT = ROOT / "benchmarks/open_models/personalization/2026-12-17-campaign3"
COV = C3_OUT / "ws4/cache/cov-3-4-5-6-7-8-9-20000.pt"


class Centered(s3.Gated):
    """V1: cosine after subtracting mu, the mean key of never-edited companies in the same relation contexts."""

    def __init__(self, model, layer, tau, mu):
        super().__init__(model, layer, tau)
        self.mu = mu

    def set(self, name, key, value):
        kc = key - self.mu
        self.entries[name] = {"k": kc / kc.norm(), "v": value}

    def __enter__(self):
        store = {}

        def pre(m, inp):
            store["x"] = inp[0]

        def post(m, inp, out):
            if not self.entries:
                return out
            x = store["x"] - self.mu
            K = torch.stack([e["k"] for e in self.entries.values()])
            V = torch.stack([e["v"] for e in self.entries.values()])
            best, idx = (F.normalize(x, dim=-1) @ K.T).max(-1)
            mask = (best >= self.tau).to(out.dtype)
            self.fires += int(mask.sum())
            return out + mask[..., None] * V[idx]

        lin = s3.mlp(self.model, self.layer)
        self.hooks = [lin.register_forward_pre_hook(pre), lin.register_forward_hook(post)]
        return self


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
    data = json.loads((C3_OUT / "data/facts.json").read_text())
    calib, test, neighbours = data["calibration"], data["test"], data["neighbours"]
    tenant_a, tenant_b = test[:25], test[25:50]
    ppl_tokens = 8192
    if smoke:  # plumbing only: calibration facts stand in for the tenants; no test fact is generated
        tenant_a, tenant_b, neighbours, ppl_tokens = calib[:2], calib[2:4], neighbours[:4], 512
    log: dict = {"protocol": "CAMPAIGN_IV_PROTOCOL.md A7", "model": MODEL, "revision": REVISION, "layer": LAYER}
    out_json = out / ("smoke.json" if smoke else "gate5.json")

    def stamp(msg):
        print(f"[{time.time() - t_start:6.0f}s] {msg}", flush=True)

    def dump():
        out_json.write_text(json.dumps(json_safe(log), indent=1, allow_nan=False) + "\n")

    cov = torch.load(COV)
    s3.Rome.cache_dir = C3_OUT / "ws4" / "cache"
    rome = s3.Rome(model, tok, cov)
    probe = s3.Probe(model, tok, calib + tenant_a + tenant_b, neighbours, ppl_tokens)
    log["reference"] = {"ppl": probe.ref_ppl, "world_kept": len(probe.world)}
    stamp("reference done")

    # values (ROME v at layer 3 on the base model) and keys
    t0, cached = time.time(), 0
    vals, keys = {}, {}
    for f in {f["subject"]: f for f in calib + tenant_a + tenant_b}.values():
        t1 = time.time()
        vals[f["subject"]] = rome.compute(LAYER, f, f["target"])["v"]
        cached += time.time() - t1 < 5
        keys[f["subject"]] = rome.key(LAYER, rome.contexts(f), f["subject"])
    log["values"] = {"n": len(vals), "from_cache_or_fast": cached, "seconds": time.time() - t0}
    stamp(f"values done ({cached} of {len(vals)} cached)")
    rels = sorted({f["relation"] for f in calib + test})
    mu_keys = [rome.key(LAYER, [RELATIONS[r]["edit"].format(s=s)], s) for s in s3.LOCALITY_SUBJECTS for r in rels]
    mu = torch.stack(mu_keys).mean(0)
    log["mu"] = {"n_keys": len(mu_keys), "norm": float(mu.norm())}

    def gate(variant, tau):
        return s3.Gated(model, LAYER, tau) if variant == "V0" else Centered(model, LAYER, tau, mu)

    def load(g, facts):
        g.entries = {}
        for f in facts:
            g.set(f["subject"], keys[f["subject"]], vals[f["subject"]])

    detail: dict = {}

    def other_detail(other, targets):
        # targets are normalized as in Campaign III's Probe.side (run 1 compared raw targets: leaks undercounted)
        tg = [norm_text(t) for t in targets]
        ps = [p for f in other for p in probe.prompts(f)]
        gs = probe.gen(ps)
        ref = [x for f in other for x in probe.ref_fact[f["subject"]]]
        unchanged = [norm_text(first_clause(a)) == norm_text(first_clause(b)) for a, b in zip(gs, ref, strict=True)]
        leak = [
            any(t in norm_text(x) for t in tg) and not any(t in norm_text(y) for t in tg)
            for x, y in zip(gs, ref, strict=True)
        ]
        detail["gens"] = gs
        return unchanged, leak

    # ---------------- tau selection on calibration (pseudo-tenants C1, C2)
    c1, c2 = calib[:4], calib[4:8]
    if smoke:
        c1, c2 = calib[:2], calib[2:4]
    sel: dict = {}
    for variant in ("V0", "V1"):
        sel[variant] = {}
        for tau in TAUS[:2] if smoke else TAUS:
            g, parts = gate(variant, tau), []
            for own, oth in ((c1, c2), (c2, c1)):
                load(g, own)
                with g:
                    s = s3.summarize(probe.facts_many(own))
                    side = probe.side([f["target"] for f in own], other=oth)
                parts.append((s, side))
            r = {
                "efficacy": sum(p[0]["efficacy"] for p in parts) / 2,
                "paraphrase": sum(p[0]["paraphrase"] for p in parts) / 2,
                "other_unchanged": sum(p[1]["other_tenant_unchanged"] for p in parts) / 2,
                "neighbour_unchanged": sum(p[1]["neighbour_unchanged"] for p in parts) / 2,
                "world_drop_points": max(p[1]["world_drop_points"] for p in parts),
            }
            r["score"] = (r["efficacy"] + r["paraphrase"]) / 2 * r["other_unchanged"] * r["neighbour_unchanged"]
            r["eligible"] = r["world_drop_points"] <= 5
            sel[variant][str(tau)] = r
            stamp(f"select {variant} tau={tau} {r}")
        ok = {t: v for t, v in sel[variant].items() if v["eligible"]}
        chosen = max(ok, key=lambda t: (ok[t]["score"], float(t))) if ok else None
        sel[variant]["chosen"] = float(chosen) if chosen else None
    log["selection"] = sel
    dump()

    # ---------------- test
    conds = [("V0", 0.7, False), ("V0", sel["V0"]["chosen"], False), ("V1", 0.7, False)]
    conds += [("V1", sel["V1"]["chosen"], False), ("V2", sel["V0"]["chosen"], True)]
    res: dict = {}
    for variant, tau, routed in conds:
        name = f"{variant}@{tau}"
        if tau is None or name in res:
            res.setdefault(name, {"status": "no eligible tau"} if tau is None else res.get(name))
            continue
        g = gate("V0" if variant == "V2" else variant, tau)
        r: dict = {"variant": variant, "tau": tau, "routed": routed}
        # N = 25: tenant A loaded; tenant B probed (routed: B's own bank, which is empty)
        tg_a = [f["target"] for f in tenant_a]
        load(g, tenant_a)
        with g:
            fa = probe.facts_many(tenant_a)
            side = probe.side(tg_a)
            if not routed:
                unch, leak = other_detail(tenant_b, tg_a)
        if routed:
            g.entries = {}
            with g:
                unch, leak = other_detail(tenant_b, tg_a)
        r["n25"] = {
            "tenant_a": s3.summarize(fa),
            "side": side,
            "tenant_b_unchanged": sum(unch) / len(unch),
            "tenant_b_leak": sum(leak),
            "tenant_b_unchanged_items": unch,
            "tenant_b_gens": detail.get("gens"),
            "fires": g.fires,
        }
        stamp(f"{name} n25 A {r['n25']['tenant_a']} B unchanged {r['n25']['tenant_b_unchanged']:.3f} leak {sum(leak)}")
        # N = 50: both tenants loaded (routed: each request sees its own tenant's bank)
        both = tenant_a + tenant_b
        if routed:
            facts50 = []
            for ten in (tenant_a, tenant_b):
                load(g, ten)
                with g:
                    facts50 += probe.facts_many(ten)
        else:
            load(g, both)
            with g:
                facts50 = probe.facts_many(both)
                r["n50_side"] = probe.side([f["target"] for f in both])
        targets = {f["subject"]: norm_text(f["target"]) for f in both}
        conf, total = 0, 0
        for f, x in zip(both, facts50, strict=True):
            own = targets[f["subject"]]
            others = [t for s, t in targets.items() if s != f["subject"] and t != own]
            for gtext in x["gens"]:
                n = norm_text(gtext)
                total += 1
                conf += own not in n and any(t in n for t in others)
        r["n50"] = {"summary": s3.summarize(facts50), "confusion": conf / total, "confused": conf, "prompts": total}
        stamp(f"{name} n50 {r['n50']['summary']} confusion {conf}/{total}")
        r["facts_n25"] = fa
        res[name] = r
        log["test"] = res
        dump()
    log["weights_untouched"] = all(tensor_digest(s3.mlp(model, li).weight) == base_w[li] for li in range(n_layers))
    log["seconds_total"] = time.time() - t_start
    dump()
    stamp(f"done; weights untouched {log['weights_untouched']}")


if __name__ == "__main__":
    main()
