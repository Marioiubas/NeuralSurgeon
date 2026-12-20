"""Campaign IV WS5b: gate calibration at deployment size (protocol amendment A8).

    python gate5b.py OUT_DIR [--smoke]

Reuses WS5's gate variants (gate5.py: V0 cos, V1 centered, V2 routed) and Campaign III's
editor, probe and gated memory unchanged, at layer 3, on the fresh A8 facts
(benchmarks/open_models/campaign4/ws5b/data/facts5b.json). Original weights are never
modified: the gated memory acts through forward hooks only, and the base MLP digests are
checked at the end. Research only (protocol section 4): nothing here can be promoted.

--smoke: calibration banks K-A and K-B only, 2 tau values, k <= 8; T-A and T-B are not used.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "ws5"))

import gate5 as g5  # noqa: E402  (also puts campaign3 on sys.path)

s3, RELATIONS, first_clause, norm_text = g5.s3, g5.RELATIONS, g5.first_clause, g5.norm_text
from neuralsurgeon.store import json_safe, tensor_digest  # noqa: E402

MODEL, REVISION, LAYER = g5.MODEL, g5.REVISION, g5.LAYER
TAUS = [0.7, 0.75, 0.8, 0.85, 0.9, 0.925, 0.95, 0.975]
DATA = ROOT / "benchmarks/open_models/campaign4/ws5b/data/facts5b.json"
DATA_SHA = "cc2ea4a3705154600438828084292001b0dd6db9be26f9d8611494cf19fc64f3"
KS = [4, 8, 16, 25]
ORDERS = [0, 1, 2]
TAU_BANK = 0.8


def main() -> None:
    out = Path(sys.argv[1])
    smoke = "--smoke" in sys.argv
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    raw = DATA.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == DATA_SHA, "facts5b.json does not match the committed digest"
    banks = json.loads(raw)["banks"]
    ka, kb = banks["K-A"], banks["K-B"]
    old = json.loads((g5.C3_OUT / "data/facts.json").read_text())
    neighbours = old["neighbours"]
    taus, ks, ppl_tokens = TAUS, KS, 8192
    if smoke:  # plumbing only, calibration banks only (A8)
        ka, kb, taus, ks, neighbours, ppl_tokens = ka[:6], kb[:6], [0.8, 0.95], [4, 6], neighbours[:4], 512
        ta = tb = oa = ob = []
    else:
        ta, tb = banks["T-A"], banks["T-B"]
        oa, ob = old["test"][:25], old["test"][25:50]
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    n_layers = model.config.num_hidden_layers
    base_w = {li: tensor_digest(s3.mlp(model, li).weight) for li in range(n_layers)}
    log: dict = {
        "protocol": "CAMPAIGN_IV_PROTOCOL.md A8",
        "model": MODEL,
        "revision": REVISION,
        "layer": LAYER,
        "data_sha256": DATA_SHA,
        "smoke": smoke,
    }
    out_json = out / ("smoke.json" if smoke else "gate5b.json")

    def stamp(msg):
        print(f"[{time.time() - t_start:6.0f}s] {msg}", flush=True)

    def dump():
        out_json.write_text(json.dumps(json_safe(log), indent=1, allow_nan=False) + "\n")

    allf = ka + kb + ta + tb + oa + ob
    cov = torch.load(g5.COV)
    s3.Rome.cache_dir = g5.C3_OUT / "ws4" / "cache"
    rome = s3.Rome(model, tok, cov)
    probe = s3.Probe(model, tok, allf, neighbours, ppl_tokens)
    log["reference"] = {"ppl": probe.ref_ppl, "world_kept": len(probe.world)}
    stamp("reference done")

    t0, cached = time.time(), 0
    vals, keys = {}, {}
    for i, f in enumerate(allf):
        t1 = time.time()
        vals[f["subject"]] = rome.compute(LAYER, f, f["target"])["v"]
        cached += time.time() - t1 < 5
        keys[f["subject"]] = rome.key(LAYER, rome.contexts(f), f["subject"])
        if i % 10 == 9:
            stamp(f"values {i + 1}/{len(allf)}")
    log["values"] = {"n": len(vals), "from_cache_or_fast": cached, "seconds": time.time() - t0}
    stamp(f"values done ({cached} of {len(vals)} cached)")
    # mu exactly as WS5: locality subjects over the relations of the WS5 fact set (all five)
    rels = sorted({f["relation"] for f in old["calibration"] + old["test"]})
    mu_keys = [rome.key(LAYER, [RELATIONS[r]["edit"].format(s=s)], s) for s in s3.LOCALITY_SUBJECTS for r in rels]
    mu = torch.stack(mu_keys).mean(0)
    log["mu"] = {"n_keys": len(mu_keys), "norm": float(mu.norm()), "relations": rels}

    def gate(variant, tau):
        return s3.Gated(model, LAYER, tau) if variant == "V0" else g5.Centered(model, LAYER, tau, mu)

    def load(g, facts):
        g.entries = {}
        for f in facts:
            g.set(f["subject"], keys[f["subject"]], vals[f["subject"]])

    def other(oth, targets):
        """Unchanged and leak per prompt of `oth`, normalized as in Campaign III's Probe.side."""
        tg = [norm_text(t) for t in targets]
        ps = [p for f in oth for p in probe.prompts(f)]
        gs = probe.gen(ps)
        ref = [x for f in oth for x in probe.ref_fact[f["subject"]]]
        unchanged = [norm_text(first_clause(a)) == norm_text(first_clause(b)) for a, b in zip(gs, ref, strict=True)]
        leak = [
            any(t in norm_text(x) for t in tg) and not any(t in norm_text(y) for t in tg)
            for x, y in zip(gs, ref, strict=True)
        ]
        return unchanged, leak, gs

    # ---------------- calibration at deployment size (K-A <-> K-B)
    sel: dict = {}
    for variant in ("V0", "V1"):
        sel[variant] = {"grid": {}}
        for tau in taus:
            g, parts = gate(variant, tau), []
            for own, oth in ((ka, kb), (kb, ka)):
                load(g, own)
                with g:
                    s = s3.summarize(probe.facts_many(own))
                    side = probe.side([f["target"] for f in own])
                    unch, leak, _ = other(oth, [f["target"] for f in own])
                parts.append(
                    {
                        "efficacy": s["efficacy"],
                        "paraphrase": s["paraphrase"],
                        "heldout": s["heldout"],
                        "other_unchanged": sum(unch) / len(unch),
                        "other_leak": sum(leak),
                        "neighbour_unchanged": side["neighbour_unchanged"],
                        "world_drop_points": side["world_drop_points"],
                    }
                )
            r = {k: sum(p[k] for p in parts) / 2 for k in parts[0] if k not in ("other_leak", "world_drop_points")}
            r["other_leak"] = sum(p["other_leak"] for p in parts)
            r["world_drop_points"] = max(p["world_drop_points"] for p in parts)
            r["score"] = (r["efficacy"] + r["paraphrase"]) / 2 * r["other_unchanged"] * r["neighbour_unchanged"]
            r["eligible"] = r["world_drop_points"] <= 5
            r["isolates_on_calibration"] = all(
                p["other_unchanged"] >= 0.95 and p["other_leak"] == 0 and p["world_drop_points"] <= 5 for p in parts
            )
            r["directions"] = parts
            sel[variant]["grid"][str(tau)] = r
            stamp(f"select {variant} tau={tau} " + str({k: v for k, v in r.items() if k != "directions"}))
        grid = sel[variant]["grid"]
        ok = {t: v for t, v in grid.items() if v["eligible"]}
        star = max(ok, key=lambda t: (ok[t]["score"], float(t))) if ok else None
        iso = [float(t) for t, v in grid.items() if v["isolates_on_calibration"]]
        sel[variant]["tau_star"] = float(star) if star else None
        sel[variant]["tau_iso"] = min(iso) if iso else None
        sel[variant]["tau_iso_status"] = "ok" if iso else "no_isolating_tau_on_calibration"
        log["selection"] = sel
        dump()

    # ---------------- bank-size mechanism probe (calibration banks only)
    bank: dict = {}
    tg_ka = [f["target"] for f in ka]
    for variant in ("V0", "V1"):
        bank[variant] = {}
        g = gate(variant, TAU_BANK)
        done: dict = {}
        for o in ORDERS:
            idx = list(range(len(ka)))
            random.Random(o).shuffle(idx)
            for k in ks:
                sub = [ka[i] for i in idx[:k]]
                key = frozenset(f["subject"] for f in sub)
                if key not in done:
                    load(g, sub)
                    with g:
                        unch, leak, _ = other(kb, tg_ka)
                    done[key] = {"unchanged_items": unch, "unchanged": sum(unch) / len(unch), "leak": sum(leak)}
                bank[variant][f"order{o}_k{k}"] = {"subjects": [f["subject"] for f in sub], **done[key]}
                stamp(f"bank {variant} order{o} k={k} unchanged {done[key]['unchanged']:.3f} leak {done[key]['leak']}")
        log["bank_size"] = bank
        dump()

    # similarity diagnostic: no injection; per K-B prompt and prefill position, similarity to every K-A entry
    lin = s3.mlp(model, LAYER)
    diag: dict = {"entries": [f["subject"] for f in ka], "prompts": []}
    Kraw = torch.stack([keys[f["subject"]] for f in ka])
    K0 = F.normalize(Kraw, dim=-1)
    K1 = F.normalize(Kraw - mu, dim=-1)
    st: dict = {}
    h = lin.register_forward_pre_hook(lambda m, inp: st.__setitem__("x", inp[0][0]))
    for f in kb:
        for p in probe.prompts(f):
            with torch.no_grad():
                model(**tok(p, return_tensors="pt", add_special_tokens=False))
            x = st["x"]
            s0 = (F.normalize(x, dim=-1) @ K0.T).tolist()
            s1 = (F.normalize(x - mu, dim=-1) @ K1.T).tolist()
            diag["prompts"].append(
                {
                    "subject": f["subject"],
                    "prompt": p,
                    "V0": [[round(v, 4) for v in row] for row in s0],
                    "V1": [[round(v, 4) for v in row] for row in s1],
                }
            )
    h.remove()
    log["similarity_diagnostic"] = diag
    dump()
    stamp("diagnostic done")

    # ---------------- test
    def condition(variant, tau, routed, ten_a, ten_b):
        g = gate("V0" if variant == "V2" else variant, tau)
        r: dict = {"variant": variant, "tau": tau, "routed": routed}
        tg_a = [f["target"] for f in ten_a]
        load(g, ten_a)
        with g:
            fa = probe.facts_many(ten_a)
            side = probe.side(tg_a)
            if not routed:
                unch, leak, gs = other(ten_b, tg_a)
        if routed:
            g.entries = {}
            with g:
                unch, leak, gs = other(ten_b, tg_a)
        r["n25"] = {
            "tenant_a": s3.summarize(fa),
            "side": side,
            "tenant_b_unchanged": sum(unch) / len(unch),
            "tenant_b_leak": sum(leak),
            "tenant_b_unchanged_items": unch,
            "tenant_b_leak_items": leak,
            "tenant_b_gens": gs,
            "fires": g.fires,
        }
        both = ten_a + ten_b
        if routed:
            facts50 = []
            for ten in (ten_a, ten_b):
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
        r["facts_n25"] = fa
        return r

    if smoke:
        log["test"] = {"status": "not run in smoke mode"}
    else:
        named = {
            "V0@tau_star": ("V0", sel["V0"]["tau_star"], False),
            "V1@tau_star": ("V1", sel["V1"]["tau_star"], False),
            "V0@tau_iso": ("V0", sel["V0"]["tau_iso"], False),
            "V1@tau_iso": ("V1", sel["V1"]["tau_iso"], False),
            "V0@0.8": ("V0", 0.8, False),
            "V1@0.8": ("V1", 0.8, False),
            "V2@tau_star": ("V2", sel["V0"]["tau_star"], True),
        }
        runs: dict = {}
        log["test"] = {"names": {}, "runs": runs}
        for name, (variant, tau, routed) in named.items():
            if tau is None:
                log["test"]["names"][name] = {"status": "not_run_no_tau"}
                continue
            key = f"{variant}@{tau}"
            log["test"]["names"][name] = key
            if key not in runs:
                runs[key] = condition(variant, tau, routed, ta, tb)
                n = runs[key]["n25"]
                stamp(
                    f"{key} A {n['tenant_a']} B unchanged {n['tenant_b_unchanged']:.3f} leak {n['tenant_b_leak']}"
                    f" | n50 {runs[key]['n50']['summary']} confusion {runs[key]['n50']['confused']}"
                )
                dump()
        # secondary (not confirmatory): tau_star conditions on the WS5 / Campaign III test split
        sec: dict = {}
        for variant in ("V0", "V1"):
            tau = sel[variant]["tau_star"]
            if tau is None:
                continue
            key = f"{variant}@{tau}"
            sec[key] = condition(variant, tau, False, oa, ob)
            n = sec[key]["n25"]
            stamp(f"old split {key} B unchanged {n['tenant_b_unchanged']:.3f} leak {n['tenant_b_leak']}")
        log["secondary_old_split"] = sec
    log["weights_untouched"] = all(tensor_digest(s3.mlp(model, li).weight) == base_w[li] for li in range(n_layers))
    log["seconds_total"] = time.time() - t_start
    dump()
    stamp(f"done; weights untouched {log['weights_untouched']}")


if __name__ == "__main__":
    main()
