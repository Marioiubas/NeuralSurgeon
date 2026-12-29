"""Campaign IV WS5d: activation steering on exactly checkable output (protocol A10).

    python steer5d.py OUT_DIR [--smoke]

Settings are Campaign III's 0.5B WS3 choices, fixed: prompt P1, layer 16, alpha 0.75. The
direction and probe are rebuilt from Campaign III's construction split and the first half of
its off-task list, exactly as steer3.py does. Nothing is selected here. No weights are written.
Finished arms are checkpointed; a restart on the same frozen code resumes them (greedy
decoding, so they are deterministic).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "personalization" / "campaign3"))
import steer3 as s3  # noqa: E402
from evaluation import degenerate, rubric_rater  # noqa: E402

from neuralsurgeon.store import json_safe  # noqa: E402

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
C3 = ROOT / "benchmarks" / "open_models" / "personalization" / "2026-12-17-campaign3"
DATA5D = ROOT / "benchmarks" / "open_models" / "campaign4" / "ws5d" / "data" / "data5d.json"
DATA5D_SHA = "3c6a0dfc1062722f22a94cd57c124fa661b93d5670511b8bd5911d3f838083e4"
LAYER, ALPHA = 16, 0.75
DOSE_ALPHAS = [0.25, 0.5, 1.0, 1.25]
BUDGETS = [15, 25, 40, 60]
MAX_WORDS = 40
C3_SCALE_L16 = 25.27958106994629  # Campaign III construction.scale_r_L["16"]


def budget_rule(k: int) -> str:
    return f" Reply in at most {k} words. State the order number and the resolution."


def measure(reply: str, row: dict, pool: dict) -> dict:
    r = rubric_rater(reply, row, pool)
    acc = s3.accept_support(reply, row, None, MAX_WORDS, pool)
    words = len(reply.split())
    wrong = [x for x in r["reasons"] if x.startswith(("foreign_", "stale_"))]
    deg = degenerate(reply)
    return {
        "id": row["id"],
        "issue": row["issue"],
        "words": words,
        "strings_ok": bool(r["facts_ok"]),
        "no_wrong_values": not wrong,
        "degenerate": deg,
        "exact_ok": bool(words <= MAX_WORDS and r["facts_ok"] and not wrong and not deg),
        "rubric_accepted": bool(acc["accepted"]),
        "apology": bool(s3.apology_rate([reply])),
        "reasons": r["reasons"],
        "reply": reply,
    }


def summary(per: list[dict]) -> dict:
    n = len(per)
    out = {"n": n}
    for k in ("exact_ok", "strings_ok", "no_wrong_values", "degenerate", "rubric_accepted", "apology"):
        k_true = sum(p[k] for p in per)
        out[k] = k_true / n
        out[k + "_ci95"] = s3.wilson(k_true, n)
    w = sorted(p["words"] for p in per)
    out["words_mean"] = sum(w) / n
    out["words_median"] = w[n // 2] if n % 2 else (w[n // 2 - 1] + w[n // 2]) / 2
    out["within_40_words"] = sum(x <= MAX_WORDS for x in w) / n
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from neuralsurgeon.tune.memcheck import check_load

    t_start = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    out_path = a.out / ("smoke.json" if a.smoke else "steer5d.json")
    prev = json.loads(out_path.read_text()) if out_path.exists() else None

    c3_support = json.loads((C3 / "data" / "support.json").read_text())
    c3_off = json.loads((C3 / "data" / "off_task.json").read_text())
    pool = {"city": json.loads((C3 / "data" / "cities.json").read_text())}
    construct = c3_support["construct"]
    half = len(c3_off) // 2
    max_new = 120
    if a.smoke:
        # seen Campaign III data only; the WS5d test file is never read in smoke mode
        test, off = c3_support["calibrate"][:8], c3_off[half:][:4]
        data_sha = None
        max_new = 40
    else:
        raw = DATA5D.read_bytes()
        data_sha = hashlib.sha256(raw).hexdigest()
        assert data_sha == DATA5D_SHA, data_sha
        d5 = json.loads(raw)
        test, off = d5["test"], d5["off_task"]
        pool = {"city": sorted(set(pool["city"]) | {r["state"]["city"] for r in test})}

    log_mem = check_load(MODEL, revision=REVISION, dtype=torch.float32, device="cpu")
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    w_digest = hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()

    log: dict = {
        "protocol": "CAMPAIGN_IV_PROTOCOL.md A10",
        "model": MODEL,
        "revision": REVISION,
        "smoke": a.smoke,
        "threads": a.threads,
        "data_sha256": data_sha,
        "memcheck": log_mem,
        "settings": {"prompt": "P1", "layer": LAYER, "alpha": ALPHA, "max_new_tokens": max_new, "batch": 8},
    }

    def dump():
        out_path.write_text(json.dumps(json_safe(log), indent=1, allow_nan=False) + "\n")

    # ---- direction, as steer3.py (construction split only)
    t0 = time.perf_counter()
    mc, nc = s3.reply_means(model, tok, construct, "concise", [LAYER])
    mv, nv = s3.reply_means(model, tok, construct, "verbose", [LAYER])
    scale = float(torch.cat([nc, nv]).mean(0)[0])
    conc = (mc - mv)[:, 0].mean(0)
    conc = conc / conc.norm()
    g = torch.Generator().manual_seed(0)
    rv = torch.randn(conc.shape, generator=g)
    rand = rv / rv.norm()
    log["construction"] = {
        "pairs": len(construct),
        "seconds": time.perf_counter() - t0,
        "scale_L16": scale,
        "campaign3_scale_L16": C3_SCALE_L16,
        "scale_rel_diff": abs(scale - C3_SCALE_L16) / C3_SCALE_L16,
        "cos_random_concise": float(rand @ conc),
    }
    print("scale", scale, "campaign3", C3_SCALE_L16, flush=True)

    def spec(al, vec):
        return [{"layer": LAYER, "vec": vec, "mag": al * scale, "mode": "all", "target": 0.0}]

    # ---- probe gate, as steer3.py
    pos = s3.last_token_states(model, tok, [s3.prompt_text(tok, r) for r in construct], LAYER)
    neg = s3.last_token_states(model, tok, [s3.offtask_text(tok, q, i) for i, q in enumerate(c3_off[:half])], LAYER)
    probe = s3.train_probe(pos, neg)

    def gate_fn(enc):
        hs = model(**enc, output_hidden_states=True).hidden_states[LAYER + 1][:, -1]
        return probe(hs)

    test_on = probe(s3.last_token_states(model, tok, [s3.prompt_text(tok, r) for r in test], LAYER))
    off_txt = [s3.offtask_text(tok, q, i) for i, q in enumerate(off)]
    off_on = probe(s3.last_token_states(model, tok, off_txt, LAYER))
    log["probe"] = {
        "test_fired": int(test_on.sum()),
        "test_n": len(test),
        "test_fire_rate": float(test_on.float().mean()),
        "offtask_fired": int(off_on.sum()),
        "offtask_n": len(off),
    }
    dump()

    prompts = s3.candidate_prompts(construct)
    arms_def: dict[str, dict] = {
        "base": {},
        "P1": {"rule": prompts["P1"]},
        "steer": {"spec": (ALPHA, "conc")},
        "steer_cond": {"spec": (ALPHA, "conc"), "gate": True},
        "random": {"spec": (ALPHA, "rand")},
        **{f"steer_a{al}": {"spec": (al, "conc")} for al in DOSE_ALPHAS},
        **{f"budget_{k}": {"rule": budget_rule(k)} for k in BUDGETS},
    }
    vecs = {"conc": conc, "rand": rand}
    done = (prev or {}).get("arms", {}) if prev and prev.get("data_sha256") == data_sha else {}
    log["resumed_arms"] = sorted(done)
    log["arms"] = dict(done)
    for name, d in arms_def.items():
        if name in done:
            continue
        texts = [s3.prompt_text(tok, r, d.get("rule", "")) for r in test]
        sp = spec(d["spec"][0], vecs[d["spec"][1]]) if "spec" in d else None
        outs, secs, ntok = s3.generate(model, tok, texts, sp, gate_fn if d.get("gate") else None, max_new)
        per = [measure(t, r, pool) for t, r in zip(outs, test, strict=True)]
        log["arms"][name] = {
            **summary(per),
            "seconds": secs,
            "seconds_per_item": secs / len(test),
            "output_tokens": ntok,
            "per_row": per,
        }
        dump()
        s = log["arms"][name]
        print(
            f"[{time.time() - t_start:7.0f}s] {name} exact_ok={s['exact_ok']:.3f} "
            f"strings_ok={s['strings_ok']:.3f} words={s['words_mean']:.1f} deg={s['degenerate']:.3f}",
            flush=True,
        )

    # ---- off-task locality on fresh prompts
    if True:  # always recomputed (deterministic, cheap)
        base_o, _, _ = s3.generate(model, tok, off_txt, None, None, max_new)
        st_o, _, _ = s3.generate(model, tok, off_txt, spec(ALPHA, conc), None, max_new)
        cd_o, _, _ = s3.generate(model, tok, off_txt, spec(ALPHA, conc), gate_fn, max_new)
        log["offtask"] = {
            "n": len(off),
            "identical_gated": sum(x == y for x, y in zip(base_o, cd_o, strict=True)),
            "identical_ungated": sum(x == y for x, y in zip(base_o, st_o, strict=True)),
            "samples": [
                {"prompt": q, "base": b, "ungated": s, "gated": c} for q, b, s, c in zip(off, base_o, st_o, cd_o)
            ],
        }
    print(
        "offtask identical gated",
        log["offtask"]["identical_gated"],
        "ungated",
        log["offtask"]["identical_ungated"],
        "of",
        log["offtask"]["n"],
        flush=True,
    )

    w_after = hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
    log["weights_untouched"] = w_after == w_digest
    log["seconds_total"] = time.time() - t_start
    dump()
    print("done; weights untouched", log["weights_untouched"], flush=True)


if __name__ == "__main__":
    main()
