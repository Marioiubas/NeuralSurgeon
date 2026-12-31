"""C1: attribution patching (AtP) against exact activation patching (registration C1_REGISTRATION.md).

One size per call; finished facts are kept in a checkpoint, so a stopped run resumes where it was.

    python experiments/track_c/c1.py 0.5b benchmarks/track_c/c1/0.5b.json   # includes the harness check first
    python experiments/track_c/c1.py 1.5b benchmarks/track_c/c1/1.5b.json
    python experiments/track_c/c1.py 4b   benchmarks/track_c/c1/4b.json     # only if 1.5B did not stop the study

Raw values only; the judging is in c1_analysis.py. CPU, no download, no tokens; the base weights are never written
(the planted edit exists in memory only and is reverted and checked).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
C3 = ROOT / "experiments/personalization/campaign3"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(C3))
sys.path.insert(0, str(C3.parent))

import patching as ws2  # noqa: E402  (WS2's prompt, token and metric helpers, unchanged)
import weight_edit as we  # noqa: E402  (frozen editor, used as it is)
from facts import PREFIXES  # noqa: E402

from neuralsurgeon.store import strict_json  # noqa: E402

DATA = ROOT / "benchmarks/open_models/personalization/2026-12-17-campaign3/data/facts.json"
WS2_RAW = ROOT / "benchmarks/open_models/personalization/2026-12-17-campaign3/ws2/patching.json"
COMPONENTS = ("resid", "attn", "mlp")
SIZES: dict[str, dict[str, Any]] = {
    "0.5b": {"model": "Qwen/Qwen2.5-0.5B-Instruct", "revision": "7ae557604adf67be50417f59c2c2f167def9a775",
             "dtype": "float32", "edit_layer": 3, "facts": 20, "limit_h": 4.0},
    "1.5b": {"model": "Qwen/Qwen2.5-1.5B-Instruct", "revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
             "dtype": "float32", "edit_layer": 3, "facts": 20, "limit_h": 11.0},
    "4b": {"model": "Qwen/Qwen3.5-4B", "revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
           "dtype": "bfloat16", "edit_layer": 4, "facts": 10, "limit_h": 16.0},
}  # fmt: skip
A_FROM = 10  # facts 1-10 were WS2's
B_FACTS = 6
CHECK_FACTS = 2  # WS2's first two, for the harness check at 0.5B
CHECK_TOL = 1e-3
THREADS = 3


# ---------------------------------------------------------------- model layout (Qwen2.5 and Qwen3.5)


def layers(model):
    core = model.model.language_model if hasattr(model.model, "language_model") else model.model
    return core.layers


def module(model, comp: str, li: int):
    blk = layers(model)[li]
    mixer = blk.self_attn.o_proj if hasattr(blk, "self_attn") else blk.linear_attn.out_proj
    return {"resid": blk, "attn": mixer, "mlp": blk.mlp.down_proj}[comp]


ONLY_LAYERS: set[int] | None = None  # the smoke test sweeps the first and last layer only


def sites(model):
    n = len(layers(model))
    return [(c, li) for c in COMPONENTS for li in range(n) if ONLY_LAYERS is None or li in ONLY_LAYERS]


def _out(o):
    return o[0] if isinstance(o, tuple) else o


def ld(logits, pos, a, b):
    x = logits[:, pos]
    lp = (x if x.dtype == torch.float64 else x.float()).log_softmax(-1)
    return lp[:, a] - lp[:, b]


@torch.no_grad()
def record(model, ids):
    acts, hs = {}, []
    for c, li in sites(model):
        hs.append(
            module(model, c, li).register_forward_hook(
                lambda m, i, o, k=(c, li): acts.__setitem__(k, _out(o).detach().clone())
            )
        )
    try:
        logits = model(input_ids=ids).logits
    finally:
        for h in hs:
            h.remove()
    return acts, logits


@torch.no_grad()
def exact(model, ids, clean_acts, pos_out, t_id, a_id, ld_clean, ld_corr) -> dict[str, list[float]]:
    """Recovery at every site: row p of a batch gets the clean activation at position p only."""
    T = ids.shape[1]
    batch = ids.repeat(T, 1)
    rows = torch.arange(T)
    out = {}
    for c, li in sites(model):
        cl = clean_acts[(c, li)][0]

        def hook(m, i, o, cl=cl):
            h = _out(o).clone()
            h[rows, rows] = cl.to(h.dtype)
            return (h, *o[1:]) if isinstance(o, tuple) else h

        hk = module(model, c, li).register_forward_hook(hook)
        try:
            lg = model(input_ids=batch).logits
        finally:
            hk.remove()
        x = ld(lg, pos_out, t_id, a_id)
        out[f"{c}:{li}"] = ((x - ld_corr) / (ld_clean - ld_corr)).tolist()
    return out


def atp(model, ids, clean_acts, pos_out, t_id, a_id, ld_clean, ld_corr) -> tuple[dict, dict, float]:
    """AtP estimate and difference norm at every site, from one forward and one backward pass on the corrupted run."""
    acts, hs = {}, []

    def keep(m, i, o, k):
        t = _out(o)
        t.retain_grad()
        acts[k] = t

    for c, li in sites(model):
        hs.append(module(model, c, li).register_forward_hook(lambda m, i, o, k=(c, li): keep(m, i, o, k)))
    try:
        emb = model.get_input_embeddings()(ids).detach().requires_grad_(True)
        logits = model(inputs_embeds=emb).logits
        metric = ld(logits, pos_out, t_id, a_id)[0]
        metric.backward()
    finally:
        for h in hs:
            h.remove()
    est, norm = {}, {}
    for (c, li), a in acts.items():
        d = clean_acts[(c, li)][0].float() - a.detach()[0].float()
        g = a.grad[0].float()
        est[f"{c}:{li}"] = ((d * g).sum(-1) / (ld_clean - ld_corr)).tolist()
        norm[f"{c}:{li}"] = d.norm(dim=-1).tolist()
    return est, norm, float(metric.detach())


# ---------------------------------------------------------------- task A


def a_inputs(tok, f, pool):
    alt = ws2.same_length_alt(tok, f, pool[f["relation"]])
    if alt is None:
        return None, "no alternative with the same token count"
    q = f["heldout"][0]
    ci, cls = ws2.segments(tok, f["edit"], f["target"], q, f["subject"])
    xi, _ = ws2.segments(tok, f["edit"], alt, q, f["subject"])
    if len(ci) != len(xi):
        return None, "token count mismatch"
    return (alt, ci, xi, cls), None


def run_a(model, tok, f, pool, want_atp=True):
    got, why = a_inputs(tok, f, pool)
    if got is None:
        return None, why
    alt, ci, xi, cls = got
    t_id, a_id = ws2.tok_ids(tok, " " + f["target"])[0], ws2.tok_ids(tok, " " + alt)[0]
    c_acts, c_lg = record(model, torch.tensor([ci]))
    _, x_lg = record(model, torch.tensor([xi]))
    last = len(ci) - 1
    ld_c, ld_x = float(ld(c_lg, last, t_id, a_id)), float(ld(x_lg, last, t_id, a_id))
    if ld_c - ld_x < 1.0:
        return None, f"clean-corrupt logit difference {ld_c - ld_x:.2f} < 1"
    res = {"subject": f["subject"], "relation": f["relation"], "target": f["target"], "alt": alt, "ld_clean": ld_c,
           "ld_corrupt": ld_x, "classes": cls, "T": len(ci)}  # fmt: skip
    t0 = time.time()
    if want_atp:
        est, norm, ld_x2 = atp(model, torch.tensor([xi]), c_acts, last, t_id, a_id, ld_c, ld_x)
        res |= {"atp": est, "norm": norm, "ld_corrupt_atp_run": ld_x2, "atp_seconds": time.time() - t0}
    t1 = time.time()
    res["exact"] = exact(model, torch.tensor([xi]), c_acts, last, t_id, a_id, ld_c, ld_x)
    res["exact_seconds"] = time.time() - t1
    return res, None


# ---------------------------------------------------------------- task B (planted edit)


class Editor(we.Editor):
    """The frozen editor, with its key returned in float32 so that it also works for a bfloat16 model (identity for
    float32). Recorded in C1_FREEZE.md."""

    def key(self, layer, prompts, subject):
        return super().key(layer, prompts, subject).float()


def run_b(model, tok, facts, layer):
    we.mlp_out = lambda m, li: layers(m)[li].mlp.down_proj  # point the frozen editor at this model's MLPs
    t0 = time.time()
    cov = we.second_moments(model, tok, [layer], we.COV_TOKENS)
    ed = Editor(model, tok, PREFIXES, cov)
    out = {"cov_seconds": time.time() - t0, "edits": []}
    for f in facts:
        r: dict[str, Any] = {"subject": f["subject"]}
        try:
            d = ed.compute(layer, f, f["target"])
        except Exception as e:  # the edit did not take
            r |= {"took": False, "status": f"editor failed: {type(e).__name__}: {e}"}
            out["edits"].append(r)
            continue
        ids = torch.tensor([ws2.tok_ids(tok, f["edit"])])
        T = ids.shape[1]
        _, base_lg = record(model, ids)
        ed.apply(d)
        e_acts, e_lg = record(model, ids)
        if not ed.revert_all():
            raise RuntimeError("the editor did not revert exactly; stop")
        t_id = ws2.tok_ids(tok, " " + f["target"])[0]
        b_id = int(base_lg[0, -1].argmax())
        ld_e, ld_b = float(ld(e_lg, T - 1, t_id, b_id)), float(ld(base_lg, T - 1, t_id, b_id))
        r |= {"ld_edited": ld_e, "ld_base": ld_b, "took": ld_e - ld_b >= 1.0, "T": T, "delta_norm": d["delta_norm"],
              "subject_last_pos": we.subject_pos(tok, f["edit"], f["subject"])}  # fmt: skip
        if r["took"]:
            est, norm, _ = atp(model, ids, e_acts, T - 1, t_id, b_id, ld_e, ld_b)
            r |= {"atp": est, "norm": norm, "exact": exact(model, ids, e_acts, T - 1, t_id, b_id, ld_e, ld_b)}
        out["edits"].append(r)
        print(f"B {f['subject']} took={r['took']}", flush=True)
    return out


# ---------------------------------------------------------------- harness check (0.5B)


def harness_check(model, tok, test, pool):
    raw = json.loads(WS2_RAW.read_text())["A"]["facts"]
    out = {"tolerance": CHECK_TOL, "facts": []}
    for f in test[:CHECK_FACTS]:
        res, why = run_a(model, tok, f, pool)
        ref = next(r for r in raw if r["subject"] == f["subject"])
        if res is None:
            out["facts"].append({"subject": f["subject"], "status": why})
            continue
        diff = max(
            abs(a - b) for s, v in res["exact"].items() for a, b in zip(v, ref["sites"][s]["patch"], strict=True)
        )
        out["facts"].append({"subject": f["subject"], "max_abs_diff": diff, "trial": res})
    out["passed"] = all(
        isinstance(r.get("max_abs_diff"), float) and r["max_abs_diff"] <= CHECK_TOL for r in out["facts"]
    )
    return out


# ---------------------------------------------------------------- runner


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("size", choices=sorted(SIZES))
    ap.add_argument("out", type=Path)
    ap.add_argument("--smoke", action="store_true", help="one fact outside the measured sets, not judged")
    a = ap.parse_args()
    cfg = SIZES[a.size]
    torch.set_num_threads(THREADS)
    torch.manual_seed(0)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ckpt = a.out.with_suffix(".checkpoint.json")
    log: dict[str, Any] = json.loads(ckpt.read_text()) if ckpt.exists() else {}
    if log and (log.get("model"), log.get("revision"), log.get("smoke")) != (cfg["model"], cfg["revision"], a.smoke):
        raise SystemExit("checkpoint is for another run")
    log.setdefault("registration", "experiments/track_c/C1_REGISTRATION.md")
    log |= {"size": a.size, "model": cfg["model"], "revision": cfg["revision"], "dtype": cfg["dtype"],
            "edit_layer": cfg["edit_layer"], "threads": THREADS, "smoke": a.smoke,
            "torch": torch.__version__}  # fmt: skip
    log.setdefault("seconds_used", 0.0)
    log.setdefault("A", {"facts": [], "skipped": []})
    start = time.time() - log["seconds_used"]

    def save():
        log["seconds_used"] = time.time() - start
        tmp = ckpt.with_suffix(".tmp")
        tmp.write_text(strict_json(log) + "\n")
        tmp.replace(ckpt)

    def over_limit():
        return time.time() - start > cfg["limit_h"] * 3600

    tok = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg["revision"])
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"], revision=cfg["revision"], dtype=getattr(torch, cfg["dtype"])
    ).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    log["layers"] = len(layers(model))
    facts = json.loads(DATA.read_text())
    test = facts["test"]
    pool: dict[str, set] = {}
    for f in facts["calibration"] + test:
        pool.setdefault(f["relation"], set()).update([f["target"], f["alt"]])

    if a.smoke:  # one calibration fact and one B edit that are in no measured set; two layers only
        global ONLY_LAYERS
        ONLY_LAYERS = {0, len(layers(model)) - 1}
        res, why = run_a(model, tok, facts["calibration"][0], pool)
        log["smoke_A"] = res or {"status": why}
        save()  # kept even if B is cut off
        log["smoke_B"] = run_b(model, tok, [test[B_FACTS]], cfg["edit_layer"])
        save()
        a.out.write_text(strict_json(log, indent=1) + "\n")
        return

    if a.size == "0.5b" and "harness_check" not in log:
        log["harness_check"] = harness_check(model, tok, test, pool)
        save()
        print(f"harness check passed={log['harness_check']['passed']}", flush=True)
    if a.size == "0.5b" and not log["harness_check"]["passed"]:
        raise SystemExit("harness check failed: fix the harness before anything else runs")

    if "B" not in log and not over_limit():
        log["B"] = run_b(model, tok, test[:B_FACTS], cfg["edit_layer"])
        save()
    done = {r["subject"] for r in log["A"]["facts"]} | {r["subject"] for r in log["A"]["skipped"]}
    for f in test[A_FROM:]:
        if len(log["A"]["facts"]) >= cfg["facts"]:
            break
        if f["subject"] in done:
            continue
        if over_limit():
            log["stopped_by_limit"] = True
            break
        res, why = run_a(model, tok, f, pool)
        if res is None:
            log["A"]["skipped"].append({"subject": f["subject"], "reason": why})
        else:
            log["A"]["facts"].append(res)
        save()
        print(f"A {f['subject']} {'done' if res else why} ({len(log['A']['facts'])}/{cfg['facts']})", flush=True)
    log["finished"] = len(log["A"]["facts"]) >= cfg["facts"] and "B" in log
    save()
    a.out.write_text(strict_json(log, indent=1) + "\n")


if __name__ == "__main__":
    main()
