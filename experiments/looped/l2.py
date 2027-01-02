"""L2: attribution patching (AtP) against exact patching in Ouro-1.4B, per layer and loop (L2_REGISTRATION.md).

Runs in the transformers 4.57.6 environment (see ouro/NOTICE.md):

    .venv-ouro/bin/python experiments/looped/l2.py timing benchmarks/looped/l2/run_timing.json
    .venv-ouro/bin/python experiments/looped/l2.py run benchmarks/looped/l2/run.json --facts 20

A site is (component, layer, loop, position). Each module runs once per loop, so its t-th call in a forward pass is
loop t; the hooks count calls. Task A (in-context fact) and task B (planted ROME edit) are C1's and WS2's, with
their prompts, tokens and metric unchanged; only the sites are new. No generation: every pass is a forward pass
with ``use_cache=False`` on a batch that repeats one prompt, so nothing is padded. Raw values only; the judging is
in l2_analysis.py. A checkpoint is written after every fact and edit, and the run resumes from it. The base weights
are only read: the planted edit is in memory, reverted and checked by digest.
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
for p in (ROOT, ROOT / "experiments/looped", ROOT / "experiments/personalization",
          ROOT / "experiments/personalization/campaign3"):  # fmt: skip
    sys.path.insert(0, str(p))

import ouro  # noqa: E402
import patching as ws2  # noqa: E402  (WS2's prompt, token and metric helpers, unchanged)
import weight_edit as we  # noqa: E402  (frozen editor, used as it is)
from facts import PREFIXES  # noqa: E402

from neuralsurgeon.store import strict_json, tensor_digest  # noqa: E402

REGISTRATION = "experiments/looped/L2_REGISTRATION.md"
DATA = ROOT / "benchmarks/open_models/personalization/2026-12-17-campaign3/data/facts.json"
COMPONENTS = ("resid", "attn", "mlp")
LOOPS = 4
EDIT_LAYER = 8
A_FROM, A_WANT, A_MIN = 10, 20, 16
B_FACTS = 6
CHECK_TOL = 1e-4
USABLE = TOOK = 1.0  # WS2's and C1's thresholds on the logit difference (tests lower them)
LIMIT_H = 16.0
B_RESERVE_H = 3.0  # task A stops early enough to leave this for task B
THREADS = 4
PASS_S = (0.97, 0.63)  # seconds per pass at 4 loops = a + b * rows, from benchmarks/looped/l2/timing.json

we.mlp_out = lambda m, li: m.model.layers[li].mlp.down_proj  # point the frozen editor at Ouro's MLPs, as L1


class HarnessFailure(RuntimeError):
    """A revert did not restore the base, or the start-of-run check failed: the run stops."""


# ---------------------------------------------------------------- sites


def n_layers(model) -> int:
    return len(model.model.layers)


def module(model, comp: str, li: int):
    blk = model.model.layers[li]
    return {"resid": blk, "attn": blk.self_attn.o_proj, "mlp": blk.mlp.down_proj}[comp]


def modules(model) -> list[tuple[str, int]]:
    return [(c, li) for c in COMPONENTS for li in range(n_layers(model))]


def loops(model) -> int:
    return int(model.model.total_ut_steps)


def key(c: str, li: int, t: int | str) -> str:
    """Site key without the position: t is the loop (1-based) or "all" for the layer-level patch."""
    return f"{c}:{li}:{t}"


def _out(o):
    return o[0] if isinstance(o, tuple) else o


def _replace(o, h):
    return (h, *o[1:]) if isinstance(o, tuple) else h


def ld(logits, pos, a, b):
    x = logits[:, pos]
    lp = (x if x.dtype == torch.float64 else x.float()).log_softmax(-1)
    return lp[:, a] - lp[:, b]


def forward(model, ids=None, embeds=None):
    return model(input_ids=ids, inputs_embeds=embeds, use_cache=False).logits


@torch.no_grad()
def record(model, ids) -> tuple[dict[tuple[str, int], list[torch.Tensor]], torch.Tensor]:
    """Every module's output at every call (loop), and the logits."""
    acts: dict[tuple[str, int], list[torch.Tensor]] = {s: [] for s in modules(model)}
    hs = [
        module(model, c, li).register_forward_hook(lambda m, i, o, k=(c, li): acts[k].append(_out(o).detach().clone()))
        for c, li in modules(model)
    ]
    try:
        logits = forward(model, ids)
    finally:
        for h in hs:
            h.remove()
    if any(len(v) != loops(model) for v in acts.values()):
        raise HarnessFailure(f"expected {loops(model)} calls per module, got {sorted({len(v) for v in acts.values()})}")
    return acts, logits


@torch.no_grad()
def patched_logits(model, ids, comp, li, clean: list[torch.Tensor], positions: list[int], at: set[int]):
    """Row r of a batch gets the clean activation at position positions[r], at the calls (0-based loops) in ``at``."""
    R = len(positions)
    batch = ids.repeat(R, 1)
    rows, pos = torch.arange(R), torch.tensor(positions)
    calls = {"n": 0}

    def hook(m, i, o):
        t = calls["n"]
        calls["n"] += 1
        if t not in at:
            return None
        h = _out(o).clone()
        h[rows, pos] = clean[t][0, pos].to(h.dtype)
        return _replace(o, h)

    hk = module(model, comp, li).register_forward_hook(hook)
    try:
        return forward(model, batch)
    finally:
        hk.remove()


def exact(model, ids, clean_acts, positions, pos_out, t_id, a_id, ld_clean, ld_corr) -> dict[str, list[float]]:
    """Recovery at every (component, layer, loop) and at the layer level (all loops), at each position."""
    out = {}
    L = loops(model)
    for c, li in modules(model):
        for t in [*range(1, L + 1), "all"]:
            at = set(range(L)) if t == "all" else {t - 1}
            lg = patched_logits(model, ids, c, li, clean_acts[(c, li)], positions, at)
            x = ld(lg, pos_out, t_id, a_id)
            out[key(c, li, t)] = ((x - ld_corr) / (ld_clean - ld_corr)).tolist()
    return out


def atp(model, ids, clean_acts, pos_out, t_id, a_id, ld_clean, ld_corr) -> tuple[dict, dict, float]:
    """AtP estimate and difference norm at every (component, layer, loop) and every position, from one forward and
    one backward pass on the corrupted run."""
    acts: dict[tuple[str, int], list[torch.Tensor]] = {s: [] for s in modules(model)}

    def keep(m, i, o, k):
        t = _out(o)
        t.retain_grad()
        acts[k].append(t)

    hs = [
        module(model, c, li).register_forward_hook(lambda m, i, o, k=(c, li): keep(m, i, o, k))
        for c, li in modules(model)
    ]
    try:
        emb = model.get_input_embeddings()(ids).detach().requires_grad_(True)
        logits = forward(model, embeds=emb)
        metric = ld(logits, pos_out, t_id, a_id)[0]
        metric.backward()
    finally:
        for h in hs:
            h.remove()
    est, norm = {}, {}
    for (c, li), calls in acts.items():
        for t, a in enumerate(calls, start=1):
            d = clean_acts[(c, li)][t - 1][0].float() - a.detach()[0].float()
            g = a.grad[0].float()
            est[key(c, li, t)] = ((d * g).sum(-1) / (ld_clean - ld_corr)).tolist()
            norm[key(c, li, t)] = d.norm(dim=-1).tolist()
    return est, norm, float(metric.detach())


def check(model, res: dict) -> dict[str, Any]:
    """The registered harness check: resid at the last layer, last loop, last position recovers 1; the AtP pass's
    corrupted LD equals the recorded one."""
    last = key("resid", n_layers(model) - 1, loops(model))
    rec = res["exact"][last][-1]  # the last measured position is the last token
    dl = abs(res["ld_corrupt_atp_run"] - res["ld_corrupt"])
    return {"resid_last_recovery": rec, "ld_corrupt_diff": dl, "tolerance": CHECK_TOL,
            "passed": abs(rec - 1.0) <= CHECK_TOL and dl <= CHECK_TOL}  # fmt: skip


def measure(model, c_ids, x_ids, c_acts, positions, last, t_id, a_id, ld_c, ld_x) -> dict[str, Any]:
    t0 = time.time()
    est, norm, ld_x2 = atp(model, x_ids, c_acts, last, t_id, a_id, ld_c, ld_x)
    res = {"atp": est, "norm": norm, "ld_corrupt_atp_run": ld_x2, "atp_seconds": time.time() - t0}
    t1 = time.time()
    res["exact"] = exact(model, x_ids, c_acts, positions, last, t_id, a_id, ld_c, ld_x)
    res["exact_seconds"] = time.time() - t1
    return res


# ---------------------------------------------------------------- task A


def a_positions(cls: list[str]) -> list[int]:
    return [i for i, c in enumerate(cls) if c == "fact_value"] + [len(cls) - 1]


def run_a(model, tok, f, pool) -> tuple[dict | None, str | None]:
    alt = ws2.same_length_alt(tok, f, pool[f["relation"]])
    if alt is None:
        return None, "no alternative with the same token count"
    q = f["heldout"][0]
    ci, cls = ws2.segments(tok, f["edit"], f["target"], q, f["subject"])
    xi, _ = ws2.segments(tok, f["edit"], alt, q, f["subject"])
    if len(ci) != len(xi):
        return None, "token count mismatch"
    t_id, a_id = ws2.tok_ids(tok, " " + f["target"])[0], ws2.tok_ids(tok, " " + alt)[0]
    c_ids, x_ids = torch.tensor([ci]), torch.tensor([xi])
    c_acts, c_lg = record(model, c_ids)
    _, x_lg = record(model, x_ids)
    last = len(ci) - 1
    ld_c, ld_x = float(ld(c_lg, last, t_id, a_id)), float(ld(x_lg, last, t_id, a_id))
    if ld_c - ld_x < USABLE:
        return None, f"clean-corrupt logit difference {ld_c - ld_x:.2f} < 1"
    positions = a_positions(cls)
    res = {"subject": f["subject"], "relation": f["relation"], "target": f["target"], "alt": alt, "ld_clean": ld_c,
           "ld_corrupt": ld_x, "classes": cls, "T": len(ci), "positions": positions}  # fmt: skip
    res |= measure(model, c_ids, x_ids, c_acts, positions, last, t_id, a_id, ld_c, ld_x)
    res["check"] = check(model, res)
    return res, None


# ---------------------------------------------------------------- task B (planted edit)


def run_b(model, tok, facts, layer, ckpt_b: dict | None = None, save=lambda b: None, over=lambda: False):
    out = ckpt_b or {"edits": []}
    base = tensor_digest(we.mlp_out(model, layer).weight)
    t0 = time.time()
    cov = we.second_moments(model, tok, [layer], we.COV_TOKENS)  # recomputed on resume; deterministic
    out.setdefault("cov_seconds", []).append(time.time() - t0)
    ed = we.Editor(model, tok, PREFIXES, cov)
    done = {r["subject"] for r in out["edits"]}
    for f in facts:
        if f["subject"] in done:
            continue
        if over():
            out["stopped_by_limit"] = True
            break
        t_start = time.time()
        r: dict[str, Any] = {"subject": f["subject"]}
        try:
            d = ed.compute(layer, f, f["target"])
        except Exception as e:  # the edit did not take
            r |= {"took": False, "status": f"editor failed: {type(e).__name__}: {e}"}
            out["edits"].append(r)
            save(out)
            continue
        ids_l = ws2.tok_ids(tok, f["edit"])
        ids, T = torch.tensor([ids_l]), len(ids_l)
        _, base_lg = record(model, ids)
        ed.apply(d)
        try:
            e_acts, e_lg = record(model, ids)
        finally:
            ok = ed.revert_all()
        if not ok or tensor_digest(we.mlp_out(model, layer).weight) != base:
            raise HarnessFailure("the editor did not revert to the base weight; stop")
        t_id = ws2.tok_ids(tok, " " + f["target"])[0]
        b_id = int(base_lg[0, -1].argmax())
        ld_e, ld_b = float(ld(e_lg, T - 1, t_id, b_id)), float(ld(base_lg, T - 1, t_id, b_id))
        spos = we.subject_pos(tok, f["edit"], f["subject"])
        if spos == T - 1:
            raise HarnessFailure(f"{f['subject']}: the subject's last token is the prompt's last token")
        r |= {"ld_edited": ld_e, "ld_base": ld_b, "took": ld_e - ld_b >= TOOK, "T": T, "delta_norm": d["delta_norm"],
              "subject_last_pos": spos, "positions": [spos, T - 1], "ld_clean": ld_e, "ld_corrupt": ld_b}  # fmt: skip
        if r["took"]:
            r |= measure(model, ids, ids, e_acts, [spos, T - 1], T - 1, t_id, b_id, ld_e, ld_b)
            r["check"] = check(model, r)
        r["seconds"] = time.time() - t_start
        out["edits"].append(r)
        save(out)
        print(f"B {f['subject']} took={r['took']}", flush=True)
    return out


# ---------------------------------------------------------------- runner


def load_all(threads: int):
    torch.manual_seed(0)
    torch.set_num_threads(threads)
    model, tok = ouro.load()
    for p in model.parameters():
        p.requires_grad_(False)
    facts = json.loads(DATA.read_text())
    pool: dict[str, set] = {}
    for f in facts["calibration"] + facts["test"]:
        pool.setdefault(f["relation"], set()).update([f["target"], f["alt"]])
    return model, tok, facts, pool


def base_log(model) -> dict[str, Any]:
    import transformers

    return {"registration": REGISTRATION, "model": "ByteDance/Ouro-1.4B", "revision": ouro.REVISION,
            "dtype": "float32", "loops": loops(model), "layers": n_layers(model), "edit_layer": EDIT_LAYER,
            "threads": THREADS, "torch": torch.__version__, "transformers": transformers.__version__,
            "generation": "none; forward passes with use_cache=False on unpadded batches"}  # fmt: skip


def mean_rows(tok, facts, pool) -> float:
    """Mean number of measured positions over the facts A would use, from tokens alone."""
    rows = []
    for f in facts["test"][A_FROM:]:
        alt = ws2.same_length_alt(tok, f, pool[f["relation"]])
        if alt is None:
            continue
        _, cls = ws2.segments(tok, f["edit"], f["target"], f["heldout"][0], f["subject"])
        rows.append(len(a_positions(cls)))
    return sum(rows[:A_WANT]) / len(rows[:A_WANT])


def timing(a) -> None:
    """One calibration fact (A) and one calibration edit (B), end to end, and the projection (section 7)."""
    t0 = time.time()
    model, tok, facts, pool = load_all(a.threads)
    log = base_log(model) | {"mode": "timing", "load_seconds": time.time() - t0}
    for f in facts["calibration"]:
        t = time.time()
        res, why = run_a(model, tok, f, pool)
        if res is not None:
            log["A"] = {"subject": f["subject"], "rows": len(res["positions"]), "seconds": time.time() - t,
                        "check": res["check"]}  # fmt: skip
            break
        log.setdefault("A_skipped", []).append({"subject": f["subject"], "reason": why})
    b = run_b(model, tok, facts["calibration"][:1], EDIT_LAYER)
    e = b["edits"][0]
    log["B"] = {"subject": e["subject"], "took": e["took"], "seconds": e.get("seconds"),
                "cov_seconds": b["cov_seconds"][0], "check": e.get("check")}  # fmt: skip
    rows = mean_rows(tok, facts, pool)
    scale = (PASS_S[0] + PASS_S[1] * rows) / (PASS_S[0] + PASS_S[1] * log["A"]["rows"])
    a_fact = log["A"]["seconds"] * scale
    b_edit = e.get("seconds") or 0.0
    fixed = log["load_seconds"] + b["cov_seconds"][0]
    n = A_WANT
    while n > A_MIN and fixed + n * a_fact + B_FACTS * b_edit > LIMIT_H * 3600:
        n -= 1
    proj = fixed + n * a_fact + B_FACTS * b_edit
    log["projection"] = {"mean_rows_A": rows, "seconds_per_A_fact": a_fact, "seconds_per_B_edit": b_edit,
                         "facts": n, "seconds": proj, "limit_seconds": LIMIT_H * 3600,
                         "fits": proj <= LIMIT_H * 3600}  # fmt: skip
    if not log["B"]["took"]:
        log["projection"]["note"] = "the calibration edit did not take; B's per-edit time is a lower bound"
    write(a.out, log)
    print(json.dumps(log["projection"], indent=1), flush=True)


def write(path: Path, log: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(strict_json(log, indent=1) + "\n")
    tmp.replace(path)


def run(a) -> None:
    ckpt = a.out.with_suffix(".checkpoint.json")
    log: dict[str, Any] = json.loads(ckpt.read_text()) if ckpt.exists() else {}
    t_load = time.time()
    model, tok, facts, pool = load_all(a.threads)
    head = base_log(model) | {"mode": "run", "facts_wanted": a.facts}
    if log and any(log.get(k) != v for k, v in head.items()):
        raise SystemExit("checkpoint is for another run")
    log = head | log
    log.setdefault("seconds_used", 0.0)
    log.setdefault("A", {"facts": [], "skipped": []})
    start = t_load - log["seconds_used"]  # the load is counted, on a resume too

    def save():
        log["seconds_used"] = time.time() - start
        write(ckpt, log)

    def a_over():
        return time.time() - start > (LIMIT_H - B_RESERVE_H) * 3600

    done = {r["subject"] for r in log["A"]["facts"]} | {r["subject"] for r in log["A"]["skipped"]}
    for f in facts["test"][A_FROM:]:
        if len(log["A"]["facts"]) >= a.facts:
            break
        if f["subject"] in done:
            continue
        if a_over():
            log["A"]["stopped_by_limit"] = True
            break
        t = time.time()
        res, why = run_a(model, tok, f, pool)
        if res is None:
            log["A"]["skipped"].append({"subject": f["subject"], "reason": why})
        else:
            res["seconds"] = time.time() - t
            log["A"]["facts"].append(res)
            if len(log["A"]["facts"]) == 1 and not res["check"]["passed"]:
                log["status"] = "void: harness not verified (start-of-run check failed on the first A fact)"
                save()
                write(a.out, log)
                print(log["status"], flush=True)
                return
        save()
        n = len(log["A"]["facts"])
        print(f"A {f['subject']} {'done' if res else why} ({n}/{a.facts})", flush=True)

    def b_save(b):
        log["B"] = b
        save()

    log["B"] = run_b(model, tok, facts["test"][:B_FACTS], EDIT_LAYER, log.get("B"), b_save,
                     lambda: time.time() - start > LIMIT_H * 3600)  # fmt: skip
    log["status"] = "done"
    save()
    write(a.out, log)
    if ckpt.exists() and json.loads(ckpt.read_text()) == json.loads(a.out.read_text()):
        ckpt.unlink()
    print("done", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["timing", "run"])
    ap.add_argument("out", type=Path)
    ap.add_argument("--facts", type=int, default=A_WANT)
    ap.add_argument("--threads", type=int, default=THREADS)
    a = ap.parse_args()
    if a.mode == "run" and not A_MIN <= a.facts <= A_WANT:
        raise SystemExit(f"--facts must be between {A_MIN} and {A_WANT}")
    (timing if a.mode == "timing" else run)(a)


if __name__ == "__main__":
    main()
