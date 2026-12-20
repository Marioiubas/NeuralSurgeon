"""Campaign III, WS2: activation patching (causal localization) on Qwen2.5-0.5B.

Protocol: docs/research/CAMPAIGN_III_PROTOCOL.md (WS2, pre-registered).

    python patching.py DATA_DIR OUT.json [--threads 2] [--smoke]

A  in-context fact: patch clean (true fact stated) activations into the corrupted
   run (alternative value stated), per layer, token position and component.
B  edited fact (positive control): patch a ROME-edited model's activations into
   the base model's run on the edit prompt.
C  concision preference: patch the run with the concision instruction into the run
   without it, at the shared suffix positions; metric is teacher-forced
   log p(concise reply) - log p(verbose reply) over their first 12 tokens.
Controls at every site: an off-target activation (another prompt's clean run, same
site) and Gaussian noise with the norm of the clean - corrupt difference.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import weight_edit as we  # noqa: E402
from facts import PREFIXES  # noqa: E402

from neuralsurgeon.store import json_safe  # noqa: E402

COMPONENTS = ("resid", "attn", "mlp")


def module(model, comp, layer):
    blk = model.model.layers[layer]
    return {"resid": blk, "attn": blk.self_attn.o_proj, "mlp": blk.mlp.down_proj}[comp]


def _out(o):
    return o[0] if isinstance(o, tuple) else o


@torch.no_grad()
def record(model, ids, mask=None):
    """Activations of every component at every layer: {(comp, layer): [batch, T, d]}."""
    acts, hs = {}, []
    for comp in COMPONENTS:
        for li in range(len(model.model.layers)):
            hs.append(
                module(model, comp, li).register_forward_hook(
                    lambda m, i, o, k=(comp, li): acts.__setitem__(k, _out(o).detach().clone())
                )
            )
    try:
        logits = model(input_ids=ids, attention_mask=mask).logits
    finally:
        for h in hs:
            h.remove()
    return acts, logits


@torch.no_grad()
def patched(model, ids, comp, layer, edits, mask=None):
    """Run a batch where row b gets out[b, pos_b] = vec_b at (comp, layer). edits: list of (pos, vec)."""

    def hook(m, i, o):
        h = _out(o).clone()
        for b, (pos, vec) in enumerate(edits):
            if pos is not None:
                if isinstance(pos, list):
                    h[b, pos] = vec
                else:
                    h[b, pos] = vec
        return (h, *o[1:]) if isinstance(o, tuple) else h

    hk = module(model, comp, layer).register_forward_hook(hook)
    try:
        return model(input_ids=ids, attention_mask=mask).logits
    finally:
        hk.remove()


def ld(logits, pos, a, b):
    lp = logits[:, pos].log_softmax(-1)
    return lp[:, a] - lp[:, b]


def recov(x, clean, corrupt):
    return ((x - corrupt) / (clean - corrupt)).tolist()


# ---------------------------------------------------------------- A: in-context facts


def tok_ids(tok, text):
    return tok(text, add_special_tokens=False).input_ids


def same_length_alt(tok, f, pool):
    n = len(tok_ids(tok, " " + f["target"]))
    for v in [f["alt"], *sorted(pool)]:
        if (
            v != f["target"]
            and len(tok_ids(tok, " " + v)) == n
            and tok_ids(tok, " " + v)[0] != tok_ids(tok, " " + f["target"])[0]
        ):
            return v
    return None


def segments(tok, statement_head, value, question, subject):
    """Token position classes of `Fact: {head} {value}.\n{question}`."""
    pre = tok_ids(tok, "Fact: " + statement_head)
    val = tok_ids(tok, " " + value)
    post = tok_ids(tok, ".\n" + question)
    ids = pre + val + post
    cls = ["fact_other"] * len(pre) + ["fact_value"] * len(val) + ["question_other"] * len(post)
    head_text = "Fact: " + statement_head
    s0 = head_text.index(subject)
    a = len(tok_ids(tok, head_text[:s0]))
    b = len(tok_ids(tok, head_text[: s0 + len(subject)]))
    for i in range(a, b):
        cls[i] = "fact_subject"
    q_start = len(pre) + len(val)
    qt = ".\n" + question
    s1 = qt.index(subject)
    a = q_start + len(tok_ids(tok, qt[:s1]))
    b = q_start + len(tok_ids(tok, qt[: s1 + len(subject)]))
    for i in range(a, min(b, len(cls))):
        cls[i] = "question_subject"
    cls[-1] = "last"
    return ids, cls


def experiment_a(model, tok, facts, pool, gen, ckpt=None):
    """ckpt: JSON file of finished per-fact results (restart safety); noise is seeded per fact."""
    per_fact, skipped = [], []
    done = json.loads(ckpt.read_text()) if ckpt is not None and ckpt.exists() else {}
    built = []
    for f in facts:
        alt = same_length_alt(tok, f, pool[f["relation"]])
        if alt is None:
            skipped.append({"subject": f["subject"], "reason": "no alternative with the same token count"})
            continue
        q = f["heldout"][0]
        ci, cls = segments(tok, f["edit"], f["target"], q, f["subject"])
        xi, _ = segments(tok, f["edit"], alt, q, f["subject"])
        if len(ci) != len(xi):
            skipped.append({"subject": f["subject"], "reason": "token count mismatch"})
            continue
        built.append((f, alt, ci, xi, cls))
    # clean activations for all (also used as off-target sources)
    cleans = {}
    for f, _alt, ci, _xi, _cls in built:
        cleans[f["subject"]] = record(model, torch.tensor([ci]))
    for idx, (f, alt, ci, xi, cls) in enumerate(built):
        if f["subject"] in done:
            if done[f["subject"]] is not None:
                per_fact.append(done[f["subject"]])
            else:
                skipped.append({"subject": f["subject"], "reason": "clean-corrupt logit difference < 1 (checkpointed)"})
            continue
        gen = torch.Generator().manual_seed(1000 + idx)
        t_id, a_id = tok_ids(tok, " " + f["target"])[0], tok_ids(tok, " " + alt)[0]
        c_acts, c_logits = cleans[f["subject"]]
        x_acts, x_logits = record(model, torch.tensor([xi]))
        last = len(ci) - 1
        ld_c, ld_x = float(ld(c_logits, last, t_id, a_id)), float(ld(x_logits, last, t_id, a_id))
        if ld_c - ld_x < 1.0:
            skipped.append({"subject": f["subject"], "reason": f"clean-corrupt logit difference {ld_c - ld_x:.2f} < 1"})
            done[f["subject"]] = None
            continue
        other = built[(idx + 1) % len(built)]
        o_acts = cleans[other[0]["subject"]][0]
        T = len(ci)
        res = {
            "subject": f["subject"],
            "relation": f["relation"],
            "target": f["target"],
            "alt": alt,
            "ld_clean": ld_c,
            "ld_corrupt": ld_x,
            "classes": cls,
            "sites": {},
        }
        batch = torch.tensor([xi] * T)
        for comp in COMPONENTS:
            for li in range(len(model.model.layers)):
                key = (comp, li)
                cl, xa, oa = c_acts[key][0], x_acts[key][0], o_acts[key][0]
                pl = patched(model, batch, comp, li, [(p, cl[p]) for p in range(T)])
                rec = recov(ld(pl, last, t_id, a_id), ld_c, ld_x)
                To = oa.shape[0]
                ol = patched(model, batch, comp, li, [(p, oa[min(p, To - 1)]) for p in range(T)])
                orec = recov(ld(ol, last, t_id, a_id), ld_c, ld_x)
                diff = (cl - xa).norm(dim=-1)
                noise = torch.randn(xa.shape, generator=gen)
                noise = noise / noise.norm(dim=-1, keepdim=True) * diff[:, None]
                nl = patched(model, batch, comp, li, [(p, xa[p] + noise[p]) for p in range(T)])
                nrec = recov(ld(nl, last, t_id, a_id), ld_c, ld_x)
                res["sites"][f"{comp}:{li}"] = {"patch": rec, "offtarget": orec, "noise": nrec}
        per_fact.append(res)
        if ckpt is not None:
            done[f["subject"]] = res
            tmp = ckpt.with_suffix(".tmp")
            tmp.write_text(json.dumps(json_safe(done), allow_nan=False))
            tmp.replace(ckpt)
        print(f"A {f['subject']} done", flush=True)
    return per_fact, skipped


def heads_a(model, tok, per_fact, facts_by_subject, top_layers):
    """Per-head patching at the final position via the o_proj input slice."""
    cfg = model.config
    nh = cfg.num_attention_heads
    hd = cfg.hidden_size // nh
    out = {}
    for f_res in per_fact:
        f = facts_by_subject[f_res["subject"]]
        ci, _ = segments(tok, f["edit"], f["target"], f["heldout"][0], f["subject"])
        xi, _ = segments(tok, f["edit"], f_res["alt"], f["heldout"][0], f["subject"])
        t_id, a_id = tok_ids(tok, " " + f["target"])[0], tok_ids(tok, " " + f_res["alt"])[0]
        last = len(ci) - 1
        for li in top_layers:
            got = {}
            o = module(model, "attn", li)
            h = o.register_forward_pre_hook(lambda m, i, got=got: got.__setitem__("x", i[0].detach().clone()))
            with torch.no_grad():
                model(input_ids=torch.tensor([ci]))
            h.remove()
            cx = got["x"][0, last]

            def pre(m, i, head, last=last, cx=cx):
                x = i[0].clone()
                x[0, last, head * hd : (head + 1) * hd] = cx[head * hd : (head + 1) * hd]
                return (x,)

            for head in range(nh):
                hk = o.register_forward_pre_hook(lambda m, i, head=head: pre(m, i, head))
                with torch.no_grad():
                    lg = model(input_ids=torch.tensor([xi])).logits
                hk.remove()
                r = recov(ld(lg, last, t_id, a_id), f_res["ld_clean"], f_res["ld_corrupt"])[0]
                out.setdefault(f"{li}:{head}", []).append(r)
    return {k: {"mean": sum(v) / len(v), "values": v} for k, v in out.items()}


# ---------------------------------------------------------------- B: edited fact


def experiment_b(model, tok, facts, gen, layer=3, n=6):
    cov = we.second_moments(model, tok, [layer], we.COV_TOKENS)
    ed = we.Editor(model, tok, PREFIXES, cov)
    out = []
    for f in facts[:n]:
        d = ed.compute(layer, f, f["target"])
        ids = torch.tensor([tok_ids(tok, f["edit"])])
        T = ids.shape[1]
        base_acts, base_logits = record(model, ids)
        ed.apply(d)
        e_acts, e_logits = record(model, ids)
        assert ed.revert_all()
        t_id = tok_ids(tok, " " + f["target"])[0]
        b_id = int(base_logits[0, -1].argmax())
        ld_e, ld_b = float(ld(e_logits, T - 1, t_id, b_id)), float(ld(base_logits, T - 1, t_id, b_id))
        subj_last = we.subject_pos(tok, f["edit"], f["subject"])
        res = {
            "subject": f["subject"],
            "ld_edited": ld_e,
            "ld_base": ld_b,
            "subject_last_pos": subj_last,
            "tokens": tok.convert_ids_to_tokens(ids[0].tolist()),
            "sites": {},
        }
        batch = ids.repeat(T, 1)
        for comp in COMPONENTS:
            for li in range(len(model.model.layers)):
                el, bl = e_acts[(comp, li)][0], base_acts[(comp, li)][0]
                pl = patched(model, batch, comp, li, [(p, el[p]) for p in range(T)])
                diff = (el - bl).norm(dim=-1)
                noise = torch.randn(bl.shape, generator=gen)
                noise = noise / noise.norm(dim=-1, keepdim=True) * diff[:, None]
                nl = patched(model, batch, comp, li, [(p, bl[p] + noise[p]) for p in range(T)])
                res["sites"][f"{comp}:{li}"] = {
                    "patch": recov(ld(pl, T - 1, t_id, b_id), ld_e, ld_b),
                    "noise": recov(ld(nl, T - 1, t_id, b_id), ld_e, ld_b),
                }
        out.append(res)
        print(f"B {f['subject']} done", flush=True)
    return out


# ---------------------------------------------------------------- C: concision preference


def experiment_c(model, tok, tickets, gen, rule=" Keep your reply under 40 words.", n_reply=12):
    from steer3 import prompt_text

    def score(logits, plen, reply):
        lp = logits[:, plen - 1 : plen - 1 + len(reply)].log_softmax(-1)
        return float(lp.gather(-1, torch.tensor(reply)[None, :, None]).sum())

    out = []
    for i, r in enumerate(tickets):
        ic = tok_ids(tok, prompt_text(tok, r, rule))
        ix = tok_ids(tok, prompt_text(tok, r))
        po = tok_ids(tok, prompt_text(tok, tickets[(i + 1) % len(tickets)], rule))
        k = 0
        while k < min(len(ic), len(ix)) and ic[-1 - k] == ix[-1 - k]:
            k += 1
        replies = {"conc": tok_ids(tok, r["concise"])[:n_reply], "verb": tok_ids(tok, r["verbose"])[:n_reply]}
        rec = {}
        for name, rep in replies.items():
            for src, ids in (("c", ic), ("x", ix), ("o", po)):
                rec[(src, name)] = record(model, torch.tensor([ids + rep]))
        m_clean = score(rec[("c", "conc")][1], len(ic), replies["conc"]) - score(
            rec[("c", "verb")][1], len(ic), replies["verb"]
        )
        m_corr = score(rec[("x", "conc")][1], len(ix), replies["conc"]) - score(
            rec[("x", "verb")][1], len(ix), replies["verb"]
        )
        res = {"id": r["id"], "clean": m_clean, "corrupt": m_corr, "shared_suffix": k, "sites": {}}
        for comp in COMPONENTS:
            for li in range(len(model.model.layers)):
                for pos_name, rel in (("last", [1]), ("suffix", list(range(1, k + 1)))):
                    vals = {}
                    for cname in ("patch", "offtarget", "noise"):
                        ms = []
                        for name, rep in replies.items():
                            ca = rec[("c", name)][0][(comp, li)][0]
                            xa = rec[("x", name)][0][(comp, li)][0]
                            oa = rec[("o", name)][0][(comp, li)][0]
                            pos_x = [len(ix) - j for j in rel]
                            src = [len(ic) - j for j in rel]
                            if cname == "patch":
                                vec = ca[src]
                            elif cname == "offtarget":
                                vec = oa[[len(po) - j for j in rel if len(po) - j >= 0]]
                                if len(vec) != len(rel):
                                    vec = None
                            else:
                                d = (ca[src] - xa[pos_x]).norm(dim=-1)
                                z = torch.randn(len(rel), xa.shape[-1], generator=gen)
                                vec = xa[pos_x] + z / z.norm(dim=-1, keepdim=True) * d[:, None]
                            if vec is None:
                                ms = None
                                break
                            lg = patched(model, torch.tensor([ix + rep]), comp, li, [(pos_x, vec)])
                            ms.append(score(lg, len(ix), rep))
                        if ms is None or abs(m_clean - m_corr) < 1e-6:
                            vals[cname] = None
                        else:
                            vals[cname] = (ms[0] - ms[1] - m_corr) / (m_clean - m_corr)
                    res["sites"][f"{comp}:{li}:{pos_name}"] = vals
        out.append(res)
        print(f"C {r['id']} done", flush=True)
    return out


@torch.no_grad()
def record_one(model, ids, comp, li):
    got = {}
    h = module(model, comp, li).register_forward_hook(lambda m, i, o: got.__setitem__("a", _out(o).detach().clone()))
    try:
        lg = model(input_ids=ids).logits
    finally:
        h.remove()
    return got["a"], lg


# ---------------------------------------------------------------- analysis


def implicated(per_fact, classes_key="classes"):
    """Mean recovery per (component, layer, position class), with control percentiles per component."""
    agg, ctrl = {}, {c: [] for c in COMPONENTS}
    for r in per_fact:
        for site, v in r["sites"].items():
            comp, li = site.split(":")[:2]
            for p, x in enumerate(v["patch"]):
                cl = (
                    r[classes_key][p]
                    if classes_key in r
                    else (
                        "subject_last"
                        if p == r.get("subject_last_pos")
                        else ("last" if p == len(v["patch"]) - 1 else "other")
                    )
                )
                agg.setdefault((comp, int(li), cl), []).append(x)
            for k in ("offtarget", "noise"):
                if k in v:
                    ctrl[comp] += [x for x in v[k] if x is not None]
    p95 = {c: (sorted(v)[int(0.95 * (len(v) - 1))] if v else None) for c, v in ctrl.items()}
    rows = []
    for (comp, li, cl), xs in sorted(agg.items()):
        m = sum(xs) / len(xs)
        rows.append(
            {
                "component": comp,
                "layer": li,
                "position": cl,
                "mean_recovery": m,
                "n": len(xs),
                "implicated": m >= 0.5 and p95[comp] is not None and m > p95[comp],
            }
        )
    return {"control_p95": p95, "sites": rows, "implicated": [r for r in rows if r["implicated"]]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--revision", default="7ae557604adf67be50417f59c2c2f167def9a775")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--parts", default="ABC")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    model = AutoModelForCausalLM.from_pretrained(a.model, revision=a.revision, dtype=torch.float32).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    facts = json.loads((a.data / "facts.json").read_text())
    test = facts["test"][:10]
    pool = {}
    for f in facts["calibration"] + facts["test"]:
        pool.setdefault(f["relation"], set()).update([f["target"], f["alt"]])
    tickets = json.loads((a.data / "support.json").read_text())["construct"][:8]
    n_b = 6
    if a.smoke:
        test, tickets, n_b = test[:2], tickets[:1], 1
        we.COV_TOKENS = 2000
    gen = torch.Generator().manual_seed(0)
    log = {
        "model": a.model,
        "revision": a.revision,
        "protocol": "docs/research/CAMPAIGN_III_PROTOCOL.md#ws2",
        "smoke": a.smoke,
    }
    if a.out.exists():  # resume: keep finished parts (each part is deterministic given model, data and seed)
        prev = json.loads(a.out.read_text())
        if prev.get("model") == a.model and prev.get("revision") == a.revision and prev.get("smoke") == a.smoke:
            log |= {k: prev[k] for k in ("A", "B", "C") if k in prev}
            log["resumed_parts"] = [k for k in ("A", "B", "C") if k in prev]
            a.parts = "".join(x for x in a.parts if x not in prev)

    def dump():
        a.out.write_text(json.dumps(json_safe(log), indent=1, allow_nan=False) + "\n")

    if "A" in a.parts:
        per, skipped = experiment_a(
            model, tok, test, pool, gen, ckpt=a.out.with_name(a.out.stem + "_A_checkpoint.json")
        )
        an = implicated(per)
        attn_rank = {}
        for r in an["sites"]:
            if r["component"] == "attn":
                attn_rank[r["layer"]] = max(attn_rank.get(r["layer"], -9), r["mean_recovery"])
        top = sorted(attn_rank, key=lambda k: -attn_rank[k])[:3]
        log["A"] = {
            "facts": per,
            "skipped": skipped,
            "analysis": an,
            "head_layers": top,
            "heads": heads_a(model, tok, per, {f["subject"]: f for f in test}, top),
        }
        dump()
    if "B" in a.parts:
        per = experiment_b(model, tok, test, gen, n=n_b)
        log["B"] = {"facts": per, "analysis": implicated(per, classes_key="_none_")}
        dump()
    if "C" in a.parts:
        per = experiment_c(model, tok, tickets, gen)
        agg = {}
        for r in per:
            for site, v in r["sites"].items():
                agg.setdefault(site, {"patch": [], "offtarget": [], "noise": []})
                for k in v:
                    if v[k] is not None:
                        agg[site][k].append(v[k])
        summ = {s: {k: (sum(x) / len(x) if x else None) for k, x in v.items()} for s, v in agg.items()}
        log["C"] = {"tickets": per, "mean_recovery": summ}
        dump()
    log["seconds_total"] = time.time() - t0
    dump()


if __name__ == "__main__":
    main()
