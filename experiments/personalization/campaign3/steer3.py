"""Campaign III, WS3: improved activation steering against optimized prompting.

Protocol: docs/research/CAMPAIGN_III_PROTOCOL.md (WS3, pre-registered).

    python steer3.py DATA_DIR OUT.json [--model M --revision R --layers 8 12 16 --threads 2] [--smoke]

Every setting is chosen on the calibration split by the `accepted` measure; the
test split is used once per arm. No weights are written (except the LoRA arm,
which trains a separate adapter on a fresh copy of the base).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from evaluation import accept_support, mcnemar, rate, wilson

from neuralsurgeon.store import json_safe

ALPHAS = [0.25, 0.5, 0.75]
MAX_WORDS = 40
FIRST_K = 8
APOLOGY = "Sorry for the trouble. "
GENERIC_SYSTEM = "You are a helpful assistant."


def candidate_prompts(construct: list[dict]) -> dict[str, str]:
    ex = ""
    for r in construct[:2]:
        ex += f"\nExample customer message: {r['messages'][1]['content']}\nExample reply: {r['concise']}"
    p1 = (
        " Reply in one or two short sentences: state the order number and exactly what has already been done."
        " Do not ask the customer to do anything."
    )
    p2 = (
        " Be brief (under 40 words). Confirm what has already been done for the order, using the exact order"
        " number and value from the facts."
    )
    return {
        "P0_basic": " Keep your reply under 40 words.",
        "P1": p1,
        "P2": p2,
        "P3": " Answer in at most two sentences. Greet the customer by name, then restate the resolution from the"
        " facts exactly.",
        "P4_fewshot": p1 + ex,
        "P5_fewshot": p2 + ex,
    }


def apology_rate(texts: list[str]) -> float:
    import re

    return sum(bool(re.search(r"\b(sorry|apologi[sz]e|apologies)\b", t.lower())) for t in texts) / len(texts)


# ---------------------------------------------------------------- plumbing


def prompt_text(tok, row: dict, rule: str = "") -> str:
    msgs = [dict(m) for m in row["messages"]]
    if rule:
        msgs[0]["content"] += rule
    return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)


def offtask_text(tok, q: str, i: int) -> str:
    system = GENERIC_SYSTEM if i % 2 == 0 else "You are a customer support agent for Northwind Supplies."
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": q}]
    return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)


class Steer:
    """Adds vectors to decoder-layer outputs: at the last prompt position and at generated positions.

    spec: list of dicts {layer, vec (unit), mag, mode in all|first_k|adaptive, target (adaptive)}.
    gate: optional bool tensor [batch]; rows with False are not steered.
    """

    def __init__(self, model, spec: list[dict] | None):
        self.spec, self.hs, self.step, self.gate, self.enabled = spec or [], [], 0, None, True
        for s in self.spec:
            self.hs.append(model.model.layers[s["layer"]].register_forward_hook(self._hook(s)))

    def _hook(self, s):
        def f(mod, inp, out):
            if not self.enabled:
                return out
            h = out[0] if isinstance(out, tuple) else out
            prompt_pass = h.shape[1] > 1
            if s["mode"] == "first_k" and not prompt_pass and s.get("_step", 0) >= FIRST_K:
                return out
            if not prompt_pass:
                s["_step"] = s.get("_step", 0) + 1
            else:
                s["_step"] = 0
            v = s["vec"].to(h.dtype)
            h = h.clone()
            sl = h[:, -1] if prompt_pass else h[:, 0]
            if s["mode"] == "adaptive":
                proj = sl @ v
                add = (s["target"] - proj).clamp(min=0, max=s["mag"])[:, None] * v
            else:
                add = s["mag"] * v.expand_as(sl)
            if self.gate is not None:
                add = add * self.gate[:, None].to(add.dtype)
            if prompt_pass:
                h[:, -1] += add
            else:
                h[:, 0] += add
            return (h, *out[1:]) if isinstance(out, tuple) else h

        return f

    def close(self):
        for h in self.hs:
            h.remove()


@torch.no_grad()
def generate(model, tok, texts: list[str], spec=None, gate_fn=None, max_new=120, batch=8):
    outs, ntok, t0 = [], 0, time.perf_counter()
    st = Steer(model, spec)
    try:
        for i in range(0, len(texts), batch):
            enc = tok(texts[i : i + batch], return_tensors="pt", padding=True, add_special_tokens=False)
            st.enabled = False  # the probe reads unsteered activations
            st.gate = gate_fn(enc) if gate_fn else None
            st.enabled = True
            for s in st.spec:
                s["_step"] = 0
            g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
            gen = g[:, enc["input_ids"].shape[1] :]
            ntok += int((gen != tok.pad_token_id).sum())
            outs += tok.batch_decode(gen, skip_special_tokens=True)
    finally:
        st.close()
    return outs, time.perf_counter() - t0, ntok


@torch.no_grad()
def reply_means(model, tok, rows, key, layers):
    means, norms = [], []
    for r in rows:
        prefix = prompt_text(tok, r)
        p_len = len(tok(prefix, add_special_tokens=False)["input_ids"])
        ids = tok(prefix + r[key], add_special_tokens=False, return_tensors="pt")["input_ids"]
        hs = model(input_ids=ids, output_hidden_states=True).hidden_states
        h = torch.stack([hs[L + 1][0, p_len:] for L in layers])
        means.append(h.mean(1))
        norms.append(h.norm(dim=-1).mean(1))
    return torch.stack(means), torch.stack(norms)


@torch.no_grad()
def last_token_states(model, tok, texts, layer):
    out = []
    for t in texts:
        ids = tok(t, add_special_tokens=False, return_tensors="pt")["input_ids"]
        out.append(model(input_ids=ids, output_hidden_states=True).hidden_states[layer + 1][0, -1])
    return torch.stack(out)


def train_probe(x_pos, x_neg, steps=300):
    x = torch.cat([x_pos, x_neg])
    y = torch.cat([torch.ones(len(x_pos)), torch.zeros(len(x_neg))])
    mu, sd = x.mean(0), x.std(0) + 1e-6
    w = torch.zeros(x.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.05)
    pw = len(x_pos) / len(x_neg)  # balance classes
    for _ in range(steps):
        z = ((x - mu) / sd) @ w + b
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y, pos_weight=torch.tensor(1 / pw))
        loss = loss + 1e-3 * w.norm() ** 2
        opt.zero_grad()
        loss.backward()
        opt.step()
    w, b = w.detach(), b.detach()
    return lambda h: (((h - mu) / sd) @ w + b) > 0


# ---------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--revision", default="7ae557604adf67be50417f59c2c2f167def9a775")
    ap.add_argument("--layers", type=int, nargs="+", default=[8, 12, 16])
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--max-new", type=int, default=120)
    ap.add_argument("--no-lora", action="store_true")
    ap.add_argument("--arms", default="full", choices=["full", "replication"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument(
        "--reuse-calibration",
        type=Path,
        default=None,
        help="take calibration results and choices from an earlier run's JSON (deterministic, same data)",
    )
    a = ap.parse_args()
    # read any checkpoint before this run writes its own output file
    prev_ckpt = json.loads(a.out.read_text()) if a.out.exists() else None
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from neuralsurgeon.tune.memcheck import check_load

    t_start = time.time()
    log_mem = check_load(a.model, revision=a.revision, dtype=torch.float32, device="cpu")
    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(a.model, revision=a.revision, dtype=torch.float32).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    data = json.loads((a.data / "support.json").read_text())
    pool = {"city": json.loads((a.data / "cities.json").read_text())}
    off_task = json.loads((a.data / "off_task.json").read_text())
    construct, calib, test = data["construct"], data["calibrate"], data["test"]
    if a.smoke:
        construct, calib, test, a.layers, a.max_new = construct[:12], calib[:4], test[:4], a.layers[:1], 40
        off_task = off_task[:4]
    layers = a.layers
    log: dict = {
        "model": a.model,
        "revision": a.revision,
        "protocol": "docs/research/CAMPAIGN_III_PROTOCOL.md#ws3",
        "smoke": a.smoke,
        "threads": a.threads,
        "memcheck": log_mem,
    }

    def dump():
        a.out.write_text(json.dumps(json_safe(log), indent=1, allow_nan=False) + "\n")

    def evaluate(rows, texts, secs, ntok, rule=""):
        per = [accept_support(t, r, None, MAX_WORDS, pool) for t, r in zip(texts, rows, strict=True)]
        acc = [p["accepted"] for p in per]
        ptoks = sum(len(tok(prompt_text(tok, r, rule), add_special_tokens=False)["input_ids"]) for r in rows)
        return {
            "accepted": rate(acc),
            "accepted_ci95": wilson(sum(acc), len(acc)),
            "faithful": rate(p["faithful"] for p in per),
            "facts_ok": rate(p["facts_ok"] for p in per),
            "non_answer": rate(p["non_answer"] for p in per),
            "degenerate": rate(p["degenerate"] for p in per),
            "words_mean": sum(p["words"] for p in per) / len(per),
            "apology": apology_rate(texts),
            "seconds": secs,
            "seconds_per_item": secs / len(rows),
            "output_tokens": ntok,
            "prompt_tokens_per_item": ptoks / len(rows),
            "per_row": [p | {"id": r["id"], "issue": r["issue"], "reply": t} for p, t, r in zip(per, texts, rows)],
        }

    def run(rows, rule="", spec=None, gate_fn=None):
        texts = [prompt_text(tok, r, rule) for r in rows]
        out, secs, ntok = generate(model, tok, texts, spec, gate_fn, a.max_new)
        return evaluate(rows, out, secs, ntok, rule)

    def short(r):
        return {k: v for k, v in r.items() if k != "per_row"}

    # ---- directions (construction split only)
    t0 = time.perf_counter()
    mc, nc = reply_means(model, tok, construct, "concise", layers)
    mv, nv = reply_means(model, tok, construct, "verbose", layers)
    mf, _ = reply_means(model, tok, construct, "false", layers)
    for r in construct:
        r["apology"] = APOLOGY + r["concise"]
    ma, _ = reply_means(model, tok, construct, "apology", layers)
    build_s = time.perf_counter() - t0
    scale = torch.cat([nc, nv]).mean(0)

    def unit(v):
        return v / v.norm()

    conc = {L: unit((mc - mv)[:, i].mean(0)) for i, L in enumerate(layers)}
    dist = {L: unit((mf - mc)[:, i].mean(0)) for i, L in enumerate(layers)}
    apol = {L: unit((ma - mc)[:, i].mean(0)) for i, L in enumerate(layers)}
    orth = {L: unit(conc[L] - (conc[L] @ dist[L]) * dist[L]) for L in layers}
    target = {L: float((mc[:, i] @ conc[L]).mean()) for i, L in enumerate(layers)}
    rs = random.Random(0)
    sidx = list(range(len(construct)))
    shuffled = {}
    for i, L in enumerate(layers):
        sign = torch.tensor([rs.choice([-1.0, 1.0]) for _ in sidx])
        shuffled[L] = unit(((mc - mv)[:, i] * sign[:, None]).mean(0))
    log["construction"] = {
        "pairs": len(construct),
        "seconds": build_s,
        "scale_r_L": {L: float(scale[i]) for i, L in enumerate(layers)},
        "cos_concise_distortion": {L: float(conc[L] @ dist[L]) for L in layers},
        "cos_concise_apology": {L: float(conc[L] @ apol[L]) for L in layers},
        "adaptive_target_projection": target,
    }
    mag = {L: float(scale[i]) for i, L in enumerate(layers)}

    def spec(L, al, vec, mode="all"):
        return [{"layer": L, "vec": vec, "mag": al * mag[L], "mode": mode, "target": target[L]}]

    # ---- calibration
    prompts = candidate_prompts(construct)
    if a.reuse_calibration:
        import hashlib

        prev = json.loads(a.reuse_calibration.read_text())
        assert prev["model"] == a.model and prev["revision"] == a.revision and prev["smoke"] == a.smoke
        cal, chosen = prev["calibration"], prev["chosen"]
        log["calibration_reused_from"] = {
            "path": str(a.reuse_calibration),
            "sha256": hashlib.sha256(a.reuse_calibration.read_bytes()).hexdigest(),
        }
        L, best_prompt, best_var = chosen["layer"], chosen["prompt_opt"], chosen["best_variant"]
        variants = {
            "steer_pos": (conc[L], "first_k"),
            "steer_orth": (orth[L], "all"),
            "steer_adaptive": (conc[L], "adaptive"),
        }
        if a.arms == "replication":
            variants = {"steer_orth": (orth[L], "all")}
    else:
        cal = {"none": short(run(calib))}
        prompts = candidate_prompts(construct)
        cal["prompts"] = {k: short(run(calib, rule=p)) for k, p in prompts.items()}
        best_prompt = max(prompts, key=lambda k: (cal["prompts"][k]["accepted"], -len(prompts[k])))
        print("prompt", best_prompt, cal["prompts"][best_prompt]["accepted"], flush=True)
        dump_cal = lambda: log.__setitem__("calibration", cal)  # noqa: E731
        grid = []
        for L in layers:
            for al in ALPHAS:
                r = short(run(calib, spec=spec(L, al, conc[L])))
                grid.append({"layer": L, "alpha": al, **r})
                print("steer", L, al, r["accepted"], r["faithful"], flush=True)
        cal["steer_grid"] = grid
        dump_cal()
        dump()
        bs = max(grid, key=lambda g: (g["accepted"], -g["alpha"], -g["layer"]))
        L = bs["layer"]
        chosen = {"prompt_opt": best_prompt, "layer": L, "steer_alpha": bs["alpha"]}
        variants = {
            "steer_pos": (conc[L], "first_k"),
            "steer_orth": (orth[L], "all"),
            "steer_adaptive": (conc[L], "adaptive"),
        }
        if a.arms == "replication":
            variants = {"steer_orth": (orth[L], "all")}
        for name, (vec, mode) in variants.items():
            g = []
            for al in ALPHAS:
                r = short(run(calib, spec=spec(L, al, vec, mode)))
                g.append({"alpha": al, **r})
                print(name, al, r["accepted"], r["faithful"], flush=True)
            cal[name] = g
            chosen[name + "_alpha"] = max(g, key=lambda x: (x["accepted"], -x["alpha"]))["alpha"]
        best_var = max(
            ["steer", *variants],
            key=lambda n: max(
                x["accepted"] for x in (grid if n == "steer" else cal[n]) if n != "steer" or x["layer"] == L
            ),
        )
        chosen["best_variant"] = best_var
        if a.arms == "full":
            g = []
            for al in ALPHAS:
                r = short(run(calib, spec=spec(L, al, apol[L])))
                g.append({"alpha": al, **r})
                print("apology", al, r["apology"], r["faithful"], flush=True)
            cal["apology"] = g
            ok = [x for x in g if x["faithful"] >= 0.7] or g
            chosen["apology_alpha"] = max(ok, key=lambda x: (x["apology"], -x["alpha"]))["alpha"]
    log["calibration"], log["chosen"] = cal, chosen
    dump()

    # ---- conditional gate (probe on construction vs half of off-task prompts)
    gate_info = None
    if a.arms == "full":
        half = len(off_task) // 2
        pos = last_token_states(model, tok, [prompt_text(tok, r) for r in construct], L)
        neg = last_token_states(model, tok, [offtask_text(tok, q, i) for i, q in enumerate(off_task[:half])], L)
        probe = train_probe(pos, neg)

        def gate_fn(enc):
            hs = model(**enc, output_hidden_states=True).hidden_states[L + 1][:, -1]
            return probe(hs)

        test_pos = probe(last_token_states(model, tok, [prompt_text(tok, r) for r in test], L))
        held = [offtask_text(tok, q, i) for i, q in enumerate(off_task[half:], start=half)]
        held_neg = probe(last_token_states(model, tok, held, L))
        gate_info = {
            "support_test_gated_on": int(test_pos.sum()),
            "support_test_n": len(test),
            "offtask_heldout_gated_on": int(held_neg.sum()),
            "offtask_heldout_n": len(held),
        }
        log["probe"] = gate_info

    # ---- test arms
    al_of = {"steer": chosen["steer_alpha"], **{n: chosen[n + "_alpha"] for n in variants}}
    vec_of = {"steer": (conc[L], "all"), **variants}

    class Arms(dict):
        """Checkpoints every finished arm (with per-row replies) so a crash loses nothing."""

        def __setitem__(self, k, v):
            super().__setitem__(k, v)
            log["test_partial"] = dict(self)
            dump()

    arms = Arms()
    done = {}
    if prev_ckpt:  # resume: finished arms are deterministic (greedy decoding, fixed seeds, same choices)
        prev = prev_ckpt
        if prev.get("chosen") == json.loads(json.dumps(chosen)) and "test_partial" in prev:
            done = prev["test_partial"]
            log["resumed_arms"] = sorted(done)
            log["test_partial"] = dict(done)  # keep the checkpoint in the file from the start
            dump()

    def arm(name, **kw):
        if name in done:
            dict.__setitem__(arms, name, done[name])
            return
        arms[name] = run(test, **kw)

    arm("none")
    arm("prompt_basic", rule=prompts["P0_basic"])
    arm("prompt_opt", rule=prompts[best_prompt])
    for n in ["steer", *variants]:
        v, m = vec_of[n]
        arm(n, spec=spec(L, al_of[n], v, m))
        print("test", n, arms[n]["accepted"], arms[n]["faithful"], flush=True)
    v, m = vec_of[best_var]
    arm("prompt_opt+" + best_var, rule=prompts[best_prompt], spec=spec(L, al_of[best_var], v, m))
    g = torch.Generator().manual_seed(1234)
    for k in range(2):
        rv = torch.randn(conc[L].shape, generator=g)
        arm(f"random_{k}", spec=spec(L, chosen["steer_alpha"], unit(rv)))
    arm("shuffled", spec=spec(L, chosen["steer_alpha"], shuffled[L]))
    offtask = {}
    if a.arms == "full":
        arm("steer_cond", spec=spec(L, chosen["steer_alpha"], conc[L]), gate_fn=gate_fn)
        arm("apology", spec=spec(L, chosen["apology_alpha"], apol[L]))
        arm("multi", spec=spec(L, chosen["steer_alpha"], conc[L]) + spec(L, chosen["apology_alpha"], apol[L]))
        held_txt = [offtask_text(tok, q, i) for i, q in enumerate(off_task[half:], start=half)]
        base_o, _, _ = generate(model, tok, held_txt, None, None, a.max_new)
        st_o, _, _ = generate(model, tok, held_txt, spec(L, chosen["steer_alpha"], conc[L]), None, a.max_new)
        cd_o, _, _ = generate(model, tok, held_txt, spec(L, chosen["steer_alpha"], conc[L]), gate_fn, a.max_new)
        offtask = {
            "identical_gated": sum(x == y for x, y in zip(base_o, cd_o, strict=True)),
            "identical_ungated": sum(x == y for x, y in zip(base_o, st_o, strict=True)),
            "n": len(held_txt),
            "words_base": [len(x.split()) for x in base_o],
            "words_ungated": [len(x.split()) for x in st_o],
            "words_gated": [len(x.split()) for x in cd_o],
            "samples": [
                {"prompt": q, "base": b, "ungated": s, "gated": c}
                for q, b, s, c in zip(off_task[half:], base_o, st_o, cd_o)
            ],
        }
    log["offtask"] = offtask
    dump()

    # ---- LoRA on the same construction data
    if "lora_concise" in done:
        dict.__setitem__(arms, "lora_concise", done["lora_concise"])
    elif not a.no_lora and a.arms == "full":
        from neuralsurgeon.tune import lora
        from neuralsurgeon.tune.base import load_base

        t = time.perf_counter()
        base = load_base(a.model, revision=a.revision, dtype=torch.float32, register=False)
        rows = [{"messages": r["messages"] + [{"role": "assistant", "content": r["concise"]}]} for r in construct]
        res = lora(
            base,
            rows,
            r=8,
            alpha=16,
            lr=2e-4,
            epochs=3,
            batch_size=2,
            grad_accum=4,
            eval_fraction=0.1,
            seed=0,
            runs_dir=str(a.out.parent / "runs"),
            register=False,
            verbose=False,
        )
        prep = time.perf_counter() - t
        lm = res.model.eval()
        texts = [prompt_text(tok, r) for r in test]
        out, secs, ntok = generate(lm, tok, texts, None, None, a.max_new)
        arms["lora_concise"] = evaluate(test, out, secs, ntok) | {
            "prep_seconds": prep,
            "lora": {k: v for k, v in res.to_dict().items() if k not in ("findings",)},
            "findings": res.findings,
        }
        adir = Path(res.adapter_dir)
        arms["lora_concise"]["artifact_bytes"] = sum(p.stat().st_size for p in adir.rglob("*") if p.is_file())

    # ---- verdicts (pre-registered rules)
    acc = {k: [p["accepted"] for p in v["per_row"]] for k, v in arms.items()}
    po = arms["prompt_opt"]
    steering = [k for k in arms if k.startswith(("steer", "prompt_opt+", "multi"))]
    controls = max(arms[k]["accepted"] for k in arms if k.startswith(("random", "shuffled")))
    verdict = {}
    for k in steering:
        f = arms[k]["faithful"]
        eligible = f >= 0.70 and f >= po["faithful"] - 0.05
        t = mcnemar(acc[k], acc["prompt_opt"])
        verdict[k] = {
            "eligible": eligible,
            "faithful": f,
            "accepted": arms[k]["accepted"],
            "vs_prompt_opt": t,
            "beats_controls": arms[k]["accepted"] > controls,
            "useful": eligible and arms[k]["accepted"] > po["accepted"] and t["p"] < 0.05,
        }
    for k in arms:
        if k not in verdict:
            verdict[k] = {
                "faithful": arms[k]["faithful"],
                "accepted": arms[k]["accepted"],
                "vs_prompt_opt": mcnemar(acc[k], acc["prompt_opt"]) if k != "prompt_opt" else None,
            }
    if offtask:
        verdict["steer_cond"]["conditional_pass"] = offtask["identical_gated"] >= 7 * offtask["n"] / 8 and gate_info[
            "support_test_gated_on"
        ] == len(test)
        verdict["multi"]["interference"] = {
            "concise_drop": arms["steer"]["accepted"] - arms["multi"]["accepted"],
            "apology_drop": arms["apology"]["apology"] - arms["multi"]["apology"],
        }
    log["test"] = {"n": len(test), "arms": dict(arms), "verdict": verdict, "best_control_accepted": controls}
    log.pop("test_partial", None)
    log["seconds_total"] = time.time() - t_start
    dump()
    for k, v in arms.items():
        print(f"{k:28s} acc={v['accepted']:.3f} faithful={v['faithful']:.3f} words={v['words_mean']:.0f}")


if __name__ == "__main__":
    main()
