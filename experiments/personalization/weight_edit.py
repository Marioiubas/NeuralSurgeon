"""Personalization study 2: rank-one weight edits of fictional business facts.

Protocol: docs/research/WEIGHT_SURGERY_PROTOCOL.md (pre-registered).

    python weight_edit.py OUT.json [--model M --revision R] [--layers 3 6 9 12 15] [--smoke]

A ROME-style edit (Meng et al., 2022) of one layer's MLP output projection,
written from the paper's update rule. Edits are kept as separate delta records;
the model's weights are always rebuilt from the untouched base plus the active
deltas, and reverting is checked by digest. Nothing is saved over a checkpoint.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from facts import dataset

from neuralsurgeon.store import json_safe, tensor_digest

STEPS = 25
LR = 0.5
KL_WEIGHT = 0.0625
WD = 1e-3
CLAMP = 4.0
COV_TOKENS = 20_000
RIDGE = 1e-2


def mlp_out(model, layer: int):
    return model.model.layers[layer].mlp.down_proj


def ids_of(tok, text: str) -> list[int]:
    return tok(text, add_special_tokens=False).input_ids


def subject_pos(tok, prompt: str, subject: str) -> int:
    """Index of the subject's last token in ``prompt``."""
    end = prompt.index(subject) + len(subject)
    return len(ids_of(tok, prompt[:end])) - 1


# ---------------------------------------------------------------- statistics


@torch.no_grad()
def second_moments(model, tok, layers: list[int], n_tokens: int) -> dict[int, torch.Tensor]:
    from datasets import load_dataset

    text = "\n".join(
        t for t in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"] if t.strip()
    )
    ids = ids_of(tok, text[: n_tokens * 8])[:n_tokens]
    acc = dict.fromkeys(layers)
    count = 0

    def hook(li):
        def f(mod, inp):
            x = inp[0].reshape(-1, inp[0].shape[-1]).double()
            m = x.T @ x
            acc[li] = m if acc[li] is None else acc[li] + m

        return f

    hs = [mlp_out(model, li).register_forward_pre_hook(hook(li)) for li in layers]
    try:
        for i in range(0, len(ids), 512):
            chunk = torch.tensor([ids[i : i + 512]])
            model(chunk)
            count += chunk.shape[1]
    finally:
        for h in hs:
            h.remove()
    return {li: (acc[li] / count).float() for li in layers}


@torch.no_grad()
def wikitext_ids(tok, n: int) -> list[int]:
    from datasets import load_dataset

    text = "\n".join(
        t for t in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"] if t.strip()
    )
    return ids_of(tok, text[: n * 8])[:n]


@torch.no_grad()
def perplexity(model, ids: list[int], window: int = 1024) -> float:
    nll, n = 0.0, 0
    for i in range(0, len(ids) - 1, window):
        x = torch.tensor([ids[i : i + window + 1]])
        if x.shape[1] < 2:
            break
        logits = model(x[:, :-1]).logits
        nll += F.cross_entropy(logits[0], x[0, 1:], reduction="sum").item()
        n += x.shape[1] - 1
    return math.exp(nll / n)


# ---------------------------------------------------------------- generation and measures


@torch.no_grad()
def greedy(model, tok, prompts: list[str], max_new: int, batch: int = 16) -> list[str]:
    out = []
    tok.padding_side = "left"
    for i in range(0, len(prompts), batch):
        enc = tok(prompts[i : i + batch], return_tensors="pt", padding=True, add_special_tokens=False)
        g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        out += tok.batch_decode(g[:, enc.input_ids.shape[1] :], skip_special_tokens=True)
    return out


def hit(text: str, target: str) -> bool:
    return text.strip().lower().startswith(target.lower())


class Probe:
    """Everything measured after an edit, against the unedited model's reference."""

    def __init__(self, model, tok, data, ppl_tokens: int):
        self.model, self.tok = model, tok
        self.neighbours = data["neighbours"]
        self.ppl_ids = wikitext_ids(tok, ppl_tokens)
        self.ref_neigh = greedy(model, tok, self.neighbours, 8)
        world = greedy(model, tok, [w["prompt"] for w in data["world"]], 6)
        self.world = [w for w, g in zip(data["world"], world, strict=True) if hit(g, w["target"])]
        self.ref_ppl = perplexity(model, self.ppl_ids)

    def fact(self, f: dict, target: str | None = None, prefix: str = "") -> dict:
        target = target or f["target"]
        gens = greedy(self.model, self.tok, [prefix + p for p in [f["edit"], *f["para"]]], 8)
        return {
            "efficacy": hit(gens[0], target),
            "paraphrase": [hit(g, target) for g in gens[1:]],
            "old": [hit(g, f["target"]) for g in gens] if target != f["target"] else None,
            "gens": gens,
        }

    def side(self) -> dict:
        n = greedy(self.model, self.tok, self.neighbours, 8)
        w = greedy(self.model, self.tok, [x["prompt"] for x in self.world], 6)
        return {
            "neighbourhood": sum(a.strip() == b.strip() for a, b in zip(n, self.ref_neigh, strict=True)) / len(n),
            "world": sum(hit(g, x["target"]) for g, x in zip(w, self.world, strict=True)) / len(self.world),
            "ppl_change": perplexity(self.model, self.ppl_ids) / self.ref_ppl - 1,
        }


# ---------------------------------------------------------------- the edit


class Editor:
    def __init__(self, model, tok, prefixes: list[str], cov: dict[int, torch.Tensor]):
        self.model, self.tok, self.prefixes, self.cov = model, tok, prefixes, cov
        self.base = {}  # layer -> untouched weight
        self.deltas: list[dict] = []
        self.issued = 0  # edit ids never repeat, even after a revert
        self._cinv = {}

    def cinv(self, layer: int) -> torch.Tensor:
        if layer not in self._cinv:
            c = self.cov[layer].double()
            c = c + RIDGE * c.diagonal().mean() * torch.eye(c.shape[0], dtype=c.dtype)
            self._cinv[layer] = torch.linalg.inv(c).float()
        return self._cinv[layer]

    def contexts(self, f: dict) -> list[str]:
        return [f["edit"]] + [p + " " + f["edit"] for p in self.prefixes]

    @torch.no_grad()
    def key(self, layer: int, prompts: list[str], subject: str) -> torch.Tensor:
        ks = []
        for p in prompts:
            pos = subject_pos(self.tok, p, subject)
            got = {}
            h = mlp_out(self.model, layer).register_forward_pre_hook(
                lambda m, i, got=got, pos=pos: got.__setitem__("k", i[0][0, pos].clone())
            )
            try:
                self.model(torch.tensor([ids_of(self.tok, p)]))
            finally:
                h.remove()
            ks.append(got["k"])
        return torch.stack(ks).mean(0)

    def compute(self, layer: int, f: dict, target: str) -> dict:
        """Find delta at the subject's last token so the model produces ``target``; return the rank-one update."""
        tok, model = self.tok, self.model
        tgt = ids_of(tok, " " + target)
        rows, spos, tpos = [], [], []
        for p in self.contexts(f):
            pi = ids_of(tok, p)
            rows.append(pi + tgt)
            spos.append(subject_pos(tok, p, f["subject"]))
            tpos.append(len(pi))
        probe = [f["probe"]]
        prow = [ids_of(tok, x) for x in probe]
        ppos = [subject_pos(tok, x, f["subject"]) for x in probe]
        L = max(len(r) for r in rows + prow)
        pad = tok.pad_token_id or 0

        def batch(rs):
            x = torch.full((len(rs), L), pad)
            m = torch.zeros((len(rs), L), dtype=torch.long)
            for i, r in enumerate(rs):
                x[i, : len(r)] = torch.tensor(r)
                m[i, : len(r)] = 1
            return x, m

        x, m = batch(rows + prow)
        positions = spos + ppos
        n_rows = len(rows)
        hidden = mlp_out(model, layer).out_features
        delta = torch.zeros(hidden, requires_grad=True)
        state = {"on": False}

        def add(mod, inp, out):
            if not state["on"]:
                return out
            out = out.clone()
            out[torch.arange(len(positions)), torch.tensor(positions)] += delta
            return out

        h = mlp_out(model, layer).register_forward_hook(add)
        try:
            with torch.no_grad():
                base_logits = model(input_ids=x, attention_mask=m).logits
                ref = F.log_softmax(
                    base_logits[n_rows + torch.arange(len(prow)), torch.tensor([len(r) - 1 for r in prow])], -1
                )
                orig_norm = None
            got = {}
            g = mlp_out(model, layer).register_forward_hook(
                lambda mod, i, o: got.__setitem__("v", o[0, spos[0]].detach().clone())
            )
            with torch.no_grad():
                model(input_ids=x[:1], attention_mask=m[:1])
            g.remove()
            orig_norm = got["v"].norm()
            opt = torch.optim.Adam([delta], lr=LR)
            state["on"] = True
            for _ in range(STEPS):
                logits = model(input_ids=x, attention_mask=m).logits
                lp = F.log_softmax(logits, -1)
                nll = 0.0
                for i in range(n_rows):
                    for j, t in enumerate(tgt):
                        nll = nll - lp[i, tpos[i] + j - 1, t]
                nll = nll / (n_rows * len(tgt))
                cur = lp[n_rows + torch.arange(len(prow)), torch.tensor([len(r) - 1 for r in prow])]
                kl = F.kl_div(cur, ref, log_target=True, reduction="batchmean")
                loss = nll + KL_WEIGHT * kl + WD * delta.norm() ** 2
                opt.zero_grad()
                loss.backward()
                opt.step()
                with torch.no_grad():
                    mx = CLAMP * orig_norm
                    if delta.norm() > mx:
                        delta.mul_(mx / delta.norm())
            final_nll = float(nll)
        finally:
            h.remove()
        k = self.key(layer, self.contexts(f), f["subject"])
        ck = self.cinv(layer) @ k
        u = ck / (ck @ k)
        return {
            "layer": layer,
            "subject": f["subject"],
            "relation": f["relation"],
            "target": target,
            "v": delta.detach().clone(),
            "u": u,
            "final_nll": final_nll,
            "delta_norm": float(delta.norm()),
            "orig_norm": float(orig_norm),
        }

    # -- versioned deltas: weights are always base + active deltas

    def _rebuild(self) -> None:
        with torch.no_grad():
            for layer, w0 in self.base.items():
                w = w0.clone()
                for d in self.deltas:
                    if d["layer"] == layer:
                        w += torch.outer(d["v"], d["u"])
                mlp_out(self.model, layer).weight.copy_(w)

    def apply(self, d: dict) -> dict:
        layer = d["layer"]
        if layer not in self.base:
            w = mlp_out(self.model, layer).weight.detach().clone()
            self.base[layer] = w
            d["base_digest"] = tensor_digest(w)
        else:
            d["base_digest"] = tensor_digest(self.base[layer])
        self.issued += 1
        d["id"] = f"edit-{self.issued:03d}"
        d["delta_digest"] = tensor_digest(torch.outer(d["v"], d["u"]))
        self.deltas.append(d)
        self._rebuild()
        return d

    def revert_all(self) -> bool:
        self.deltas = []
        self._rebuild()
        return all(tensor_digest(mlp_out(self.model, li).weight) == tensor_digest(w) for li, w in self.base.items())

    def save(self, d: dict, folder: Path) -> str:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{d['id']}.pt"
        torch.save(
            {
                k: d[k]
                for k in ("id", "layer", "subject", "relation", "target", "u", "v", "base_digest", "delta_digest")
            },
            path,
        )
        return str(path.name)


def record(d: dict) -> dict:
    return {
        k: d[k]
        for k in (
            "id",
            "layer",
            "subject",
            "relation",
            "target",
            "final_nll",
            "delta_norm",
            "orig_norm",
            "base_digest",
            "delta_digest",
        )
        if k in d
    }


def rate(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def score(facts: list[dict], side: list[dict], probe_world_n: int) -> dict:
    return {
        "efficacy": rate(f["efficacy"] for f in facts),
        "paraphrase": rate(p for f in facts for p in f["paraphrase"]),
        "neighbourhood": rate(s["neighbourhood"] for s in side),
        "world": rate(s["world"] for s in side),
        "world_drop_points": 100 * (1 - rate(s["world"] for s in side)),
        "ppl_change": rate(s["ppl_change"] for s in side),
        "world_kept_n": probe_world_n,
    }


def passes(s: dict) -> dict:
    checks = {
        "efficacy>=0.9": s["efficacy"] >= 0.9,
        "paraphrase>=0.7": s["paraphrase"] >= 0.7,
        "neighbourhood>=0.9": s["neighbourhood"] >= 0.9,
        "world_drop<=5": s["world_drop_points"] <= 5,
        "ppl_change<=0.02": s["ppl_change"] <= 0.02,
    }
    return {"checks": checks, "success": all(checks.values())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--revision", default="7ae557604adf67be50417f59c2c2f167def9a775")
    ap.add_argument("--layers", type=int, nargs="+", default=[3, 6, 9, 12, 15])
    ap.add_argument("--ppl-tokens", type=int, default=8192)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(0)
    torch.set_num_threads(4)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        a.model, revision=a.revision, dtype=torch.float32, use_safetensors=True, trust_remote_code=False
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    data = dataset()
    calib, test = data["calibration"], data["test"]
    if a.smoke:
        a.ppl_tokens, calib, test = 1024, calib[:2], test[:3]
        data["world"] = data["world"][:12]
        data["neighbours"] = data["neighbours"][:6]
    out_path = Path(a.out)
    edit_dir = out_path.with_suffix("").parent / (out_path.stem + "-edits")
    log: dict = {
        "model": a.model,
        "revision": a.revision,
        "protocol": "docs/research/WEIGHT_SURGERY_PROTOCOL.md",
        "data_sha256": data["sha256"],
        "smoke": a.smoke,
        "hyper": {
            "steps": STEPS,
            "lr": LR,
            "kl": KL_WEIGHT,
            "wd": WD,
            "clamp": CLAMP,
            "cov_tokens": COV_TOKENS,
            "ridge": RIDGE,
        },
    }

    def dump():
        out_path.write_text(json.dumps(json_safe(log), indent=1, allow_nan=False))

    t = time.time()
    cov = second_moments(model, tok, a.layers, 4000 if a.smoke else COV_TOKENS)
    log["seconds_statistics"] = time.time() - t
    probe = Probe(model, tok, data, a.ppl_tokens)
    log["reference"] = {"ppl": probe.ref_ppl, "world_kept": len(probe.world), "world_total": len(data["world"])}
    ed = Editor(model, tok, data["prefixes"], cov)

    # before any edit: the unedited model should not already know the facts
    log["unedited"] = {f["subject"]: probe.fact(f) for f in test}

    # --- layer selection on calibration facts only
    sel = {}
    for li in a.layers:
        fs, ss = [], []
        for f in calib:
            d = ed.apply(ed.compute(li, f, f["target"]))
            fs.append(probe.fact(f))
            ss.append(probe.side())
            assert ed.revert_all()
            del d
        sel[li] = score(fs, ss, len(probe.world))
        print("layer", li, sel[li], flush=True)
    log["layer_selection"] = sel
    ok = [li for li in a.layers if sel[li]["world_drop_points"] <= 5] or a.layers
    layer = max(ok, key=lambda li: (sel[li]["paraphrase"], -li))
    log["layer"] = layer
    dump()

    # --- single edits
    fs, ss, recs, secs = [], [], [], []
    for f in test:
        t = time.time()
        d = ed.compute(layer, f, f["target"])
        secs.append(time.time() - t)
        ed.apply(d)
        recs.append(record(d) | {"file": ed.save(d, edit_dir / "single")})
        fs.append(probe.fact(f) | {"subject": f["subject"]})
        ss.append(probe.side())
        assert ed.revert_all()
    s = score(fs, ss, len(probe.world))
    log["single"] = {
        "summary": s,
        "rule": passes(s),
        "facts": fs,
        "side": ss,
        "edits": recs,
        "seconds_per_edit": rate(secs),
    }
    print("single", s, passes(s), flush=True)
    dump()

    # --- random rank-one control of the same Frobenius norm
    g = torch.Generator().manual_seed(0)
    rs = []
    for r in recs:
        dd = torch.load(edit_dir / "single" / r["file"])
        norm = torch.outer(dd["v"], dd["u"]).norm()
        v = torch.randn(dd["v"].shape, generator=g)
        u = torch.randn(dd["u"].shape, generator=g)
        v, u = v / v.norm() * norm.sqrt(), u / u.norm() * norm.sqrt()
        ed.apply({"layer": layer, "subject": "random", "relation": "-", "target": "-", "v": v, "u": u})
        rs.append(probe.side())
        assert ed.revert_all()
    log["random"] = {
        "neighbourhood": rate(x["neighbourhood"] for x in rs),
        "world": rate(x["world"] for x in rs),
        "ppl_change": rate(x["ppl_change"] for x in rs),
    }
    dump()

    # --- in-context baseline (no edit)
    ic = [probe.fact(f, prefix=f"Fact: {f['edit']} {f['target']}.\n") for f in test]
    log["in_context"] = {
        "efficacy": rate(x["efficacy"] for x in ic),
        "paraphrase": rate(p for x in ic for p in x["paraphrase"]),
        "facts": ic,
    }
    dump()

    # --- sequential edits, each computed on the already-edited model
    seq = []
    for f in test:
        d = ed.compute(layer, f, f["target"])
        ed.apply(d)
        seq.append(record(d) | {"file": ed.save(d, edit_dir / "sequential")})
    fs = [probe.fact(f) | {"subject": f["subject"]} for f in test]
    s = score(fs, [probe.side()], len(probe.world))
    log["sequential"] = {"summary": s, "rule": passes(s), "facts": fs, "edits": seq}
    print("sequential", s, flush=True)
    dump()

    # --- contradiction: overwrite the first fact with its alternative value
    f0 = test[0]
    d = ed.compute(layer, f0, f0["alt"])
    ed.apply(d)
    r = probe.fact(f0, target=f0["alt"])
    log["contradiction"] = {
        "edit": record(d) | {"file": ed.save(d, edit_dir / "sequential")},
        "new_on_edit": r["efficacy"],
        "new_on_paraphrase": sum(r["paraphrase"]),
        "old_anywhere": any(r["old"]),
        "success": r["efficacy"] and sum(r["paraphrase"]) >= 2 and not any(r["old"]),
        "gens": r["gens"],
        "side": probe.side(),
    }
    dump()

    # --- revert: rebuild from the base with no deltas
    log["revert"] = {"digest_match": ed.revert_all(), "side_after": probe.side()}
    log["seconds_total"] = time.time() - t0
    log["edit_bytes"] = sum(p.stat().st_size for p in (edit_dir / "single").glob("*.pt")) / max(1, len(recs))
    dump()
    print(
        "done",
        json.dumps(json_safe({k: log[k] for k in ("layer", "random", "contradiction", "revert")}), default=str)[:1500],
    )


if __name__ == "__main__":
    main()
