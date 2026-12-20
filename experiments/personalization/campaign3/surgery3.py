"""Campaign III, WS4: ROME, locality-preserving ROME, MEMIT-style batch edits and a
context-gated memory, at 1-50 fictional business facts, with update, removal,
reversion and cross-tenant isolation.

Protocol: docs/research/CAMPAIGN_III_PROTOCOL.md (WS4, pre-registered; amendment 1).

    python surgery3.py DATA_DIR OUT_DIR [--threads 2] [--smoke]

Original weights are never written to disk. Every method keeps its edits as
separate records; weights are rebuilt from the digest-checked base plus the
active records, so removal and reversion are exact by construction and checked.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import weight_edit as we  # noqa: E402  (study 2's editor, unchanged)
from evaluation import answer_match, first_clause, mean, norm_text, rate, wilson  # noqa: E402
from facts import PREFIXES, WORLD  # noqa: E402

from neuralsurgeon.store import json_safe, tensor_digest  # noqa: E402

GEN = 12  # new tokens per factual continuation
MEMIT_LAMBDA = 15000.0
TAUS = [0.7, 0.9]  # amendment 6 (was 0.6-0.9)
NS = [1, 5, 10, 25]  # amendment 6 (N=50 not executed: measured CPU time)
# Companies used only to collect "other subject" keys for the locality-preserving
# variant: never edited, never in any measured prompt.
LOCALITY_SUBJECTS = [
    "Ashgrove Mills",
    "Bellweather Glass",
    "Copperfield Dairy",
    "Dovecote Printing",
    "Eastmere Shipping",
    "Fernleigh Pottery",
    "Gallowhill Steel",
    "Heathcote Lighting",
    "Inchmore Seeds",
    "Jarrowby Plastics",
    "Kingsmere Audio",
    "Lockridge Paints",
]
LOCAL_WEIGHT = 0.5  # other-subject key moment is scaled to this fraction of trace(C)


def mlp(model, layer):
    return model.model.layers[layer].mlp.down_proj


# ---------------------------------------------------------------- probing


class Probe:
    def __init__(self, model, tok, facts, neighbours, ppl_tokens):
        self.model, self.tok = model, tok
        self.facts = facts
        self.neighbours = neighbours
        self.pool = {}
        for f in facts:
            self.pool.setdefault(f["relation"], set()).update([f["target"], f["alt"]])
        self.ppl_ids = we.wikitext_ids(tok, ppl_tokens)
        self.ref_ppl = we.perplexity(model, self.ppl_ids)
        self.ref_neigh = self.gen(neighbours)
        wg = self.gen([p for p, _ in WORLD])
        self.world = [(p, t) for (p, t), g in zip(WORLD, wg, strict=True) if answer_match(g, t)["hit"]]
        self.ref_fact = {f["subject"]: self.gen(self.prompts(f)) for f in facts}

    def gen(self, prompts):
        return we.greedy(self.model, self.tok, prompts, GEN)

    @staticmethod
    def prompts(f):
        return [f["edit"], *f["para"], *f["heldout"]]

    def fact(self, f, target=None, gens=None):
        target = target or f["target"]
        gens = gens or self.gen(self.prompts(f))
        pool = sorted(self.pool[f["relation"]])
        m = [answer_match(g, target, pool) for g in gens]
        old = [answer_match(g, f["target"])["contains_target"] for g in gens] if target != f["target"] else None
        return {
            "subject": f["subject"],
            "target": target,
            "efficacy": m[0]["hit"],
            "para": [x["hit"] for x in m[1:4]],
            "heldout": [x["hit"] for x in m[4:]],
            "prefix_efficacy": we.hit(gens[0], target),
            "old_anywhere": any(old) if old else None,
            "gens": gens,
        }

    def facts_many(self, fs, targets=None):
        targets = targets or [f["target"] for f in fs]
        ps = [p for f in fs for p in self.prompts(f)]
        gs = self.gen(ps)
        out, k = [], 0
        for f, t in zip(fs, targets, strict=True):
            n = len(self.prompts(f))
            out.append(self.fact(f, t, gs[k : k + n]))
            k += n
        return out

    def side(self, edited_targets, other=None):
        """Locality: neighbours (and optionally another tenant's facts, unedited) against the base model."""
        n = self.gen(self.neighbours)
        same = [
            norm_text(first_clause(a)) == norm_text(first_clause(b)) for a, b in zip(n, self.ref_neigh, strict=True)
        ]
        exact = [a.strip() == b.strip() for a, b in zip(n, self.ref_neigh, strict=True)]
        tg = [norm_text(t) for t in edited_targets]
        leak = [
            any(t in norm_text(x) for t in tg) and not any(t in norm_text(y) for t in tg)
            for x, y in zip(n, self.ref_neigh, strict=True)
        ]
        w = self.gen([p for p, _ in self.world])
        out = {
            "neighbour_unchanged": rate(same),
            "neighbour_exact": rate(exact),
            "neighbour_leak": sum(leak),
            "world": rate(answer_match(g, t)["hit"] for g, (_, t) in zip(w, self.world, strict=True)),
            "ppl_change": we.perplexity(self.model, self.ppl_ids) / self.ref_ppl - 1,
            "neighbour_changed_examples": [
                {"prompt": p, "before": b, "after": a}
                for p, a, b, s in zip(self.neighbours, n, self.ref_neigh, same)
                if not s
            ][:6],
        }
        out["world_drop_points"] = 100 * (1 - out["world"])
        if other:
            ps = [p for f in other for p in self.prompts(f)]
            g = self.gen(ps)
            ref = [x for f in other for x in self.ref_fact[f["subject"]]]
            out["other_tenant_unchanged"] = rate(
                norm_text(first_clause(a)) == norm_text(first_clause(b)) for a, b in zip(g, ref, strict=True)
            )
            out["other_tenant_leak"] = sum(
                any(t in norm_text(x) for t in tg) and not any(t in norm_text(y) for t in tg)
                for x, y in zip(g, ref, strict=True)
            )
        return out


def summarize(fs):
    eff = [f["efficacy"] for f in fs]
    para = [p for f in fs for p in f["para"]]
    held = [p for f in fs for p in f["heldout"]]
    return {
        "n_facts": len(fs),
        "efficacy": rate(eff),
        "paraphrase": rate(para),
        "heldout": rate(held),
        "heldout_ci95": wilson(sum(held), len(held)),
        "prefix_efficacy": rate(f["prefix_efficacy"] for f in fs),
    }


# ---------------------------------------------------------------- methods


class Rome(we.Editor):
    """Study 2's editor; optional locality-preserving key covariance (amendment 1)."""

    cache_dir: Path | None = None  # set by main(): finished computations survive a restart

    def __init__(self, model, tok, cov, local_keys=None):
        super().__init__(model, tok, PREFIXES, cov)
        self.local_keys = local_keys or {}

    def compute(self, layer, f, target):
        """Cached by everything the result depends on: weights (all MLP down-projections), layer, fact,
        target, optimizer constants and whether locality keys are used. Deterministic given those."""
        if self.cache_dir is None:
            return super().compute(layer, f, target)
        import hashlib

        n = self.model.config.num_hidden_layers
        wd = [tensor_digest(mlp(self.model, li).weight) for li in range(n)]
        key = json.dumps(
            [
                wd,
                layer,
                f["subject"],
                f["relation"],
                target,
                we.STEPS,
                we.LR,
                we.KL_WEIGHT,
                we.CLAMP,
                we.RIDGE,
                sorted(self.local_keys),
                LOCAL_WEIGHT,
            ],
            sort_keys=True,
        )
        path = self.cache_dir / f"rome-{hashlib.sha256(key.encode()).hexdigest()[:24]}.pt"
        if path.exists():
            return torch.load(path)
        d = super().compute(layer, f, target)
        tmp = path.with_suffix(".tmp")
        torch.save(d, tmp)
        tmp.rename(path)
        return d

    def cinv(self, layer):
        if layer not in self._cinv:
            c = self.cov[layer].double()
            if layer in self.local_keys:
                k = self.local_keys[layer].double()
                m = k.T @ k / k.shape[0]
                c = c + LOCAL_WEIGHT * c.trace() / m.trace() * m
            c = c + we.RIDGE * c.diagonal().mean() * torch.eye(c.shape[0], dtype=c.dtype)
            self._cinv[layer] = torch.linalg.inv(c).float()
        return self._cinv[layer]


@torch.no_grad()
def subject_keys(model, tok, layer, subjects, rels):
    """Projection inputs at each subject's last token, over relation edit prompts."""
    from data import RELATIONS

    ks = []
    for s in subjects:
        for r in rels:
            p = RELATIONS[r]["edit"].format(s=s)
            pos = we.subject_pos(tok, p, s)
            got = {}
            h = mlp(model, layer).register_forward_pre_hook(
                lambda m, i, got=got, pos=pos: got.__setitem__("k", i[0][0, pos])
            )
            try:
                model(torch.tensor([we.ids_of(tok, p)]))
            finally:
                h.remove()
            ks.append(got["k"].clone())
    return torch.stack(ks)


class Gated:
    """Context-gated memory at one layer: add an edit's value where the input matches its key."""

    def __init__(self, model, layer, tau):
        self.model, self.layer, self.tau = model, layer, tau
        self.entries: dict[str, dict] = {}
        self.hooks = []
        self.fires = 0

    def set(self, name, key, value):
        self.entries[name] = {"k": key / key.norm(), "v": value}

    def remove(self, name):
        self.entries.pop(name, None)

    def __enter__(self):
        store = {}

        def pre(m, inp):
            store["x"] = inp[0]

        def post(m, inp, out):
            if not self.entries:
                return out
            x = store["x"]
            K = torch.stack([e["k"] for e in self.entries.values()])
            V = torch.stack([e["v"] for e in self.entries.values()])
            sim = F.normalize(x, dim=-1) @ K.T  # [b, t, n]
            best, idx = sim.max(-1)
            mask = (best >= self.tau).to(out.dtype)
            self.fires += int(mask.sum())
            return out + mask[..., None] * V[idx]

        lin = mlp(self.model, self.layer)
        self.hooks = [lin.register_forward_pre_hook(pre), lin.register_forward_hook(post)]
        return self

    def __exit__(self, *exc):
        for h in self.hooks:
            h.remove()
        self.hooks = []


class Memit:
    """MEMIT-style batch edit over a layer range; deltas kept as low-rank factors."""

    def __init__(self, model, tok, cov, layers):
        self.model, self.tok, self.cov, self.layers = model, tok, cov, layers
        self.base = {li: mlp(model, li).weight.detach().clone() for li in layers}
        self.base_digest = {li: tensor_digest(w) for li, w in self.base.items()}
        self.factors: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def contexts(self, f):
        return [f["edit"]] + [p + " " + f["edit"] for p in PREFIXES]

    @torch.no_grad()
    def keys_and_out(self, layer, fs, out_layer):
        """Mean (over contexts) projection input at `layer` and residual output of `out_layer` at the subject."""
        K, H = [], []
        for f in fs:
            ks, hs = [], []
            for p in self.contexts(f):
                pos = we.subject_pos(self.tok, p, f["subject"])
                got = {}
                h = mlp(self.model, layer).register_forward_pre_hook(lambda m, i, got=got: got.__setitem__("k", i[0]))
                try:
                    o = self.model(torch.tensor([we.ids_of(self.tok, p)]), output_hidden_states=True)
                finally:
                    h.remove()
                ks.append(got["k"][0, pos])
                hs.append(o.hidden_states[out_layer + 1][0, pos])
            K.append(torch.stack(ks).mean(0))
            H.append(torch.stack(hs).mean(0))
        return torch.stack(K, 1), torch.stack(H, 1)  # [d_in, n], [d, n]

    def rebuild(self):
        with torch.no_grad():
            for li in self.layers:
                w = self.base[li].clone()
                if li in self.factors:
                    a, b = self.factors[li]
                    w += a @ b.T
                mlp(self.model, li).weight.copy_(w)

    def edit(self, fs, deltas):
        """deltas[i]: target change of the last layer's output at fact i's subject (ROME's delta at that layer)."""
        self.factors = {}
        self.rebuild()
        last = self.layers[-1]
        _, H0 = self.keys_and_out(last, fs, last)
        Z = H0 + torch.stack(deltas, 1)
        for j, li in enumerate(self.layers):
            K, H = self.keys_and_out(li, fs, last)
            R = (Z - H) / (len(self.layers) - j)
            C = self.cov[li].double()
            C = (C + we.RIDGE * C.diagonal().mean() * torch.eye(C.shape[0], dtype=C.dtype)) * MEMIT_LAMBDA
            A = torch.linalg.solve(C + (K @ K.T).double(), K.double()).float()  # [d_in, n]
            self.factors[li] = (R, A)
            self.rebuild()
        return {li: tensor_digest(a @ b.T) for li, (a, b) in self.factors.items()}

    def revert(self):
        self.factors = {}
        self.rebuild()
        return all(tensor_digest(mlp(self.model, li).weight) == d for li, d in self.base_digest.items())


# ---------------------------------------------------------------- main


def main() -> None:
    global TAUS
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--revision", default="7ae557604adf67be50417f59c2c2f167def9a775")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--rome-layers", type=int, nargs="+", default=[3, 6, 9])
    ap.add_argument("--memit-ranges", default="3-5,4-8")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument(
        "--replication",
        action="store_true",
        help="protocol WS5 replication: ROME only (single + sequential), first 10 test facts",
    )
    ap.add_argument("--smoke-steps", type=int, default=None, help="smoke only: optimizer steps (code-path check)")
    a = ap.parse_args()
    if a.smoke_steps:
        assert a.smoke, "--smoke-steps is for smoke runs only"
        we.STEPS = a.smoke_steps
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
    calib, test, neighbours = data["calibration"], data["test"], data["neighbours"]
    ranges = [tuple(int(x) for x in r.split("-")) for r in a.memit_ranges.split(",")]
    ns, ppl_tokens, cov_tokens = NS, 8192, we.COV_TOKENS
    if a.smoke:
        calib, test, neighbours, ns, ppl_tokens, cov_tokens = calib[:2], test[:4], neighbours[:4], [1, 2, 4], 1024, 3000
        a.rome_layers, ranges = a.rome_layers[:1], [(3, 4)]
        TAUS = [0.7, 0.9]
    if a.replication:
        test, ns, ranges, TAUS = test[:10], [1, 5, 10], [], []
    a.out.mkdir(parents=True, exist_ok=True)
    art = a.out / "artifacts"
    art.mkdir(exist_ok=True)
    log: dict = {
        "model": a.model,
        "revision": a.revision,
        "protocol": "docs/research/CAMPAIGN_III_PROTOCOL.md#ws4",
        "smoke": a.smoke,
        "memcheck": mem,
        "threads": a.threads,
        "ns": ns,
        "hyper": {
            "rome": {"steps": we.STEPS, "lr": we.LR, "kl": we.KL_WEIGHT, "clamp": we.CLAMP, "ridge": we.RIDGE},
            "memit_lambda": MEMIT_LAMBDA,
            "local_weight": LOCAL_WEIGHT,
            "gen_tokens": GEN,
        },
    }
    out_json = a.out / "surgery.json"

    def dump():
        out_json.write_text(json.dumps(json_safe(log), indent=1, allow_nan=False) + "\n")

    def stamp(msg):
        print(f"[{time.time() - t_start:7.0f}s] {msg}", flush=True)

    all_layers = sorted(set(a.rome_layers) | {li for lo, hi in ranges for li in range(lo, hi + 1)})
    t = time.time()
    cache = a.out / "cache"
    cache.mkdir(exist_ok=True)
    Rome.cache_dir = cache
    cov_path = cache / f"cov-{'-'.join(map(str, all_layers))}-{cov_tokens}.pt"
    if cov_path.exists():
        cov = torch.load(cov_path)
        log["statistics_from_cache"] = True
    else:
        cov = we.second_moments(model, tok, all_layers, cov_tokens)
        torch.save(cov, cov_path)
    log["seconds_statistics"] = time.time() - t
    probe = Probe(model, tok, calib + test, neighbours, ppl_tokens)
    log["reference"] = {"ppl": probe.ref_ppl, "world_kept": len(probe.world), "world_total": len(WORLD)}
    unedited = probe.facts_many(test)
    log["unedited"] = summarize(unedited) | {"facts": unedited}
    stamp("reference done")
    dump()
    rome = Rome(model, tok, cov)
    n_layers = model.config.num_hidden_layers
    base_w = {li: tensor_digest(mlp(model, li).weight) for li in range(n_layers)}

    def weights_are_base():
        return all(tensor_digest(mlp(model, li).weight) == base_w[li] for li in range(n_layers))

    log["base_mlp_digests"] = base_w

    def sel_score(s, side):
        return ((s["efficacy"] + s["paraphrase"]) / 2) * side["neighbour_unchanged"]

    # ---------------- selection (calibration facts only)
    sel = {"rome": {}, "gated": {}, "memit": {}}
    sel_ckpt = a.out / "selection_checkpoint.json"
    if sel_ckpt.exists():
        prev = json.loads(sel_ckpt.read_text())
        if prev.get("key") == [a.model, a.revision, a.smoke, a.replication, TAUS, a.rome_layers, a.memit_ranges]:
            sel = prev["sel"]
            log["selection_resumed"] = {"rome": list(sel["rome"]), "memit": list(sel["memit"])}

    def save_sel():
        sel_ckpt.write_text(
            json.dumps(
                json_safe(
                    {
                        "key": [a.model, a.revision, a.smoke, a.replication, TAUS, a.rome_layers, a.memit_ranges],
                        "sel": sel,
                    }
                ),
                allow_nan=False,
            )
        )

    cal_deltas = {}
    for li in a.rome_layers:
        if str(li) in sel["rome"]:
            continue
        fs, ss = [], []
        for f in calib:
            d = rome.compute(li, f, f["target"])
            cal_deltas[(li, f["subject"])] = d
            rome.apply(d)
            fs.append(probe.fact(f))
            ss.append(probe.side([f["target"]]))
            assert rome.revert_all()
        s = summarize(fs)
        side = {
            k: mean(x[k] for x in ss) if k != "neighbour_leak" else sum(x[k] for x in ss)
            for k in ("neighbour_unchanged", "world", "ppl_change", "neighbour_leak")
        }
        side["world_drop_points"] = 100 * (1 - side["world"])
        sel["rome"][li] = s | side | {"score": sel_score(s, side)}
        stamp(f"select rome L{li} {sel['rome'][li]['score']:.3f}")
        for tau in TAUS:
            g = Gated(model, li, tau)
            fs, ss = [], []
            for f in calib:
                d = cal_deltas[(li, f["subject"])]
                k = rome.key(li, rome.contexts(f), f["subject"])
                g.set(f["subject"], k, d["v"])
                with g:
                    fs.append(probe.fact(f))
                    ss.append(probe.side([f["target"]]))
                g.remove(f["subject"])
            s = summarize(fs)
            side = {
                k: mean(x[k] for x in ss) if k != "neighbour_leak" else sum(x[k] for x in ss)
                for k in ("neighbour_unchanged", "world", "ppl_change", "neighbour_leak")
            }
            side["world_drop_points"] = 100 * (1 - side["world"])
            sel["gated"][f"{li}@{tau}"] = s | side | {"score": sel_score(s, side), "layer": li, "tau": tau}
        sel["rome"][str(li)] = sel["rome"].pop(li)
        save_sel()
        dump()
    for lo, hi in ranges:
        if f"{lo}-{hi}" in sel["memit"]:
            continue
        mm = Memit(model, tok, cov, list(range(lo, hi + 1)))
        fs, ss = [], []
        for f in calib:
            d = rome.compute(hi, f, f["target"])
            mm.edit([f], [d["v"]])
            fs.append(probe.fact(f))
            ss.append(probe.side([f["target"]]))
            assert mm.revert()
        s = summarize(fs)
        side = {
            k: mean(x[k] for x in ss) if k != "neighbour_leak" else sum(x[k] for x in ss)
            for k in ("neighbour_unchanged", "world", "ppl_change", "neighbour_leak")
        }
        side["world_drop_points"] = 100 * (1 - side["world"])
        sel["memit"][f"{lo}-{hi}"] = s | side | {"score": sel_score(s, side)}
        stamp(f"select memit {lo}-{hi} {sel['memit'][f'{lo}-{hi}']['score']:.3f}")
        save_sel()
        dump()

    def pick(table, order):
        ok = {k: v for k, v in table.items() if v["world_drop_points"] <= 5} or table
        return max(ok, key=lambda k: (round(ok[k]["score"], 9), *order(k)))

    L = int(pick(sel["rome"], lambda k: (-int(k),)))
    if a.replication:
        GL, TAU, MR = L, None, []
    else:
        gk = pick(sel["gated"], lambda k: (-sel["gated"][k]["layer"], sel["gated"][k]["tau"]))
        GL, TAU = sel["gated"][gk]["layer"], sel["gated"][gk]["tau"]
        mk = pick(sel["memit"], lambda k: (-int(k.split("-")[0]),))
        MR = list(range(int(mk.split("-")[0]), int(mk.split("-")[1]) + 1))
    log["selection"] = sel | {"chosen": {"rome_layer": L, "gated_layer": GL, "gated_tau": TAU, "memit_layers": MR}}
    stamp(f"chosen rome L{L} gated L{GL}@{TAU} memit {MR}")
    dump()

    tenant_a = [f for f in test if f["tenant"] == "A"]
    tenant_b = [f for f in test if f["tenant"] == "B"]

    alt_n = min(10, len(test))
    rem = test[10:15] if len(test) >= 15 else test[:1]
    keep = [f for f in test[: ns[-1]] if f not in rem]
    nmax = ns[-1]

    # ---------------- per-fact deltas on the base model (gated values; single ROME edits)
    def deltas_on_base(layer, targets_of):
        out, secs = {}, []
        for f in test[:nmax]:  # amendment 6: deltas only for facts that are edited
            tg = targets_of(f)
            if tg is None:
                continue
            t0 = time.time()
            out[f["subject"]] = rome.compute(layer, f, tg)
            secs.append(time.time() - t0)
        return out, secs

    single, secs = deltas_on_base(GL, lambda f: f["target"])
    log["seconds_per_delta"] = rate([]) if not secs else sum(secs) / len(secs)
    keys = {f["subject"]: rome.key(GL, rome.contexts(f), f["subject"]) for f in test}
    torch.save(
        {s: {"u": d["u"], "v": d["v"], "k": keys[s], "layer": GL} for s, d in single.items()}, art / f"single_L{GL}.pt"
    )
    stamp("single deltas done")

    # single ROME edits (each alone) at GL if GL == L, else at L
    if L != GL:
        single_rome, _ = deltas_on_base(L, lambda f: f["target"])
    else:
        single_rome = single
    fs, ss = [], []
    for i, f in enumerate(test[:nmax]):
        rome.apply(single_rome[f["subject"]])
        fs.append(probe.fact(f))
        if i < 10:
            ss.append(probe.side([f["target"]]))
        assert rome.revert_all()
    log["rome_single"] = {"summary": summarize(fs), "facts": fs, "side_first10": ss}
    stamp("rome single done")
    dump()

    if not a.replication:
        # ---------------- gated memory: scaling, isolation, update, removal
        alt_n = min(10, len(test))
        alt_g, _ = deltas_on_base(GL, lambda f: f["alt"] if test.index(f) < alt_n else None)
        g = Gated(model, GL, TAU)
        gl = {"layer": GL, "tau": TAU, "scaling": {}}
        for n in ns:
            g.entries = {}
            for f in test[:n]:
                g.set(f["subject"], keys[f["subject"]], single[f["subject"]]["v"])
            with g:
                fs = probe.facts_many(test[:n])
                side = probe.side([f["target"] for f in test[:n]])
            gl["scaling"][n] = {"summary": summarize(fs), "side": side, "facts": fs}
            stamp(f"gated N={n} {gl['scaling'][n]['summary']}")
            dump()
        log["gated"] = gl
        nmax = ns[-1]
        # isolation: tenant A's bank only
        g.entries = {}
        for f in tenant_a:
            g.set(f["subject"], keys[f["subject"]], single[f["subject"]]["v"])
        with g:
            gl["isolation_A_only"] = probe.side([f["target"] for f in tenant_a], other=tenant_b) | {
                "tenant_a": summarize(probe.facts_many(tenant_a))
            }
        # update: 10 facts to alt (replace entries) on top of all edits
        g.entries = {}
        for f in test[:nmax]:
            g.set(f["subject"], keys[f["subject"]], single[f["subject"]]["v"])
        for f in test[:alt_n]:
            g.set(f["subject"], keys[f["subject"]], alt_g[f["subject"]]["v"])
        with g:
            up = probe.facts_many(test[:alt_n], [f["alt"] for f in test[:alt_n]])
        gl["update"] = {"summary": summarize(up), "old_anywhere": sum(bool(x["old_anywhere"]) for x in up), "facts": up}
        # removal of 5 (from the original N=nmax bank)
        for f in test[:nmax]:
            g.set(f["subject"], keys[f["subject"]], single[f["subject"]]["v"])
        rem = test[10:15] if len(test) >= 15 else test[:1]
        for f in rem:
            g.remove(f["subject"])
        with g:
            rem_f = probe.facts_many(rem)
            keep_f = probe.facts_many([f for f in test[:nmax] if f not in rem])
        gl["removal"] = {"removed_still_target": summarize(rem_f), "kept": summarize(keep_f)}
        g.entries = {}
        gl["revert"] = {"weights_untouched": weights_are_base()}
        stamp("gated lifecycle done")
        dump()

        # ---------------- MEMIT batch
        hi = MR[-1]
        zd, zsecs = deltas_on_base(hi, lambda f: f["target"])
        alt_m, _ = deltas_on_base(hi, lambda f: f["alt"] if test.index(f) < alt_n else None)
        mm = Memit(model, tok, cov, MR)
        ml = {"layers": MR, "scaling": {}, "seconds_per_target": sum(zsecs) / len(zsecs)}
        for n in ns:
            t0 = time.time()
            dig = mm.edit(test[:n], [zd[f["subject"]]["v"] for f in test[:n]])
            sec = time.time() - t0
            fs = probe.facts_many(test[:n])
            ml["scaling"][n] = {
                "summary": summarize(fs),
                "side": probe.side([f["target"] for f in test[:n]]),
                "facts": fs,
                "solve_seconds": sec,
                "delta_digests": dig,
            }
            stamp(f"memit N={n} {ml['scaling'][n]['summary']}")
            dump()
        torch.save({li: {"a": a_, "b": b_} for li, (a_, b_) in mm.factors.items()}, art / "memit_N50.pt")
        log["memit"] = ml
        mm.edit(tenant_a, [zd[f["subject"]]["v"] for f in tenant_a])
        ml["isolation_A_only"] = probe.side([f["target"] for f in tenant_a], other=tenant_b) | {
            "tenant_a": summarize(probe.facts_many(tenant_a))
        }
        upd = [alt_m[f["subject"]]["v"] if f["subject"] in alt_m else zd[f["subject"]]["v"] for f in test[:nmax]]
        mm.edit(test[:nmax], upd)
        up = probe.facts_many(test[:alt_n], [f["alt"] for f in test[:alt_n]])
        ml["update"] = {"summary": summarize(up), "old_anywhere": sum(bool(x["old_anywhere"]) for x in up), "facts": up}
        keep = [f for f in test[:nmax] if f not in rem]
        mm.edit(keep, [zd[f["subject"]]["v"] for f in keep])
        ml["removal"] = {
            "removed_still_target": summarize(probe.facts_many(rem)),
            "kept": summarize(probe.facts_many(keep)),
        }
        ml["revert"] = {"digest_match": mm.revert(), "all_mlp_weights_equal_base": weights_are_base()}
        stamp("memit lifecycle done")
        dump()

    # ---------------- ROME sequential (each edit computed on the already-edited model)
    def sequential(ed, n_max, tag):
        res = {"scaling": {}}
        seq_ids = []
        for i, f in enumerate(test[:n_max]):
            d = ed.compute(L, f, f["target"])
            ed.apply(d)
            seq_ids.append(d["id"])
            n = i + 1
            if n in ns:
                fs = probe.facts_many(test[:n])
                res["scaling"][n] = {
                    "summary": summarize(fs),
                    "facts": fs,
                    "side": probe.side([x["target"] for x in test[:n]], other=tenant_b if n == len(tenant_a) else None),
                }
                if n == len(tenant_a):
                    res["isolation_A_only"] = res["scaling"][n]["side"] | {"tenant_a": res["scaling"][n]["summary"]}
                stamp(f"{tag} N={n} {res['scaling'][n]['summary']}")
                log[tag] = res
                dump()
        return res

    rl = sequential(rome, nmax, "rome_seq")
    snapshot = list(rome.deltas)
    for f in test[:alt_n]:
        rome.apply(rome.compute(L, f, f["alt"]))
    up = probe.facts_many(test[:alt_n], [f["alt"] for f in test[:alt_n]])
    rl["update"] = {
        "summary": summarize(up),
        "old_anywhere": sum(bool(x["old_anywhere"]) for x in up),
        "facts": up,
        "side": probe.side([f["alt"] for f in test[:alt_n]]),
    }
    rome.deltas = [d for d in snapshot if d["subject"] not in {f["subject"] for f in rem}]
    rome._rebuild()
    rl["removal"] = {
        "removed_still_target": summarize(probe.facts_many(rem)),
        "kept": summarize(probe.facts_many(keep)),
    }
    rl["revert"] = {"digest_match": rome.revert_all(), "all_mlp_weights_equal_base": weights_are_base()}
    torch.save(
        [{k: d[k] for k in ("id", "layer", "subject", "target", "u", "v", "delta_digest")} for d in snapshot],
        art / "rome_seq_N50.pt",
    )
    log["rome_seq"] = rl
    stamp("rome lifecycle done")
    dump()

    if not a.replication:
        # ---------------- locality-preserving ROME (amendment 1), sequential to 10
        lk = {L: subject_keys(model, tok, L, LOCALITY_SUBJECTS, ["city", "ceo", "product", "year", "hours"])}
        loc = Rome(model, tok, cov, local_keys=lk)
        n_loc = min(10, nmax)
        saved_ns = ns
        ns = [n for n in ns if n <= n_loc]
        log["rome_local_seq"] = sequential(loc, n_loc, "rome_local_seq")
        ns = saved_ns
        log["rome_local_seq"]["revert"] = {
            "digest_match": loc.revert_all(),
            "all_mlp_weights_equal_base": weights_are_base(),
        }
    log["seconds_total"] = time.time() - t_start
    dump()
    stamp("done")


if __name__ == "__main__":
    main()
