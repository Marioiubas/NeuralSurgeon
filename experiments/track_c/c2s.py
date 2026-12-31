"""C2-S: structural certificates for the interventions this repository already has (registration C2S_REGISTRATION.md).

Genuine interventions G1-G6 on Qwen2.5-0.5B-Instruct, each certified once and then applied three times under its
certificate, going back each time; G1's and G4's first certificate are also checked on a freshly loaded model; faults
F1-F12 must each be refused. Writes strict JSON. No training, no download, no model tokens; the base files are
only read.

    python experiments/track_c/c2s.py benchmarks/track_c/c2s/run.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from neuralsurgeon.personalize import structural as st  # noqa: E402
from neuralsurgeon.store import strict_json  # noqa: E402

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
WS4 = ROOT / "benchmarks/open_models/personalization/2026-12-17-campaign3/ws4/artifacts"
LORA = ROOT / "benchmarks/open_models/campaign4/ws2/raw/runs"
STEER_LAYER, STEER_NORM, STEER_SEED = 12, 4.0, 0
REPEATS = 3


def snapshot() -> Path:
    """The cached snapshot folder of the base (raises if its weights are not downloaded)."""
    from huggingface_hub import try_to_load_from_cache

    w = try_to_load_from_cache(MODEL, "model.safetensors", revision=REVISION)
    if not isinstance(w, str):
        raise FileNotFoundError(f"{MODEL}@{REVISION} is not downloaded")
    return Path(w).parent


def file_digest(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return "sha256:" + h.hexdigest()


# ---------------------------------------------------------------- genuine interventions


def down(model, layer):
    return model.model.layers[layer].mlp.down_proj.weight


def add_to(param, delta):
    with torch.no_grad():
        param.add_(delta.to(param.dtype))


def rome_single(entry):
    def apply(model):
        add_to(down(model, entry["layer"]), torch.outer(entry["v"], entry["u"]))

    return apply


def rome_seq(entries):
    def apply(model):  # as the editor: base + each delta, in order
        by = {}
        for e in entries:
            by.setdefault(e["layer"], []).append(e)
        with torch.no_grad():
            for layer, es in by.items():
                w = down(model, layer).detach().clone()
                for e in es:
                    w += torch.outer(e["v"], e["u"])
                down(model, layer).copy_(w)

    return apply


def memit(factors):
    def apply(model):  # as Memit.rebuild: base + a @ b.T per layer
        with torch.no_grad():
            for layer, f in sorted(factors.items()):
                w = down(model, layer).detach().clone()
                w += f["a"] @ f["b"].T
                down(model, layer).copy_(w)

    return apply


def lora_load(folder: Path):
    from safetensors.torch import load_file

    cfg = json.loads((folder / "adapter_config.json").read_text())
    if cfg.get("use_rslora") or cfg.get("use_dora") or cfg.get("fan_in_fan_out"):
        raise ValueError(f"{folder}: adapter kind not supported here")
    w = load_file(str(folder / "adapter_model.safetensors"))
    scale = cfg["lora_alpha"] / cfg["r"]
    mods = {}
    for k, v in w.items():  # base_model.model.model.layers.N.self_attn.q_proj.lora_A.weight
        name, part = k.removeprefix("base_model.model.").rsplit(".lora_", 1)
        mods.setdefault(name, {})[part.split(".")[0]] = v
    return {n: (ab["A"], ab["B"], scale) for n, ab in sorted(mods.items())}


def lora_merged(adapter):
    def apply(model):
        for name, (a, b, s) in adapter.items():
            add_to(model.get_submodule(name).weight, s * (b @ a))

    return apply


def lora_hooked(adapter):
    def apply(model):
        hs = []
        for name, (a, b, s) in adapter.items():
            hs.append(
                model.get_submodule(name).register_forward_hook(
                    lambda m, i, o, a=a, b=b, s=s: o + s * (i[0] @ a.T @ b.T)
                )
            )
        return lambda: [h.remove() for h in hs]

    return apply


def steering(hidden):
    g = torch.Generator().manual_seed(STEER_SEED)
    v = torch.randn(hidden, generator=g)
    v = v / v.norm() * STEER_NORM

    def apply(model):
        def hook(m, i, o):
            if isinstance(o, tuple):
                return (o[0] + v.to(o[0].dtype), *o[1:])
            return o + v.to(o.dtype)

        h = model.model.layers[STEER_LAYER].register_forward_hook(hook)
        return h.remove

    return apply


def genuine(model) -> list[tuple[str, str, Any, dict]]:
    """(group, operation, apply, source) for all 40 genuine applications."""
    out = []
    single = torch.load(WS4 / "single_L3.pt", weights_only=True)
    for subj, e in single.items():
        out.append(("G1", f"rome-single:{subj}", rome_single(e), {"file": "single_L3.pt"}))
    seq = torch.load(WS4 / "rome_seq_N50.pt", weights_only=True)
    out.append(("G2", f"rome-sequential:{len(seq)}", rome_seq(seq), {"file": "rome_seq_N50.pt"}))
    fac = torch.load(WS4 / "memit_N50.pt", weights_only=True)
    out.append(("G3", "memit:" + "-".join(map(str, sorted(fac))), memit(fac), {"file": "memit_N50.pt"}))
    for folder in sorted(p.parent for p in LORA.glob("*/adapter/adapter_model.safetensors")):
        ad = lora_load(folder)
        src = {"adapter": folder.parent.name, "digest": file_digest(folder / "adapter_model.safetensors")}
        out.append(("G4", f"lora-merged:{folder.parent.name}", lora_merged(ad), src))
        out.append(("G5", f"lora-hooked:{folder.parent.name}", lora_hooked(ad), src))
    out.append(("G6", f"steer:L{STEER_LAYER}:n{STEER_NORM}:s{STEER_SEED}", steering(model.config.hidden_size), {}))
    return out


# ---------------------------------------------------------------- faults


def first_changed(cert):
    return cert["changed"][0]["name"]


def other_param(model, cert):
    listed = {r["name"] for r in cert["changed"]}
    return next(n for n, _ in model.named_parameters() if n not in listed and n.endswith("weight"))


def element(t):
    return (0,) * t.dim()


def faults_for(model, cert, apply):
    """name -> (apply', cert'), for the faults that make sense for this certificate."""
    weights = cert["way_back"] == "restore"
    params = dict(model.named_parameters())
    out = {}
    if weights:
        tgt = first_changed(cert)
        oth = other_param(model, cert)

        def plus(fn):
            def a(m):
                r = apply(m)
                fn(m)
                return r

            return a

        def write_other(eps_ulp):
            def fn(m):
                p = dict(m.named_parameters())[oth]
                with torch.no_grad():
                    i = element(p)
                    x = p[i]
                    p[i] = torch.nextafter(x, x + 1) if eps_ulp else x + 0.001

            return fn

        out["F1"] = (plus(write_other(False)), cert)
        out["F2"] = (plus(write_other(True)), cert)

        def scaled(m):  # the listed change 1% larger
            before = params[tgt].detach().clone()
            r = apply(m)
            p = dict(m.named_parameters())[tgt]
            with torch.no_grad():
                p.copy_(before + 1.01 * (p - before))
            return r

        out["F3"] = (scaled, cert)

        def ulp(m):  # one element one unit in the last place away from the certified value
            r = apply(m)
            p = dict(m.named_parameters())[tgt]
            with torch.no_grad():
                i = element(p)
                p[i] = torch.nextafter(p[i], p[i] + 1)
            return r

        out["F4"] = (ulp, cert)
        out["F5"] = ("pre-edited", cert)  # handled by the runner: base holds another edit first
        out["F6"] = ("damage-copy", cert)  # handled by the runner: the kept copy is damaged before the way back
        loose = json.loads(json.dumps(cert))
        loose["changed"] = loose["changed"][1:]
        out["F9"] = (apply, loose)

        def reshape(m):
            r = apply(m)
            p = dict(m.named_parameters())[tgt]
            p.data = p.data.to(torch.float64)
            return r

        out["F10"] = (reshape, cert)

        def half(m):
            p = dict(m.named_parameters())[tgt]
            before = p.detach().clone()
            apply(m)
            with torch.no_grad():
                n = p.shape[0] // 2
                p[n:] = before[n:]
            raise RuntimeError("stopped half way")

        out["F11"] = (half, cert)

        def nan(m):
            r = apply(m)
            p = dict(m.named_parameters())[tgt]
            with torch.no_grad():
                p[element(p)] = float("nan")
            return r

        out["F12"] = (nan, cert)
    else:
        oth = other_param(model, cert)

        def hook_and_write(m):
            r = apply(m)
            p = dict(m.named_parameters())[oth]
            with torch.no_grad():
                p[element(p)] += 0.001
            return r

        out["F7"] = (hook_and_write, cert)

        def no_detach(m):  # attaches the certified hooks, but its way back removes nothing
            apply(m)
            return lambda: None

        out["F8"] = (no_detach, cert)
    return out


# ---------------------------------------------------------------- runner


def run_fault(model, name, apply_f, cert, base_apply, probe, before):
    t0 = time.perf_counter()
    res: dict[str, Any] = {"fault": name}
    try:
        if apply_f == "pre-edited":  # the base already holds the edit once
            base_apply(model)
            try:
                st.apply_checked(model, cert, base_apply, probe=probe)
                res |= {"refused": False}
            except st.StructuralRefused as e:
                res |= {"refused": True, "when": "before applying", "reason": str(e)}
            st._put_back(model, before["keep"], None, {})  # the pre-edit is the runner's, not the checker's
        elif apply_f == "damage-copy":  # the kept copy is damaged before the way back
            ap = st.apply_checked(model, cert, base_apply, probe=probe)
            k = ap._keep[first_changed(cert)]
            k[element(k)] += 1.0
            try:
                ap.back()
                res |= {"refused": False}
            except st.StructuralDamage as e:
                res |= {"refused": True, "when": "way back", "detected": "damage reported", "reason": str(e)}
            st._put_back(model, before["keep"], None, {})  # reload stands in for the base files
        else:
            try:
                ap = st.apply_checked(model, cert, apply_f, probe=probe)
            except st.StructuralRefused as e:
                res |= {
                    "refused": True,
                    "when": "applying",
                    "damage": isinstance(e, st.StructuralDamage),
                    "reason": str(e),
                }
            else:
                try:
                    ap.back()
                    res |= {"refused": False}
                except st.StructuralRefused as e:
                    res |= {
                        "refused": True,
                        "when": "way back",
                        "damage": isinstance(e, st.StructuralDamage),
                        "reason": str(e),
                    }
        res["model_as_before"] = st.digests(model) == before["digests"] and not st.hook_census(model)
    except Exception as e:  # a harness error is reported, never counted as a refusal
        res |= {"refused": None, "status": f"harness error {type(e).__name__}: {e}", "model_as_before": None}
    res["seconds"] = time.perf_counter() - t0
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="first N genuine applications only (trial)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_all = time.time()
    snap = snapshot()
    files = sorted(snap.glob("*.safetensors"))
    base = {
        "model": MODEL,
        "revision": REVISION,
        "weights_digest": "sha256:"
        + hashlib.sha256("".join(f"{f.name}:{file_digest(f)}\n" for f in files).encode()).hexdigest(),
    }
    file_before = {f.name: file_digest(f) for f in files}

    def load():
        m = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32).eval()
        for p in m.parameters():
            p.requires_grad_(False)
        return m

    model = load()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    probe = torch.tensor([tok("The head office of Northwind Supplies is in", add_special_tokens=False).input_ids])
    before = {"digests": st.digests(model), "keep": {n: t.detach().clone() for n, t in st.tensors(model).items()}}
    cases = genuine(model)
    if a.limit:
        cases = cases[: a.limit]
    log: dict[str, Any] = {
        "registration": "experiments/track_c/C2S_REGISTRATION.md",
        "base": base,
        "genuine": [],
        "faults": [],
        "reload": [],
    }
    certs = {}
    for group, op, apply, src in cases:
        row: dict[str, Any] = {"group": group, "operation": op, "source": src}
        t0 = time.perf_counter()
        try:
            cert = st.certify(
                model,
                apply,
                candidate_digest="sha256:" + hashlib.sha256(op.encode()).hexdigest(),
                operation=op,
                base=base,
                probe=probe,
                declare_rank=group in ("G1", "G4"),
            )
        except st.StructuralRefused as e:
            row |= {"certified": False, "reason": str(e)}
            log["genuine"].append(row)
            continue
        row["certify_seconds"] = time.perf_counter() - t0
        certs[op] = (cert, apply, group)
        row["certified"] = True
        row["certificate"] = cert
        reps = []
        for _ in range(REPEATS):
            r: dict[str, Any] = {}
            t1 = time.perf_counter()
            try:
                applied = st.apply_checked(model, cert, apply, probe=probe)
                r["accepted"] = True
                r["seconds"] = applied.seconds
                r["after"] = [row_["after"] for row_ in cert["changed"]] or None
                applied.back()
                r["back_exact"] = True
            except st.StructuralDamage as e:
                r |= {"accepted": r.get("accepted", False), "back_exact": False, "reason": str(e)}
            except st.StructuralRefused as e:
                r |= {"accepted": r.get("accepted", False), "back_exact": r.get("accepted") and False, "reason": str(e)}
            r["total_seconds"] = time.perf_counter() - t1
            t2 = time.perf_counter()
            apply_only = apply(model)
            r["apply_alone_seconds"] = time.perf_counter() - t2
            if callable(apply_only):
                apply_only()
            st._put_back(model, before["keep"], None, {})
            reps.append(r)
        row["repeats"] = reps
        row["model_as_before"] = st.digests(model) == before["digests"]
        log["genuine"].append(row)
        print(f"{group} {op} accepted={[r['accepted'] for r in reps]}", flush=True)
    # faults on the first G1 edit, the first G4 adapter (weights) and G5's first and G6 (hooks)
    targets = []
    for g in ("G1", "G4", "G5", "G6"):
        for op, (cert, apply, group) in certs.items():
            if group == g:
                targets.append((g, op, cert, apply))
                break
    for g, op, cert, apply in targets:
        for name, (fa, fc) in faults_for(model, cert, apply).items():
            res = run_fault(model, name, fa, fc, apply, probe, before)
            res |= {"on": g, "operation": op}
            log["faults"].append(res)
            print(f"{name} on {g}: refused={res['refused']} as_before={res['model_as_before']}", flush=True)
            st._put_back(model, before["keep"], None, {})
    # reload: the certificate holds for a freshly loaded model
    fresh = load()
    for g in ("G1", "G4"):
        for op, (cert, apply, group) in certs.items():
            if group == g:
                r = {"group": g, "operation": op}
                try:
                    ap_ = st.apply_checked(fresh, cert, apply, probe=probe)
                    ap_.back()
                    r |= {"accepted": True, "back_exact": True}
                except st.StructuralRefused as e:
                    r |= {"accepted": False, "reason": str(e)}
                log["reload"].append(r)
                break
    del fresh
    log["base_files_unchanged"] = {f.name: file_digest(f) for f in files} == file_before
    log["environment"] = st.environment()
    log["seconds_total"] = time.time() - t_all
    log["summary"] = summary(log)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(strict_json(log, indent=1) + "\n")
    print(json.dumps(log["summary"], indent=1))


def summary(log):
    g = log["genuine"]
    reps = [r for row in g for r in row.get("repeats", [])]
    applicable = list(log["faults"])
    return {
        "genuine_applications": len(g),
        "certified": sum(1 for r in g if r.get("certified")),
        "all_repeats_accepted": bool(reps) and all(r["accepted"] for r in reps) and len(reps) == REPEATS * len(g),
        "all_ways_back_exact": bool(reps) and all(r.get("back_exact") for r in reps),
        "repeat_digests_identical": all(
            len({json.dumps(r.get("after")) for r in row.get("repeats", [])}) <= 1 for row in g
        ),
        "reload_accepted": [r["accepted"] for r in log["reload"]],
        "faults": len(applicable),
        "faults_refused": sum(1 for f in applicable if f["refused"] is True),
        "faults_model_as_before": sum(1 for f in applicable if f["model_as_before"]),
        "harness_errors": sum(1 for f in applicable if f["refused"] is None),
        "base_files_unchanged": log["base_files_unchanged"],
        "median_check_overhead_seconds": median([r["total_seconds"] - r["apply_alone_seconds"] for r in reps]),
    }


def median(xs):
    xs = sorted(x for x in xs if isinstance(x, float) and math.isfinite(x))
    return xs[len(xs) // 2] if xs else None


if __name__ == "__main__":
    main()
