"""L3: the loop count in the structural certificate (registration L3_REGISTRATION.md).

Three parts, each writing strict JSON:

    python experiments/looped/l3.py standin benchmarks/looped/l3/standin.json
    .venv-ouro/bin/python experiments/looped/l3.py ouro benchmarks/looped/l3/ouro.json      # transformers 4.57.6
    python experiments/looped/l3.py plain benchmarks/looped/l3/plain.json                   # C2-S base, G5 and G6

Genuine cases G1-G4 (looped) are certified once and applied three times at every certified loop count, going back
each time; faults L-F1 to L-F8 are run against G1's certificate. G5 is the C2-S G1 edit on Qwen2.5-0.5B under a v2
certificate with ``loops: null``; G6 is that edit under the v1 certificate the C2-S run itself made. The base files
are only read.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/looped"))

from neuralsurgeon.personalize import structural as st  # noqa: E402
from neuralsurgeon.store import strict_json  # noqa: E402

REPEATS = 3
OURO_EDIT_LAYER, OURO_STEER_LAYER, STEER_NORM, SEED = 4, 12, 4.0, 0
PROBE_TEXT = "The head office of Northwind Supplies is in"


# ---------------------------------------------------------------- interventions


def rank_one(weight_of, rows: int, cols: int, scale: float = 1.0):
    g = torch.Generator().manual_seed(SEED)
    v = torch.randn(rows, generator=g)
    u = torch.randn(cols, generator=g)
    delta = scale * torch.outer(v / v.norm(), u / u.norm())

    def apply(model):
        w = weight_of(model)
        with torch.no_grad():
            w.add_(delta.to(w.dtype))

    return apply


def steering(layer_of, hidden: int, norm: float = STEER_NORM):
    g = torch.Generator().manual_seed(SEED)
    vec = torch.randn(hidden, generator=g)
    vec = vec / vec.norm() * norm

    def apply(model):
        def hook(m, i, o):
            if isinstance(o, tuple):
                return (o[0] + vec.to(o[0].dtype), *o[1:])
            return o + vec.to(o.dtype)

        return layer_of(model).register_forward_hook(hook).remove

    return apply


# ---------------------------------------------------------------- the checks


def state(model, reader):
    return st.digests(model), st.hook_census(model), reader.get(model) if reader else None


def certify(model, apply, op, base, probe, loops=None, version=1, rank=False):
    return st.certify(
        model, apply, candidate_digest="sha256:" + hashlib.sha256(op.encode()).hexdigest(), operation=op, base=base,
        probe=probe, loops=loops, version=version, declare_rank=rank,
    )  # fmt: skip


def applications(model, reader, cert, apply, probe, counts) -> list[dict[str, Any]]:
    """Apply under the certificate REPEATS times at each loop count in ``counts`` (None: not looped)."""
    out = []
    for t in counts:
        if t is not None:
            reader.set(model, t)
        for _ in range(REPEATS):
            r: dict[str, Any] = {"loops": t}
            s0 = state(model, reader)
            ap = None  # drop the last application (it holds a copy of every weight) before the next one copies them
            gc.collect()
            t0 = time.perf_counter()
            try:
                ap = st.apply_checked(model, cert, apply, probe=probe)
                r["accepted"] = True
                ap.back()
                r["back_exact"] = state(model, reader) == s0
            except st.StructuralDamage as e:
                r |= {"accepted": r.get("accepted", False), "back_exact": False, "reason": str(e)}
            except st.StructuralRefused as e:
                r |= {"accepted": r.get("accepted", False), "back_exact": None, "reason": str(e)}
            r["seconds"] = time.perf_counter() - t0
            out.append(r)
    return out


def faults(model, reader, cert, apply, probe) -> list[dict[str, Any]]:
    """L-F1 to L-F8 against G1's certificate (certified at 4 loops)."""
    trained = cert["loops"]["certified"][0]

    def at(t):
        return lambda: reader.set(model, t)

    def widened(fake: bool):
        c = copy.deepcopy(cert)
        c["loops"]["certified"] = [1, 2, 3, 4]
        if fake:
            for t in "123":
                c["loops"]["probe_digests"][t] = "sha256:" + hashlib.sha256(f"made-up {t}".encode()).hexdigest()
        return c

    def sneaky(m):
        apply(m)
        reader.set(m, 2)

    v1 = copy.deepcopy(cert)
    v1["schema"] = st.SCHEMA
    del v1["loops"]
    null = copy.deepcopy(cert)
    null["loops"] = None
    unknown = copy.deepcopy(cert)
    unknown["loops"]["read_by"] = "made-up-reader"
    cases = [
        ("L-F1", "model set to 2 loops", at(2), cert, apply),
        ("L-F2", "model set to 8 loops", at(8), cert, apply),
        ("L-F3", "widened to 1-4 without probe digests", None, widened(False), apply),
        ("L-F4", "widened to 1-4 with made-up probe digests", None, widened(True), apply),
        ("L-F5", "the intervention sets 2 loops while applying", None, cert, sneaky),
        ("L-F6", "a v1 certificate", None, v1, apply),
        ("L-F7", "a v2 certificate with loops: null", None, null, apply),
        ("L-F8", "an unknown loop reader", None, unknown, apply),
    ]
    out = []
    for name, what, prep, c, fn in cases:
        reader.set(model, trained)
        if prep:
            prep()
        s0 = state(model, reader)
        r: dict[str, Any] = {"fault": name, "what": what}
        ap = None  # as in applications(): one copy of the weights at a time
        gc.collect()
        t0 = time.perf_counter()
        try:
            ap = st.apply_checked(model, c, fn, probe=probe)
        except st.StructuralRefused as e:
            r |= {"refused": True, "when": "applying", "damage": isinstance(e, st.StructuralDamage), "reason": str(e)}
        except Exception as e:  # a harness error is reported, never counted as a refusal
            r |= {"refused": None, "status": f"harness error {type(e).__name__}: {e}"}
        else:
            try:
                ap.back()
                r["refused"] = False
            except st.StructuralRefused as e:
                r |= {"refused": True, "when": "way back", "damage": isinstance(e, st.StructuralDamage)}
                r["reason"] = str(e)
        r["model_as_before"] = state(model, reader) == s0
        r["seconds"] = time.perf_counter() - t0
        out.append(r)
    reader.set(model, trained)
    return out


def looped_part(model, reader, base, probe, cases) -> dict[str, Any]:
    log: dict[str, Any] = {"base": base, "reader": reader.name, "genuine": [], "faults": []}
    s_base = state(model, reader)
    g1 = None
    for group, op, apply, counts, rank in cases:
        reader.set(model, 4)
        row: dict[str, Any] = {"group": group, "operation": op, "certified_loops": counts}
        t0 = time.perf_counter()
        try:
            cert = certify(model, apply, op, base, probe, loops=counts, rank=rank)
        except st.StructuralRefused as e:
            row |= {"certified": False, "reason": str(e)}
            log["genuine"].append(row)
            continue
        row |= {"certified": True, "certify_seconds": time.perf_counter() - t0, "certificate": cert}
        row["applications"] = applications(model, reader, cert, apply, probe, counts)
        reader.set(model, 4)
        row["model_as_before"] = state(model, reader) == s_base
        log["genuine"].append(row)
        print(group, op, [(a["loops"], a["accepted"], a["back_exact"]) for a in row["applications"]], flush=True)
        if group == "G1":
            g1 = (cert, apply)
    if g1:
        log["faults"] = faults(model, reader, g1[0], g1[1], probe)
        for f in log["faults"]:
            print(f["fault"], "refused" if f["refused"] else f["refused"], f["model_as_before"], flush=True)
    log["model_as_base_at_end"] = state(model, reader) == s_base
    return log


# ---------------------------------------------------------------- parts


def part_standin() -> dict[str, Any]:
    sys.path.insert(0, str(ROOT / "tests"))
    import test_structural_loops as t

    st.register_loop_reader(t.READER)
    m = t.model()
    base = dict(t.BASE)

    def w(model):
        return model.layers[0].down.weight

    def lay(model):
        return model.layers[1]

    cases = [
        ("G1", "rank-one:layers.0.down", rank_one(w, 8, 16, 0.5), [4], True),
        ("G2", "rank-one:layers.0.down", rank_one(w, 8, 16, 0.5), [1, 2, 3, 4], True),
        ("G3", "steer:layers.1", steering(lay, 8, 0.4), [4], False),
        ("G4", "steer:layers.1", steering(lay, 8, 0.4), [1, 2, 3, 4], False),
    ]
    return looped_part(m, t.READER, base, t.PROBE, cases) | {"model": "tests/test_structural_loops.py:TinyLooped"}


def part_ouro() -> dict[str, Any]:
    import ouro

    folder = ouro.snapshot()
    file_before = {n: ouro.sha256(folder / n) for n in ouro.DIGESTS}
    model, tok = ouro.load(loops=4)
    for p in model.parameters():
        p.requires_grad_(False)
    reader = st.loop_reader_for(model)
    assert reader is not None and reader.name == "ouro", "the Ouro reader must recognise the model"
    base = {"model": ouro.REPO, "revision": ouro.REVISION, "weights_digest": ouro.DIGESTS["model.safetensors"]}
    probe = torch.tensor([tok(PROBE_TEXT, add_special_tokens=False).input_ids])
    cfg = model.config

    def w(m):
        return m.model.layers[OURO_EDIT_LAYER].mlp.down_proj.weight

    def lay(m):
        return m.model.layers[OURO_STEER_LAYER]

    edit, steer = f"rank-one:L{OURO_EDIT_LAYER}.down_proj", f"steer:L{OURO_STEER_LAYER}:n{STEER_NORM}"
    h, i = cfg.hidden_size, cfg.intermediate_size
    cases = [
        ("G1", edit, rank_one(w, h, i), [4], True),
        ("G2", edit, rank_one(w, h, i), [1, 2, 3, 4], True),
        ("G3", steer, steering(lay, h), [4], False),
        ("G4", steer, steering(lay, h), [1, 2, 3, 4], False),
    ]
    log = looped_part(model, reader, base, probe, cases)
    import transformers

    log |= {
        "transformers": transformers.__version__,
        "base_files_unchanged": {n: ouro.sha256(folder / n) for n in ouro.DIGESTS} == file_before,
    }
    return log


def part_plain() -> dict[str, Any]:
    sys.path.insert(0, str(ROOT / "experiments/track_c"))
    import c2s
    from transformers import AutoModelForCausalLM, AutoTokenizer

    run = json.loads((ROOT / "benchmarks/track_c/c2s/run.json").read_text())
    g1 = run["genuine"][0]
    assert g1["group"] == "G1" and g1["certified"], "the C2-S run's first case must be its first G1 edit"
    single = torch.load(c2s.WS4 / "single_L3.pt", weights_only=True)
    subj = g1["operation"].split(":", 1)[1]
    apply = c2s.rome_single(single[subj])
    model = AutoModelForCausalLM.from_pretrained(c2s.MODEL, revision=c2s.REVISION, dtype=torch.float32).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tok = AutoTokenizer.from_pretrained(c2s.MODEL, revision=c2s.REVISION)
    probe = torch.tensor([tok(PROBE_TEXT, add_special_tokens=False).input_ids])
    assert st.loop_reader_for(model) is None, "Qwen2.5 must not be taken for a looped model"
    s0 = state(model, None)
    log: dict[str, Any] = {"base": run["base"], "genuine": []}
    v2 = certify(model, apply, g1["operation"], run["base"], probe, version=2, rank=True)
    for group, what, cert in (
        ("G5", "v2 certificate made now, loops: null", v2),
        ("G6", "the v1 certificate made in the C2-S run", g1["certificate"]),
    ):
        row = {"group": group, "what": what, "operation": g1["operation"], "certificate": cert}
        row["applications"] = applications(model, None, cert, apply, probe, [None])
        row["model_as_before"] = state(model, None) == s0
        log["genuine"].append(row)
        print(group, [(a["accepted"], a["back_exact"]) for a in row["applications"]], flush=True)
    import transformers

    log["transformers"] = transformers.__version__
    return log


def summary(log: dict[str, Any]) -> dict[str, Any]:
    apps = [a for g in log["genuine"] for a in g.get("applications", [])]
    fs = log.get("faults", [])
    return {
        "genuine_cases": len(log["genuine"]),
        "certified": sum(1 for g in log["genuine"] if g.get("certified", True)),
        "applications": len(apps),
        "accepted": sum(1 for a in apps if a["accepted"]),
        "back_exact": sum(1 for a in apps if a.get("back_exact")),
        "faults": len(fs),
        "faults_refused": sum(1 for f in fs if f["refused"] is True),
        "faults_model_as_before": sum(1 for f in fs if f["model_as_before"]),
        "harness_errors": sum(1 for f in fs if f["refused"] is None),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["standin", "ouro", "plain"])
    ap.add_argument("out", type=Path)
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0 = time.time()
    log = {"standin": part_standin, "ouro": part_ouro, "plain": part_plain}[a.part]()
    log = {"registration": "experiments/looped/L3_REGISTRATION.md", "part": a.part, **log}
    log["environment"] = st.environment()
    log["seconds_total"] = time.time() - t0
    log["summary"] = summary(log)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(strict_json(log, indent=1) + "\n")
    print(json.dumps(log["summary"], indent=1))


if __name__ == "__main__":
    main()
