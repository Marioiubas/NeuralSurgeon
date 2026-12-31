"""L1: does a ROME edit in Ouro-1.4B hold at other loop counts? (registration L1_REGISTRATION.md)

Runs in the transformers 4.57.6 environment (see ouro/NOTICE.md):

    .venv-ouro/bin/python experiments/looped/l1.py timing benchmarks/looped/l1/timing.json
    .venv-ouro/bin/python experiments/looped/l1.py run benchmarks/looped/l1/run.json --facts 20 --side 8

The frozen editor and probe (experiments/personalization/weight_edit.py) are used unchanged; only ``mlp_out`` is
pointed at Ouro's ``layers[l].mlp.down_proj``. Arms per test fact: R (frozen editor), R-mean (same v, key averaged
over the four loops), C (the statement before the prompt, no weight change), each measured at every loop count.
A checkpoint is written after every fact and the run resumes from it. The base files are only read; every edit is
on the copy in memory and is reverted and checked by digest.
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
for p in (ROOT, ROOT / "experiments/looped", ROOT / "experiments/personalization"):
    sys.path.insert(0, str(p))

import ouro  # noqa: E402
import weight_edit as we  # noqa: E402

from neuralsurgeon.store import strict_json, tensor_digest  # noqa: E402

COUNTS = [1, 2, 3, 4, 6, 8]
TRAINED = 4
LAYER_GRID = [4, 8]
N_CALIB = 4
N_TEST = 20
N_SIDE = 8
MIN_FACTS, MIN_SIDE = 12, 6
PPL_TOKENS = 2048
LIMIT_H = 20.0

we.mlp_out = lambda m, li: m.model.layers[li].mlp.down_proj  # point the frozen editor at Ouro's MLPs


class HarnessFailure(RuntimeError):
    """A revert did not restore the base: the run stops (registration section 3)."""


# ---------------------------------------------------------------- the R-mean key


@torch.no_grad()
def keys_per_loop(model, tok, layer: int, prompts: list[str], subject: str) -> torch.Tensor:
    """Keys at the subject's last token, one per loop: shape (prompts, loops, width)."""
    out = []
    for p in prompts:
        pos = we.subject_pos(tok, p, subject)
        got: list[torch.Tensor] = []
        h = we.mlp_out(model, layer).register_forward_pre_hook(
            lambda m, i, got=got, pos=pos: got.append(i[0][0, pos].clone())
        )
        try:
            model(torch.tensor([we.ids_of(tok, p)]))
        finally:
            h.remove()
        out.append(torch.stack(got))
    return torch.stack(out)


def u_for(ed: we.Editor, layer: int, k: torch.Tensor) -> torch.Tensor:
    """The frozen editor's rank-one direction for key ``k``: C^-1 k / (k^T C^-1 k)."""
    ck = ed.cinv(layer) @ k
    return ck / (ck @ k)


# ---------------------------------------------------------------- measuring at every loop count


def at_counts(model, fn, counts=None) -> dict[str, Any]:
    out = {}
    try:
        for t in counts or COUNTS:
            ouro.set_loops(model, t)
            out[str(t)] = fn(t)
    finally:
        ouro.set_loops(model, TRAINED)
    return out


def measure(model, probes, f: dict, side: bool, prefix: str = "") -> dict[str, Any]:
    def one(t):
        r = probes[t].fact(f, prefix=prefix)
        if side:  # the frozen probe divides by the world facts known at this count; none known: null, with why
            r["side"] = probes[t].side() if probes[t].world else None
            if r["side"] is None:
                r["side_status"] = "no world fact known at this loop count; side effects not measured"
        return r

    return at_counts(model, one)


FACTS_JSON = ROOT / "benchmarks/open_models/personalization/2026-12-17-campaign3/data/facts.json"


def l1_data() -> dict:
    """As Campaign III's edit study (WS4): facts.json's facts and neighbours, facts.py's world facts and prefixes."""
    import hashlib

    from facts import PREFIXES, WORLD

    j = json.loads(FACTS_JSON.read_text())
    d = {
        "calibration": j["calibration"],
        "test": j["test"],
        "neighbours": j["neighbours"],
        "world": [{"prompt": p, "target": t} for p, t in WORLD],
        "prefixes": PREFIXES,
    }
    d["sha256"] = hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()
    return d


class Run:
    def __init__(self, threads: int) -> None:
        torch.manual_seed(0)
        torch.set_num_threads(threads)
        self.t0 = time.time()
        self.model, self.tok = ouro.load(loops=TRAINED)
        for p in self.model.parameters():
            p.requires_grad_(False)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.data = l1_data()
        self.base = {li: tensor_digest(we.mlp_out(self.model, li).weight) for li in LAYER_GRID}
        self.seconds: dict[str, float] = {"load": time.time() - self.t0}

    def prepare(self) -> dict[str, Any]:
        t = time.time()
        self.cov = we.second_moments(self.model, self.tok, LAYER_GRID, we.COV_TOKENS)
        self.seconds["covariance"] = time.time() - t
        self.ed = we.Editor(self.model, self.tok, self.data["prefixes"], self.cov)
        t = time.time()
        self.probes = {}
        for c in COUNTS:
            ouro.set_loops(self.model, c)
            self.probes[c] = we.Probe(self.model, self.tok, self.data, PPL_TOKENS)
        ouro.set_loops(self.model, TRAINED)
        self.seconds["references"] = time.time() - t
        kept4 = len(self.probes[TRAINED].world)
        return {
            str(c): {
                "ppl": self.probes[c].ref_ppl,
                "world_kept": len(self.probes[c].world),
                "world_total": len(self.data["world"]),
                "usable": len(self.probes[c].world) >= 0.5 * kept4,
            }
            for c in COUNTS
        }

    def revert(self) -> None:
        ok = self.ed.revert_all()
        now = {li: tensor_digest(we.mlp_out(self.model, li).weight) for li in LAYER_GRID}
        if not ok or now != self.base:
            raise HarnessFailure(f"revert did not restore the base: {now} != {self.base}")

    def edit_once(self, layer: int, f: dict) -> dict[str, Any]:
        """Compute v once at the trained count; measure R, R-mean and C at every count."""
        assert self.model.model.total_ut_steps == TRAINED
        t = time.time()
        d = self.ed.compute(layer, f, f["target"])
        secs = {"compute": time.time() - t}
        keys = keys_per_loop(self.model, self.tok, layer, self.ed.contexts(f), f["subject"])
        if keys.shape[1] != TRAINED:
            raise HarnessFailure(f"expected {TRAINED} keys per prompt, got {keys.shape[1]}")
        k_last, k_mean = keys[:, -1].mean(0), keys.mean(1).mean(0)
        u_mean = u_for(self.ed, layer, k_mean)
        cos = torch.nn.functional.cosine_similarity
        rec = {
            "layer": layer,
            "subject": f["subject"],
            "final_nll": d["final_nll"],
            "delta_norm": d["delta_norm"],
            "orig_norm": d["orig_norm"],
            "u_matches_last_loop_key": float(d["u"] @ k_last),  # 1 if the frozen key is the last loop's
            "u_dot_key_per_loop": [float(d["u"] @ keys[:, t].mean(0)) for t in range(TRAINED)],
            "u_mean_dot_key_per_loop": [float(u_mean @ keys[:, t].mean(0)) for t in range(TRAINED)],
            "key_cos_to_last_loop": [float(cos(keys[:, t].mean(0), k_last, dim=0)) for t in range(TRAINED)],
            "u_cos_R_vs_Rmean": float(cos(d["u"], u_mean, dim=0)),
        }
        return {"d": d, "u_mean": u_mean, "record": rec, "seconds": secs}

    def arms(self, e: dict, f: dict, side: bool) -> dict[str, Any]:
        out, secs = {}, e["seconds"]
        for name, u in (("R", e["d"]["u"]), ("R-mean", e["u_mean"])):
            t = time.time()
            self.ed.apply(dict(e["d"], u=u))
            try:
                out[name] = measure(self.model, self.probes, f, side)
            finally:
                self.revert()
            secs[name] = time.time() - t
        t = time.time()
        out["C"] = measure(self.model, self.probes, f, False, prefix=f["statement"] + " ")
        secs["C"] = time.time() - t
        return out

    def choose_layer(self, log: dict) -> int:
        sel = {}
        for li in LAYER_GRID:
            rows = []
            for f in self.data["calibration"][:N_CALIB]:
                d = self.ed.compute(li, f, f["target"])
                self.ed.apply(d)
                try:
                    r = self.probes[TRAINED].fact(f)
                finally:
                    self.revert()
                rows.append({"subject": f["subject"], "efficacy": r["efficacy"], "paraphrase": r["paraphrase"]})
            eff = sum(r["efficacy"] for r in rows) / len(rows)
            par = sum(sum(r["paraphrase"]) / len(r["paraphrase"]) for r in rows) / len(rows)
            sel[str(li)] = {"facts": rows, "efficacy": eff, "paraphrase": par, "score": (eff + par) / 2}
            print("layer", li, sel[str(li)]["score"], flush=True)
        log["layer_selection"] = sel
        return max(LAYER_GRID, key=lambda li: (sel[str(li)]["score"], -li))


# ---------------------------------------------------------------- the two modes


def timing(a) -> None:
    """One calibration fact, end to end, on the first layer of the grid; projects the run (registration s. 5)."""
    r = Run(a.threads)
    log: dict[str, Any] = {"mode": "timing", "registration": "experiments/looped/L1_REGISTRATION.md"}
    log["reference"] = r.prepare()
    f = r.data["calibration"][0]
    t = time.time()
    e = r.edit_once(LAYER_GRID[0], f)
    out = r.arms(e, f, side=True)
    per_fact_side = time.time() - t
    sec = r.seconds | e["seconds"]
    t = time.time()  # what one calibration edit costs besides its compute: one probe at the trained count
    r.ed.apply(e["d"])
    try:
        r.probes[TRAINED].fact(f)
    finally:
        r.revert()
    calib_probe = time.time() - t
    t = time.time()  # one arm without side effects, at every count
    r.ed.apply(e["d"])
    try:
        measure(r.model, r.probes, f, False)
    finally:
        r.revert()
    one_arm_noside = time.time() - t
    per_fact_noside = sec["compute"] + 2 * one_arm_noside + sec["C"]
    fixed = sec["load"] + sec["covariance"] + sec["references"]
    calib = N_CALIB * len(LAYER_GRID) * (sec["compute"] + calib_probe)
    limit = LIMIT_H * 3600

    def total(n, s):
        return fixed + calib + s * per_fact_side + (n - s) * per_fact_noside

    n, s = N_TEST, N_SIDE
    while total(n, s) > limit and n > MIN_FACTS:
        n -= 1
    while total(n, s) > limit and s > MIN_SIDE:
        s -= 1
    log |= {
        "fact": f["subject"],
        "seconds": sec,
        "per_fact_with_side": per_fact_side,
        "one_arm_without_side": one_arm_noside,
        "calibration_probe": calib_probe,
        "per_fact_without_side": per_fact_noside,
        "projection_seconds": {"registered_20_8": total(N_TEST, N_SIDE), "chosen": total(n, s)},
        "limit_seconds": limit,
        "chosen": {"facts": n, "side": s},
        "fits": total(n, s) <= limit,
        "trial_output": out,
        "trial_record": e["record"],
    }
    write(a.out, log)
    print(json.dumps({k: log[k] for k in ("seconds", "projection_seconds", "chosen", "fits")}, indent=1))


def run(a) -> None:
    ck = a.out.with_suffix(".checkpoint.json")
    log: dict[str, Any] = json.loads(ck.read_text()) if ck.exists() else {}
    r = Run(a.threads)
    started = time.time() - log.get("seconds_before_resume", 0.0)
    ref = r.prepare()
    if log:
        if log["reference"] != ref:
            raise HarnessFailure("references differ from the checkpoint's; not resuming")
        log.setdefault("resumes", []).append(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    else:
        log = {
            "mode": "run",
            "registration": "experiments/looped/L1_REGISTRATION.md",
            "model": {"repo": ouro.REPO, "revision": ouro.REVISION, "digests": ouro.DIGESTS},
            "settings": {"counts": COUNTS, "facts": a.facts, "side": a.side, "layer_grid": LAYER_GRID,
                         "ppl_tokens": PPL_TOKENS, "limit_h": LIMIT_H},
            "data_sha256": r.data["sha256"],
            "reference": ref,
            "seconds_prepare": dict(r.seconds),
            "facts": [],
        }  # fmt: skip
        test = r.data["test"][: a.facts]
        log["unedited"] = {fct["subject"]: at_counts(r.model, lambda c, fct=fct: r.probes[c].fact(fct)) for fct in test}
        log["known_at_trained"] = [s for s, u in log["unedited"].items() if u[str(TRAINED)]["efficacy"]]
        log["layer"] = r.choose_layer(log)
        save(ck, log, started)
    test = [f for f in r.data["test"][: a.facts] if f["subject"] not in log["known_at_trained"]]
    if len(test) < MIN_FACTS:
        log["status"] = f"void: {len(test)} unknown test facts, fewer than {MIN_FACTS}"
        write(a.out, log)
        return
    done = {x["subject"] for x in log["facts"]}
    for i, f in enumerate(r.data["test"][: a.facts]):
        if f["subject"] in done or f["subject"] in log["known_at_trained"]:
            continue
        if time.time() - started > LIMIT_H * 3600:
            log["status"] = "stopped: time limit reached"
            break
        e = r.edit_once(log["layer"], f)
        arms = r.arms(e, f, side=i < a.side)
        log["facts"].append(e["record"] | {"index": i, "side": i < a.side, "arms": arms, "seconds": e["seconds"]})
        save(ck, log, started)
        print(i, f["subject"], {k: v[str(TRAINED)]["efficacy"] for k, v in arms.items()}, flush=True)
    log.setdefault("status", "done")
    log["seconds_total"] = time.time() - started
    write(a.out, log)
    if a.out.exists() and json.loads(a.out.read_text())["facts"] == log["facts"]:
        ck.unlink()


def save(ck: Path, log: dict, started: float) -> None:
    log["seconds_before_resume"] = time.time() - started
    write(ck, log)


def write(path: Path, log: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(strict_json(we.json_safe(log), indent=1) + "\n")
    tmp.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["timing", "run"])
    ap.add_argument("out", type=Path)
    ap.add_argument("--facts", type=int, default=N_TEST)
    ap.add_argument("--side", type=int, default=N_SIDE)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    if a.mode == "run" and (a.facts < MIN_FACTS or a.side < MIN_SIDE or a.facts > N_TEST or a.side > a.facts):
        raise SystemExit("facts and side must be within the registered bounds")
    (timing if a.mode == "timing" else run)(a)


if __name__ == "__main__":
    main()
