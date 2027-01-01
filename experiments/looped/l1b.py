"""L1b: L1 again with one-at-a-time generation, on test facts 21-40 (registration L1B_REGISTRATION.md)

Runs in the transformers 4.57.6 environment (see ouro/NOTICE.md):

    .venv-ouro/bin/python experiments/looped/l1b.py timing benchmarks/looped/l1b/timing.json
    .venv-ouro/bin/python experiments/looped/l1b.py run benchmarks/looped/l1b/run.json --facts 20 --side 8

Everything is L1's (experiments/looped/l1.py, frozen, imported unchanged) except three things:

- generation: the frozen probe's ``weight_edit.greedy`` is called with a batch of one, so nothing is padded (in the
  vendored Ouro code a padded batch generated with the cache is wrong at 2 or more loops; see L1_RESULTS.md);
- data: test facts 21-40 of Campaign III's facts.json, in file order; side effects on the first 8 of them;
- a start-of-run check on the real model, before any edit: at every loop count, the harness's generation of the first
  8 world-fact prompts must equal a greedy loop without the cache, token for token, or the run stops as void.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import l1  # noqa: E402  (frozen; sets the editor's mlp_out for Ouro on import)
from l1 import TRAINED, at_counts, ouro, save, we, write  # noqa: E402

REGISTRATION = "experiments/looped/L1B_REGISTRATION.md"
FIRST, LAST = 20, 40  # test facts 21-40, as 0-based slice bounds
N_CHECK, CHECK_TOKENS = 8, 6

FROZEN_GREEDY = we.greedy
FROZEN_L1_DATA = l1.l1_data  # kept before timing() swaps l1.l1_data for l1b_data


def greedy_one_at_a_time(model, tok, prompts: list[str], max_new: int, batch: int = 1) -> list[str]:
    """The frozen ``weight_edit.greedy``, always with a batch of one (the ``batch`` argument is ignored)."""
    return FROZEN_GREEDY(model, tok, prompts, max_new, batch=1)


greedy_one_at_a_time.one_at_a_time = True  # type: ignore[attr-defined]


def install() -> None:
    """Make the frozen probe generate one prompt at a time (weight_edit.py itself is not modified)."""
    we.greedy = greedy_one_at_a_time


def l1b_data() -> dict:
    """L1's data with the test facts replaced by entries 21-40 of facts.json; everything else as L1."""
    import hashlib

    d = FROZEN_L1_DATA()
    d.pop("sha256")
    d["test"] = d["test"][FIRST:LAST]
    d["test_entries"] = [FIRST + 1, LAST]  # 1-based, inclusive
    d["sha256"] = hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()
    return d


# ---------------------------------------------------------------- the generation check


@torch.no_grad()
def nocache_ids(model, tok, prompt: str, n: int) -> list[int]:
    """Greedy decoding with a full forward pass per token and no cache; stops at the end-of-text token."""
    ids = torch.tensor([we.ids_of(tok, prompt)])
    out: list[int] = []
    for _ in range(n):
        nxt = int(model(ids, use_cache=False).logits[0, -1].argmax())
        if nxt == tok.eos_token_id:
            break
        out.append(nxt)
        ids = torch.cat([ids, torch.tensor([[nxt]])], 1)
    return out


@torch.no_grad()
def generation_check(model, tok, prompts: list[str], n: int, counts=None) -> dict[str, Any]:
    """At every count: the harness's generation (we.greedy) against greedy decoding without the cache."""
    rows: dict[str, Any] = {}
    ok = True
    for t in counts or l1.COUNTS:
        ouro.set_loops(model, t)
        got = we.greedy(model, tok, prompts, n)
        ref = [tok.decode(nocache_ids(model, tok, p, n), skip_special_tokens=True) for p in prompts]
        rows[str(t)] = [
            {"prompt": p, "harness": g, "nocache": r, "equal": g == r}
            for p, g, r in zip(prompts, got, ref, strict=True)
        ]
        ok = ok and all(x["equal"] for x in rows[str(t)])
    ouro.set_loops(model, TRAINED)
    return {"equal": ok, "tokens": n, "by_count": rows}


class Run(l1.Run):
    def __init__(self, threads: int) -> None:
        install()
        super().__init__(threads)
        self.data = l1b_data()


# ---------------------------------------------------------------- the two modes


def timing(a) -> None:
    """As L1's timing check, with L1b's generation and data; projects the run (registration section 2)."""
    install()
    orig = l1.l1_data
    l1.l1_data = l1b_data  # the timing fact is calibration fact 1, which L1b's data shares with L1's
    try:
        l1.timing(a)
    finally:
        l1.l1_data = orig
    log = json.loads(a.out.read_text())
    log["registration"] = REGISTRATION
    log["generation"] = "one prompt at a time"
    write(a.out, log)


def run(a) -> None:
    ck = a.out.with_suffix(".checkpoint.json")
    log: dict[str, Any] = json.loads(ck.read_text()) if ck.exists() else {}
    r = Run(a.threads)
    started = time.time() - log.get("seconds_before_resume", 0.0)
    ref = r.prepare()
    check = generation_check(r.model, r.tok, [w["prompt"] for w in r.data["world"][:N_CHECK]], CHECK_TOKENS)
    if log:
        if log["reference"] != ref:
            raise l1.HarnessFailure("references differ from the checkpoint's; not resuming")
        log.setdefault("resumes", []).append(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        log.setdefault("generation_check_on_resume", []).append(check)
    else:
        log = {
            "mode": "run",
            "registration": REGISTRATION,
            "model": {"repo": ouro.REPO, "revision": ouro.REVISION, "digests": ouro.DIGESTS},
            "settings": {"counts": l1.COUNTS, "facts": a.facts, "side": a.side, "layer_grid": l1.LAYER_GRID,
                         "ppl_tokens": l1.PPL_TOKENS, "limit_h": l1.LIMIT_H, "test_entries": r.data["test_entries"],
                         "generation": "one prompt at a time"},
            "data_sha256": r.data["sha256"],
            "reference": ref,
            "generation_check": check,
            "seconds_prepare": dict(r.seconds),
            "facts": [],
        }  # fmt: skip
    if not check["equal"]:
        log["status"] = "void: generation not verified (harness output differs from decoding without the cache)"
        write(a.out, log)
        print(log["status"], flush=True)
        return
    if "layer" not in log:
        test = r.data["test"][: a.facts]
        log["unedited"] = {fct["subject"]: at_counts(r.model, lambda c, fct=fct: r.probes[c].fact(fct)) for fct in test}
        log["known_at_trained"] = [s for s, u in log["unedited"].items() if u[str(TRAINED)]["efficacy"]]
        log["layer"] = r.choose_layer(log)
        save(ck, log, started)
    test = [f for f in r.data["test"][: a.facts] if f["subject"] not in log["known_at_trained"]]
    if len(test) < l1.MIN_FACTS:
        log["status"] = f"void: {len(test)} unknown test facts, fewer than {l1.MIN_FACTS}"
        write(a.out, log)
        return
    done = {x["subject"] for x in log["facts"]}
    for i, f in enumerate(r.data["test"][: a.facts]):
        if f["subject"] in done or f["subject"] in log["known_at_trained"]:
            continue
        if time.time() - started > l1.LIMIT_H * 3600:
            log["status"] = "stopped: time limit reached"
            break
        e = r.edit_once(log["layer"], f)
        arms = r.arms(e, f, side=i < a.side)
        log["facts"].append(
            e["record"]
            | {"index": i, "entry": FIRST + 1 + i, "side": i < a.side, "arms": arms, "seconds": e["seconds"]}
        )
        save(ck, log, started)
        print(i, f["subject"], {k: v[str(TRAINED)]["efficacy"] for k, v in arms.items()}, flush=True)
    log.setdefault("status", "done")
    log["seconds_total"] = time.time() - started
    write(a.out, log)
    if a.out.exists() and json.loads(a.out.read_text())["facts"] == log["facts"]:
        ck.unlink()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["timing", "run"])
    ap.add_argument("out", type=Path)
    ap.add_argument("--facts", type=int, default=l1.N_TEST)
    ap.add_argument("--side", type=int, default=l1.N_SIDE)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    if a.mode == "run" and (a.facts < l1.MIN_FACTS or a.side < l1.MIN_SIDE or a.facts > l1.N_TEST or a.side > a.facts):
        raise SystemExit("facts and side must be within the registered bounds")
    (timing if a.mode == "timing" else run)(a)


if __name__ == "__main__":
    main()
