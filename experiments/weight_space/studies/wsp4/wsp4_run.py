"""WSP-4: run the arms. Every result file holds what the model put first, not whether it is right.

python wsp4_run.py circuit FACTS CONSTANTS OUT [--model small] [--threads 4]
python wsp4_run.py prompts FACTS OUT [--model small]
python wsp4_run.py editors FACTS OUT --set A [--threads 2]      the older methods: hours"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[2] / "personalization"
sys.path[:0] = [str(HERE), str(OLD), str(OLD / "campaign3")]

import torch  # noqa: E402
from wsp4_circuit import PREFIXES, Circuit, wordings  # noqa: E402
from wsp4_model import (  # noqa: E402
    Item,
    continued,
    digest,
    first_choices,
    ids,
    load,
    perplexity,
    text_statistics,
    wikitext,
)

Row = dict[str, Any]
TEXT, PPL = 262_144, 8192


def right(said: dict[str, list[int]], x: Item) -> bool:
    return said[x.key] == x.pieces


def fact_items(tok: Any, data: Row, facts: list[Row], front: Any = None) -> list[Item]:
    """The questions about these facts with the pieces of the answers. `front(fact, prompt)`: text before the prompt."""
    out = []
    for f in facts:
        k = data["kinds"][f["kind"]]
        asks = [(f"main/{f['id']}", k["main"].format(s=f["subject"]), f["answer"])]
        for part in ("construct", "test"):
            asks += [(f"{part}/{f['id']}/{i}", w.format(s=f["subject"]), f["answer"]) for i, w in enumerate(k[part])]
        if f["use"]:
            asks.append((f"use/{f['id']}", f["use"]["question"], f["use"]["answer"]))
        out += [Item(key, (front(f, p) if front else "") + p, ids(tok, " " + a)) for key, p, a in asks]
    return out


def side_prompts(data: Row) -> dict[str, str]:
    out = {
        f"others/{i:02d}/{name}/{j}": w.format(s=s)
        for i, s in enumerate(data["others"])
        for name, k in data["kinds"].items()
        for j, w in enumerate([k["main"], *k["test"]])
    }
    return out | {f"statements/{i:02d}": p for i, p in enumerate(data["statements"])}


def base_items(model: Any, tok: Any, data: Row) -> list[Item]:
    """Questions that no edit is about, with the unedited model's own next pieces."""
    return continued(model, tok, side_prompts(data))


class Bench:
    """One model and one set of facts; writes one file for each arm, set and number of facts."""

    def __init__(self, data: Row, out: Path, which: str):
        self.data, self.out, self.which = data, out, which
        self.model, self.tok = load(which)
        out.mkdir(parents=True, exist_ok=True)
        self.base = digest(self.model)
        self.side = base_items(self.model, self.tok, data)
        self.text = wikitext(self.tok, "test", PPL)
        self.start = time.time()

    def facts(self, s: str) -> list[Row]:
        return [f for f in self.data["facts"] if f["set"] in s]

    def note(self, arm: str, s: str, facts: list[Row], side: bool = True, ppl: bool = False, **more: Any) -> None:
        front = more.pop("front", None)
        items = fact_items(self.tok, self.data, facts, front)
        rest = [Item(x.key, (front(None, x.prompt) if front else "") + x.prompt, x.pieces) for x in self.side if side]
        t = time.time()
        said = first_choices(self.model, self.tok, [*items, *rest])
        record = {
            "schema": "wsp4-raw/v1", "model": self.which, "arm": arm, "set": s, "facts": [f["id"] for f in facts],
            "wanted": {x.key: x.pieces for x in items}, "base": {x.key: x.pieces for x in rest}, "said": said,
            "perplexity": perplexity(self.model, self.text) if ppl else None,
            "seconds_asking": round(time.time() - t, 1),
            "weights_before": self.base, "weights_now": digest(self.model),
        }  # fmt: skip
        name = f"{self.which}-{arm}-{s}-{len(facts)}" + (f"-{facts[0]['id']}" if len(facts) == 1 else "")
        (self.out / f"{name}.json").write_text(json.dumps(record | more, indent=None, allow_nan=False) + "\n")
        print(f"{time.time() - self.start:7.0f} s  {name}", flush=True)

    def done(self, name: str) -> bool:
        return (self.out / f"{self.which}-{name}.json").exists()


@torch.no_grad()
def really_said(model: Any, tok: Any, items: list[Item]) -> dict[str, str]:
    """The ordinary way to let a model write, without a penalty for repeating: to compare with the first choices."""
    out = {}
    for x in items:
        row = torch.tensor([ids(tok, x.prompt)])
        got = model.generate(
            row, attention_mask=torch.ones_like(row), max_new_tokens=len(x.pieces), do_sample=False,
            repetition_penalty=1.0, pad_token_id=tok.eos_token_id,
        )  # fmt: skip
        out[x.key] = tok.decode(got[0, row.shape[1] :])
    return out


def circuit(b: Bench, constants: Row) -> None:
    c = Circuit(b.model, b.tok, b.data, text_statistics(b.which, TEXT, b.out / "cache"))
    seen = c.look(b.data["facts"])
    b.note("none", "AB", b.facts("AB"), ppl=True)

    def arm(name: str, s: str, facts: list[Row], how: str = "real", **kw: Any) -> None:
        t = time.time()
        units = c.neurons(facts, constants["chosen"], seen, how)
        c.write(units)
        took = time.time() - t
        if len(facts) == 25 and how == "real":
            tests = [x for x in fact_items(b.tok, b.data, facts) if x.key.startswith("test")]
            kw["written"] = really_said(b.model, b.tok, tests)
            kw["wanted_text"] = {x.key: b.tok.decode(x.pieces) for x in tests}
        more = {
            "neurons": [u.index for u in units],
            "changed": c.changed(),
            "seconds_solving": took,
            "general": len(c.general),
        }
        b.note(name, s, facts, **kw, **more)
        c.undo()

    for s in ("A", "B"):
        facts = b.facts(s)
        arm("circuit", s, facts, ppl=True)
        arm("swap", s, facts, "swap")
        arm("random", s, facts, "random")
        arm("circuit", s, facts[:10])
    arm("circuit", "AB", b.facts("AB"), ppl=True)
    for f in b.data["facts"]:
        arm("circuit", f["set"], [f], side=False)
    assert digest(b.model) == b.base, "the base was not restored"
    b.note("restored", "AB", b.facts("AB"))


# ---------------------------------------------------------------- the fact in front of the question


def words(t: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", t.lower())


def best_matching(statements: list[str], question: str, n: int = 3) -> list[str]:
    """BM25 with the usual constants."""
    bags = [Counter(words(s)) for s in statements]
    mean = sum(sum(b.values()) for b in bags) / len(bags)
    score = []
    for i, b in enumerate(bags):
        total = 0.0
        for w in words(question):
            if b[w]:
                df = sum(1 for o in bags if o[w])
                idf = math.log(1 + (len(bags) - df + 0.5) / (df + 0.5))
                total += idf * b[w] * 2.5 / (b[w] + 1.5 * (0.25 + 0.75 * sum(b.values()) / mean))
        score.append((-total, i))
    return [statements[i] for _, i in sorted(score)[:n]]


def statement(data: Row, f: Row) -> str:
    return f"{data['kinds'][f['kind']]['main'].format(s=f['subject'])} {f['answer']}."


def prompts(b: Bench) -> None:
    for s in ("A", "B"):
        facts = b.facts(s)
        known = [statement(b.data, f) for f in facts]

        def found(_f: Row | None, p: str, known: list[str] = known) -> str:
            return "".join(f"Fact: {x}\n" for x in best_matching(known, p))

        def given(f: Row, _p: str) -> str:
            return f"Fact: {statement(b.data, f)}\n"

        b.note("retrieval", s, facts, front=found)
        b.note("oracle", s, facts, side=False, front=given)


# ---------------------------------------------------------------- the older editors


def editors(b: Bench, s: str) -> None:
    """ROME (layer 3) and MEMIT (layers 3 to 5) of Campaign III, unchanged, with this study's construction wordings."""
    import surgery3 as old
    import weight_edit as we

    facts = b.facts(s)

    def dress(f: Row) -> Row:
        k = b.data["kinds"][f["kind"]]
        main = k["main"].format(s=f["subject"])
        new = {"edit": main, "probe": f"{f['subject']} is a", "relation": f["kind"], "target": f["answer"]}
        return f | new | {"built": wordings(k, f["subject"])}

    class Rome(old.Rome):
        def contexts(self, f: Row) -> list[str]:
            return f["built"]

    class Memit(old.Memit):
        def contexts(self, f: Row) -> list[str]:
            return f["built"]

    assert len(PREFIXES) == 6
    cache = b.out / "cache"
    cache.mkdir(exist_ok=True)
    kept = cache / "cov.pt"
    if not kept.exists():
        torch.save(we.second_moments(b.model, b.tok, [3, 4, 5], we.COV_TOKENS), cache / f"cov-{s}.tmp")
        (cache / f"cov-{s}.tmp").rename(kept)
    cov = torch.load(kept)
    Rome.cache_dir = cache
    dressed = [dress(f) for f in facts]
    for f, x in zip(facts, dressed):
        if not b.done(f"rome-{s}-1-{f['id']}"):
            rome = Rome(b.model, b.tok, cov)
            t = time.time()
            rome.apply(rome.compute(3, x, x["target"]))
            took = time.time() - t
            b.note("rome", s, [f], side=False, seconds_solving=took)
            assert rome.revert_all()
    if not b.done(f"rome-{s}-25"):
        rome = Rome(b.model, b.tok, cov)
        t = time.time()
        for x in dressed:
            rome.apply(rome.compute(3, x, x["target"]))
        b.note("rome", s, facts, ppl=True, seconds_solving=time.time() - t)
        assert rome.revert_all()
    if not b.done(f"memit-{s}-25"):
        rome = Rome(b.model, b.tok, cov)
        t = time.time()
        deltas = [rome.compute(5, x, x["target"])["v"] for x in dressed]
        memit = Memit(b.model, b.tok, cov, [3, 4, 5])
        memit.edit(dressed, deltas)
        b.note("memit", s, facts, ppl=True, seconds_solving=time.time() - t)
        assert memit.revert()
    assert digest(b.model) == b.base, "the base was not restored"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["circuit", "prompts", "editors"])
    ap.add_argument("facts", type=Path)
    ap.add_argument("rest", type=Path, nargs="+", help="[CONSTANTS] OUT")
    ap.add_argument("--model", default="small")
    ap.add_argument("--set", default="A")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    b = Bench(json.loads(a.facts.read_text()), a.rest[-1], a.model)
    if a.what == "circuit":
        circuit(b, json.loads(a.rest[0].read_text()))
    elif a.what == "prompts":
        prompts(b)
    else:
        editors(b, a.set)


if __name__ == "__main__":
    main()
