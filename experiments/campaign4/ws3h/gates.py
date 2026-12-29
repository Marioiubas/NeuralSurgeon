"""Campaign IV WS3h ask-back gates and the clarifying question (amendment A16). No model here.

M  relative margin of the TA scores           S  product slots (family, noun) read from the e-mail
V  emitted code not in the shop's catalog     L  lowest token probability inside the emitted code
C  S or L or V                                (L's probabilities are computed by eff_h.py)
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ws3g"))
import retrieval_g as rg  # noqa: E402

GRID_M = [round(i * 0.005, 3) for i in range(81)]
GRID_S = [round(0.30 + i * 0.05, 2) for i in range(13)]
GRID_L = [round(i * 0.01, 2) for i in range(101)]
NULLISH = {"", "unclear", "unknown", "n/a", "null", "none"}
MAX_LISTED = 6


def emitted_code(output: str, key: str) -> str | None:
    """The product code an output commits to, or None if the output amounts to asking."""
    if not output:
        return None
    try:
        v = json.loads(output).get(key)
    except (json.JSONDecodeError, AttributeError):
        return None
    if v is None or (isinstance(v, str) and v.strip().lower() in NULLISH):
        return None
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


# ------------------------------------------------------------------ margin


class ScoredTA:
    """WS3g's TA index, also returning scores. Its ranking is asserted equal to GramBM25.rank."""

    def __init__(self, d: dict):
        al = rg.aliases()
        self.ix = {}
        for b, cat in d["catalogs"].items():
            docs = []
            for c in cat:
                a = al[rg.noun_of(c["product"])]
                docs.append(f"{c['product']}: {c['sku']} " + " ".join(a["en"] + a["el"]))
            self.ix[b] = rg.GramBM25(docs, rg.uni_trigrams)

    def scores(self, biz: str, q: str) -> list[float]:
        m = self.ix[biz]
        qs, out = m.grams(q), []
        for i, t in enumerate(m.tf):
            s = 0.0
            for g in qs:
                if g in t:
                    s += m.idf[g] * t[g] * (m.k1 + 1) / (t[g] + m.k1 * (1 - m.b + m.b * m.len[i] / m.avg))
            out.append(s)
        assert sorted(range(len(out)), key=lambda i: -out[i]) == m.rank(q)
        return out

    def margin(self, biz: str, q: str) -> float:
        a, b = sorted(self.scores(biz, q), reverse=True)[:2]
        return (a - b) / a if a > 0 else 0.0


# ------------------------------------------------------------------ slots


def dice(a: set, b: set) -> float:
    return 2 * len(a & b) / (len(a) + len(b)) if a and b else 0.0


class Slots:
    def __init__(self, d: dict):
        al = rg.aliases()
        self.products = {
            b: [(c["product"].split(" ", 1)[0], rg.noun_of(c["product"]), c) for c in cat]
            for b, cat in d["catalogs"].items()
        }
        self.fams = {b: sorted({f for f, _, _ in p}) for b, p in self.products.items()}
        self.nouns = {b: sorted({n for _, n, _ in p}) for b, p in self.products.items()}
        self.fg = {f: (rg.fold(f), set(rg.uni_trigrams(f))) for fs in self.fams.values() for f in fs}
        self.ng = {
            n: [set(rg.uni_trigrams(t)) for t in [n, *al[n]["en"], *al[n]["el"]]]
            for ns in self.nouns.values()
            for n in ns
        }

    def sims(self, biz: str, email: str) -> tuple[dict, dict]:
        words = re.findall(r"\w+", rg.fold(email))
        wg = [set(rg.uni_trigrams(w)) for w in words]
        fam = {}
        for f in self.fams[biz]:
            name, g = self.fg[f]
            fam[f] = max(
                1.0 if w.startswith(name) and len(w) > len(name) else dice(g, x) for w, x in zip(words, wg, strict=True)
            )
        wins = [set().union(*wg[i : i + n]) for n in range(1, 5) for i in range(len(wg) - n + 1)]
        noun = {n: max(dice(g, w) for g in self.ng[n] for w in wins) for n in self.nouns[biz]}
        return fam, noun

    @staticmethod
    def asks(sims: tuple[dict, dict], tf: float, tn: float) -> bool:
        f = sorted(sims[0].values(), reverse=True)
        n = sorted(sims[1].values(), reverse=True)
        return f[0] < tf or f[1] >= tf or n[0] < tn or n[0] == n[1]

    def candidates(self, biz: str, sims: tuple[dict, dict], tf: float, tn: float) -> list[dict]:
        fs = {f for f, s in sims[0].items() if s >= tf} or set(sims[0])
        ns = {n for n, s in sims[1].items() if s >= tn} or set(sims[1])
        return [c for f, n, c in self.products[biz] if f in fs and n in ns]


def question(lex: dict, email: str, cands: list[dict]) -> str:
    """Deterministic clarifying question, in Greek if the e-mail contains Greek letters."""
    lang = "el" if re.search(r"[\u0370-\u03ff\u1f00-\u1fff]", email) else "en"
    if 1 <= len(cands) <= MAX_LISTED:
        return lex["question"][lang].format(options=", ".join(c["product"] for c in cands))
    return lex["question_open"][lang]


# ------------------------------------------------------------------ calibration


def choose(options: list[tuple], clear: list[int], unclear: list[int], ask, cap: float) -> dict:
    """Most unclear items asked subject to the cap on clear items; ties: fewer clear, then lower threshold."""
    best = None
    for o in options:
        c, u = sum(ask(i, o) for i in clear), sum(ask(i, o) for i in unclear)
        if c > cap * len(clear):
            continue
        key = (-u, c, o)
        if best is None or key < best[0]:
            best = (
                key,
                {
                    "threshold": list(o),
                    "asked_clear": c,
                    "n_clear": len(clear),
                    "asked_unclear": u,
                    "n_unclear": len(unclear),
                },
            )
    if best is None:
        raise SystemExit("no threshold satisfies the cap")
    return best[1]
