"""Campaign IV WS3k ask-back rule S2 and its ablations (amendment A20). No model here.

S2: drop negated spans; find the family by whole word (or one edit if there is none); find the
noun by WS3h's trigram Dice; ask unless exactly one family and one noun are found.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ws3h"))
import gates  # noqa: E402

rg, dice = gates.rg, gates.dice
TAU_N = 0.40  # fixed in A20
TAU_S = (0.40, 0.40)  # WS3h's thresholds for S, unchanged
# Matched on folded text (marks removed, casefolded), so "όχι" is "οχι".
CUE = re.compile(r"\b(?:not|instead of|rather than|οχι|αντι για)\b[^.,;:!?()\[\]{}\n]*")


def edits(a: str, b: str) -> int:
    """Damerau-Levenshtein distance with adjacent swaps; anything over 1 may be reported as 2."""
    if abs(len(a) - len(b)) > 1:
        return 2
    d = [[i + j if 0 in (i, j) else 0 for j in range(len(b) + 1)] for i in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return min(d[-1][-1], 2)


def slots(sl: gates.Slots, biz: str, email: str, negation: bool = True, old_family: bool = False) -> tuple[set, dict]:
    """(families found, similarity of each noun)."""
    text = rg.fold(email)
    if negation:
        text = CUE.sub(" ", text)
    words = re.findall(r"\w+", text)
    fams = {f: sl.fg[f][0] for f in sl.fams[biz]}
    if old_family:
        hit = {f: [w for w in words if family_sim(sl, f, w) >= TAU_S[0]] for f in fams}
    else:
        hit = {f: [w for w in words if w.startswith(name)] for f, name in fams.items()}
        if not any(hit.values()):
            hit = {f: [w for w in words if edits(name, w) <= 1] for f, name in fams.items()}
    used = {w for ws in hit.values() for w in ws}
    grams = [set(rg.uni_trigrams(w)) for w in words if w not in used]
    wins = [set().union(*grams[i : i + n]) for n in range(1, 5) for i in range(len(grams) - n + 1)]
    noun = {n: max((dice(g, w) for g in sl.ng[n] for w in wins), default=0.0) for n in sl.nouns[biz]}
    return {f for f, ws in hit.items() if ws}, noun


def family_sim(sl: gates.Slots, fam: str, word: str) -> float:
    """WS3h's family similarity for one word."""
    name, g = sl.fg[fam]
    return 1.0 if word.startswith(name) and len(word) > len(name) else dice(g, set(rg.uni_trigrams(word)))


def asks(s: tuple[set, dict], tau: float = TAU_N) -> bool:
    n = sorted(s[1].values(), reverse=True)
    return len(s[0]) != 1 or n[0] < tau or n[0] == n[1]


def lookup(sl: gates.Slots, biz: str, s: tuple[set, dict]) -> str | None:
    """K: the catalog code of the one family and noun found, or None when S2 asks."""
    if asks(s):
        return None
    fam, noun = next(iter(s[0])), max(s[1], key=s[1].get)
    return next((c["sku"] for f, n, c in sl.products[biz] if f == fam and n == noun), None)


def candidates(sl: gates.Slots, biz: str, s: tuple[set, dict], tau: float = TAU_N) -> list[dict]:
    fs = s[0] or set(sl.fams[biz])
    ns = {n for n, v in s[1].items() if v >= tau} or set(sl.nouns[biz])
    return [c for f, n, c in sl.products[biz] if f in fs and n in ns]
