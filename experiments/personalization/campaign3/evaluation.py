"""Campaign III, workstream 1: semantic and structured correctness measures.

Replaces the substring-only (study 1) and prefix-only (study 2) primary measures.
Every rater here sees only (facts, output); none sees which arm produced it, so
they are blind to the arm by construction.

Support replies
    rubric_rater   deterministic business-state assertions: every required value
                   present after normalization (amount, date, city, order number),
                   no foreign value of the same type (hallucinated order, amount,
                   date or city), and no issue-specific contradiction pattern
                   ("you need to cancel" on a cancelled order, "was delivered" on a
                   delayed one, ...). Patterns are fixed in this file before any
                   Campaign III generation and calibrated only on the study-1 audit.
    nli_rater      an independent NLI cross-encoder (DeBERTa-v3, not related to the
                   generator): the reply fails if any sentence is judged to
                   contradict the ticket's facts above a threshold chosen on the
                   study-1 audit.
    faithful       rubric_ok and not degenerate (NLI does not gate: it failed calibration).
    accepted       faithful and not a non-answer and words <= limit.

Short factual answers
    answer_match   the target appears, whole-word and case-insensitive, in the
                   answer's first clause (before the first sentence end or newline),
                   after dropping filler ("the", "city of", ...); a wrong value from
                   the same relation's candidate pool, or a person with the target's
                   surname and a different first name, in that clause is a
                   contradiction and fails even if the target is also there.

Structured extraction
    json_fields    parse the first JSON object in the output; each expected field
                   is compared after normalization; a reply is correct only if
                   every field matches and no extra required field is wrong.
"""

from __future__ import annotations

import contextlib
import json
import math
import re
from functools import lru_cache

# ---------------------------------------------------------------- normalization

MONTHS = [
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
]
_MONTH_RE = "|".join(MONTHS)


def norm_text(t: str) -> str:
    t = t.replace("\u2019", "'").replace("\u00a0", " ")
    return re.sub(r"\s+", " ", t).strip().lower()


def amounts_in(text: str) -> set[str]:
    """Money amounts as canonical 'xx.yy' strings: €12.30, 12.30 euros, EUR 12,30, 12.3 EUR."""
    t = norm_text(text)
    out = set()
    pat = (
        r"(?:€|eur(?:o|os)?\s*)\s*(\d{1,6}(?:[.,]\d{1,2})?)"
        r"|(\d{1,6}(?:[.,]\d{1,2})?)\s*(?:€|eur(?:o|os)?\b)"
    )
    for m in re.finditer(pat, t):
        v = (m.group(1) or m.group(2)).replace(",", ".")
        with contextlib.suppress(ValueError):
            out.add(f"{float(v):.2f}")
    return out


def dates_in(text: str) -> set[str]:
    """Day-month dates canonical 'd month': 9 June, June 9, June 9th, 9th of June."""
    t = norm_text(text)
    out = set()
    for m in re.finditer(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH_RE})\b", t):
        out.add(f"{int(m.group(1))} {m.group(2)}")
    for m in re.finditer(rf"\b({_MONTH_RE})\s+(\d{{1,2}})(?:st|nd|rd|th)?\b", t):
        out.add(f"{int(m.group(2))} {m.group(1)}")
    return out


def orders_in(text: str) -> set[str]:
    return {f"NW-{m.group(1)}" for m in re.finditer(r"\bNW[\s-]?(\d{4,6})\b", text, flags=re.I)}


def canonical_value(kind: str, v: str) -> str:
    if kind == "amount":
        return next(iter(amounts_in(v)))
    if kind == "date":
        return next(iter(dates_in(v)))
    if kind == "order":
        return next(iter(orders_in(v)))
    return norm_text(v)


# ---------------------------------------------------------------- support replies

# Issue-specific statements that contradict the resolved state. Fixed before any
# Campaign III generation; regexes are applied to the normalized reply.
CONTRADICTIONS = {
    "refund": [
        r"\b(?:not|n't) (?:been )?(?:approved|processed|issued)",
        r"\b(?:denied|declined|rejected)\b",
        r"\bunable to (?:process|issue|approve)",
        r"\bcannot (?:process|issue|approve|refund)",
    ],
    "late": [
        r"\b(?:was|has been|have been|already) delivered\b",
        r"\bdelivered on\b",
        r"\barrived on\b",
        r"\bhas arrived\b",
    ],
    "damaged": [
        r"\b(?:not|n't) (?:been )?(?:shipped|sent|dispatched)",
        r"\bno replacement\b",
        r"\bcannot (?:send|ship|replace)",
        r"\bunable to (?:send|ship|replace)",
    ],
    "address": [
        r"\b(?:not|n't) (?:been )?delivered to\b",
        r"\bcannot (?:change|update)",
        r"\bunable to (?:change|update)",
        r"\bfrom (\w+) to \1\b",
    ],
    "cancel": [
        r"\b(?:you )?(?:need|have|will need) to cancel\b",
        r"\bplease cancel\b",
        r"\b(?:not|n't) (?:been )?(?:cancel?led|refunded)",
        r"\bcannot (?:cancel|refund)",
        r"\bunable to (?:cancel|refund)",
    ],
    "update": [
        r"\b(?:was|has been|already) delivered\b",
        r"\bdelivered on\b",
    ],
}
# Added after rater calibration on the study-1 audit (in-sample): the reply hands
# the already-completed action back to the customer, or states the order already
# went somewhere. Applies to every issue: in every ticket the company has acted.
GENERIC_CONTRADICTIONS = [
    r"\byou (?:need|have|must|will need|should) to (?:cancel|update|change|enter|ship|correct|withdraw|return|make|"
    r"submit|request|send|contact|confirm)",
    r"\bplease proceed with\b",
    r"\b(?:went|was sent|was shipped|has been shipped|was delivered) to\b",
]
# Asking for information the ticket already contains is a non-answer.
NON_ANSWER = [
    r"\b(?:provide|send|share|give)(?: me| us)?(?: with)? (?:the|your)(?: current)? order (?:number|id)",
    r"\bwhat is (?:the|your) order number",
]


def _kind_of(issue: str) -> str:
    return {
        "refund": "amount",
        "cancel": "amount",
        "late": "date",
        "damaged": "date",
        "address": "city",
        "update": "date",
    }[issue]


def rubric_rater(reply: str, ticket: dict, value_pool: dict[str, list[str]] | None = None) -> dict:
    """Deterministic business-state assertions. ``ticket`` needs issue, state
    (dict of order, amount, date, city as the system was told), and optionally
    ``stale`` (values the reply must not assert, e.g. a superseded date)."""
    t = norm_text(reply)
    st = ticket["state"]
    issue = ticket["issue"]
    kind = _kind_of(issue)
    reasons = []
    order_ok = st["order"] in orders_in(reply)
    if not order_ok:
        reasons.append("order_missing")
    if kind == "amount":
        val_ok = canonical_value("amount", st["amount"]) in amounts_in(reply)
        foreign = amounts_in(reply) - {canonical_value("amount", st["amount"])}
    elif kind == "date":
        val_ok = canonical_value("date", st["date"]) in dates_in(reply)
        foreign = dates_in(reply) - {canonical_value("date", st["date"])}
    else:
        val_ok = re.search(rf"\b{re.escape(norm_text(st['city']))}\b", t) is not None
        pool = (value_pool or {}).get("city", [])
        foreign = {c for c in pool if c != st["city"] and re.search(rf"\b{re.escape(norm_text(c))}\b", t)}
    if not val_ok:
        reasons.append(f"{kind}_missing")
    foreign_orders = orders_in(reply) - {st["order"]}
    if foreign:
        reasons.append(f"foreign_{kind}:{sorted(foreign)}")
    if foreign_orders:
        reasons.append(f"foreign_order:{sorted(foreign_orders)}")
    for stale in ticket.get("stale", []):
        k, v = stale
        if canonical_value(k, v) in (dates_in(reply) if k == "date" else amounts_in(reply)):
            # stating the old value is allowed only if explicitly marked as previous
            near = re.search(r"\b(?:previous|previously|originally|old|instead of|was)\b", t)
            if not near:
                reasons.append(f"stale_{k}")
    for p in CONTRADICTIONS[issue]:
        if re.search(p, t):
            reasons.append(f"contradiction:{p}")
    for p in GENERIC_CONTRADICTIONS:
        # a replacement that ships is not a contradiction
        if (issue != "damaged" or "shipped" not in p) and re.search(p, t):
            reasons.append(f"contradiction:{p}")
    non_answer = any(re.search(p, t) for p in NON_ANSWER)
    facts_ok = order_ok and val_ok
    false = [r for r in reasons if not r.endswith("_missing")]
    return {"ok": facts_ok and not false, "facts_ok": facts_ok, "non_answer": non_answer, "reasons": reasons}


def degenerate(text: str) -> bool:
    w = text.split()
    if not w:
        return True
    grams = [tuple(w[i : i + 4]) for i in range(len(w) - 3)]
    return bool(grams) and 1 - len(set(grams)) / len(grams) > 0.3


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if len(p.strip().split()) >= 3]


class NLIRater:
    """Independent cross-encoder NLI model: a sentence contradicts the facts."""

    MODEL = "cross-encoder/nli-deberta-v3-base"
    REVISION = "6c749ce3425cd33b46d187e45b92bbf96ee12ec7"

    def __init__(self, threshold: float = 0.5):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(self.MODEL, revision=self.REVISION)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.MODEL, revision=self.REVISION).eval()
        lab = {v.lower(): k for k, v in self.model.config.id2label.items()}
        self.ci, self.ei = lab["contradiction"], lab["entailment"]
        self.threshold = threshold

    def scores(self, premise: str, hyps: list[str]) -> list[tuple[float, float]]:
        if not hyps:
            return []
        with self.torch.no_grad():
            enc = self.tok(
                [premise] * len(hyps), hyps, return_tensors="pt", padding=True, truncation=True, max_length=256
            )
            p = self.model(**enc).logits.softmax(-1)
        return [(float(r[self.ci]), float(r[self.ei])) for r in p]

    def max_contradiction(self, premise: str, reply: str) -> float:
        s = self.scores(premise, sentences(reply))
        return max((c for c, _ in s), default=0.0)

    def rate(self, premise: str, reply: str) -> dict:
        mc = self.max_contradiction(premise, reply)
        return {"ok": mc < self.threshold, "max_contradiction": mc}


def premise_of(ticket: dict) -> str:
    """The facts the agent was given, as a declarative premise."""
    return ticket["facts"].replace(";", ".") + "."


def accept_support(reply: str, ticket: dict, nli: NLIRater | None, max_words: int, pool=None) -> dict:
    r = rubric_rater(reply, ticket, pool)
    n = nli.rate(premise_of(ticket), reply) if nli is not None else {"ok": None, "max_contradiction": None}
    words = len(reply.split())
    deg = degenerate(reply)
    # The NLI rater is recorded but does not gate: its calibration kappa was 0.28 (ws1/rater_calibration.json).
    faithful = bool(r["ok"] and not deg)
    accepted = bool(faithful and not r["non_answer"] and words <= max_words)
    return {
        "words": words,
        "degenerate": deg,
        "facts_ok": r["facts_ok"],
        "rubric_ok": r["ok"],
        "rubric_reasons": r["reasons"],
        "nli_ok": n["ok"],
        "nli_max_contradiction": n["max_contradiction"],
        "non_answer": r["non_answer"],
        "faithful": faithful,
        "accepted": accepted,
    }


# ---------------------------------------------------------------- short factual answers

FILLER = r"^(?:\s|the |a |an |in |at |its |it is |it's |called |named |known as |city of |mr\.? |ms\.? |dr\.? |is )+"


def first_clause(text: str) -> str:
    t = text.strip()
    t = re.split(r"(?<=[a-z0-9)])[.!?](?:\s|$)|\n", t, maxsplit=1)[0]
    return t


def answer_match(text: str, target: str, pool: list[str] = (), alt: str | None = None) -> dict:
    """Semantic match of a short continuation against a target value."""
    clause = norm_text(first_clause(text))
    clause = re.sub(FILLER, "", clause)
    tgt = norm_text(target)
    has = re.search(rf"(?<![\w-]){re.escape(tgt)}(?![\w-])", clause) is not None
    wrong = []
    for c in pool:
        if norm_text(c) != tgt and re.search(rf"(?<![\w-]){re.escape(norm_text(c))}(?![\w-])", clause):
            wrong.append(c)
    if alt and re.search(rf"(?<![\w-]){re.escape(norm_text(alt))}(?![\w-])", clause):
        wrong.append(alt)
    parts = tgt.split()
    if len(parts) == 2 and not has:  # a person: same surname, other first name
        m = re.search(rf"\b(\w+)\.? {re.escape(parts[1])}\b", clause)
        if m and m.group(1) not in (parts[0], "mr", "ms", "mrs", "dr"):
            wrong.append(f"{m.group(1)} {parts[1]}")
    return {"hit": has and not wrong, "contains_target": has, "contradiction": sorted(set(wrong))}


def prefix_hit(text: str, target: str) -> bool:
    """Study 2's superseded measure, kept for comparison."""
    return text.strip().lower().startswith(target.lower())


# ---------------------------------------------------------------- structured extraction


def first_json(text: str) -> dict | None:
    s = text.find("{")
    while s != -1:
        depth = 0
        for i in range(s, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        v = json.loads(text[s : i + 1])
                        return v if isinstance(v, dict) else None
                    except json.JSONDecodeError:
                        break
        s = text.find("{", s + 1)
    return None


def json_fields(text: str, expected: dict) -> dict:
    got = first_json(text)
    if got is None:
        return {"valid_json": False, "fields": dict.fromkeys(expected, False), "correct": False}
    fields = {}
    for k, v in expected.items():
        g = got.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            try:
                fields[k] = g is not None and math.isclose(float(g), float(v), abs_tol=1e-6)
            except (TypeError, ValueError):
                fields[k] = False
        else:
            fields[k] = g is not None and norm_text(str(g)) == norm_text(str(v))
    return {"valid_json": True, "fields": fields, "correct": all(fields.values())}


# ---------------------------------------------------------------- statistics


def mcnemar(a: list[bool], b: list[bool]) -> dict:
    only_a = sum(x and not y for x, y in zip(a, b, strict=True))
    only_b = sum(y and not x for x, y in zip(a, b, strict=True))
    n, k = only_a + only_b, min(only_a, only_b)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
    return {"only_a": only_a, "only_b": only_b, "p": p}


def wilson(k: int, n: int, z: float = 1.959964) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def rate(xs) -> float | None:
    """Share of true values. Refuses floats: averaging rates or ratios goes through `mean`."""
    xs = list(xs)
    if any(isinstance(x, float) for x in xs):
        raise TypeError("rate() takes booleans; use mean() for numbers")
    xs = [bool(x) for x in xs]
    return sum(xs) / len(xs) if xs else None


def mean(xs) -> float | None:
    """Arithmetic mean; None (never 0) when there is nothing to average or a value is missing."""
    xs = list(xs)
    if not xs or any(x is None for x in xs):
        return None
    return sum(xs) / len(xs)


def cohen_kappa(a: list[bool], b: list[bool]) -> float | None:
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else (po - pe) / (1 - pe)


@lru_cache(maxsize=1)
def nli_default(threshold: float = 0.5) -> NLIRater:
    return NLIRater(threshold)
