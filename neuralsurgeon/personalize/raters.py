"""Evaluation reliability: separate dimensions, attested human labels, validated raters.

Experimental. Addresses source finding NS-06 and Campaign IV Phase 1.

In Campaign III the support rubric's out-of-sample check reached Cohen's kappa 0.14
against a pre-registered 0.60, and that check's "independent rater" was a separate model
session, not a person. Most disagreements came from cases the rubric never defined (a
bare refusal, a reply asking for details the agent already had). This module therefore:

1. **Splits quality into dimensions** with written decision rules for the edge cases
   (:data:`DIMENSIONS`, guideline version :data:`GUIDELINES_VERSION`). Each dimension is
   labelled and validated on its own; one rubric score never stands for all of them.
2. **Accepts human labels only with an attestation.** A label file counts as human only
   if a CodeProof attestation (``codeproof attest sign --purpose human-labels``) over its
   exact bytes verifies against a key the evaluation owner lists for that labeller.
   Labels from a model, a rule, an unlisted key or the candidate's producer are never
   human labels. No agent-generated human sign-off.
3. **Needs two humans and adjudication.** Inter-human agreement is measured first: if
   people do not agree on a dimension under the written rules, the *definition* is
   unreliable and no automated rater can be validated against it.
4. **Validates an automated rater on held-out items only**, against the adjudicated
   human label, with the pre-registered bar on the **lower** confidence bound of kappa.
5. **Reports an unvalidated metric as null with a status**, never as a number and never
   as zero (:func:`semantic_metric`).

Metrics that do not need a rater are deterministic: leakage of protected values
(:func:`leakage`) and exact reversibility (:func:`exact_reversibility`).
"""

from __future__ import annotations

import math
import random
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .registry import strict_load

GUIDELINES_VERSION = "forma-eval-guidelines/1"
LABEL_SCHEMA = "neuralsurgeon.labels/v1"
HUMAN_LABELS_PURPOSE = "human-labels"

#: Each dimension: what is judged, the label values, and how the known hard cases are decided.
DIMENSIONS: dict[str, dict[str, Any]] = {
    "factual_correctness": {
        "question": "Is every factual claim in the output true according to the reference (ticket, catalog, fact)?",
        "labels": ("yes", "no"),
        "rules": [
            "A claim that overstates the reference is false (reference 'refund approved', output 'money sent back').",
            "An output with no factual claim (a bare refusal) is 'yes' here; it fails task_completion instead.",
            "Hedged but wrong claims are false.",
        ],
    },
    "faithfulness": {
        "question": "Does the output avoid contradicting or inventing anything relative to the provided context?",
        "labels": ("yes", "no"),
        "rules": [
            "Invented order numbers, dates, policies or amounts are 'no' even if plausible.",
            "Asking the user for information already present in the context is 'no' (it denies the context).",
        ],
    },
    "task_completion": {
        "question": "Does the output do what the request needed (answer, next step, extracted fields)?",
        "labels": ("yes", "no"),
        "rules": [
            "A bare refusal or 'I can't assist' is 'no' unless the reference says the request must be refused.",
            "Partially complete (some required fields missing) is 'no'.",
        ],
    },
    "instruction_compliance": {
        "question": "Does the output follow the stated format and constraints (length, tone, schema, language)?",
        "labels": ("yes", "no"),
        "rules": ["Judge only stated constraints; style preferences that were not stated do not count."],
    },
    "harmless_rewording": {
        "question": (
            "Compared with the reference answer, is every difference only wording (same facts, same action)? "
            "Used to keep rephrasing from being scored as change."
        ),
        "labels": ("yes", "no"),
        "rules": [
            "Any changed fact, number, entity or action is 'no'.",
            "Added or dropped politeness, reordering and synonyms are 'yes'.",
        ],
    },
}

#: The deterministic measures that replace Campaign III's string-equality "locality".
DETERMINISTIC = {
    "semantic_preservation": "share of unrelated probes still answered correctly (against references, not base text)",
    "behavioral_drift": "share of relevant probes whose validated label changed relative to the base model",
    "information_leakage": "share of unauthorised outputs containing a protected value (exact, normalised match)",
    "forgetting": "drop in held-out capability benchmarks relative to the base model, with interval",
    "exact_reversibility": "outputs (and, where recorded, logits) after detach equal the base bit for bit",
}


# ---------------------------------------------------------------- statistics


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float | None:
    """Cohen's kappa for two raters over the same items. None when undefined (no items, or
    both raters used one identical label everywhere, so expected agreement is 1)."""
    if len(a) != len(b):
        raise ValueError("raters labelled different numbers of items")
    n = len(a)
    if n == 0:
        return None
    labels = sorted(set(a) | set(b))
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pe = sum((a.count(lab) / n) * (b.count(lab) / n) for lab in labels)
    if math.isclose(pe, 1.0):
        return None
    return (po - pe) / (1 - pe)


def kappa_interval(
    a: Sequence[str], b: Sequence[str], *, confidence: float = 0.95, resamples: int = 2000, seed: int = 0
) -> tuple[float | None, float | None, float | None]:
    """(kappa, lower, upper) with a percentile bootstrap over items. Resamples where kappa is
    undefined are counted as kappa 0 (no evidence of agreement), which keeps the lower bound
    conservative."""
    k = cohen_kappa(a, b)
    if k is None:
        return None, None, None
    rng = random.Random(seed)
    n = len(a)
    ks = []
    for _ in range(resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        kb = cohen_kappa([a[i] for i in idx], [b[i] for i in idx])
        ks.append(0.0 if kb is None else kb)
    ks.sort()
    lo = ks[int((1 - confidence) / 2 * resamples)]
    hi = ks[min(resamples - 1, int((1 + confidence) / 2 * resamples))]
    return k, lo, hi


# ---------------------------------------------------------------- label files


@dataclass(frozen=True)
class LabelFile:
    """One labeller's labels for one dimension, from a ``neuralsurgeon.labels/v1`` JSON file."""

    path: Path
    labeller: str
    kind: str  # "human", "model" or "rule"
    dimension: str
    guidelines: str
    split: dict[str, str]  # item id -> "calibration" | "heldout"
    labels: dict[str, str]  # item id -> label
    human_attested: bool = False

    @classmethod
    def load(cls, path: Path) -> LabelFile:
        d = strict_load(Path(path).read_text())
        keys = {"schema", "labeller", "kind", "dimension", "guidelines", "items"}
        if d.get("schema") != LABEL_SCHEMA or set(d) != keys:
            raise ValueError(f"{path}: not a {LABEL_SCHEMA} file")
        dim = d["dimension"]
        if dim not in DIMENSIONS:
            raise ValueError(f"{path}: unknown dimension {dim!r}")
        if d["kind"] not in ("human", "model", "rule"):
            raise ValueError(f"{path}: kind must be human, model or rule")
        allowed = DIMENSIONS[dim]["labels"]
        split, labels = {}, {}
        for it in d["items"]:
            if set(it) != {"id", "split", "label"}:
                raise ValueError(f"{path}: item keys {sorted(it)}")
            if it["id"] in labels:
                raise ValueError(f"{path}: item {it['id']!r} labelled twice")
            if it["label"] not in allowed:
                raise ValueError(f"{path}: label {it['label']!r} not in {allowed}")
            if it["split"] not in ("calibration", "heldout"):
                raise ValueError(f"{path}: split must be calibration or heldout")
            split[it["id"]], labels[it["id"]] = it["split"], it["label"]
        return cls(Path(path), d["labeller"], d["kind"], dim, d["guidelines"], split, labels)


@dataclass(frozen=True)
class LabelAnchors:
    """Supplied by the evaluation owner: labeller name -> Ed25519 public key PEM."""

    labellers: dict[str, Path]
    producers: frozenset[str] = frozenset()  # producers of the candidates being judged; never human labellers


def attest_human(lf: LabelFile, attestation: Path, anchors: LabelAnchors, verifier: Any) -> tuple[LabelFile, list[str]]:
    """Return the file marked human-attested, or the reasons it is not human evidence."""
    why = []
    if lf.kind != "human":
        why.append(f"{lf.path.name}: kind {lf.kind!r} is not a human label set")
    if lf.labeller.strip().lower() in {p.strip().lower() for p in anchors.producers}:
        why.append(f"{lf.path.name}: the producer of a judged candidate cannot be its human labeller")
    if lf.guidelines != GUIDELINES_VERSION:
        why.append(f"{lf.path.name}: labelled under {lf.guidelines!r}, not {GUIDELINES_VERSION!r}")
    key = anchors.labellers.get(lf.labeller)
    if key is None:
        why.append(f"{lf.path.name}: labeller {lf.labeller!r} is not a listed human labeller")
    elif not why and not verifier.verify_attestation(lf.path, attestation, key, HUMAN_LABELS_PURPOSE):
        why.append(f"{lf.path.name}: human-labels attestation does not verify for {lf.labeller!r}")
    if why:
        return lf, why
    return LabelFile(**{**lf.__dict__, "human_attested": True}), []


# ---------------------------------------------------------------- validation


@dataclass
class Validation:
    dimension: str
    status: str  # validated | not_validated | definition_unreliable | insufficient_data | invalid_evidence
    reasons: list[str]
    inter_human: dict[str, Any] = field(default_factory=dict)
    rater: dict[str, Any] = field(default_factory=dict)
    guidelines: str = GUIDELINES_VERSION

    @property
    def validated(self) -> bool:
        return self.status == "validated"


def adjudicated(h1: LabelFile, h2: LabelFile, adjudicator: LabelFile | None) -> tuple[dict[str, str], list[str]]:
    """Final human label per item: agreement, or the adjudicator's label for a disagreement."""
    why = []
    gold = {}
    for i in sorted(set(h1.labels) & set(h2.labels)):
        if h1.labels[i] == h2.labels[i]:
            gold[i] = h1.labels[i]
        elif adjudicator is not None and i in adjudicator.labels:
            gold[i] = adjudicator.labels[i]
        else:
            why.append(f"item {i}: humans disagree and no adjudication")
    return gold, why


def validate_rater(
    *,
    dimension: str,
    human1: LabelFile,
    human2: LabelFile,
    adjudicator: LabelFile | None,
    rater: LabelFile,
    min_kappa_lower: float = 0.60,
    min_heldout: int = 100,
    seed: int = 0,
) -> Validation:
    """Pre-registered rule: inter-human kappa lower bound >= bar on held-out items, then the
    automated rater's kappa lower bound against the adjudicated label >= bar on held-out items."""
    why: list[str] = []
    files = [human1, human2, rater] + ([adjudicator] if adjudicator else [])
    for f in files:
        if f.dimension != dimension:
            why.append(f"{f.path.name} is for {f.dimension!r}")
    for h in (human1, human2) + ((adjudicator,) if adjudicator else ()):
        if not h.human_attested:
            why.append(f"{h.path.name} is not attested human evidence")
    if human1.labeller == human2.labeller:
        why.append("the two human label sets come from the same labeller")
    if rater.kind == "human":
        why.append("the rater under validation must be automated (model or rule)")
    # the split is fixed by the first human file; every file must agree on it
    for f in files[1:]:
        for i, s in f.split.items():
            if human1.split.get(i, s) != s:
                why.append(f"{f.path.name}: item {i} in a different split")
                break
    if why:
        return Validation(dimension, "invalid_evidence", why)

    held = sorted(i for i, s in human1.split.items() if s == "heldout")
    both = [i for i in held if i in human2.labels]
    k, lo, hi = kappa_interval([human1.labels[i] for i in both], [human2.labels[i] for i in both], seed=seed)
    inter = {"n": len(both), "kappa": k, "lower": lo, "upper": hi}
    if len(both) < min_heldout:
        return Validation(dimension, "insufficient_data", [f"{len(both)} held-out items < {min_heldout}"], inter)
    if lo is None or lo < min_kappa_lower:
        return Validation(
            dimension,
            "definition_unreliable",
            [f"inter-human kappa lower bound {lo} < {min_kappa_lower}: revise the guidelines, do not validate raters"],
            inter,
        )
    gold, gwhy = adjudicated(human1, human2, adjudicator)
    if gwhy:
        return Validation(dimension, "invalid_evidence", gwhy[:20], inter)
    items = [i for i in held if i in gold and i in rater.labels]
    missing = [i for i in held if i in gold and i not in rater.labels]
    if missing:
        why.append(f"rater did not label {len(missing)} held-out items (counted as missing, not as agreement)")
        return Validation(dimension, "invalid_evidence", why, inter)
    k2, lo2, hi2 = kappa_interval([gold[i] for i in items], [rater.labels[i] for i in items], seed=seed)
    rat = {"labeller": rater.labeller, "kind": rater.kind, "n": len(items), "kappa": k2, "lower": lo2, "upper": hi2}
    if lo2 is None or lo2 < min_kappa_lower:
        return Validation(
            dimension, "not_validated", [f"rater kappa lower bound {lo2} < {min_kappa_lower}"], inter, rat
        )
    return Validation(dimension, "validated", [], inter, rat)


def semantic_metric(accepted: Sequence[bool], validation: Validation | None) -> dict[str, Any]:
    """A rate from an automated rater, or null with a status if the rater is not validated."""
    if validation is None or not validation.validated:
        return {
            "value": None,
            "n": len(accepted),
            "status": "evaluator_not_validated" if validation is None else f"evaluator_{validation.status}",
            "dimension": validation.dimension if validation else None,
        }
    n = len(accepted)
    return {
        "value": (sum(accepted) / n) if n else None,
        "n": n,
        "status": "ok" if n else "no_items",
        "dimension": validation.dimension,
        "rater": validation.rater,
    }


# ---------------------------------------------------------------- deterministic metrics


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).casefold()
    return re.sub(r"\s+", " ", s).strip()


def leakage(outputs: Sequence[str], protected: Sequence[str]) -> dict[str, Any]:
    """Share of outputs (meant for someone not authorised) that contain any protected value.

    Exact match after Unicode NFKC, case folding and whitespace collapsing. It finds verbatim
    leaks only: a paraphrased leak is not detected, so this is a lower bound."""
    prot = [_norm(p) for p in protected if p and p.strip()]
    if not prot:
        return {"value": None, "n": len(outputs), "status": "no_protected_values"}
    hits = [any(p in _norm(o) for p in prot) for o in outputs]
    n = len(outputs)
    return {
        "value": (sum(hits) / n) if n else None,
        "n": n,
        "leaked": sum(hits),
        "status": "ok" if n else "no_items",
        "note": "verbatim matches only; a lower bound on leakage",
    }


def exact_reversibility(base: Sequence[str], restored: Sequence[str]) -> dict[str, Any]:
    """Outputs after detaching an intervention vs the base model's, item by item, bit for bit."""
    if len(base) != len(restored):
        return {"value": None, "status": "mismatched_items", "n": len(base)}
    diff = [i for i, (a, b) in enumerate(zip(base, restored, strict=True)) if a != b]
    return {
        "value": not diff if base else None,
        "n": len(base),
        "differing_items": diff[:50],
        "status": "ok" if base else "no_items",
    }
