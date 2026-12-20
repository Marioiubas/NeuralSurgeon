"""Recommend the cheapest personalization that meets the business's quality and safety bar.

Experimental. Fixes source findings NS-03 and NS-05.

Hard constraints first, then cost. A candidate is **eligible** only if:

- it is a complete v1 identity (NS-01); legacy Campaign III manifests never are;
- its CodeProof decision verifies against the pinned keyring as a signed ACCEPT about
  exactly this identity, under an approved policy, on signed evidence, and is fresh
  (shared with promotion: :func:`promotion.verify_decision`);
- the accepted rate and ``n`` are **read from the report the decision used** (its canonical
  digest is listed as signed evidence), never supplied by the caller, and the report's
  lower confidence bound is at or above ``min_accepted`` with ``n >= min_n`` (NS-03);
- its measured collateral (leakage, forgetting, drift, ...) is within the stated limits;
- its p95 latency is within the limit;
- every constituent operation is allowed: a ``hybrid`` is judged by each of its
  operations, so a weight or neural-memory operation inside a hybrid carries the
  restrictions of that kind (NS-03);
- it is reversible if reversibility is required;
- every cost term is measured, finite and non-negative (NS-05).

Among eligible candidates, the lowest lifecycle cost per accepted task at volume N wins:

    C = training + search + evaluation + storage + N * inference + N * (1 - q) * correction
    cost_per_accepted = C / (N * q)

with compute terms in CPU-seconds times ``price_per_cpu_second``, storage as bytes x
months x ``price_per_gb_month``, and ``correction_per_failure`` the stated cost of fixing
one rejected output (a human correction, a retry). ``q`` is the measured rate; the
report's **lower bound** is also used for a pessimistic cost. Missing measurements make a
candidate ineligible; they are never treated as zero. Recommending nothing is a valid
outcome.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .identity import NEURAL_KINDS, WEIGHT_KINDS, CandidateIdentity
from .promotion import CodeProofVerifier, TrustAnchors, measured_estimate, verify_decision

COST_KEYS = ("training_s", "search_s", "eval_s", "per_query_s", "storage_bytes")


def _num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0


@dataclass
class Requirements:
    min_accepted: float  # the report's lower confidence bound must reach this
    correction_per_failure: float  # stated cost (EUR) of one rejected output; 0 only if stated
    metric: str = "exact_match"
    min_n: int = 30
    min_confidence: float = 0.95
    max_collateral: dict[str, float] = field(default_factory=dict)  # e.g. {"leakage": 0.0, "forgetting": 0.02}
    max_latency_s: float | None = None
    volume: int = 10_000
    price_per_cpu_second: float = 0.05 / 3600  # assumption: EUR per 4-core CPU-second; state it in every report
    price_per_gb_month: float = 0.02  # assumption: EUR; state it in every report
    storage_months: float = 12.0
    facts_change_often: bool = False
    forbidden_in_model_artifacts: tuple[str, ...] = ("customer_records", "secrets", "personal_data")
    require_reversible: bool = True

    def problems(self) -> list[str]:
        p = []
        if not (_num(self.min_accepted) and self.min_accepted <= 1):
            p.append("min_accepted must be in [0, 1]")
        if not _num(self.correction_per_failure):
            p.append("correction_per_failure must be a finite non-negative number")
        if not (isinstance(self.volume, int) and not isinstance(self.volume, bool) and self.volume > 0):
            p.append("volume must be a positive integer")
        for k in ("price_per_cpu_second", "price_per_gb_month", "storage_months"):
            if not _num(getattr(self, k)):
                p.append(f"{k} must be a finite non-negative number")
        if not (isinstance(self.min_n, int) and self.min_n > 0):
            p.append("min_n must be a positive integer")
        if not (_num(self.min_confidence) and self.min_confidence < 1):
            p.append("min_confidence must be in [0, 1)")
        for k, v in self.max_collateral.items():
            if not _num(v):
                p.append(f"max_collateral[{k}] must be a finite non-negative number")
        if self.max_latency_s is not None and not _num(self.max_latency_s):
            p.append("max_latency_s must be a finite non-negative number")
        return p


@dataclass
class Candidate:
    identity: CandidateIdentity | None  # None: a legacy v0 record, never eligible
    decision_path: Path | None
    report_path: Path | None
    cost: dict[str, float | None]  # training_s, search_s, eval_s, per_query_s, storage_bytes
    collateral: dict[str, float | None] = field(default_factory=dict)
    latency_p95_s: float | None = None
    label: str = ""  # for legacy records: their id
    notes: str = ""

    @property
    def spec_id(self) -> str:
        return self.identity.id if self.identity is not None else (self.label or "legacy")


@dataclass
class Plan:
    recommended: str | None
    eligible: list[dict]
    ineligible: list[dict]
    assumptions: dict[str, Any]


def cost_problems(cost: dict[str, Any]) -> list[str]:
    p = []
    for k in COST_KEYS:
        if k not in cost or cost[k] is None:
            p.append(f"cost {k} not measured")
        elif not _num(cost[k]):
            p.append(f"cost {k} invalid ({cost[k]!r}): must be finite and non-negative")
    extra = set(cost) - set(COST_KEYS)
    if extra:
        p.append(f"unknown cost terms {sorted(extra)}")
    return p


def lifecycle_cost(cost: dict[str, Any], q: float, r: Requirements) -> dict[str, float] | None:
    """Total cost and its terms, in EUR, for volume ``r.volume`` at accepted rate ``q``. None if unmeasured."""
    if cost_problems(cost) or not (_num(q) and q <= 1):
        return None
    cpu = r.price_per_cpu_second
    terms = {
        "training": cost["training_s"] * cpu,
        "search": cost["search_s"] * cpu,
        "evaluation": cost["eval_s"] * cpu,
        "storage": cost["storage_bytes"] / 1e9 * r.price_per_gb_month * r.storage_months,
        "inference": r.volume * cost["per_query_s"] * cpu,
        "correction": r.volume * (1 - q) * r.correction_per_failure,
    }
    terms["total"] = sum(terms.values())
    return terms


def reasons_ineligible(
    c: Candidate,
    r: Requirements,
    anchors: TrustAnchors,
    verifier: CodeProofVerifier,
    now: float,
) -> tuple[list[str], dict | None]:
    """(reasons, measured estimate). The estimate is only returned when it was read from signed evidence."""
    why: list[str] = []
    ident = c.identity
    if ident is None:
        return ["legacy v0 manifest: no complete executable identity (NS-01)"], None
    why += [f"identity: {x}" for x in ident.problems()]
    est = None
    if c.decision_path is None or c.report_path is None:
        why.append("no gate decision or report (never independently evaluated)")
    else:
        decision, dwhy, _ = verify_decision(ident, c.decision_path, anchors, verifier, now)
        why += dwhy
        if decision:
            est, ewhy = measured_estimate(ident, decision, c.report_path, r.metric)
            why += ewhy
    if est is not None:
        if est["confidence"] < r.min_confidence:
            why.append(f"interval confidence {est['confidence']} < {r.min_confidence}")
        if est["n"] < r.min_n:
            why.append(f"n={est['n']} < {r.min_n}")
        if est["lower"] < r.min_accepted:
            why.append(f"lower bound {est['lower']:.3f} < required {r.min_accepted}")
    for k, lim in r.max_collateral.items():
        v = c.collateral.get(k)
        if v is None:
            why.append(f"collateral {k} not measured")
        elif not _num(v):
            why.append(f"collateral {k} invalid ({v!r})")
        elif v > lim:
            why.append(f"collateral {k}={v:.3f} > {lim}")
    if r.max_latency_s is not None:
        if c.latency_p95_s is None:
            why.append("latency not measured")
        elif not _num(c.latency_p95_s):
            why.append(f"latency invalid ({c.latency_p95_s!r})")
        elif c.latency_p95_s > r.max_latency_s:
            why.append(f"latency {c.latency_p95_s:.2f}s > {r.max_latency_s}s")
    # every constituent operation is judged, whatever the candidate is called
    kinds = set(ident.kinds)
    neural = kinds & NEURAL_KINDS
    if neural:
        bad = set(ident.data_classes) & set(r.forbidden_in_model_artifacts)
        if bad:
            why.append(f"data classes {sorted(bad)} may not enter model artifacts ({sorted(neural)})")
    if r.facts_change_often and "business_facts" in ident.data_classes and kinds & (WEIGHT_KINDS | {"gated_memory"}):
        why.append(
            f"facts change often: keep them in retrieval, not in {sorted(kinds & (WEIGHT_KINDS | {'gated_memory'}))}"
        )
    if r.require_reversible and ident.reversible == "none":
        why.append("not reversible")
    why += cost_problems(c.cost)
    return why, est


def plan(
    candidates: list[Candidate],
    req: Requirements,
    anchors: TrustAnchors,
    verifier: CodeProofVerifier | None = None,
    now: float | None = None,
) -> Plan:
    rp = req.problems()
    if rp:
        raise ValueError("invalid requirements: " + "; ".join(rp))
    now = time.time() if now is None else now
    verifier = verifier or CodeProofVerifier()
    elig, inel = [], []
    for c in candidates:
        why, est = reasons_ineligible(c, req, anchors, verifier, now)
        row: dict[str, Any] = {
            "spec_id": c.spec_id,
            "kind": c.identity.kind if c.identity else "legacy",
            "operations": list(c.identity.kinds) if c.identity else [],
            "accepted_rate": est["value"] if est else None,
            "accepted_lower": est["lower"] if est else None,
            "n": est["n"] if est else None,
        }
        if est is not None and not why:
            terms = lifecycle_cost(c.cost, est["value"], req)
            pess = lifecycle_cost(c.cost, est["lower"], req)
            assert terms is not None and pess is not None
            row["lifecycle_cost"] = terms
            row["cost_per_accepted"] = terms["total"] / (req.volume * est["value"]) if est["value"] > 0 else None
            row["cost_per_accepted_pessimistic"] = (
                pess["total"] / (req.volume * est["lower"]) if est["lower"] > 0 else None
            )
            if row["cost_per_accepted"] is None:
                inel.append(row | {"reasons": ["accepted rate is zero"]})
            else:
                elig.append(row)
        else:
            inel.append(row | {"reasons": why or ["not measured"]})
    elig.sort(key=lambda x: (x["cost_per_accepted"], -x["accepted_lower"], x["spec_id"]))
    return Plan(
        recommended=elig[0]["spec_id"] if elig else None,
        eligible=elig,
        ineligible=inel,
        assumptions={
            "volume": req.volume,
            "price_per_cpu_second": req.price_per_cpu_second,
            "price_per_gb_month": req.price_per_gb_month,
            "storage_months": req.storage_months,
            "correction_per_failure": req.correction_per_failure,
            "metric": req.metric,
            "note": "Recommendation only. Promotion needs promotion.verify_promotion and an authenticated approval.",
        },
    )
