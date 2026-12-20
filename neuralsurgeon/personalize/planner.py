"""Recommend the cheapest personalization that meets the business's quality and safety bar.

Hard constraints first, then cost. A candidate is **eligible** only if:

- its CodeProof gate decision accepted it, the decision verifies, is about this exact
  manifest, and is no older than ``max_evidence_age_days``;
- its measured accepted rate is present (not ``None``) with ``n >= min_n``;
- its measured collateral (locality, interference) is within the stated limits;
- its p95 latency is within the limit;
- the data policy allows it (e.g. no business data written into weights when facts
  change often, no customer records in any reusable artifact);
- it is reversible if reversibility is required.

Among eligible candidates, the one with the lowest lifecycle cost per accepted task
at the stated volume is recommended:

    lifecycle(N) = preparation + search + evaluation + storage + N * per_query
    cost_per_accepted = lifecycle(N) / (N * accepted_rate)

Missing measurements make a candidate ineligible; they are never treated as zero.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

WEIGHT_KINDS = {"weight_delta", "adapter"}


@dataclass
class Requirements:
    min_accepted: float  # lower bound the gate checked; repeated here for the report
    min_n: int = 30
    max_collateral: dict[str, float] = field(
        default_factory=dict
    )  # e.g. {"neighbour_changed": 0.1, "world_drop": 0.05}
    max_latency_s: float | None = None
    volume: int = 10_000
    price_per_cpu_second: float = 0.05 / 3600  # assumption: EUR per 4-core CPU-second; state it in every report
    facts_change_often: bool = False
    forbidden_in_weights: tuple[str, ...] = ("customer_records", "secrets", "personal_data")
    require_reversible: bool = True
    max_evidence_age_days: float = 30.0


@dataclass
class Candidate:
    spec_id: str
    kind: str
    manifest_digest: str
    decision: dict | None  # CodeProof gate decision record, or None if never gated
    decision_verified: bool
    accepted_rate: float | None
    n: int | None
    cost: dict[str, float | None]  # prep_s, search_s, eval_s, per_query_s, storage_bytes
    collateral: dict[str, float | None] = field(default_factory=dict)
    latency_p95_s: float | None = None
    reversible: str = "detach"
    data_classes: tuple[str, ...] = ()
    notes: str = ""


@dataclass
class Plan:
    recommended: str | None
    eligible: list[dict]
    ineligible: list[dict]
    assumptions: dict[str, Any]


def lifecycle_cost(c: Candidate, volume: int, price: float) -> float | None:
    keys = ("prep_s", "search_s", "eval_s", "per_query_s")
    vals = [c.cost.get(k) for k in keys]
    if any(v is None for v in vals):
        return None
    prep, search, ev, per_query = (float(v) for v in vals if v is not None)
    return (prep + search + ev + volume * per_query) * price


def _age_days(decision: dict) -> float | None:
    ts = decision.get("decided_at")
    if not ts:
        return None
    from datetime import datetime

    try:
        t = datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None
    return (time.time() - t) / 86400


def reasons_ineligible(c: Candidate, r: Requirements) -> list[str]:
    why = []
    d = c.decision
    if d is None:
        why.append("no gate decision (never independently evaluated)")
    else:
        if d.get("outcome") != "accept":
            why.append(f"gate outcome {d.get('outcome')!r}")
        if not c.decision_verified:
            why.append("gate decision failed its integrity check")
        subj = [s.get("digest") for s in d.get("subjects", [])]
        if not subj or any(x != c.manifest_digest for x in subj):
            why.append("gate decision is not bound to this candidate's manifest digest")
        age = _age_days(d)
        if age is None or age > r.max_evidence_age_days:
            why.append(f"evidence stale or undated (age {age})")
    if c.accepted_rate is None or c.n is None:
        why.append("accepted rate not measured")
    elif c.n < r.min_n:
        why.append(f"n={c.n} < {r.min_n}")
    for k, lim in r.max_collateral.items():
        v = c.collateral.get(k)
        if v is None:
            why.append(f"collateral {k} not measured")
        elif v > lim:
            why.append(f"collateral {k}={v:.3f} > {lim}")
    if r.max_latency_s is not None:
        if c.latency_p95_s is None:
            why.append("latency not measured")
        elif c.latency_p95_s > r.max_latency_s:
            why.append(f"latency {c.latency_p95_s:.2f}s > {r.max_latency_s}s")
    if c.kind in WEIGHT_KINDS or c.kind == "gated_memory":
        bad = set(c.data_classes) & set(r.forbidden_in_weights)
        if bad:
            why.append(f"data classes {sorted(bad)} may not be stored in reusable model artifacts")
    if c.kind in WEIGHT_KINDS and r.facts_change_often and "business_facts" in c.data_classes:
        why.append("facts change often: keep them in retrieval, not in weights")
    if r.require_reversible and c.reversible == "none":
        why.append("not reversible")
    if lifecycle_cost(c, r.volume, r.price_per_cpu_second) is None:
        why.append("cost not fully measured")
    return why


def plan(candidates: list[Candidate], req: Requirements) -> Plan:
    elig, inel = [], []
    for c in candidates:
        why = reasons_ineligible(c, req)
        cost = lifecycle_cost(c, req.volume, req.price_per_cpu_second)
        row: dict[str, Any] = {
            "spec_id": c.spec_id,
            "kind": c.kind,
            "accepted_rate": c.accepted_rate,
            "lifecycle_cost": cost,
            "cost_per_accepted": (
                cost / (req.volume * c.accepted_rate) if cost is not None and c.accepted_rate else None
            ),
        }
        if why:
            inel.append(row | {"reasons": why})
        else:
            elig.append(row)
    elig.sort(key=lambda x: (x["cost_per_accepted"], -x["accepted_rate"]))
    return Plan(
        recommended=elig[0]["spec_id"] if elig else None,
        eligible=elig,
        ineligible=inel,
        assumptions={
            "volume": req.volume,
            "price_per_cpu_second": req.price_per_cpu_second,
            "note": "Recommendation only. Promotion needs an approval record (Deployments.promote).",
        },
    )
