"""Experimental: plan, gate and roll back business personalization of a pretrained model.

Status: experimental research code from Personalization Campaign III
(docs/research/CAMPAIGN_III_RESULTS.md). Not part of the stable API.

- `registry`: immutable base-model identities and content-addressed, versioned
  intervention records (prompts, retrieval stores, steering vectors, weight deltas,
  adapters), each bound to the exact base it was made for.
- `planner`: picks the cheapest intervention whose independent evidence meets the
  business requirements; anything without a passing, fresh, digest-bound report is
  ineligible, never "probably fine".
- `codeproof` / `computemesh`: thin adapters over the real CLIs (CodeProof 0.32
  `eval` / `seal` / `gate`; ComputeMesh 1.2 `cmesh submit`).

Nothing here promotes automatically: `Deployments.promote` needs a gate decision
that accepted the exact candidate and a separate approval record naming it.
"""

from .planner import Candidate, Plan, Requirements, lifecycle_cost, plan
from .registry import Approval, BaseIdentity, Deployments, InterventionSpec, Registry

__all__ = [
    "Approval",
    "BaseIdentity",
    "Candidate",
    "Deployments",
    "InterventionSpec",
    "Plan",
    "Registry",
    "Requirements",
    "lifecycle_cost",
    "plan",
]
