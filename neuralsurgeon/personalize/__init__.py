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

Nothing here promotes automatically: `Deployments.promote` takes only a
`VerifiedPromotion`, which `promotion.verify_promotion` issues after checking a signed
CodeProof decision about the candidate's complete v1 identity (`identity`) and an
approval signed by a trusted approver who is not its producer.
"""

from .identity import CandidateIdentity, EvidenceBinding, Operation, Runtime
from .planner import Candidate, Plan, Requirements, lifecycle_cost, plan
from .promotion import PromotionRefused, TrustAnchors, VerifiedPromotion, verify_promotion
from .registry import BaseIdentity, Deployments, InterventionSpec, Registry

__all__ = [
    "CandidateIdentity",
    "EvidenceBinding",
    "Operation",
    "PromotionRefused",
    "Runtime",
    "TrustAnchors",
    "VerifiedPromotion",
    "verify_promotion",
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
