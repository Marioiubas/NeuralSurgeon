"""Immutable base identities, versioned intervention records, gated deployments with exact rollback."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

KINDS = ("prompt", "retrieval", "steering", "weight_delta", "gated_memory", "adapter", "hybrid", "none")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def canonical(obj: Any) -> bytes:
    """Strict canonical JSON: sorted keys, no NaN/Infinity."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def strict_load(text: str) -> Any:
    """Parse JSON rejecting NaN/Infinity and duplicate keys."""

    def no_dupes(pairs):
        d = {}
        for k, v in pairs:
            if k in d:
                raise ValueError(f"duplicate key {k!r}")
            d[k] = v
        return d

    def bad_constant(c):
        raise ValueError(f"non-standard JSON constant {c}")

    return json.loads(text, object_pairs_hook=no_dupes, parse_constant=bad_constant)


@dataclass(frozen=True)
class BaseIdentity:
    """A pinned, immutable base model: hub id and revision plus the digest of its weights."""

    model: str
    revision: str
    weights_digest: str  # sha256 over the weight files (or a manifest of their digests)
    tokenizer_digest: str | None = None
    license: str | None = None

    @property
    def id(self) -> str:
        return "base:" + hashlib.sha256(canonical(asdict(self))).hexdigest()[:16]


@dataclass(frozen=True)
class InterventionSpec:
    """One personalization candidate, bound to its base. Content-addressed: any change is a new id.

    ``artifacts`` maps a role (``delta``, ``vector``, ``adapter``, ``store``, ``prompt``) to an
    artifact digest held by the registry. ``reversible`` states how it is undone:
    ``detach`` (inference-time, nothing in the weights), ``rebuild`` (weights rebuilt from
    the base plus remaining deltas), ``none``.
    """

    name: str
    kind: str
    base_id: str
    base_weights_digest: str
    artifacts: dict[str, str] = field(default_factory=dict)
    operation: dict[str, Any] = field(default_factory=dict)  # layer, position policy, rank, strength, tau, ...
    calibration: dict[str, Any] = field(default_factory=dict)  # data split digests and the selection rule used
    producer: str = "unknown"  # who or what produced the candidate (never the evaluator)
    parent: str | None = None
    reversible: str = "detach"
    data_classes: tuple[str, ...] = ()  # e.g. ("business_facts",); never raw customer records in weights

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown intervention kind {self.kind!r}")
        if self.reversible not in ("detach", "rebuild", "none"):
            raise ValueError("reversible must be detach, rebuild or none")

    def manifest(self) -> dict:
        return asdict(self) | {"data_classes": list(self.data_classes)}

    @property
    def digest(self) -> str:
        return "sha256:" + hashlib.sha256(canonical(self.manifest())).hexdigest()

    @property
    def id(self) -> str:
        return f"{self.name}@{self.digest[7:19]}"


class Registry:
    """Local, append-only store of bases, artifacts and intervention records."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        for d in ("bases", "interventions", "artifacts"):
            (self.root / d).mkdir(parents=True, exist_ok=True)

    def _write_once(self, path: Path, data: bytes) -> None:
        if path.exists():
            if path.read_bytes() != data:
                raise FileExistsError(f"{path} exists with different content: records are immutable")
            return
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)

    def add_base(self, base: BaseIdentity) -> str:
        self._write_once(self.root / "bases" / f"{base.id}.json", canonical(asdict(base)))
        return base.id

    def base(self, base_id: str) -> BaseIdentity:
        return BaseIdentity(**strict_load((self.root / "bases" / f"{base_id}.json").read_text()))

    def add_artifact(self, path: str | Path) -> str:
        d = sha256_file(path)
        dest = self.root / "artifacts" / d.replace(":", "_")
        if not dest.exists():
            shutil.copyfile(path, dest)
        if sha256_file(dest) != d:
            raise OSError(f"artifact copy of {path} does not match its digest")
        return d

    def artifact_path(self, digest: str) -> Path:
        p = self.root / "artifacts" / digest.replace(":", "_")
        if not p.exists() or sha256_file(p) != digest:
            raise FileNotFoundError(f"artifact {digest} missing or altered")
        return p

    def add(self, spec: InterventionSpec) -> str:
        base = self.base(spec.base_id)
        if base.weights_digest != spec.base_weights_digest:
            raise ValueError("intervention is bound to a different base weights digest")
        for d in spec.artifacts.values():
            self.artifact_path(d)
        if spec.parent is not None and not (self.root / "interventions" / f"{spec.parent}.json").exists():
            raise KeyError(f"parent {spec.parent} not registered")
        self._write_once(self.root / "interventions" / f"{spec.id}.json", canonical(spec.manifest()))
        return spec.id

    def manifest_path(self, spec_id: str) -> Path:
        """The exact manifest bytes; pass this file to `codeproof eval --model-file` to bind evidence to it."""
        return self.root / "interventions" / f"{spec_id}.json"

    def get(self, spec_id: str) -> InterventionSpec:
        m = strict_load(self.manifest_path(spec_id).read_text())
        m["data_classes"] = tuple(m.get("data_classes", ()))
        return InterventionSpec(**m)

    def list(self) -> list[str]:
        return sorted(p.stem for p in (self.root / "interventions").glob("*.json"))

    # -- v1 candidates (complete executable identity, NS-01) -------------------------

    def add_candidate(self, ident: Any) -> str:
        """Register a ``CandidateIdentity``. Refused if incomplete or if any artifact it names
        (base weights and tokenizer digests excepted when they are only pinned, not stored)
        is missing from the registry or altered."""
        problems = ident.problems()
        if problems:
            raise ValueError("incomplete candidate identity: " + "; ".join(problems))
        for op in ident.operations:
            for d in op.artifacts.values():
                self.artifact_path(d)
        self.artifact_path(ident.runtime.chat_template_digest)
        if ident.parent is not None and not self.candidate_path(ident.parent).exists():
            raise KeyError(f"parent {ident.parent} not registered")
        (self.root / "candidates").mkdir(exist_ok=True)
        self._write_once(self.candidate_path(ident.id), ident.manifest_bytes())
        return ident.id

    def candidate_path(self, cand_id: str) -> Path:
        return self.root / "candidates" / f"{cand_id}.json"

    def get_candidate(self, cand_id: str) -> Any:
        """Load a v1 candidate and re-check it: the stored bytes must be canonical, complete,
        name the id they are stored under, and every stored artifact must still verify."""
        from .identity import CandidateIdentity

        data = self.candidate_path(cand_id).read_bytes()
        ident = CandidateIdentity.from_bytes(data)
        if ident.id != cand_id:
            raise ValueError(f"{cand_id}: stored manifest has id {ident.id}")
        problems = ident.problems()
        if problems:
            raise ValueError("incomplete candidate identity: " + "; ".join(problems))
        for op in ident.operations:
            for d in op.artifacts.values():
                self.artifact_path(d)
        self.artifact_path(ident.runtime.chat_template_digest)
        return ident


class Deployments:
    """Alias -> candidate history. Promotion is explicit and evidence-bound; rollback is exact."""

    def __init__(self, registry: Registry):
        self.reg = registry
        self.log = registry.root / "deployments.jsonl"

    def history(self, alias: str) -> list[dict]:
        if not self.log.exists():
            return []
        rows = [strict_load(x) for x in self.log.read_text().splitlines() if x.strip()]
        return [r for r in rows if r["alias"] == alias]

    def current(self, alias: str) -> str | None:
        h = self.history(alias)
        return h[-1]["candidate"] if h else None

    def _append(self, row: dict) -> None:
        with self.log.open("a") as f:
            f.write(canonical(row).decode() + "\n")

    def used_requests(self) -> set[str]:
        if not self.log.exists():
            return set()
        rows = [strict_load(x) for x in self.log.read_text().splitlines() if x.strip()]
        return {r["request_digest"] for r in rows if r.get("request_digest")}

    def promote(self, alias: str, verified: Any) -> dict:
        """Point ``alias`` at a candidate. Accepts only a ``VerifiedPromotion`` from
        ``promotion.verify_promotion`` (NS-02): decision integrity, signer role, policy, freshness,
        complete candidate identity and the approver's signature are checked there, not assumed.
        A promotion request is used once."""
        from .promotion import PromotionRefused, VerifiedPromotion

        if not isinstance(verified, VerifiedPromotion):
            raise TypeError("promote() takes a VerifiedPromotion from verify_promotion()")
        if verified.alias != alias:
            raise PromotionRefused([f"verified promotion is for alias {verified.alias!r}"])
        if verified.request_digest in self.used_requests():
            raise PromotionRefused(["this promotion request was already used"])
        self.reg.get_candidate(verified.candidate_id)  # still complete and intact now
        row = verified.record() | {
            "action": "promote",
            "previous": self.current(alias),
            "at": time.time(),
        }
        self._append(row)
        return row

    def rollback(self, alias: str, approver: str, reason: str) -> dict:
        """Return ``alias`` to the candidate before the current one, after checking its records still verify.

        Local bookkeeping only: in Noetform, IntelligenceOS owns rollback decisions and their
        authorisation; this records one it made."""
        h = list(self.history(alias))
        if not h:
            raise LookupError(f"{alias} has no deployment")
        prev = h[-1]["previous"]
        if prev is not None:
            ident = self.reg.get_candidate(prev)  # complete, canonical, artifacts verify
            recorded = next(r.get("candidate_digest") for r in reversed(h) if r["candidate"] == prev)
            if ident.digest != recorded:
                raise OSError("previous candidate's identity changed since it was deployed")
        row = {
            "alias": alias,
            "candidate": prev,
            "action": "rollback",
            "from": h[-1]["candidate"],
            "previous": h[-2]["previous"] if len(h) > 1 else None,
            "approver": approver,
            "reason": reason,
            "at": time.time(),
        }
        self._append(row)
        return row
