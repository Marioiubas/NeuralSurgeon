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


@dataclass(frozen=True)
class Approval:
    """An explicit approval of one candidate on the strength of one gate decision.

    The approver is recorded, not authenticated here: a deployment should require the
    approval to arrive through an authenticated channel (CodeProof ``approve`` signs
    one). An approval by the candidate's producer is refused."""

    approver: str
    candidate_digest: str
    decision_digest: str
    reason: str
    at: float = field(default_factory=time.time)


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

    def promote(self, alias: str, spec_id: str, decision: dict, approval: Approval) -> dict:
        """Point ``alias`` at ``spec_id``. Refused unless the gate accepted this exact candidate.

        ``decision`` is a CodeProof gate decision record (``codeproof gate --decision-out``) whose
        integrity the caller has checked (`codeproof.check_decision`)."""
        spec = self.reg.get(spec_id)
        manifest_digest = sha256_file(self.reg.manifest_path(spec_id))
        decision_digest = decision.get("decision_digest", "")
        if decision.get("outcome") != "accept":
            raise PermissionError(f"gate outcome is {decision.get('outcome')!r}, not accept")
        subjects = [s.get("digest") for s in decision.get("subjects", [])]
        if not subjects or any(d != manifest_digest for d in subjects):
            raise PermissionError("the gate decision is not (only) about this candidate's manifest")
        if approval.candidate_digest != manifest_digest or approval.decision_digest != decision_digest:
            raise PermissionError("approval does not name this candidate and this decision")
        if approval.approver.strip().lower() in {spec.producer.strip().lower(), "", "agent", "auto"}:
            raise PermissionError("the producer of a candidate cannot approve it, and approval cannot be automatic")
        row = {
            "alias": alias,
            "candidate": spec_id,
            "manifest_digest": manifest_digest,
            "decision_digest": decision_digest,
            "approval": asdict(approval),
            "action": "promote",
            "previous": self.current(alias),
            "at": time.time(),
        }
        self._append(row)
        return row

    def rollback(self, alias: str, approver: str, reason: str) -> dict:
        """Return ``alias`` to the candidate before the current one, after checking its records still verify."""
        h = list(self.history(alias))
        if not h:
            raise LookupError(f"{alias} has no deployment")
        prev = h[-1]["previous"]
        if prev is not None:
            spec = self.reg.get(prev)
            for d in spec.artifacts.values():
                self.reg.artifact_path(d)  # raises if an artifact changed
            if sha256_file(self.reg.manifest_path(prev)) != next(
                r["manifest_digest"] for r in reversed(h) if r["candidate"] == prev
            ):
                raise OSError("previous candidate's manifest changed since it was deployed")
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
