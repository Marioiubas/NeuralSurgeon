"""Immutable base identities, versioned intervention records, gated deployments with exact rollback."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import shutil
import time
import uuid
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..store import os_lock

KINDS = ("prompt", "retrieval", "steering", "weight_delta", "gated_memory", "adapter", "hybrid", "none")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def _tmp(path: Path) -> Path:
    """A temporary name next to ``path``, for this write alone: other processes may be writing too."""
    return path.with_name(f"{path.name}.{os.getpid()}-{uuid.uuid4().hex[:8]}.tmp")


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
        tmp = _tmp(path)
        tmp.write_bytes(data)
        os.replace(tmp, path)

    def add_base(self, base: BaseIdentity) -> str:
        self._write_once(self.root / "bases" / f"{base.id}.json", canonical(asdict(base)))
        return base.id

    def base(self, base_id: str) -> BaseIdentity:
        return BaseIdentity(**strict_load((self.root / "bases" / f"{base_id}.json").read_text()))

    def add_artifact(self, path: str | Path) -> str:
        """Copy a file into the registry and return its digest.

        The copy gets its final name only when it is complete and matches the digest. A stored
        copy that does not match (altered, or cut off by an older version) is replaced."""
        d = sha256_file(path)
        dest = self.root / "artifacts" / d.replace(":", "_")
        if dest.exists() and sha256_file(dest) == d:
            return d
        tmp = _tmp(dest)
        try:
            shutil.copyfile(path, tmp)
            if sha256_file(tmp) != d:
                raise OSError(f"artifact copy of {path} does not match its digest")
            os.replace(tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)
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
        """Where a v1 candidate is stored. Only an id of the form ``CandidateIdentity.id`` makes
        is accepted, so an id cannot name a file outside the registry."""
        from .identity import CANDIDATE_ID

        if not isinstance(cand_id, str) or not CANDIDATE_ID.fullmatch(cand_id):
            raise ValueError(f"{cand_id!r} is not a candidate id (name@12 hex digits)")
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

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        """Reading the log, deciding and writing are one step: no other process or thread writes meanwhile.

        A file system without locks raises ``OSError``, so nothing is written unprotected."""
        with open(self.reg.root / "deployments.lock", "a+b") as f:
            while not os_lock(f, True):
                time.sleep(0.01)
            try:
                yield
            finally:
                os_lock(f, False)

    def _rows(self) -> list[dict]:
        """Every complete row. Rows end with a newline; text after the last newline is a write
        that did not finish (a crash or a full disk) and is not a row. Lines are split at
        ``\\n`` only: rows are written in ASCII, and other line separators may stand in older
        rows' strings."""
        if not self.log.exists():
            return []
        lines = self.log.read_bytes().decode().split("\n")
        return [strict_load(x) for x in lines[:-1] if x.strip()]

    def history(self, alias: str) -> list[dict]:
        return [r for r in self._rows() if r["alias"] == alias]

    def current(self, alias: str) -> str | None:
        h = self.history(alias)
        return h[-1]["candidate"] if h else None

    def deployed(self, alias: str) -> Any:
        """The ``CandidateIdentity`` deployed under ``alias``, or None. It is re-read from the
        registry, its artifacts re-checked, and its digest must equal the digest logged when it
        was deployed: the id is a short name, the digest is the identity."""
        h = self.history(alias)
        if not h or h[-1]["candidate"] is None:
            return None
        ident = self.reg.get_candidate(h[-1]["candidate"])
        if ident.digest != h[-1].get("candidate_digest"):
            raise ValueError(f"{alias}: the stored candidate is not the one that was deployed (digest differs)")
        return ident

    def _stack(self, alias: str) -> list[dict]:
        """The promotions of ``alias`` still in force, the current one last: a promotion adds
        one, a rollback takes the last one off."""
        stack: list[dict] = []
        for r in self.history(alias):
            if r["action"] != "rollback":
                stack.append(r)
                continue
            if stack:
                stack.pop()
            if r["candidate"] != (stack[-1]["candidate"] if stack else None):
                raise ValueError(f"{self.log}: a rollback of {alias} does not follow from the promotions before it")
        return stack

    def _append(self, row: dict) -> None:
        """Add one row; called under the lock. A row left unfinished by an earlier crash is moved
        to ``deployments.jsonl.torn`` first, so it neither joins this row nor is lost. If this
        write fails, the log is cut back to its old length."""
        data = (
            json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False) + "\n"
        ).encode()
        with open(self.log, "a+b") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            if size:
                f.seek(size - 1)
                if f.read(1) != b"\n":
                    f.seek(0)
                    whole = f.read()
                    keep = whole.rfind(b"\n") + 1
                    with open(self.log.with_name(self.log.name + ".torn"), "ab") as t:
                        t.write(whole[keep:] + b"\n")
                    f.truncate(keep)
                    size = keep
            try:
                f.seek(0, os.SEEK_END)
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            except BaseException:
                f.truncate(size)
                raise

    def used_requests(self) -> set[str]:
        return {r["request_digest"] for r in self._rows() if r.get("request_digest")}

    def promote(self, alias: str, verified: Any, now: float | None = None) -> dict:
        """Point ``alias`` at a candidate. Accepts only a ``VerifiedPromotion`` that
        ``promotion.verify_promotion`` issued in this process, for this registry, and whose
        request has not expired at ``now`` (default: the clock). Decision integrity, signer role,
        policy, freshness, complete candidate identity and the approver's signature are checked
        there, not assumed. Here the candidate is re-read and its digest must still be the
        approved one. A promotion request is used once.

        Withdrawn keys, approvers or policies are not re-checked here: verify and promote
        together, not hours apart."""
        from .promotion import PromotionRefused, VerifiedPromotion, issued

        if not isinstance(verified, VerifiedPromotion) or not issued(verified):
            raise TypeError("promote() takes a VerifiedPromotion that verify_promotion() returned")
        now = time.time() if now is None else now
        why = []
        if verified.alias != alias:
            why.append(f"verified promotion is for alias {verified.alias!r}")
        if verified.registry != str(self.reg.root.resolve()):
            why.append("verified promotion was checked against another registry")
        if not (isinstance(now, (int, float)) and math.isfinite(now)) or not now < verified.expires_at:
            why.append("promotion request expired before promotion")
        if why:
            raise PromotionRefused(why)
        with self._locked():
            if verified.request_digest in self.used_requests():
                raise PromotionRefused(["this promotion request was already used"])
            ident = self.reg.get_candidate(verified.candidate_id)  # still complete and intact now
            if ident.digest != verified.candidate_digest:
                raise PromotionRefused(["the stored candidate is not the approved one (digest differs)"])
            row = verified.record() | {
                "action": "promote",
                "previous": self.current(alias),
                "at": time.time(),
            }
            self._append(row)
            return row

    def rollback(self, alias: str, approver: str, reason: str) -> dict:
        """Undo the promotion in force: ``alias`` returns to the candidate that was deployed before
        it, after checking that its records still verify. Repeated rollbacks go back one promotion
        at a time; after the first one is undone nothing is deployed (``current`` is None), and a
        further rollback raises ``LookupError``.

        **Not authenticated.** Anyone who can call this can roll back, and ``approver`` is a name
        the caller gives: the row records ``"authenticated": false``. Automatic or empty names and
        an empty reason are refused. The candidate it returns to is re-checked against its stored
        files and logged digest, but not against keys, approvers or policies withdrawn since it was
        deployed. Local bookkeeping only: in Noetform, IntelligenceOS owns rollback decisions and
        their authorisation; this records one it made."""
        from .identity import person
        from .promotion import automatic

        who = person(approver)
        if who is None or automatic(who):
            raise PermissionError(f"rollback needs a named person, not {approver!r}")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("rollback needs a reason")
        with self._locked():
            stack = self._stack(alias)
            if not stack:
                raise LookupError(f"{alias} has no deployment to roll back")
            undone = stack.pop()
            back = stack[-1] if stack else None
            if back is not None:
                ident = self.reg.get_candidate(back["candidate"])  # complete, canonical, artifacts verify
                if ident.digest != back.get("candidate_digest"):
                    raise OSError("previous candidate's identity changed since it was deployed")
            row = {
                "alias": alias,
                "candidate": back["candidate"] if back else None,
                "candidate_digest": back["candidate_digest"] if back else None,
                "action": "rollback",
                "from": undone["candidate"],
                "previous": stack[-2]["candidate"] if len(stack) > 1 else None,
                "approver": approver,
                "authenticated": False,
                "reason": reason,
                "at": time.time(),
            }
            self._append(row)
            return row
