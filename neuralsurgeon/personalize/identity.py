"""Complete executable identity of a personalization candidate (schema ``neuralsurgeon.intervention/v1``).

Fixes source finding NS-01. A Campaign III manifest (``InterventionSpec``, here called v0)
named the base weights and some artifacts, but not everything that decides the model's
output: the winning ``extraction-lora+retrieval`` record listed the catalog and **not the
trained adapter**, so evidence bound to that manifest did not identify what produced it.

A v1 identity binds every component that can change an output:

- the base: model, revision, weight digest **and** tokenizer digest;
- each constituent operation (``prompt``, ``retrieval``, ``adapter``, ``steering``,
  ``weight_delta``, ``gated_memory``) with every artifact its kind requires, by digest,
  and its parameters;
- the runtime: library versions, dtype, device class, chat-template digest and the
  generation parameters (sampling requires a seed).

The evaluation (dataset, references, policy) is not part of the candidate: it is bound
next to it in an :class:`EvidenceBinding`, so the same candidate can be evaluated twice
and evidence for one dataset or policy cannot be reused for another.

The kind of a candidate is derived from its operations, never declared: two or more
operations make it ``hybrid``, and a hybrid carries the restrictions of every
constituent (NS-03). A record is refused when anything required is missing.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from .registry import canonical, strict_load

SCHEMA = "neuralsurgeon.intervention/v1"
EVIDENCE_SCHEMA = "neuralsurgeon.evidence-binding/v1"

DIGEST = re.compile(r"^sha256:[0-9a-f]{64}\Z")
#: a candidate name is used in a file name: letters, digits and ``._+-``, starting with a letter or digit
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,99}")
#: a candidate id as ``CandidateIdentity.id`` makes it: name, ``@``, 12 hex digits of the digest
CANDIDATE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,99}@[0-9a-f]{12}")


def person(name: object) -> str | None:
    """A name of a person or process as compared in checks: NFKC, case-folded, outer spaces removed.

    None when it is not a non-empty text or holds an invisible, control or line-separating
    character (Unicode categories C and Z other than the plain space), which make two
    different-looking names equal or two equal-looking names different."""
    if not isinstance(name, str):
        return None
    n = unicodedata.normalize("NFKC", name).casefold().strip()
    if not n or any(unicodedata.category(ch)[0] in "CZ" and ch != " " for ch in n):
        return None
    return n


#: artifacts each operation kind must bind (role -> digest)
REQUIRED_ARTIFACTS: dict[str, tuple[str, ...]] = {
    "prompt": ("prompt_template",),
    "retrieval": ("store", "retrieval_config"),
    "adapter": ("adapter_weights", "adapter_config"),
    "steering": ("vector",),
    "weight_delta": ("delta",),
    "gated_memory": ("memory",),
}
OP_KINDS = tuple(REQUIRED_ARTIFACTS)

#: operations whose artifacts change the network's computation (weights, activations or a
#: neural store read by similarity). Data rules for model artifacts apply to all of them.
NEURAL_KINDS = frozenset({"adapter", "weight_delta", "gated_memory", "steering"})
#: operations that write learned parameters
WEIGHT_KINDS = frozenset({"adapter", "weight_delta"})

RUNTIME_REQUIRED = ("library_versions", "dtype", "device_class", "chat_template_digest", "generation")
GENERATION_REQUIRED = ("max_new_tokens", "do_sample")


def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


@dataclass(frozen=True)
class Operation:
    kind: str
    artifacts: dict[str, str] = field(default_factory=dict)  # role -> sha256 digest
    params: dict[str, Any] = field(default_factory=dict)

    def manifest(self) -> dict:
        return {"kind": self.kind, "artifacts": dict(self.artifacts), "params": dict(self.params)}


@dataclass(frozen=True)
class Runtime:
    library_versions: dict[str, str]  # e.g. {"torch": "2.16.0", "transformers": "5.27.1", "peft": "0.22.0"}
    dtype: str
    device_class: str  # e.g. "cpu-x86_64", "cuda-sm90"
    chat_template_digest: str
    generation: dict[str, Any]  # max_new_tokens, do_sample, temperature?, top_p?, seed?

    def manifest(self) -> dict:
        return {
            "library_versions": dict(self.library_versions),
            "dtype": self.dtype,
            "device_class": self.device_class,
            "chat_template_digest": self.chat_template_digest,
            "generation": dict(self.generation),
        }


@dataclass(frozen=True)
class CandidateIdentity:
    name: str
    base: dict[str, str]  # model, revision, weights_digest, tokenizer_digest
    operations: tuple[Operation, ...]
    runtime: Runtime
    producer: str
    data_classes: tuple[str, ...] = ()
    reversible: str = "detach"
    parent: str | None = None

    @property
    def kinds(self) -> tuple[str, ...]:
        """Constituent operation kinds, sorted, duplicates kept."""
        return tuple(sorted(op.kind for op in self.operations))

    @property
    def kind(self) -> str:
        """Derived, never declared: none, the single operation's kind, or hybrid."""
        if not self.operations:
            return "none"
        return self.operations[0].kind if len(self.operations) == 1 else "hybrid"

    def manifest(self) -> dict:
        return {
            "schema": SCHEMA,
            "name": self.name,
            "base": dict(self.base),
            "operations": [op.manifest() for op in self.operations],
            "runtime": self.runtime.manifest(),
            "producer": self.producer,
            "data_classes": sorted(self.data_classes),
            "reversible": self.reversible,
            "parent": self.parent,
        }

    def manifest_bytes(self) -> bytes:
        return canonical(self.manifest())

    @property
    def digest(self) -> str:
        return "sha256:" + hashlib.sha256(self.manifest_bytes()).hexdigest()

    @property
    def id(self) -> str:
        return f"{self.name}@{self.digest[7:19]}"

    def artifact_digests(self) -> list[str]:
        out = [self.base.get("weights_digest", ""), self.base.get("tokenizer_digest", "")]
        out.append(self.runtime.chat_template_digest)
        for op in self.operations:
            out.extend(op.artifacts.values())
        return out

    def problems(self) -> list[str]:
        """Everything that keeps this record from identifying an executable candidate. Empty means complete."""
        p: list[str] = []
        if not self.name or not isinstance(self.name, str):
            p.append("name missing")
        elif not NAME.fullmatch(self.name):
            p.append("name may hold only letters, digits and ._+- (at most 100), starting with a letter or digit")
        for k in ("model", "revision", "weights_digest", "tokenizer_digest"):
            if not self.base.get(k):
                p.append(f"base.{k} missing")
        for k in ("weights_digest", "tokenizer_digest"):
            v = self.base.get(k)
            if v and not DIGEST.match(v):
                p.append(f"base.{k} is not a sha256 digest")
        if person(self.producer) in (None, "unknown"):
            p.append("producer missing, or holds invisible or control characters")
        if self.reversible not in ("detach", "rebuild", "none"):
            p.append("reversible must be detach, rebuild or none")
        for i, op in enumerate(self.operations):
            if op.kind not in OP_KINDS:
                p.append(f"operations[{i}]: unknown kind {op.kind!r}")
                continue
            for role in REQUIRED_ARTIFACTS[op.kind]:
                if role not in op.artifacts:
                    p.append(f"operations[{i}] ({op.kind}): artifact {role!r} missing")
            for role, d in op.artifacts.items():
                if not isinstance(d, str) or not DIGEST.match(d):
                    p.append(f"operations[{i}] ({op.kind}): artifact {role!r} is not a sha256 digest")
            for k, v in op.params.items():
                if isinstance(v, float) and not math.isfinite(v):
                    p.append(f"operations[{i}] ({op.kind}): param {k!r} is not finite")
        rt = self.runtime
        for k in RUNTIME_REQUIRED:
            if not getattr(rt, k):
                p.append(f"runtime.{k} missing")
        if rt.chat_template_digest and not DIGEST.match(rt.chat_template_digest):
            p.append("runtime.chat_template_digest is not a sha256 digest")
        for lib in ("torch", "transformers"):
            if lib not in (rt.library_versions or {}):
                p.append(f"runtime.library_versions.{lib} missing")
        g = rt.generation or {}
        for k in GENERATION_REQUIRED:
            if k not in g:
                p.append(f"runtime.generation.{k} missing")
        if "do_sample" in g and not isinstance(g["do_sample"], bool):
            p.append("runtime.generation.do_sample must be true or false")
        if g.get("do_sample") is True and not _integer(g.get("seed")):
            p.append("runtime.generation: sampling requires an integer seed")
        if "seed" in g and g["seed"] is not None and not _integer(g["seed"]):
            p.append("runtime.generation.seed must be an integer")
        if "max_new_tokens" in g and not (_integer(g["max_new_tokens"]) and g["max_new_tokens"] > 0):
            p.append("runtime.generation.max_new_tokens must be a positive integer")
        for k, v in g.items():
            if isinstance(v, float) and not math.isfinite(v):
                p.append(f"runtime.generation.{k} is not finite")
        # detaching an unmerged adapter is exact; a weight delta written into the weights is not
        if self.reversible == "detach" and any(op.kind == "weight_delta" for op in self.operations):
            p.append("a candidate with a weight_delta cannot claim reversible=detach")
        return p

    @classmethod
    def from_manifest(cls, m: dict) -> CandidateIdentity:
        """Strict: unknown or missing top-level keys are refused."""
        keys = {
            "schema",
            "name",
            "base",
            "operations",
            "runtime",
            "producer",
            "data_classes",
            "reversible",
            "parent",
        }
        if m.get("schema") != SCHEMA:
            raise ValueError(f"not a {SCHEMA} record (schema {m.get('schema')!r})")
        if set(m) != keys:
            raise ValueError(f"unexpected or missing keys: {sorted(set(m) ^ keys)}")
        ops = []
        for o in m["operations"]:
            if set(o) != {"kind", "artifacts", "params"}:
                raise ValueError(f"operation keys {sorted(o)}")
            ops.append(Operation(o["kind"], dict(o["artifacts"]), dict(o["params"])))
        r = m["runtime"]
        rk = {"library_versions", "dtype", "device_class", "chat_template_digest", "generation"}
        if set(r) != rk:
            raise ValueError(f"runtime keys {sorted(set(r) ^ rk)}")
        return cls(
            name=m["name"],
            base=dict(m["base"]),
            operations=tuple(ops),
            runtime=Runtime(**r),
            producer=m["producer"],
            data_classes=tuple(m["data_classes"]),
            reversible=m["reversible"],
            parent=m["parent"],
        )

    @classmethod
    def from_bytes(cls, data: bytes) -> CandidateIdentity:
        ident = cls.from_manifest(strict_load(data.decode()))
        if ident.manifest_bytes() != data:
            raise ValueError("manifest bytes are not canonical: re-serialisation differs")
        return ident


@dataclass(frozen=True)
class EvidenceBinding:
    """What one piece of evidence was measured on: candidate, dataset, references, scorer, policy.

    Evidence is reusable only for the exact tuple: a changed dataset, reference set, scorer
    configuration or policy is different evidence."""

    candidate_digest: str
    dataset_digest: str
    references_digest: str
    predictions_digest: str
    scorer: dict[str, Any]  # name, version, configuration
    policy_digest: str
    evaluator: str  # who ran the scoring; must differ from the candidate's producer

    def manifest(self) -> dict:
        return {
            "schema": EVIDENCE_SCHEMA,
            "candidate_digest": self.candidate_digest,
            "dataset_digest": self.dataset_digest,
            "references_digest": self.references_digest,
            "predictions_digest": self.predictions_digest,
            "scorer": dict(self.scorer),
            "policy_digest": self.policy_digest,
            "evaluator": self.evaluator,
        }

    @property
    def digest(self) -> str:
        return "sha256:" + hashlib.sha256(canonical(self.manifest())).hexdigest()

    def problems(self, candidate: CandidateIdentity) -> list[str]:
        p = []
        if self.candidate_digest != candidate.digest:
            p.append("evidence is bound to a different candidate digest")
        for k in ("dataset_digest", "references_digest", "predictions_digest", "policy_digest"):
            if not DIGEST.match(getattr(self, k) or ""):
                p.append(f"{k} missing or not a sha256 digest")
        if not self.scorer.get("name") or not self.scorer.get("version"):
            p.append("scorer name and version required")
        if person(self.evaluator) is None or person(self.evaluator) == person(candidate.producer):
            p.append("evaluator must be named and differ from the candidate's producer")
        return p


def _integer(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def legacy_problems(manifest: dict) -> list[str]:
    """Why a Campaign III (v0, ``InterventionSpec``) manifest cannot be promoted or planned on."""
    p = ["legacy v0 manifest: does not bind tokenizer, runtime or generation parameters (NS-01)"]
    kind = manifest.get("kind")
    arts = manifest.get("artifacts", {})
    if kind in ("adapter", "hybrid") and not ({"adapter", "adapter_weights"} & set(arts)):
        p.append(f"kind {kind!r} without an adapter artifact: the trained weights are not identified")
    return p
