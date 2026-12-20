"""Adapter over the ComputeMesh CLI, ``computemesh.cli/v1`` JSON (checked against rc/1.3, e9a6df3).

Experimental. Fixes source finding NS-04.

ComputeMesh's idempotent submit returns the **existing** job for a repeated
``request_id`` and does not compare the new spec with the original
(``docs/integration-spec.md`` §6.4). Campaign III derived the key from the job name,
command, task count and input *paths*, so an experiment with changed input files,
resources, timeout or environment could silently get the old job back.

Here the key is the digest of a canonical **workload manifest**
(``neuralsurgeon.workload/v1``) that binds:

- the command template and index range;
- every input by **content** (a SHA-256 over each file's bytes and relative path) and its
  destination;
- collect patterns and the output limit;
- resources: CPUs, memory reservation, minimum memory, GPUs, VRAM, required tags;
- timeout, attempts, environment (names and values; secrets are refused);
- isolation (``native`` or ``broker``) and, for the broker, the policy digest and the
  egress, credential and MCP entries the job is authorised against;
- an optional ``identity`` dict (e.g. candidate digest, dataset digest, seed) the caller
  wants bound into the key.

Any change produces a new key, so a modified experiment is a new job. Results are read
from the single JSON document ``--json`` prints (``submitted`` / ``job`` / ``error``),
never from the human text. The admin token is read by ``cmesh`` from
``CMESH_ADMIN_TOKEN``; it is never put on the command line, written or logged.

Not available in ComputeMesh 1.3, and therefore not done here (interface requests in
docs/research/NOETFORM_INTERFACE_NOTES.md): outputs are collected **only when a task
exits 0**, so diagnostic artifacts of a failed training run cannot be collected. This
adapter does not disguise a failed workload as a success to get its files.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA = "computemesh.cli/v1"
WORKLOAD_SCHEMA = "neuralsurgeon.workload/v1"
SECRET_NAME = re.compile(r"(?i)token|secret|password|passwd|api[_-]?key|credential|private[_-]?key")


def binary() -> str:
    b = os.environ.get("CMESH_BIN") or shutil.which("cmesh")
    if not b:
        raise FileNotFoundError("cmesh not found: set CMESH_BIN or put it on PATH")
    return b


def tree_digest(path: Path) -> str:
    """SHA-256 over a file, or over every file of a directory as ``relpath\\0sha256\\n`` lines,
    sorted. Symlinks are refused (ComputeMesh refuses them in outputs; inputs should be explicit)."""
    path = Path(path)
    if path.is_symlink():
        raise ValueError(f"{path}: symlinks are not hashed; pass the target")
    if path.is_file():
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return "sha256:" + h.hexdigest()
    if not path.is_dir():
        raise FileNotFoundError(path)
    lines = []
    for p in sorted(path.rglob("*")):
        if p.is_symlink():
            raise ValueError(f"{p}: symlinks are not hashed; pass the target")
        if p.is_file():
            lines.append(f"{p.relative_to(path).as_posix()}\0{tree_digest(p)}\n")
    return "sha256:" + hashlib.sha256("".join(lines).encode()).hexdigest()


@dataclass
class Job:
    name: str
    command: list[str]  # template; {i} is the task index
    tasks: int = 1
    inputs: list[str] = field(default_factory=list)  # PATH[:DEST]
    collect: list[str] = field(default_factory=lambda: ["out/**"])
    cpus: int = 1
    mem_mib: int = 0
    min_mem_mib: int = 0
    gpus: int = 0
    vram_mib: int = 0
    require: list[str] = field(default_factory=list)
    timeout_s: int | None = None
    attempts: int = 2
    env: dict[str, str] = field(default_factory=dict)
    isolation: str = "native"  # "native" or "broker"
    broker_policy: str | None = None  # sha256 digest, required with isolation="broker"
    broker_network: list[str] = field(default_factory=list)
    broker_credentials: list[str] = field(default_factory=list)
    broker_mcp: list[str] = field(default_factory=list)
    identity: dict[str, Any] = field(default_factory=dict)  # candidate/dataset digests, seed, ...

    def problems(self) -> list[str]:
        p = []
        if not self.name or not self.command:
            p.append("name and command are required")
        if self.tasks < 1:
            p.append("tasks must be >= 1")
        if any(SECRET_NAME.search(k) for k in self.env):
            p.append("secrets must not be passed through --env; use the worker's own environment or the broker")
        if self.isolation not in ("native", "broker"):
            p.append("isolation must be native or broker")
        if self.isolation == "broker" and not (
            self.broker_policy and re.fullmatch(r"sha256:[0-9a-f]{64}", self.broker_policy)
        ):
            p.append("isolation=broker needs the broker policy digest it is authorised against")
        if self.isolation == "native" and (
            self.broker_policy or self.broker_network or self.broker_credentials or self.broker_mcp
        ):
            p.append("broker options given without isolation=broker")
        if self.vram_mib and not self.gpus:
            p.append("vram needs gpus")
        if len(self.collect) > 64:
            p.append("at most 64 collect patterns")
        return p

    def _inputs(self) -> list[dict]:
        out = []
        for spec in self.inputs:
            src, _, dest = spec.partition(":")
            path = Path(src)
            out.append({"dest": dest or path.name, "digest": tree_digest(path)})
        return sorted(out, key=lambda x: x["dest"])

    def manifest(self) -> dict:
        """The canonical workload manifest the request id is derived from."""
        return {
            "schema": WORKLOAD_SCHEMA,
            "name": self.name,
            "command": list(self.command),
            "range": [0, self.tasks - 1],
            "inputs": self._inputs(),
            "collect": sorted(self.collect),
            "resources": {
                "cpus": self.cpus,
                "mem_mib": self.mem_mib,
                "min_mem_mib": self.min_mem_mib,
                "gpus": self.gpus,
                "vram_mib": self.vram_mib,
                "require": sorted(self.require),
            },
            "timeout_s": self.timeout_s,
            "attempts": self.attempts,
            "env": dict(sorted(self.env.items())),
            "isolation": {
                "mode": self.isolation,
                "broker_policy": self.broker_policy,
                "network": sorted(self.broker_network),
                "credentials": sorted(self.broker_credentials),
                "mcp": sorted(self.broker_mcp),
            },
            "identity": self.identity,
        }

    def digest(self) -> str:
        data = json.dumps(self.manifest(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return "sha256:" + hashlib.sha256(data.encode()).hexdigest()

    def request_id(self) -> str:
        """Idempotency key: same workload -> same key; any material change -> new key. At most 128 bytes."""
        slug = re.sub(r"[^A-Za-z0-9._-]", "-", self.name)[:40]
        return f"ns-{slug}-{self.digest()[7:39]}"

    def argv(self, *, wait: bool = False) -> list[str]:
        p = self.problems()
        if p:
            raise ValueError("; ".join(p))
        a = [
            binary(),
            "submit",
            "--json",
            "--name",
            self.name,
            "--range",
            f"0:{self.tasks - 1}",
            "--cpus",
            str(self.cpus),
            "--mem",
            str(self.mem_mib),
            "--attempts",
            str(self.attempts),
            "--request-id",
            self.request_id(),
            "--isolation",
            self.isolation,
        ]
        if wait:
            a.append("--wait")
        if self.min_mem_mib:
            a += ["--min-mem", str(self.min_mem_mib)]
        if self.gpus:
            a += ["--gpus", str(self.gpus)]
        if self.vram_mib:
            a += ["--vram", str(self.vram_mib)]
        if self.timeout_s:
            a += ["--timeout", str(self.timeout_s)]
        if self.broker_policy:
            a += ["--broker-policy", self.broker_policy]
        for x in self.broker_network:
            a += ["--broker-network", x]
        for x in self.broker_credentials:
            a += ["--broker-credential", x]
        for x in self.broker_mcp:
            a += ["--broker-mcp", x]
        for t in self.require:
            a += ["--require", t]
        for i in self.inputs:
            a += ["--input", i]
        for c in self.collect:
            a += ["--collect", c]
        for k, v in self.env.items():
            a += ["--env", f"{k}={v}"]
        return [*a, "--", *self.command]


class ComputeMeshError(RuntimeError):
    pass


def parse_document(stdout: str, expected: set[str]) -> dict:
    """Parse the one JSON document ``--json`` prints. Refuses anything else.

    An ``error`` document, an unknown schema, a missing document (usage errors print none)
    or an unexpected ``kind`` raises :class:`ComputeMeshError`."""
    text = stdout.strip()
    if not text:
        raise ComputeMeshError("no JSON document on stdout (usage error, or an old cmesh without --json)")
    if "\n" in text:
        raise ComputeMeshError("more than one line on stdout: not a computemesh.cli/v1 document")
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as e:
        raise ComputeMeshError(f"stdout is not JSON: {e}") from e
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise ComputeMeshError(f"unsupported schema {doc.get('schema') if isinstance(doc, dict) else None!r}")
    if doc.get("kind") == "error":
        raise ComputeMeshError(f"cmesh: {doc.get('error')}")
    if doc.get("kind") not in expected:
        raise ComputeMeshError(f"unexpected document kind {doc.get('kind')!r}")
    return doc


@dataclass(frozen=True)
class Outcome:
    """A finished job, read from a ``job`` document. ``ok`` only when every task succeeded,
    none was cancelled, and the outcome is durable."""

    job_id: int
    state: str
    total: int
    succeeded: int
    failed: int
    cancelled: int
    durable: bool
    workload_digest: str

    @property
    def ok(self) -> bool:
        return (
            self.state == "succeeded"
            and self.durable
            and self.succeeded == self.total
            and self.failed == 0
            and self.cancelled == 0
        )


def outcome(doc: dict, workload_digest: str) -> Outcome:
    j = doc.get("job")
    if not isinstance(j, dict):
        raise ComputeMeshError("document has no job")
    for k in ("id", "state", "finished", "durable", "total", "succeeded", "failed", "cancelled"):
        if k not in j:
            raise ComputeMeshError(f"job document lacks {k!r}")
    if not j["finished"]:
        raise ComputeMeshError("job is not finished")
    return Outcome(
        job_id=int(j["id"]),
        state=str(j["state"]),
        total=int(j["total"]),
        succeeded=int(j["succeeded"]),
        failed=int(j["failed"]),
        cancelled=int(j["cancelled"]),
        durable=bool(j["durable"]),
        workload_digest=workload_digest,
    )


def _env_ok() -> None:
    for k in ("CMESH_FINGERPRINT", "CMESH_ADMIN_TOKEN"):
        if not os.environ.get(k):
            raise OSError(f"{k} is not set")


def submit(job: Job, *, wait: bool = False, timeout_s: float | None = None) -> dict:
    """Submit. Returns the ``submitted`` document (with the finished ``job`` when ``wait``).

    ``timeout_s`` bounds the CLI call: ComputeMesh notes that ``--wait`` can wait forever if
    the coordinator never commits the finish mark."""
    _env_ok()
    p = subprocess.run(job.argv(wait=wait), capture_output=True, text=True, check=False, timeout=timeout_s)
    doc = parse_document(p.stdout, {"submitted"})
    if not wait and p.returncode != 0:
        raise ComputeMeshError(f"cmesh submit exited {p.returncode}")
    return doc


def wait(job_id: int, workload_digest: str, *, timeout_s: float | None = None) -> Outcome:
    _env_ok()
    p = subprocess.run(
        [binary(), "wait", str(job_id), "--json"], capture_output=True, text=True, check=False, timeout=timeout_s
    )
    return outcome(parse_document(p.stdout, {"job"}), workload_digest)


def cancel(job_id: int) -> dict:
    _env_ok()
    p = subprocess.run([binary(), "cancel", str(job_id), "--json"], capture_output=True, text=True, check=False)
    return parse_document(p.stdout, {"cancelled"})


def fetch(job_id: int, dest: Path, result: Outcome | None = None) -> Path:
    """Fetch outputs. Refuses unless ``result`` shows a durable, fully successful job, since
    ComputeMesh publishes outputs of successful tasks only and a partial set is not a result.
    (``fetch`` has no ``--json`` in 1.3; only its exit code is used.)"""
    if result is None or not result.ok or result.job_id != job_id:
        raise ComputeMeshError("fetch needs the durable, fully successful outcome of this job")
    dest.mkdir(parents=True, exist_ok=True)
    p = subprocess.run([binary(), "fetch", str(job_id), str(dest)], capture_output=True, text=True, check=False)
    if p.returncode != 0:
        raise ComputeMeshError(f"cmesh fetch exited {p.returncode}")
    return dest
