"""Adapter over the ComputeMesh CLI (checked against cmesh 1.2.1, commit 4108eea).

Builds ``cmesh submit`` invocations for independent candidate jobs (one task per
index), e.g. one calibration or evaluation arm per index. The admin token is read
by ``cmesh`` from ``CMESH_ADMIN_TOKEN`` in the environment: it is never put on the
command line, written to a file or logged here. ``--mem`` is a reservation used for
placement, not an operating-system limit, so the job itself must still run the
NeuralSurgeon memory check before loading a model.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path


def binary() -> str:
    b = os.environ.get("CMESH_BIN") or shutil.which("cmesh")
    if not b:
        raise FileNotFoundError("cmesh not found: set CMESH_BIN or put it on PATH")
    return b


@dataclass
class Job:
    name: str
    command: list[str]  # template; {i} is the task index
    tasks: int = 1
    inputs: list[str] = field(default_factory=list)  # PATH[:DEST]
    collect: list[str] = field(default_factory=lambda: ["out/**"])
    cpus: int = 1
    mem_mib: int = 0
    require: list[str] = field(default_factory=list)
    timeout_s: int | None = None
    attempts: int = 2
    env: dict[str, str] = field(default_factory=dict)

    def request_id(self) -> str:
        """Deterministic idempotency key: resubmitting the same job returns the existing one."""
        h = hashlib.sha256(repr((self.name, self.command, self.tasks, sorted(self.inputs))).encode()).hexdigest()
        return f"ns-{self.name[:40]}-{h[:24]}"

    def argv(self) -> list[str]:
        if any(re.search(r"(?i)token|secret|password", k) for k in self.env):
            raise ValueError("secrets must not be passed through --env; use the worker's own environment")
        a = [
            binary(),
            "submit",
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
        ]
        if self.timeout_s:
            a += ["--timeout", str(self.timeout_s)]
        for t in self.require:
            a += ["--require", t]
        for i in self.inputs:
            a += ["--input", i]
        for c in self.collect:
            a += ["--collect", c]
        for k, v in self.env.items():
            a += ["--env", f"{k}={v}"]
        return [*a, "--", *self.command]


def submit(job: Job, wait: bool = False) -> str:
    """Submit; returns the job id printed by cmesh. Needs CMESH_COORDINATOR, CMESH_FINGERPRINT, CMESH_ADMIN_TOKEN."""
    for k in ("CMESH_FINGERPRINT", "CMESH_ADMIN_TOKEN"):
        if not os.environ.get(k):
            raise OSError(f"{k} is not set")
    argv = job.argv()
    if wait:
        argv.insert(2, "--wait")
    p = subprocess.run(argv, capture_output=True, text=True, check=False)
    if p.returncode != 0:
        raise RuntimeError(f"cmesh submit failed ({p.returncode}): {p.stderr.strip()[:400]}")
    m = re.search(r"\bjob[\s:#]+(\d+)", p.stdout + p.stderr, flags=re.I)
    if not m:
        raise RuntimeError(f"could not read a job id from cmesh output: {p.stdout.strip()[:200]}")
    return m.group(1)


def fetch(job_id: str, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    p = subprocess.run([binary(), "fetch", job_id, str(dest)], capture_output=True, text=True, check=False)
    if p.returncode != 0:
        raise RuntimeError(f"cmesh fetch failed: {p.stderr.strip()[:400]}")
    return dest
