"""Model Context Protocol server: lets a coding agent read recorded runs, their
findings and statistics, and (opt-in) operate on live training.

    neuralsurgeon mcp runs                    # read-only (the agent may still propose)
    neuralsurgeon mcp runs --allow-surgery    # also lets the agent change running training
    neuralsurgeon mcp runs --allow-surgery --policy policy.json   # ...within limits

A policy limits what the agent may do (see `SurgeryPolicy`)::

    {"ops": {"lr_scale": {"value": [0.01, 1.0]}, "clip": {"max_norm": [0.1, 10]},
             "pause": {}, "resume": {}},
     "params": ["*lora_*"], "max_interventions": 5, "require_reason": true}

Every proposal and surgery call, with the agent's reason and evidence, the
policy's verdict and the result, is appended to ``<run>/agent_journal.jsonl``.

Register it with an MCP client, e.g. Claude Code:

    claude mcp add neuralsurgeon -- neuralsurgeon mcp /abs/path/to/runs

Standard library only: JSON-RPC 2.0, one message per line on stdin/stdout.
Every path an agent passes is resolved inside the runs directory.
"""

from __future__ import annotations

import fnmatch
import json
import math
import sys
import time
import traceback
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .server import App

PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
SEVERITIES = ("info", "warning", "error")


def _clean(v):
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return _clean(v.tolist())
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return round(f, 6) if math.isfinite(f) else None if math.isnan(f) else ("inf" if f > 0 else "-inf")
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, Path):
        return str(v)
    return v


def _downsample(steps: np.ndarray, values: np.ndarray, n: int) -> dict:
    """At most n points; keeps the first non-finite value and the extremes visible."""
    steps, values = np.asarray(steps), np.asarray(values, dtype=float)
    if len(steps) <= n:
        return {"steps": steps, "values": values}
    keep = set(np.linspace(0, len(steps) - 1, n).round().astype(int).tolist())
    bad = np.nonzero(~np.isfinite(values))[0]
    if len(bad):
        keep.add(int(bad[0]))
    fin = np.isfinite(values)
    if fin.any():
        keep.add(int(np.nanargmax(np.where(fin, values, np.nan))))
        keep.add(int(np.nanargmin(np.where(fin, values, np.nan))))
    idx = np.array(sorted(keep), dtype=np.int64)
    return {"steps": steps[idx], "values": values[idx], "note": f"downsampled from {len(steps)} points"}


_PARAM_OPS = ("lr_scale", "freeze", "unfreeze", "clip")


class SurgeryPolicy:
    """Limits on what an agent may change through the MCP server.

    ``ops`` maps each allowed operation to bounds for its numeric arguments
    (``{"value": [lo, hi]}``); an operation not listed is refused. ``params``
    lists globs that every ``params`` pattern the agent sends must match
    (``"*lora_*"``); an operation that would select all parameters (no
    ``params``) is then refused. ``max_interventions`` caps applied
    operations per run (pause and resume do not count). ``require_reason``
    (default true) refuses calls without a reason.
    """

    def __init__(self, spec: dict):
        allowed = {"ops", "params", "max_interventions", "require_reason"}
        extra = set(spec) - allowed
        if extra:
            raise ValueError(f"unknown policy keys {sorted(extra)}; allowed: {sorted(allowed)}")
        self.ops: dict[str, dict] = {str(k): dict(v or {}) for k, v in (spec.get("ops") or {}).items()}
        self.params: list[str] | None = list(spec["params"]) if spec.get("params") else None
        self.max_interventions = spec.get("max_interventions")
        self.require_reason = bool(spec.get("require_reason", True))
        for op, bounds in self.ops.items():
            for k, b in bounds.items():
                if not (isinstance(b, (list, tuple)) and len(b) == 2 and float(b[0]) <= float(b[1])):
                    raise ValueError(f"policy ops.{op}.{k} must be [low, high]")

    @classmethod
    def load(cls, path: str | Path) -> SurgeryPolicy:
        return cls(json.loads(Path(path).read_text()))

    def to_dict(self) -> dict:
        return {
            "ops": self.ops,
            "params": self.params,
            "max_interventions": self.max_interventions,
            "require_reason": self.require_reason,
        }

    def check(self, op: str, args: dict, reason: str | None, applied_so_far: int) -> list[str]:
        """Reasons the call is refused; empty when it is allowed."""
        problems = []
        if self.require_reason and not (reason and reason.strip()):
            problems.append("a reason is required")
        if op not in self.ops:
            problems.append(f"operation {op!r} is not allowed (allowed: {sorted(self.ops)})")
            return problems
        for k, (lo, hi) in self.ops[op].items():
            if k not in args:
                problems.append(f"{op} needs {k} (allowed range [{lo}, {hi}])")
                continue
            try:
                v = float(args[k])
            except (TypeError, ValueError):
                problems.append(f"{k} must be a number")
                continue
            if not (float(lo) <= v <= float(hi)) or not math.isfinite(v):
                problems.append(f"{k}={v} is outside the allowed range [{lo}, {hi}]")
        if self.params is not None and op in _PARAM_OPS:
            pats = args.get("params")
            pats = [pats] if isinstance(pats, str) else list(pats or [])
            if not pats:
                problems.append(f"{op} must name params matching {self.params}")
            for p in pats:
                if not any(fnmatch.fnmatchcase(str(p), g) for g in self.params):
                    problems.append(f"params {p!r} is outside the allowed {self.params}")
        if (
            self.max_interventions is not None
            and op not in ("pause", "resume")
            and applied_so_far >= int(self.max_interventions)
        ):
            problems.append(f"the limit of {self.max_interventions} interventions for this run is reached")
        return problems


class Tools:
    def __init__(self, root: str | Path, allow_surgery: bool = False, policy: SurgeryPolicy | None = None):
        self.app = App(root)
        self.allow_surgery = allow_surgery
        self.policy = policy

    # ------------------------------------------------------------- journal
    def _journal_path(self, run: str) -> Path:
        return self.app._run_path(run) / "agent_journal.jsonl"

    def _journal(self, run: str, entry: dict) -> dict:
        entry = {"time": time.time(), "run": run, **entry}
        with self._journal_path(run).open("a", encoding="utf-8") as f:
            f.write(json.dumps(_clean(entry), default=str) + "\n")
        return entry

    def _read_journal(self, run: str) -> list[dict]:
        p = self._journal_path(run)
        if not p.exists():
            return []
        return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]

    def _applied(self, run: str) -> int:
        return sum(
            1
            for e in self._read_journal(run)
            if e.get("decision") == "applied" and e.get("op") not in ("pause", "resume")
        )

    def get_journal(self, run: str) -> list[dict]:
        return self._read_journal(run)

    def get_policy(self) -> dict:
        return {
            "surgery_enabled": self.allow_surgery,
            "policy": self.policy.to_dict() if self.policy else None,
        }

    def propose_intervention(
        self, run: str, op: str, args: dict | None = None, reason: str = "", evidence: dict | None = None
    ) -> dict:
        args = dict(args or {})
        verdict = self.policy.check(op, args, reason, self._applied(run)) if self.policy else []
        return self._journal(
            run,
            {
                "tool": "propose_intervention",
                "op": op,
                "args": args,
                "reason": reason,
                "evidence": evidence,
                "decision": "proposed",
                "policy_problems": verdict,
                # the policy's verdict, and whether this server could apply it (read-only servers can't)
                "policy_allows": not verdict,
                "surgery_enabled": self.allow_surgery,
                "would_be_allowed": self.allow_surgery and not verdict,
            },
        )

    def _run(self, run: str):
        return self.app.cache.get(self.app._run_path(run))

    def _tensor(self, r, tensor: str | int, kind: str | None):
        if isinstance(tensor, str) and tensor.isdigit():
            tensor = int(tensor)
        try:
            return r.tensor(tensor, kind)
        except (KeyError, IndexError):
            names = sorted(
                {
                    t.name
                    for t in r.tensors
                    if (kind is None or t.kind == kind) and str(tensor).lower() in t.name.lower()
                }
            )[:20]
            raise KeyError(
                f"no tensor {tensor!r}"
                + (f" of kind {kind!r}" if kind else "")
                + (f"; similar: {names}" if names else "; call list_tensors")
            ) from None

    # ------------------------------------------------------------------ tools
    def list_runs(self) -> list[dict]:
        return self.app.runs({})

    def run_overview(self, run: str) -> dict:
        r = self._run(run)
        info = self.app.run({"id": run})
        m = info["meta"]
        loss = r.scalars.get("loss")
        ls = None
        if loss is not None and len(loss[0]):
            s, v = np.asarray(loss[0]), np.asarray(loss[1], float)
            fin = np.isfinite(v)
            ls = {"first": v[0], "last": v[-1], "steps": len(s)}
            if fin.any():
                i = int(np.nanargmin(np.where(fin, v, np.nan)))
                ls.update(min=v[i], min_step=int(s[i]))
            if not fin.all():
                ls["first_nonfinite_step"] = int(s[np.argmax(~fin)])
        keep = (
            "name",
            "status",
            "error",
            "steps",
            "profile",
            "model",
            "num_params",
            "optimizer",
            "created",
            "duration_s",
            "torch",
            "replay",
            "parent",
            "expect",
            "dropped_records",
            "rank",
            "world_size",
            "config",  # the training settings passed to inspect(config=...): lr, schedule, batch size, ...
            "tune",  # fine-tuning runs: base model, revision, dataset IDs
        )
        return {
            "run": run,
            "meta": {k: m[k] for k in keep if m.get(k) is not None},
            "findings": [
                {
                    "severity": f["severity"],
                    "detector": f["detector"],
                    "title": f["title"],
                    "step": f.get("step"),
                    "location": f.get("location"),
                }
                for f in info["findings"]
            ],
            "loss": ls,
            "tensors_by_kind": info["kinds"],
            "first_nonfinite_step": r.first_nonfinite_step(),
            "snapshots": info["snapshots"],
            "replays": [{"id": x["id"], "replay": x["replay"]} for x in info["replays"]],
            "surgery_events": sum(e["type"] == "surgery" for e in info["events"]),
            "memory": self._memory_brief(r),
            "live": None
            if info["live"] is None
            else {k: info["live"].get(k) for k in ("step", "paused", "active", "age_s", "pid")},
            "hint": "get_findings for causes, fixes and suggested actions; rank_tensors to find the layer",
        }

    @staticmethod
    def _memory_brief(r) -> dict | None:
        from .memory import fmt_bytes, report

        rep = report(r)
        if not rep.get("measured"):
            return None
        return {
            k: fmt_bytes(rep[k])
            for k in ("params", "grads", "optimizer", "activations", "peak", "device_total", "per_sample")
            if rep.get(k) is not None
        }

    def get_findings(self, run: str, min_severity: str = "info") -> list[dict]:
        if min_severity not in SEVERITIES:
            raise ValueError(f"min_severity must be one of {SEVERITIES}")
        lo = SEVERITIES.index(min_severity)
        return [f for f in self.app.run({"id": run})["findings"] if SEVERITIES.index(f["severity"]) >= lo]

    def list_tensors(self, run: str, kind: str | None = None, contains: str | None = None, limit: int = 100) -> dict:
        r = self._run(run)
        ts = [
            t
            for t in r.tensors
            if (kind is None or t.kind == kind) and (not contains or contains.lower() in t.name.lower())
        ]
        return {
            "total": len(ts),
            "kinds": sorted({t.kind for t in r.tensors}),
            "tensors": [
                {"id": t.id, "name": t.name, "kind": t.kind, "module_type": t.module_type, "shape": t.shape}
                for t in ts[:limit]
            ],
        }

    def get_series(
        self, run: str, tensor: str | int, stat: str = "rms", kind: str | None = None, max_points: int = 200
    ) -> dict:
        r = self._run(run)
        t = self._tensor(r, tensor, kind)
        s, v = r.series(t.id, stat)
        return {"tensor": t.name, "kind": t.kind, "stat": stat, **_downsample(s, v, max_points)}

    def get_scalar(self, run: str, key: str = "loss", max_points: int = 200) -> dict:
        r = self._run(run)
        if key not in r.scalars:
            raise KeyError(f"no scalar {key!r}; available: {sorted(r.scalars)}")
        s, v = r.scalars[key]
        return {"key": key, **_downsample(s, v, max_points)}

    def rank_tensors(
        self, run: str, kind: str = "grad", stat: str = "rms", step: int | None = None, n: int = 10, order: str = "desc"
    ) -> dict:
        """Tensors of one kind ranked by a statistic at one step (the last recorded at or before it)."""
        r = self._run(run)
        ts, steps, mat = r.matrix(kind, stat)
        if not len(steps):
            raise KeyError(f"no {kind!r} statistics recorded")
        col = len(steps) - 1 if step is None else int(np.searchsorted(steps, step, side="right")) - 1
        col = max(col, 0)
        vals = mat[:, col].astype(float)
        key = np.where(np.isnan(vals), -np.inf if order == "desc" else np.inf, vals)
        idx = np.argsort(-key if order == "desc" else key, kind="stable")[:n]
        return {
            "kind": kind,
            "stat": stat,
            "step": int(steps[col]),
            "tensors": [
                {"name": ts[i].name, "module_type": ts[i].module_type, "value": vals[i], "order": ts[i].order}
                for i in idx
            ],
        }

    def live_status(self, run: str) -> dict:
        from .surgery import live

        info = live(self.app._run_path(run))
        return {"running": False} if info is None else {"running": True, **info}

    def diff_checkpoints(self, a: str, b: str, top: int = 10) -> dict:
        """a, b: '<run>@<step>' snapshot specs, or .pt files, inside the runs directory."""
        from .diff import diff

        def resolve(spec: str) -> str:
            path, _, step = spec.rpartition("@") if "@" in spec else (spec, "", "")
            p = self.app._run_path(path)
            return f"{p}@{step}" if step else str(p)

        rep = diff(resolve(a), resolve(b), spectral=False)
        d = rep.to_dict()
        d["summary"] = rep.summary(top=top)
        d["params"] = [asdict(p) for p in rep.most_changed(top)]
        if isinstance(d.get("layers"), list):
            d["layers"] = d["layers"][:top]
        return d

    def memory_forecast(self, run: str, batch_sizes: list[int] | None = None, budget: str | None = None) -> dict:
        from .memory import report

        return report(self._run(run), batch_sizes=batch_sizes or (), budget=budget)

    def surgery(
        self, run: str, op: str, args: dict | None = None, reason: str = "", evidence: dict | None = None
    ) -> dict:
        if not self.allow_surgery:
            raise PermissionError("surgery is disabled: start the server with --allow-surgery")
        args = dict(args or {})
        entry = {"tool": "surgery", "op": op, "args": args, "reason": reason, "evidence": evidence}
        if self.policy is not None:
            problems = self.policy.check(op, args, reason, self._applied(run))
            if problems:
                self._journal(run, {**entry, "decision": "rejected_by_policy", "policy_problems": problems})
                raise PermissionError("refused by the surgery policy: " + "; ".join(problems))
        res = self.app.surgery({"id": run, "command": {"op": op, **args}, "timeout": 10})
        ok = bool(res.get("ok")) if isinstance(res, dict) else False
        self._journal(run, {**entry, "decision": "applied" if ok else "failed", "result": res})
        return res


# ---------------------------------------------------------------- schemas

_RUN = {"type": "string", "description": "Run id relative to the runs directory, as list_runs returns it"}
_KIND = {
    "type": "string",
    "enum": ["act", "act_grad", "grad", "weight", "update", "opt"],
    "description": "act: activations; act_grad: activation gradients; grad: parameter gradients; "
    "weight: parameters; update: optimizer updates; opt: Adam second-moment sqrt",
}
_STAT = {
    "type": "string",
    "enum": [
        "mean",
        "std",
        "rms",
        "absmax",
        "frac_zero",
        "frac_nonfinite",
        "dead_frac",
        "sat_frac",
        "update_ratio",
        "eps_frac",
    ],
}

TOOLS: dict[str, dict] = {
    "list_runs": {
        "description": "List recorded training runs (and their replays) with status, steps and finding counts. "
        "analyzed=false: no findings were saved, so zero counts do not mean healthy; get_findings runs the detectors.",
        "schema": {"type": "object", "properties": {}},
    },
    "run_overview": {
        "description": "One run at a glance: metadata, findings (titles), loss summary, first NaN step, "
        "snapshots, replays and live status. Start here.",
        "schema": {"type": "object", "properties": {"run": _RUN}, "required": ["run"]},
    },
    "get_findings": {
        "description": "Diagnoses for a run, each with evidence, likely causes, fixes and (for live runs) "
        "surgery actions.",
        "schema": {
            "type": "object",
            "properties": {"run": _RUN, "min_severity": {"type": "string", "enum": list(SEVERITIES)}},
            "required": ["run"],
        },
    },
    "list_tensors": {
        "description": "Recorded tensors (layer activations, gradients, weights, ...) with ids and shapes.",
        "schema": {
            "type": "object",
            "properties": {
                "run": _RUN,
                "kind": _KIND,
                "contains": {"type": "string", "description": "substring of the name"},
                "limit": {"type": "integer"},
            },
            "required": ["run"],
        },
    },
    "get_series": {
        "description": "A statistic of one tensor over training steps (downsampled, keeping the extremes "
        "and the first NaN).",
        "schema": {
            "type": "object",
            "properties": {
                "run": _RUN,
                "tensor": {"type": ["string", "integer"], "description": "name or id"},
                "stat": _STAT,
                "kind": _KIND,
                "max_points": {"type": "integer"},
            },
            "required": ["run", "tensor"],
        },
    },
    "get_scalar": {
        "description": "A logged scalar over steps: loss, lr, grad_norm, or anything logged with ns.log().",
        "schema": {
            "type": "object",
            "properties": {"run": _RUN, "key": {"type": "string"}, "max_points": {"type": "integer"}},
            "required": ["run"],
        },
    },
    "rank_tensors": {
        "description": "Rank the tensors of one kind by a statistic at a step (default: last), e.g. which "
        "layer has the largest gradient right before the loss spiked.",
        "schema": {
            "type": "object",
            "properties": {
                "run": _RUN,
                "kind": _KIND,
                "stat": _STAT,
                "step": {"type": "integer"},
                "n": {"type": "integer"},
                "order": {"type": "string", "enum": ["desc", "asc"]},
            },
            "required": ["run"],
        },
    },
    "live_status": {
        "description": "Whether a run is training right now: current step, paused, active interventions.",
        "schema": {"type": "object", "properties": {"run": _RUN}, "required": ["run"]},
    },
    "diff_checkpoints": {
        "description": "Compare two snapshots ('<run>@<step>'): per-parameter relative change, update rank "
        "and per-layer change. Snapshot steps are listed by run_overview.",
        "schema": {
            "type": "object",
            "properties": {"a": {"type": "string"}, "b": {"type": "string"}, "top": {"type": "integer"}},
            "required": ["a", "b"],
        },
    },
    "memory_forecast": {
        "description": "Memory breakdown (params, grads, optimizer state, activations saved for backward, CUDA "
        "peak) and a linear forecast for other batch sizes, with the largest batch that fits "
        "a budget such as '24GB' (default: the CUDA device).",
        "schema": {
            "type": "object",
            "properties": {
                "run": _RUN,
                "batch_sizes": {"type": "array", "items": {"type": "integer"}},
                "budget": {"type": "string"},
            },
            "required": ["run"],
        },
    },
    "surgery": {
        "description": "Change a RUNNING training job at the next step boundary: lr, lr_scale, freeze, "
        "unfreeze, clip, weight_decay, reinit_dead, fp32, capture, snapshot, pause, resume, "
        'stop, undo. args e.g. {"value": 0.1, "params": ["encoder"]}. Logged on the run\'s '
        "timeline and replayed exactly. Only available with --allow-surgery.",
        "schema": {
            "type": "object",
            "properties": {
                "run": _RUN,
                "op": {"type": "string"},
                "args": {"type": "object"},
                "reason": {"type": "string", "description": "why: the diagnosis this acts on (journaled)"},
                "evidence": {"type": "object", "description": "the metrics or findings it rests on (journaled)"},
            },
            "required": ["run", "op"],
        },
        "destructive": True,
    },
    "propose_intervention": {
        "description": "Record a proposed intervention with its reason and evidence, without applying it. "
        "Returns whether the server's surgery policy would allow it. Available in read-only mode, so a "
        "person can review proposals.",
        "schema": {
            "type": "object",
            "properties": {
                "run": _RUN,
                "op": {"type": "string"},
                "args": {"type": "object"},
                "reason": {"type": "string"},
                "evidence": {"type": "object"},
            },
            "required": ["run", "op", "reason"],
        },
    },
    "get_journal": {
        "description": "Every proposal and surgery call made through this server for a run: reason, evidence, "
        "policy verdict and result.",
        "schema": {"type": "object", "properties": {"run": _RUN}, "required": ["run"]},
    },
    "get_policy": {
        "description": "Whether surgery is enabled and the limits on it (allowed operations, value ranges, "
        "parameter globs, intervention cap).",
        "schema": {"type": "object", "properties": {}},
    },
}


class Server:
    def __init__(self, tools: Tools):
        self.tools = tools

    def _tool_list(self) -> list[dict]:
        out = []
        for name, spec in TOOLS.items():
            if name == "surgery" and not self.tools.allow_surgery:
                continue
            out.append(
                {
                    "name": name,
                    "description": spec["description"],
                    "inputSchema": spec["schema"],
                    "annotations": {
                        "readOnlyHint": not spec.get("destructive", False),
                        "destructiveHint": bool(spec.get("destructive", False)),
                    },
                }
            )
        return out

    def handle(self, msg: dict) -> dict | None:
        method, mid, params = msg.get("method"), msg.get("id"), msg.get("params") or {}
        if mid is None:  # notification
            return None
        try:
            if method == "initialize":
                want = params.get("protocolVersion")
                result: dict[str, Any] = {
                    "protocolVersion": want if want in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "neuralsurgeon", "version": __version__},
                    "instructions": "Debug neural-network training runs recorded by NeuralSurgeon. "
                    "Start with list_runs, then run_overview and get_findings. A run held for review "
                    "(live_status.paused with a review) waits for surgery (when enabled) and then resume. "
                    "Give a reason and evidence with every surgery or proposal; get_policy shows the limits.",
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": self._tool_list()}
            elif method == "tools/call":
                result = self._call(str(params.get("name")), params.get("arguments") or {})
            else:
                return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"unknown method {method}"}}
        except Exception as e:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32603, "message": repr(e)}}
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    def _call(self, name: str, args: dict) -> dict:
        if name not in TOOLS or (name == "surgery" and not self.tools.allow_surgery):
            return {"content": [{"type": "text", "text": f"unknown tool {name!r}"}], "isError": True}
        fn: Callable[..., Any] = getattr(self.tools, name)
        try:
            out = fn(**args)
        except TypeError as e:
            return {"content": [{"type": "text", "text": f"bad arguments: {e}"}], "isError": True}
        except (KeyError, ValueError, PermissionError, FileNotFoundError) as e:
            return {"content": [{"type": "text", "text": f"{type(e).__name__}: {e}"}], "isError": True}
        except Exception as e:
            tb = traceback.format_exc(limit=3)
            return {"content": [{"type": "text", "text": f"{type(e).__name__}: {e}\n{tb}"}], "isError": True}
        return {"content": [{"type": "text", "text": json.dumps(_clean(out), separators=(",", ":"))}], "isError": False}

    def serve(self, stdin=None, stdout=None) -> None:
        stdin = stdin or sys.stdin
        stdout = stdout or sys.stdout
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                reply: Any = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}
            else:
                msgs = msg if isinstance(msg, list) else [msg]
                replies = [r for r in (self.handle(m) for m in msgs if isinstance(m, dict)) if r is not None]
                reply = replies if isinstance(msg, list) else (replies[0] if replies else None)
            if reply:
                stdout.write(json.dumps(reply) + "\n")
                stdout.flush()


def main(root: str, allow_surgery: bool = False, policy: str | None = None) -> int:
    pol = SurgeryPolicy.load(policy) if policy else None
    out = sys.stdout
    sys.stdout = sys.stderr  # anything printed by library code must not corrupt the protocol stream
    try:
        Server(Tools(root, allow_surgery, pol)).serve(sys.stdin, out)
    finally:
        sys.stdout = out
    return 0
