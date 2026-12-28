"""Live surgery: change a training run while it runs, without restarting it.

A running session reads commands from ``<run>/control/inbox/`` at step
boundaries (and from :meth:`Surgeon.apply` / :meth:`Surgeon.submit` in
process). Each command is logged to the run's timeline as a ``surgery`` event,
and :class:`~neuralsurgeon.Replay` applies them again at the same steps, so a
run with interventions can still be replayed exactly.

From another terminal::

    neuralsurgeon surgery runs/my-run lr_scale value=0.1 params=encoder.layer.11
    neuralsurgeon surgery runs/my-run clip max_norm=1.0
    neuralsurgeon surgery runs/my-run freeze params=embeddings
    neuralsurgeon surgery runs/my-run reinit_dead module=mlp.act
    neuralsurgeon surgery runs/my-run undo id=s2
    neuralsurgeon surgery runs/my-run stop          # snapshot, then leave the inspect() block

From Python (any process)::

    ns.surgery.send("runs/my-run", {"op": "lr", "value": 1e-4})

Operations (``params`` and ``module`` take names from ``model.named_parameters()``
/ ``named_modules()``; a name selects everything under it, ``*`` wildcards work):

=================  ==============================================================
``lr``             set the learning rate of every param group (``value``; ``groups``).
                   An LR scheduler registered with ``state=`` has its base rates
                   rescaled by the same ratio, so it doesn't undo the change.
``lr_scale``       multiply the *update* of the selected parameters by ``value``.
                   Works with any optimizer and composes with LR schedulers.
``freeze``         ``lr_scale`` 0 for the selected parameters
``unfreeze``       undo the freezes that cover the selected parameters
``clip``           clip the gradient norm of the selected parameters (``max_norm``)
``weight_decay``   set weight decay of every param group (``value``; ``groups``)
``reinit_dead``    re-initialize ReLU-family units of ``module`` that are dead on the
                   next batch: fresh incoming weights, zero outgoing weights and
                   optimizer state (ReDo, Sokar et al. 2023)
``fp32``           run ``module`` in float32 under autocast
``capture``        record everything every step for the next ``steps`` steps
``snapshot``       save a snapshot now
``stop``           save a snapshot and end the ``inspect()`` block cleanly
``pause``          hold training at the step boundary (commands still apply)
``resume``         continue after ``pause``
``undo``           revert an earlier intervention (``id``)
=================  ==============================================================

Interventions last while the session is active; hooks and wrappers are removed
when it closes (values written into the optimizer, such as ``lr``, stay).
"""

from __future__ import annotations

import collections
import contextlib
import fnmatch
import itertools
import json
import math
import os
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

from . import _stats as S
from .store import atomic_write

OPS = (
    "lr",
    "lr_scale",
    "freeze",
    "unfreeze",
    "clip",
    "weight_decay",
    "reinit_dead",
    "fp32",
    "capture",
    "snapshot",
    "stop",
    "pause",
    "resume",
    "undo",
)
# ops that only make sense in the live run, not when replaying it
_NOT_REPLAYED = ("snapshot", "stop", "capture", "reinit_dead", "pause", "resume", "review_timeout")

_PASSTHROUGH = (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout, nn.Identity)
_CHANNEL_KEEPING = (
    *_PASSTHROUGH,
    nn.MaxPool1d,
    nn.MaxPool2d,
    nn.MaxPool3d,
    nn.AvgPool1d,
    nn.AvgPool2d,
    nn.AvgPool3d,
    nn.AdaptiveAvgPool1d,
    nn.AdaptiveAvgPool2d,
    nn.AdaptiveAvgPool3d,
    nn.AdaptiveMaxPool2d,
)


class SurgeryError(ValueError):
    pass


@dataclass
class Intervention:
    id: str
    op: str
    args: dict
    step: int
    message: str = ""
    undo: Callable[[], None] | None = field(default=None, repr=False)
    params: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"id": self.id, "op": self.op, "args": self.args, "step": self.step, "message": self.message}


class Surgeon:
    """Applies interventions to a model and its optimizers between steps."""

    def __init__(
        self,
        model: nn.Module,
        optimizers=None,
        *,
        session=None,
        control_dir: str | os.PathLike | None = None,
        poll_interval: float = 0.25,
        heartbeat_interval: float = 1.0,
        dist=None,
        state: dict | None = None,
    ):
        self.model = model
        self.state = state  # schedulers, when there is no session to take them from (Replay)
        self.dist = dist  # distributed.DistContext: commands go through rank 0 to every rank
        self.session = session
        self._optimizers = (
            []
            if optimizers is None
            else ([optimizers] if isinstance(optimizers, torch.optim.Optimizer) else list(optimizers))
        )
        self.params = dict(model.named_parameters())
        self.modules = dict(model.named_modules())
        self._pname = {id(p): n for n, p in self.params.items()}
        self.active: dict[str, Intervention] = {}
        self.history: list[dict] = []
        self._n = 0
        self._scale: dict[int, float] = {}
        self._clips: list[tuple[str, list[nn.Parameter], float]] = []
        self._before: dict[int, torch.Tensor] = {}
        self._queue: collections.deque = collections.deque()
        self._lock = threading.Lock()
        self._reinit: list[dict] = []
        self._boost: tuple[int, dict] | None = None
        self._handles: list = []
        self.stop_requested = False
        self.paused = False
        self.review: dict | None = None  # why training is held for review (watch mode)
        self._pause_deadline: float | None = None
        self._on_timeout = "continue"
        self.step = 0  # the step the next intervention takes effect at
        self.control_dir = Path(control_dir) if control_dir is not None else None
        self.poll_interval = poll_interval
        self.heartbeat_interval = heartbeat_interval
        self._last_poll = 0.0
        self._last_beat = 0.0
        if self.control_dir is not None:
            (self.control_dir / "inbox").mkdir(parents=True, exist_ok=True)
            (self.control_dir / "outbox").mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------- plumbing
    @property
    def optimizers(self) -> list[torch.optim.Optimizer]:
        if self.session is not None:
            return self.session.optimizers
        return self._optimizers

    def attach(self, optimizers=None) -> Surgeon:
        """Hook the optimizers directly (when not driven by a Session)."""
        if optimizers is not None:
            self._optimizers = [optimizers] if isinstance(optimizers, torch.optim.Optimizer) else list(optimizers)
        for opt in self._optimizers:
            self._handles.append(opt.register_step_pre_hook(lambda o, a, k: self.before_step(o)))
            self._handles.append(opt.register_step_post_hook(lambda o, a, k: self.after_step(o)))
        return self

    def close(self, *, keep_heartbeat: bool = False) -> None:
        for iv in list(self.active.values()):
            if iv.op in ("fp32",) and iv.undo is not None:
                with contextlib.suppress(Exception):
                    iv.undo()
        for job in self._reinit:
            for h in job.get("handles", []):
                h.remove()
        self._reinit.clear()
        for h in self._handles:
            with contextlib.suppress(Exception):
                h.remove()
        self._handles.clear()
        if not keep_heartbeat:
            self.end_heartbeat()

    def end_heartbeat(self) -> None:
        if self.control_dir is not None:
            with contextlib.suppress(OSError):
                (self.control_dir / "live.json").unlink()

    # ------------------------------------------------------- optimizer hooks
    @torch.no_grad()
    def before_step(self, opt: torch.optim.Optimizer) -> None:
        if self._clips:
            owned = {id(p) for g in opt.param_groups for p in g["params"]}
            for _, ps, max_norm in self._clips:
                ps = [p for p in ps if id(p) in owned and p.grad is not None]
                if ps:
                    torch.nn.utils.clip_grad_norm_(ps, max_norm)
        if self._scale:
            for g in opt.param_groups:
                for p in g["params"]:
                    if id(p) in self._scale:
                        self._before[id(p)] = p.detach().clone()

    @torch.no_grad()
    def after_step(self, opt: torch.optim.Optimizer) -> None:
        if not self._before:
            return
        for g in opt.param_groups:
            for p in g["params"]:
                prev = self._before.pop(id(p), None)
                if prev is None:
                    continue
                s = self._scale.get(id(p), 1.0)
                if s == 0.0:
                    p.copy_(prev)
                else:
                    p.copy_(prev + s * (p - prev))

    # -------------------------------------------------------- step boundary
    def boundary(self, step: int) -> None:
        """Called between steps; `step` is the index of the step about to run."""
        self.step = step
        for job in list(self._reinit):
            if job.get("seen"):
                self._finish_reinit(job)
        if self._boost is not None and step >= self._boost[0]:
            self._end_boost()
        self._drain_queue()
        if self.control_dir is not None:
            now = time.time()
            if now - self._last_poll >= self.poll_interval:
                self._last_poll = now
                self._poll_inbox()
        self._run_due()  # every boundary: a distributed command must not miss its step
        if self.control_dir is not None:
            now = time.time()
            if now - self._last_beat >= self.heartbeat_interval:
                self._last_beat = now
                self.heartbeat()
        if self.paused:
            self._wait_paused()

    def _drain_queue(self) -> None:
        while True:
            with self._lock:
                cmd = self._queue.popleft() if self._queue else None
            if cmd is None:
                break
            self._take(cmd)

    def _coordinated(self) -> bool:
        return self.dist is not None and self.dist.store is not None and self.dist.world_size > 1

    def _take(self, cmd: dict) -> None:
        """A command from the queue or the inbox: apply it now, or (distributed)
        schedule it on every rank."""
        if not self._coordinated():
            self._reply(self.apply(cmd))
            return
        from .distributed import LEAD_STEPS

        base = {"op": cmd.get("op"), "step": self.step, "cid": cmd.get("cid"), "ok": False}
        if self.dist.rank != 0:
            self._reply(
                {
                    **base,
                    "message": "send commands to rank 0 (the group directory or rank-0): "
                    "they are applied on every rank at the same step",
                }
            )
            return
        try:
            joined = self.dist.joined()
        except Exception as e:
            self._lose_store(e)
            joined = 0
        if joined < self.dist.world_size:
            self._reply(
                {
                    **base,
                    "message": f"only {joined} of {self.dist.world_size} ranks are recording: "
                    "a change on some ranks only would desync the replicas. "
                    "Call inspect() on every rank.",
                }
            )
            return
        if cmd.get("op") not in OPS:
            self._reply(self.apply(cmd))  # rejected locally with the usual message
            return
        cmd = dict(cmd)
        cmd.setdefault("requested_at", time.time())
        # while paused every rank waits at this same boundary, so apply right away
        try:
            self.dist.publish(cmd, self.step if self.paused else self.step + LEAD_STEPS)
        except Exception as e:
            self._lose_store(e)
            self._reply({**base, "message": f"could not reach the other ranks: {e!r}"})

    def _lose_store(self, e: Exception) -> None:
        self.dist.store = None
        s = self.session
        if s is not None:
            s.emit_event(
                self.step,
                "distributed",
                message=f"lost the process-group store: {e!r}; surgery now applies to this rank only",
            )

    def _run_due(self) -> None:
        if not self._coordinated():
            return
        try:
            self.dist.fetch()
        except Exception as e:  # store gone (a peer exited): keep training, stop coordinating
            self._lose_store(e)
            return
        for entry in self.dist.due(self.step):
            cmd = dict(entry["cmd"])
            if self.dist.rank != 0:
                cmd.pop("cid", None)  # rank 0 answers the sender
            extra = {"ranks": self.dist.world_size, "seq": entry["seq"]}
            if entry.get("late"):
                extra["late_steps"] = entry["late"]  # ranks were not in lockstep (no DDP all-reduce?)
            self._reply(self.apply(cmd, extra=extra))

    def _reply(self, res: dict) -> None:
        cid = res.get("cid")
        if not cid or self.control_dir is None:
            return
        out = self.control_dir / "outbox" / cid
        text = json.dumps(res, default=str)
        with contextlib.suppress(OSError):  # a full disk must not end the training
            atomic_write(out, lambda tmp: tmp.write_text(text))

    def pause_for_review(self, step: int, findings: list[dict], *, timeout: float, on_timeout: str) -> None:
        """Hold training at this boundary because the watch found something.
        ``resume`` (or ``stop``) ends it; after ``timeout`` seconds training
        continues (``on_timeout="continue"``) or stops."""
        self.paused = True
        self.review = {
            "step": step,
            "findings": findings,
            "since": time.time(),
            "timeout": timeout,
            "on_timeout": on_timeout,
        }
        self._pause_deadline = time.time() + timeout
        self._on_timeout = on_timeout
        self._record(
            {
                "id": self._new_id(),
                "op": "pause",
                "args": {"reason": "watch", "findings": [f.get("detector") for f in findings]},
                "step": step,
                "ok": True,
                "message": f"held for review before step {step}: send resume (or stop) within {timeout:.0f}s",
            }
        )
        self.heartbeat()

    def _wait_paused(self) -> None:
        """Hold the training thread at this boundary until ``resume`` or ``stop``.
        Commands keep being applied and the heartbeat keeps going meanwhile."""
        if self.session is not None:
            self.session.flush()
        while self.paused and not self.stop_requested:
            if self._pause_deadline is not None and time.time() > self._pause_deadline:
                self.paused = False
                if self._on_timeout == "stop":
                    self.stop_requested = True
                self._record(
                    {
                        "id": self._new_id(),
                        "op": "review_timeout",
                        "args": {"action": self._on_timeout},
                        "step": self.step,
                        "ok": True,
                        "message": f"no decision within the review timeout; {self._on_timeout}",
                    }
                )
                break
            time.sleep(min(self.poll_interval, 0.25) or 0.05)
            self._drain_queue()
            if self.control_dir is not None:
                self._poll_inbox()
            self._run_due()
            if self.control_dir is not None:
                now = time.time()
                if now - self._last_beat >= self.heartbeat_interval:
                    self._last_beat = now
                    self.heartbeat()

    def submit(self, cmd: dict) -> None:
        """Queue a command from any thread; it is applied at the next step boundary."""
        cmd = dict(cmd)
        cmd.setdefault("requested_at", time.time())
        with self._lock:
            self._queue.append(cmd)

    def _poll_inbox(self) -> None:
        assert self.control_dir is not None
        inbox = self.control_dir / "inbox"
        try:
            names = sorted(n for n in os.listdir(inbox) if n.endswith(".json"))
        except OSError:
            return
        for n in names:
            f = inbox / n
            try:
                cmd = json.loads(f.read_text())
                if not isinstance(cmd, dict):
                    raise ValueError("not a JSON object")
            except Exception as e:
                cmd = None
                self._reply({"ok": False, "cid": n, "message": f"unreadable command: {e!r}"})
            with contextlib.suppress(OSError):
                f.unlink()
            if cmd is not None:
                cmd["cid"] = n  # the reply goes to outbox/<same name>
                self._take(cmd)
        if names:
            self.heartbeat()

    def heartbeat(self) -> None:
        if self.control_dir is None:
            return
        data = {
            "pid": os.getpid(),
            "step": self.step,
            "time": time.time(),
            "active": [iv.to_dict() for iv in self.active.values()],
            "history": self.history[-50:],
            "stop_requested": self.stop_requested,
            "paused": self.paused,
            "review": self.review if self.paused else None,
        }
        text = json.dumps(data, default=str)
        with contextlib.suppress(OSError):  # a full disk must not end the training
            atomic_write(self.control_dir / "live.json", lambda tmp: tmp.write_text(text))

    # ----------------------------------------------------------------- apply
    def apply(self, cmd: dict, *, replay: bool = False, extra: dict | None = None) -> dict:
        """Apply one command now (call between steps, from the training thread)."""
        cmd = dict(cmd)
        op = cmd.pop("op", None)
        cid = cmd.pop("cid", None)
        rid = cmd.pop("id", None) if op != "undo" else None
        prev = cmd.pop("prev", None)
        requested = cmd.pop("requested_at", None)
        cmd.pop("applied_at", None)
        res: dict[str, Any] = {"op": op, "step": self.step, "args": cmd, "cid": cid}
        if not replay:
            # wall-clock times: when the command was sent and when it took effect
            res["requested_at"] = requested
            res["applied_at"] = time.time()
        try:
            if op not in OPS:
                raise SurgeryError(f"unknown operation {op!r}; one of {', '.join(OPS)}")
            iid = rid or self._new_id()
            iv = Intervention(iid, op, cmd, self.step)
            keep, info = getattr(self, "_op_" + op)(iv, prev=prev, replay=replay)
            res.update(ok=True, id=iid, message=iv.message, **info)
            if keep:
                self.active[iid] = iv
        except SurgeryError as e:
            res.update(ok=False, message=str(e))
        except Exception as e:  # never take training down
            res.update(ok=False, message=f"{type(e).__name__}: {e}")
        if extra:
            res.update(extra)
        self._record(res)
        return res

    def _new_id(self) -> str:
        self._n += 1
        while f"s{self._n}" in self.active:
            self._n += 1
        return f"s{self._n}"

    def _record(self, res: dict) -> None:
        self.history.append({k: v for k, v in res.items() if k != "cid"})
        s = self.session
        if s is not None:
            ev = {k: v for k, v in res.items() if k not in ("step", "cid")}
            s.emit_event(res["step"], "surgery", **ev)
        if s is not None and getattr(s, "verbose", False):
            mark = "✔" if res.get("ok") else "✘"
            print(
                f"[neuralsurgeon] step {res['step']}: surgery {mark} {res.get('id', '')} "
                f"{res['op']} {res.get('message', '')}"
            )

    # ------------------------------------------------------------- selection
    def _select(self, patterns, *, required=True) -> list[tuple[str, nn.Parameter]]:
        if patterns in (None, "", "*", ["*"]):
            return list(self.params.items())
        if isinstance(patterns, str):
            patterns = [p for p in patterns.split(",") if p]
        out = {}
        for pat in patterns:
            pat = pat.strip()
            hit = False
            for n, p in self.params.items():
                if (
                    (any(c in pat for c in "*?[") and fnmatch.fnmatchcase(n, pat))
                    or n == pat
                    or n.startswith(pat.rstrip(".") + ".")
                ):
                    out[n] = p
                    hit = True
            if not hit and required:
                raise SurgeryError(f"no parameters match {pat!r}")
        return list(out.items())

    def _module(self, name) -> nn.Module:
        if not isinstance(name, str) or name not in self.modules:
            raise SurgeryError(f"no module named {name!r}")
        return self.modules[name]

    @staticmethod
    def _num(args: dict, key: str, *, default=None, lo=None) -> float:
        v = args.get(key, default)
        if v is None:
            raise SurgeryError(f"missing argument {key!r}")
        try:
            v = float(v)
        except (TypeError, ValueError):
            raise SurgeryError(f"{key} must be a number, got {v!r}") from None
        if not math.isfinite(v) or (lo is not None and v < lo):
            raise SurgeryError(f"{key} must be a finite number >= {lo}")
        return v

    def _groups(self, args) -> list[dict]:
        groups = [g for o in self.optimizers for g in o.param_groups]
        if not groups:
            raise SurgeryError("no optimizer is attached yet")
        sel = args.get("groups")
        if sel is None:
            return groups
        try:
            return [groups[int(i)] for i in (sel if isinstance(sel, (list, tuple)) else [sel])]
        except (IndexError, ValueError):
            raise SurgeryError(f"no param group {sel!r} (there are {len(groups)})") from None

    def _recompute_scale(self) -> None:
        sc: dict[int, float] = {}
        for iv in self.active.values():
            if iv.op in ("lr_scale", "freeze"):
                v = 0.0 if iv.op == "freeze" else float(iv.args["value"])
                for n in iv.params:
                    pid = id(self.params[n])
                    sc[pid] = sc.get(pid, 1.0) * v
        self._scale = {k: v for k, v in sc.items() if v != 1.0}

    # -------------------------------------------------------------- the ops
    def _set_group_key(self, iv, key, prev, replay):
        value = self._num(iv.args, "value", lo=0)
        groups = self._groups(iv.args)
        old = prev if prev is not None else [g.get(key) for g in groups]
        if len(old) != len(groups):
            raise SurgeryError(f"recorded {key} for {len(old)} param groups, the optimizer has {len(groups)}")
        # An LR scheduler recomputes lr from its base_lrs on its next step and would
        # silently put the old rate back: rescale its base rates by the same ratio,
        # so the schedule keeps its shape from the new value.
        rescaled: list[tuple[Any, int, float]] = []
        if key == "lr":
            for sch in self._schedulers():
                sgroups = sch.optimizer.param_groups
                for g, o in zip(groups, old):
                    i = next((j for j, sg in enumerate(sgroups) if sg is g), None)
                    if i is None or i >= len(sch.base_lrs):
                        continue
                    b = sch.base_lrs[i]
                    rescaled.append((sch, i, b))
                    sch.base_lrs[i] = b * (value / o) if o else value
        for g in groups:
            g[key] = value

        def undo():
            for g, v in zip(groups, old):
                g[key] = v
            for sch, i, b in rescaled:
                sch.base_lrs[i] = b

        iv.undo = undo
        iv.message = f"{key} {_fmt(old[0])} -> {_fmt(value)}" + (f" in {len(groups)} groups" if len(groups) > 1 else "")
        if rescaled:
            iv.message += f" (scheduler base rate rescaled in {len({id(r[0]) for r in rescaled})} scheduler(s))"
        return True, {"prev": old, "schedulers_rescaled": len(rescaled)}

    def _schedulers(self) -> list:
        """LR schedulers registered with the session (``state=`` / ``add_state``) or the replay."""
        objs = getattr(self.session, "extra_state", None) or self.state or {}
        return [o for o in objs.values() if hasattr(o, "base_lrs") and hasattr(o, "optimizer")]

    def _op_lr(self, iv, prev=None, replay=False):
        return self._set_group_key(iv, "lr", prev, replay)

    def _op_weight_decay(self, iv, prev=None, replay=False):
        return self._set_group_key(iv, "weight_decay", prev, replay)

    def _op_lr_scale(self, iv, prev=None, replay=False):
        v = self._num(iv.args, "value", lo=0)
        iv.args["value"] = v
        sel = self._select(iv.args.get("params"))
        iv.params = [n for n, _ in sel]
        self._finish_scale(iv)
        iv.message = f"update x{_fmt(v)} for {_count(iv.params)}"
        return True, {"params": len(iv.params)}

    def _finish_scale(self, iv):
        def undo():
            self.active.pop(iv.id, None)
            self._recompute_scale()

        iv.undo = undo
        self.active[iv.id] = iv
        self._recompute_scale()

    def _op_freeze(self, iv, prev=None, replay=False):
        sel = self._select(iv.args.get("params"))
        iv.params = [n for n, _ in sel]
        self._finish_scale(iv)
        iv.message = f"froze {_count(iv.params)}"
        return True, {"params": len(iv.params)}

    def _op_unfreeze(self, iv, prev=None, replay=False):
        names = {n for n, _ in self._select(iv.args.get("params"))}
        hits = [x for x in self.active.values() if x.op == "freeze" and names & set(x.params)]
        if not hits:
            raise SurgeryError("none of these parameters are frozen")
        for x in hits:
            if x.undo is not None:
                x.undo()
            self.active.pop(x.id, None)
        iv.message = "undid " + ", ".join(x.id for x in hits)
        return False, {"undid": [x.id for x in hits]}

    def _op_clip(self, iv, prev=None, replay=False):
        max_norm = self._num(iv.args, "max_norm", lo=0)
        if max_norm <= 0:
            raise SurgeryError("max_norm must be > 0")
        sel = self._select(iv.args.get("params"))
        iv.params = [n for n, _ in sel]
        entry = (iv.id, [p for _, p in sel], max_norm)
        self._clips.append(entry)

        def undo():
            self._clips[:] = [c for c in self._clips if c[0] != iv.id]

        iv.undo = undo
        iv.message = f"clip grad norm to {_fmt(max_norm)} over {_count(iv.params)}"
        return True, {"params": len(iv.params)}

    def _op_fp32(self, iv, prev=None, replay=False):
        name = iv.args.get("module")
        mod = self._module(name)
        bad = {str(p.dtype) for p in mod.parameters() if p.dtype != torch.float32}
        if bad:
            raise SurgeryError(f"'{name}' has {', '.join(sorted(bad))} parameters; fp32 only overrides autocast")
        had = "forward" in mod.__dict__
        orig = mod.forward

        def cast(x):
            return x.float() if isinstance(x, torch.Tensor) and x.is_floating_point() else x

        def forward(*a, **k):
            dev = next((x.device.type for x in itertools.chain(a, k.values()) if isinstance(x, torch.Tensor)), "cpu")
            with torch.autocast(device_type=dev, enabled=False):
                return orig(*map(cast, a), **{kk: cast(v) for kk, v in k.items()})

        mod.forward = forward

        def undo():
            if mod.__dict__.get("forward") is forward:
                if had:
                    mod.forward = orig
                else:
                    del mod.forward

        iv.undo = undo
        iv.message = f"'{name}' runs in fp32"
        return True, {}

    def _op_capture(self, iv, prev=None, replay=False):
        s = self.session
        if s is None:
            raise SurgeryError("capture needs a recording session")
        n = int(self._num(iv.args, "steps", default=20, lo=1))
        if self._boost is None:
            saved = s.set_cadence(**dict.fromkeys(s.CADENCE, 1))
            self._boost = (self.step + n, saved)
        else:
            self._boost = (max(self._boost[0], self.step + n), self._boost[1])
        iv.undo = self._end_boost
        iv.message = f"full capture until step {self._boost[0]}"
        return True, {"until": self._boost[0]}

    def _end_boost(self):
        if self._boost is None:
            return
        if self.session is not None:
            self.session.restore_cadence(self._boost[1])
        self._boost = None
        for k in [k for k, x in self.active.items() if x.op == "capture"]:
            self.active.pop(k)

    def _op_snapshot(self, iv, prev=None, replay=False):
        if self.session is None:
            raise SurgeryError("snapshot needs a recording session")
        f = self.session.save_snapshot(self.step - 1)
        iv.message = f"saved {f.name}"
        return False, {"file": f"snapshots/{f.name}"}

    def _op_stop(self, iv, prev=None, replay=False):
        self.stop_requested = True
        iv.message = "stopping after this step"
        return False, {}

    def _op_pause(self, iv, prev=None, replay=False):
        self.paused = True
        iv.message = f"paused before step {self.step}; send resume (or stop) to continue"
        return False, {}

    def _op_resume(self, iv, prev=None, replay=False):
        if not self.paused:
            raise SurgeryError("not paused")
        self.paused = False
        self.review = None
        self._pause_deadline = None
        iv.message = f"resumed at step {self.step}"
        return False, {}

    def _op_undo(self, iv, prev=None, replay=False):
        target = iv.args.get("id")
        x = self.active.pop(target, None)
        if x is None:
            raise SurgeryError(f"no active intervention {target!r} (active: {', '.join(self.active) or 'none'})")
        if x.undo is not None:
            x.undo()
        if x.op in ("lr_scale", "freeze"):
            self._recompute_scale()
        iv.message = f"undid {target} ({x.op})"
        return False, {}

    # ------------------------------------------------------------ reinit_dead
    def _op_reinit_dead(self, iv, prev=None, replay=False):
        name = iv.args.get("module")
        mod = self._module(name)
        if not S.dead_kind(mod):
            raise SurgeryError(f"'{name}' is a {type(mod).__name__}; reinit_dead needs a ReLU-family activation module")
        job: dict[str, Any] = {
            "iv": iv,
            "module": name,
            "order": [],
            "alive": None,
            "seen": False,
            "handles": [],
            "layout": None,  # of the last layout-fixing module that ran before `name`
        }

        def order_hook(m, i, o, n=None):
            if n not in job["order"]:
                job["order"].append(n)
            if m is not mod:
                job["layout"] = S.layout_of(m) or job["layout"]

        def act_hook(m, i, o):
            t = o if isinstance(o, torch.Tensor) else None
            if t is None or t.ndim < 2:
                return
            c = S.channel_dim_for(m, t, job["layout"]) % t.ndim
            alive = (t.detach().movedim(c, -1).reshape(-1, t.shape[c]) > 0).any(0)
            job["alive"] = alive if job["alive"] is None else job["alive"] | alive
            job["seen"] = True

        for n, m in self.model.named_modules():
            if m is not self.model and not list(m.children()):
                job["handles"].append(m.register_forward_hook(lambda m, i, o, n=n: order_hook(m, i, o, n)))
        job["handles"].append(mod.register_forward_hook(act_hook))
        self._reinit.append(job)
        iv.message = f"watching '{name}' on the next batch"
        return False, {}

    def _finish_reinit(self, job) -> None:
        for h in job["handles"]:
            h.remove()
        self._reinit.remove(job)
        res = {"op": "reinit_apply", "step": self.step, "args": {"module": job["module"]}}
        try:
            plan = self._reinit_plan(job["module"], job["order"])
            if job["alive"] is None or len(job["alive"]) != plan["units"]:
                n = None if job["alive"] is None else len(job["alive"])
                raise SurgeryError(
                    f"'{job['module']}' output has {n} units along its channel dim but "
                    f"'{plan['producer']}' produces {plan['units']}; not re-initializing"
                )
            dead = (~job["alive"]).nonzero().flatten().tolist()
            info = self.reinit_units(plan, dead)
            res.update(
                ok=True,
                id=self._new_id(),
                **info,
                message=f"re-initialized {len(dead)} of {plan['units']} units of '{job['module']}'",
            )
        except SurgeryError as e:
            res.update(ok=False, message=str(e))
        except Exception as e:
            res.update(ok=False, message=f"{type(e).__name__}: {e}")
        self._record(res)

    def _reinit_plan(self, name: str, order: list[str]) -> dict:
        if name not in order:
            raise SurgeryError(f"'{name}' did not run in the last forward pass")
        i = order.index(name)
        producer, norms = None, []
        for n in reversed(order[:i]):
            m = self.modules[n]
            if isinstance(m, _PASSTHROUGH):
                continue
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                norms.append(n)
                continue
            if isinstance(m, (nn.Linear, nn.modules.conv._ConvNd)):
                producer = n
            break
        if producer is None:
            raise SurgeryError(f"could not find the Linear/Conv layer feeding '{name}'")
        pm = self.modules[producer]
        units = pm.out_features if isinstance(pm, nn.Linear) else pm.out_channels
        consumer = None
        for n in order[i + 1 :]:
            m = self.modules[n]
            if isinstance(m, (_CHANNEL_KEEPING, nn.modules.batchnorm._BatchNorm)):
                continue
            if (isinstance(m, nn.Linear) and m.in_features == units) or (
                isinstance(m, nn.modules.conv._ConvNd) and m.in_channels == units and m.groups == 1
            ):
                consumer = n
            break
        return {"module": name, "producer": producer, "norms": norms, "consumer": consumer, "units": units}

    @torch.no_grad()
    def reinit_units(self, plan: dict, units: list[int]) -> dict:
        """Re-initialize `units` of plan['producer'] (incoming fresh, outgoing zero).

        The plan is checked against the live model before anything is changed, so a
        plan recorded on a different model raises SurgeryError and mutates nothing."""
        self._check_reinit(plan, units)
        if units:
            idx = torch.tensor(units, dtype=torch.long)
            pm = self.modules[plan["producer"]]
            w = pm.weight
            fresh = torch.empty_like(w)
            nn.init.kaiming_uniform_(fresh, a=math.sqrt(5))  # the default Linear/Conv init
            w[idx.to(w.device)] = fresh[idx.to(w.device)]
            self._reset_state(w, idx, 0)
            if getattr(pm, "bias", None) is not None:
                pm.bias[idx.to(pm.bias.device)] = 0
                self._reset_state(pm.bias, idx, 0)
            for n in plan["norms"]:
                bn = self.modules[n]
                d = idx.to(bn.running_mean.device) if bn.running_mean is not None else idx
                if bn.affine:
                    bn.weight[d] = 1
                    bn.bias[d] = 0
                    self._reset_state(bn.weight, idx, 0)
                    self._reset_state(bn.bias, idx, 0)
                if bn.running_mean is not None:
                    bn.running_mean[d] = 0
                    bn.running_var[d] = 1
            if plan["consumer"]:
                cw = self.modules[plan["consumer"]].weight
                cw[:, idx.to(cw.device)] = 0
                self._reset_state(cw, idx, 1)
        return {"plan": plan, "units": units, "count": len(units)}

    def _check_reinit(self, plan: dict, units: list[int]) -> None:
        def get(name, kinds, what):
            m = self.modules.get(name)
            if not isinstance(m, kinds):
                found = "nothing" if m is None else type(m).__name__
                raise SurgeryError(f"reinit plan: {what} {name!r} is {found} in this model")
            return m

        try:
            n = int(plan["units"])
            producer, norms, consumer = plan["producer"], list(plan.get("norms") or []), plan.get("consumer")
        except (KeyError, TypeError, ValueError) as e:
            raise SurgeryError(f"malformed reinit plan: {e}") from None
        pm = get(producer, (nn.Linear, nn.modules.conv._ConvNd), "producer")
        out = pm.out_features if isinstance(pm, nn.Linear) else pm.out_channels
        if out != n:
            raise SurgeryError(f"reinit plan: producer {producer!r} has {out} units, plan says {n}")
        for name in norms:
            bn = get(name, nn.modules.batchnorm._BatchNorm, "norm")
            if bn.num_features != n:
                raise SurgeryError(f"reinit plan: norm {name!r} has {bn.num_features} features, expected {n}")
        if consumer:
            cm = get(consumer, (nn.Linear, nn.modules.conv._ConvNd), "consumer")
            ok = cm.in_features == n if isinstance(cm, nn.Linear) else (cm.in_channels == n and cm.groups == 1)
            if not ok:
                raise SurgeryError(f"reinit plan: consumer {consumer!r} does not take {n} input units")
        if any(not isinstance(u, int) or isinstance(u, bool) or not 0 <= u < n for u in units):
            raise SurgeryError(f"reinit units must be integers in [0, {n})")
        if len(set(units)) != len(units):
            raise SurgeryError("reinit units contain duplicates")

    def _reset_state(self, p: torch.Tensor, idx: torch.Tensor, dim: int) -> None:
        for opt in self.optimizers:
            st = opt.state.get(p)
            if not st:
                continue
            for v in st.values():
                if isinstance(v, torch.Tensor) and v.shape == p.shape:
                    v.index_fill_(dim, idx.to(v.device), 0)

    # ---------------------------------------------------------------- replay
    def replay_event(self, ev: dict) -> dict | None:
        """Re-apply a recorded ``surgery`` event (used by Replay)."""
        if not ev.get("ok"):
            return None
        op = ev.get("op")
        if op == "reinit_apply":
            return self.reinit_units(ev["plan"], ev["units"])
        if op in _NOT_REPLAYED:
            return None
        cmd = {"op": op, **(ev.get("args") or {})}
        if op != "undo":
            cmd["id"] = ev.get("id")
        if "prev" in ev:
            cmd["prev"] = ev["prev"]
        return self.apply(cmd, replay=True)


# ----------------------------------------------------------------------------
# talking to a running session from another process
# ----------------------------------------------------------------------------


def live(run: str | os.PathLike, max_age: float = 15.0) -> dict | None:
    """The heartbeat of a running session, or None if it isn't running."""
    from .distributed import control_target

    f = control_target(run) / "control" / "live.json"
    try:
        data = json.loads(f.read_text())
    except (OSError, ValueError):
        return None
    data["age_s"] = time.time() - data.get("time", 0)
    return data if data["age_s"] <= max_age else None


def send(run: str | os.PathLike, cmd: dict, *, wait: bool = True, timeout: float = 30.0) -> dict | None:
    """Send a command to a running session. Returns its result when `wait`."""
    if not isinstance(cmd, dict) or cmd.get("op") not in OPS:
        raise SurgeryError(f"unknown operation {cmd.get('op') if isinstance(cmd, dict) else cmd!r}")
    from .distributed import control_target

    run = control_target(run)  # a distributed group: rank 0 forwards to every rank
    inbox = Path(run) / "control" / "inbox"
    if not inbox.is_dir():
        raise FileNotFoundError(f"{run} has no control channel (is it a run recorded with inspect()?)")
    name = f"{time.time_ns():020d}-{uuid.uuid4().hex[:8]}.json"
    tmp = inbox / (name + ".tmp")
    tmp.write_text(json.dumps({**cmd, "cid": name, "requested_at": time.time()}))
    tmp.replace(inbox / name)
    if not wait:
        return None
    out = Path(run) / "control" / "outbox" / name
    deadline = time.time() + timeout
    while time.time() < deadline:
        if out.exists():
            with contextlib.suppress(ValueError):
                res = json.loads(out.read_text())
                with contextlib.suppress(OSError):
                    out.unlink()
                return res
        time.sleep(0.05)
    return {"ok": None, "message": f"no answer within {timeout:.0f}s; the command stays queued until the next step"}


def parse_args(items: list[str]) -> dict:
    """``["value=0.1", "params=a,b"]`` -> ``{"value": 0.1, "params": ["a", "b"]}``"""
    out: dict[str, Any] = {}
    for it in items:
        if "=" not in it:
            raise SurgeryError(f"expected key=value, got {it!r}")
        k, v = it.split("=", 1)
        if k in ("params", "groups"):
            out[k] = [x for x in v.split(",") if x]
            continue
        if k == "module":  # module names like "3" (nn.Sequential) stay strings
            out[k] = v
            continue
        try:
            out[k] = json.loads(v)
        except ValueError:
            out[k] = v
    return out


def _fmt(v) -> str:
    if v is None:
        return "None"
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def _count(names: list[str]) -> str:
    if len(names) <= 3:
        return ", ".join(names)
    return f"{len(names)} parameters"
