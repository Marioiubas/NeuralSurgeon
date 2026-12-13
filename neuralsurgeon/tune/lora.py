"""LoRA fine-tuning with the debugger attached to every run.

A plain PyTorch loop (no HF Trainer): NeuralSurgeon sees every forward,
backward and optimizer step, so its detectors and the run UI work as for any
other training run, and the result says what went wrong in plain words.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import random
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from ..store import atomic_write
from .base import BaseModel, load_base
from .data import DatasetVersion, dataset

IGNORE = -100


@dataclass
class LoraConfig:
    """Settings for `lora`. The defaults are a reasonable start for small
    instruction or classification datasets.

    Data fields: a row is used as ``prompt`` + ``completion`` (the loss is on
    the completion only, unless ``train_on_prompt``), a chat ``messages`` list
    (the loss is on the last assistant turn), or plain ``text`` (loss on every
    token). For ``seq-cls`` bases, rows need ``text`` and ``label``."""

    r: int = 8
    alpha: int = 16
    dropout: float = 0.05
    target_modules: list[str] | str | None = None  # None: peft's default for the architecture, else "all-linear"
    lr: float = 2e-4
    epochs: float = 1.0
    max_steps: int | None = None
    batch_size: int = 8
    grad_accum: int = 1
    max_length: int = 512
    weight_decay: float = 0.0
    warmup_steps: int = 0
    scheduler: str = "linear"  # linear, cosine or constant (after warmup)
    max_grad_norm: float | None = 1.0
    eval_fraction: float = 0.1
    eval_every: int = 25
    seed: int = 0
    text_field: str = "text"
    prompt_field: str = "prompt"
    completion_field: str = "completion"
    messages_field: str = "messages"
    label_field: str = "label"
    train_on_prompt: bool = False
    profile: str = "light"

    def validate(self) -> None:
        if self.r < 1 or self.alpha <= 0:
            raise ValueError("r must be >= 1 and alpha > 0")
        if self.batch_size < 1 or self.grad_accum < 1 or self.max_length < 2:
            raise ValueError("batch_size and grad_accum must be >= 1 and max_length >= 2")
        if not 0 <= self.eval_fraction < 1:
            raise ValueError("eval_fraction must be in [0, 1)")
        if self.scheduler not in ("linear", "cosine", "constant"):
            raise ValueError("scheduler must be linear, cosine or constant")
        if self.max_steps is None and self.epochs <= 0:
            raise ValueError("epochs must be > 0 (or set max_steps)")


@dataclass
class TuneResult:
    """What a `lora` run produced.

    ``ok`` is False when the debugger reported an error-level finding, or
    training stopped early (``stopped_reason``); the adapter is still saved,
    so it can be inspected, but should not be used before that is understood."""

    adapter_dir: Path
    run_path: Path
    base_id: str
    dataset_id: str
    config: dict
    steps: int
    train_loss: float | None
    eval_loss: float | None
    best_eval_loss: float | None
    best_eval_step: int | None
    findings: list[dict] = field(default_factory=list)
    truncated_rows: int = 0
    rows_without_target: int = 0
    label_map: dict | None = None
    seconds: float = 0.0
    adapter_id: str | None = None
    name: str | None = None
    version: int | None = None
    parent_adapter: str | None = None
    stopped_reason: str | None = None  # set when training stopped early (low memory, out of memory)
    memory: dict = field(default_factory=dict)
    model: Any = field(default=None, repr=False)

    @property
    def ok(self) -> bool:
        return self.stopped_reason is None and not any(f.get("severity") == "error" for f in self.findings)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("model")
        d["ok"] = self.ok
        d["adapter_dir"], d["run_path"] = str(self.adapter_dir), str(self.run_path)
        return d


def _need_peft():
    try:
        import peft
    except ImportError:
        raise ImportError('LoRA needs peft: pip install "neuralsurgeon[finetune]"') from None
    return peft


def _is_oom(e: BaseException) -> bool:
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


def _free(dev: torch.device) -> None:
    import gc

    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    elif dev.type == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


def default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------- encoding


def _ids(tok: Any, text: str, special: bool) -> list[int]:
    return list(tok(text, add_special_tokens=special)["input_ids"])


def _encode_lm(row: dict, tok: Any, cfg: LoraConfig) -> tuple[list[int], list[int], bool]:
    """input_ids and labels for one causal-LM row; True if the target was cut by max_length."""
    eos = [tok.eos_token_id] if tok.eos_token_id is not None else []
    msgs = row.get(cfg.messages_field)
    if isinstance(msgs, list) and msgs and getattr(tok, "chat_template", None):
        last = msgs[-1]
        if not (isinstance(last, dict) and last.get("role") == "assistant"):
            raise ValueError(f"the last message must be the assistant's reply, got {last!r}")
        enc = tok.apply_chat_template(msgs[:-1], add_generation_prompt=True, tokenize=True)
        prompt_ids = list(enc["input_ids"] if hasattr(enc, "keys") else enc)  # a dict in transformers >= 5
        target_ids = _ids(tok, str(last.get("content", "")), False) + eos
    elif cfg.prompt_field in row and cfg.completion_field in row:
        prompt_ids = _ids(tok, str(row[cfg.prompt_field]), True)
        target_ids = _ids(tok, str(row[cfg.completion_field]), False) + eos
    elif cfg.text_field in row:
        prompt_ids, target_ids = [], _ids(tok, str(row[cfg.text_field]), True) + eos
    else:
        raise ValueError(
            f"row has none of the fields {cfg.prompt_field!r}+{cfg.completion_field!r}, "
            f"{cfg.messages_field!r} or {cfg.text_field!r}: {sorted(row)}"
        )
    ids = (prompt_ids + target_ids)[: cfg.max_length]
    if cfg.train_on_prompt or not prompt_ids:
        labels = list(ids)
    else:
        labels = ([IGNORE] * len(prompt_ids) + target_ids)[: cfg.max_length]
    cut = len(prompt_ids) + len(target_ids) > cfg.max_length
    return ids, labels, cut


def _encode_cls(row: dict, tok: Any, cfg: LoraConfig, label_map: dict) -> tuple[list[int], int, bool]:
    if cfg.text_field not in row or cfg.label_field not in row:
        raise ValueError(f"classification rows need {cfg.text_field!r} and {cfg.label_field!r}: {sorted(row)}")
    ids = _ids(tok, str(row[cfg.text_field]), True)
    return ids[: cfg.max_length], label_map[str(row[cfg.label_field])], len(ids) > cfg.max_length


def _label_map(rows: list[dict], cfg: LoraConfig) -> dict[str, int]:
    vals = {row.get(cfg.label_field) for row in rows}
    ints = [v for v in vals if isinstance(v, int) and not isinstance(v, bool)]
    if len(ints) == len(vals):
        return {str(v): v for v in sorted(ints)}
    return {str(v): i for i, v in enumerate(sorted(vals, key=str))}


def _collate(batch: list[tuple[list[int], Any]], pad_id: int, cls: bool, device: torch.device) -> dict:
    n = max(len(ids) for ids, _ in batch)
    input_ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    labels = (
        torch.tensor([y for _, y in batch], dtype=torch.long)
        if cls
        else torch.full((len(batch), n), IGNORE, dtype=torch.long)
    )
    for i, (ids, y) in enumerate(batch):
        input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        mask[i, : len(ids)] = 1
        if not cls:
            labels[i, : len(y)] = torch.tensor(y, dtype=torch.long)
    return {"input_ids": input_ids.to(device), "attention_mask": mask.to(device), "labels": labels.to(device)}


def _schedule(cfg: LoraConfig, total: int):
    def f(step: int) -> float:
        if cfg.warmup_steps and step < cfg.warmup_steps:
            return (step + 1) / cfg.warmup_steps
        if cfg.scheduler == "constant":
            return 1.0
        frac = (step - cfg.warmup_steps) / max(1, total - cfg.warmup_steps)
        frac = min(max(frac, 0.0), 1.0)
        return 1.0 - frac if cfg.scheduler == "linear" else 0.5 * (1 + math.cos(math.pi * frac))

    return f


@torch.no_grad()
def _evaluate(model: Any, batches: list[dict]) -> float | None:
    if not batches:
        return None
    was = model.training
    model.eval()
    tot, n = 0.0, 0
    for b in batches:
        loss = model(**b).loss
        w = int((b["labels"] != IGNORE).sum()) if b["labels"].dim() > 1 else len(b["labels"])
        if w and torch.isfinite(loss):
            tot += float(loss) * w
            n += w
    model.train(was)
    return tot / n if n else float("nan")


# ---------------------------------------------------------------- lora


def lora(
    base: BaseModel | str | Path,
    data: DatasetVersion | str | Path | Iterable[dict],
    config: LoraConfig | None = None,
    *,
    eval_data: DatasetVersion | str | Path | Iterable[dict] | None = None,
    runs_dir: str | Path = "runs",
    run: str | None = None,
    device: Any = None,
    expect: Iterable[str] = (),
    verbose: bool = True,
    name: str | None = None,
    resume_from: str | None = None,
    register: bool = True,
    registry: Any = None,
    memory_check: str = "error",
    memory_fraction: float = 0.8,
    memory_floor: int | str | None = None,
    watch: dict | None = None,
    step_hook: Any = None,
    **overrides: Any,
) -> TuneResult:
    """Fine-tune ``base`` on ``data`` with LoRA, recorded and diagnosed by NeuralSurgeon.

    ``base`` is a `BaseModel` (from `load_base`) or anything `load_base`
    accepts; ``data`` is a `DatasetVersion` or anything `dataset` accepts.
    Settings come from ``config`` (a `LoraConfig`) and keyword overrides
    such as ``lr=1e-4, epochs=3``. Without ``eval_data``, a seeded
    ``eval_fraction`` of the rows is held out for validation.

    The run is recorded under ``runs_dir`` (open it with ``neuralsurgeon
    open``) and the adapter is saved to ``<run>/adapter`` with a
    ``neuralsurgeon.json`` describing the base, data, settings and findings.
    Detectors in ``expect`` are treated as intended.

    With ``register`` (default) the adapter is added to the registry, as the
    next version of ``name`` if given (see `neuralsurgeon.tune.adapters`).
    ``resume_from`` (an adapter ID, name or name@version) continues training
    a registered adapter instead of starting a new one; the new adapter
    records it as its parent. Training changes ``base.model`` in place: load
    the base again for another run.

    Memory: before the first step, the memory a step needs (adapter, Adam
    state, activations for the longest batch, logits) is estimated and
    compared with what the device has free; with ``memory_check="error"``
    (default) a job that would not fit in ``memory_fraction`` of it raises
    `InsufficientMemoryError` with a breakdown, ``"warn"`` warns, ``"off"``
    skips it. While training on CPU or Apple Silicon, a watchdog stops the run
    cleanly when available RAM falls below ``memory_floor`` (default: 1 GiB or
    5% of RAM, whichever is larger); out-of-memory errors on a GPU also stop it
    cleanly. A stopped run keeps its adapter, with ``stopped_reason`` set and
    ``ok`` False.

    ``watch`` (see `neuralsurgeon.inspect`) runs the detectors while training
    and can hold training for review when one reports a problem, so an agent
    connected over MCP can diagnose it and operate before training goes on.

    ``step_hook(step, optimizer)``, if given, is called before every optimizer
    step, after gradient clipping and after the scheduler has set the learning
    rate. It is meant for controlled experiments, e.g. planting a learning-rate
    fault; the learning rate it leaves is the one logged and used."""
    from .. import recorder
    from ..analysis import analyze

    peft = _need_peft()
    from . import memcheck

    if memory_check not in ("error", "warn", "off"):
        raise ValueError('memory_check must be "error", "warn" or "off"')
    fraction = memcheck.resolve_fraction(memory_fraction)
    cfg = LoraConfig(**{**asdict(config or LoraConfig()), **overrides})
    cfg.validate()
    t_start = time.perf_counter()

    if not isinstance(base, BaseModel):
        base = load_base(base)
    if any("lora_" in n for n, _ in base.model.named_modules()):
        raise ValueError(
            "this base model already has LoRA layers from an earlier run (training changes base.model in place); "
            "load the base again with ns.tune.load_base(), or continue that adapter with resume_from="
        )
    parent_rec = None
    if resume_from is not None:
        from .adapters import get as _get_adapter

        parent_rec = _get_adapter(resume_from, registry)
        if parent_rec["base_id"] != base.id:
            raise ValueError(f"adapter {parent_rec['id']} was trained on base {parent_rec['base_id']}, not {base.id}")
    if not isinstance(data, DatasetVersion):
        data = dataset(data, tokenizer=base.tokenizer)
    ev = None
    if eval_data is not None:
        ev = eval_data if isinstance(eval_data, DatasetVersion) else dataset(eval_data, tokenizer=base.tokenizer)

    tok, cls = base.tokenizer, base.info.task == "seq-cls"
    if tok.pad_token_id is None:
        raise ValueError("the tokenizer has no padding token; load the base with ns.tune.load_base()")
    dev = torch.device(device) if device is not None else default_device()

    rows = list(data.iter_rows())
    rng = random.Random(cfg.seed)
    if ev is not None:
        train_rows, eval_rows = rows, list(ev.iter_rows())
    else:
        order = list(range(len(rows)))
        rng.shuffle(order)
        n_eval = round(len(rows) * cfg.eval_fraction) if len(rows) >= 10 else 0
        held = set(order[:n_eval])
        train_rows = [r for i, r in enumerate(rows) if i not in held]
        eval_rows = [r for i, r in enumerate(rows) if i in held]

    label_map = _label_map(rows + eval_rows, cfg) if cls else None
    if cls and label_map is not None and len(label_map) > base.model.config.num_labels:
        raise ValueError(
            f"the data has {len(label_map)} labels but the model was loaded with "
            f"num_labels={base.model.config.num_labels}; load it with num_labels={len(label_map)}"
        )

    def encode(rs: list[dict]) -> tuple[list[tuple[list[int], Any]], int]:
        out: list[tuple[list[int], Any]] = []
        cut = 0
        for r in rs:
            y: Any
            if cls:
                ids, y, c = _encode_cls(r, tok, cfg, label_map or {})
            else:
                ids, y, c = _encode_lm(r, tok, cfg)
            out.append((ids, y))
            cut += c
        return out, cut

    train_enc, truncated = encode(train_rows)
    no_target = 0 if cls else sum(1 for _, y in train_enc if all(t == IGNORE for t in y))
    if no_target == len(train_enc):
        raise ValueError(
            f"every training row loses its whole target at max_length={cfg.max_length}: the prompts are longer "
            "than max_length, so nothing would be learned. Raise max_length or shorten the prompts."
        )
    eval_enc, _ = encode(eval_rows)
    eval_batches = [
        _collate(eval_enc[i : i + cfg.batch_size], tok.pad_token_id, cls, dev)
        for i in range(0, len(eval_enc), cfg.batch_size)
    ]

    torch.manual_seed(cfg.seed)
    task_type = peft.TaskType.SEQ_CLS if cls else peft.TaskType.CAUSAL_LM
    lcfg = peft.LoraConfig(
        r=cfg.r,
        lora_alpha=cfg.alpha,
        lora_dropout=cfg.dropout,
        target_modules=cfg.target_modules,
        task_type=task_type,
    )
    if parent_rec is not None:
        model = peft.PeftModel.from_pretrained(base.model, parent_rec["files"], is_trainable=True)
        pc = model.peft_config["default"]
        cfg.r, cfg.alpha, cfg.dropout = pc.r, pc.lora_alpha, pc.lora_dropout
        tm = pc.target_modules
        cfg.target_modules = sorted(tm) if isinstance(tm, (set, list, tuple)) else tm
        if verbose:
            print(f"[neuralsurgeon] continuing adapter {parent_rec['id']}")
    else:
        model = None
    try:
        if model is None:
            model = peft.get_peft_model(base.model, lcfg)
    except ValueError as e:
        if cfg.target_modules is not None:
            raise
        lcfg.target_modules = "all-linear"  # no default for this architecture
        model = peft.get_peft_model(base.model, lcfg)
        if verbose:
            print(f"[neuralsurgeon] no LoRA default for this architecture ({e}); adapting all linear layers")
    model.to(dev)
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    longest = max((len(ids) for ids, _ in train_enc), default=1)
    estimate = memcheck.estimate_training(
        model,
        batch_size=cfg.batch_size,
        seq_len=longest,
        device=dev,
        num_logits=len(label_map) if cls and label_map else None,
        lora_dropout=cfg.dropout,
        memory_fraction=fraction,
    )
    memcheck.check_training(estimate, memory_check)
    if verbose and memory_check != "off":
        print(f"[neuralsurgeon] memory check passed:\n{estimate.format()}")
    watchdog = memcheck.Watchdog(dev, floor=memory_floor, enabled=memory_check != "off")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    stopped_reason: str | None = None
    steps_done = 0
    opt = torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=cfg.weight_decay)

    per_epoch = max(1, math.ceil(len(train_enc) / (cfg.batch_size * cfg.grad_accum)))
    total = cfg.max_steps or max(1, math.ceil(cfg.epochs * per_epoch))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _schedule(cfg, total))

    run_name = run or f"lora-{data.id[3:11]}-{_dt.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    meta = {
        "labels_shifted_by_model": not cls,
        "tune": {
            "parent_adapter": parent_rec["id"] if parent_rec else None,
            "base_id": base.id,
            "base_source": base.info.source,
            "base_revision": base.info.revision,
            "task": base.info.task,
            "dataset_id": data.id,
            "eval_dataset_id": ev.id if ev is not None else None,
            "train_rows": len(train_enc),
            "eval_rows": len(eval_enc),
            "truncated_rows": truncated,
            "rows_without_target": no_target,
            "trainable_params": sum(p.numel() for p in trainable),
            "total_params": sum(p.numel() for p in model.parameters()),
        },
    }
    evals: list[tuple[int, float]] = []
    train_losses: list[float] = []
    order = list(range(len(train_enc)))
    pos = len(order)  # forces a shuffle on the first draw

    def draw() -> list[tuple[list[int], Any]]:
        nonlocal pos
        out: list[tuple[list[int], Any]] = []
        while len(out) < cfg.batch_size:
            if pos >= len(order):
                rng.shuffle(order)
                pos = 0
            take = order[pos : pos + cfg.batch_size - len(out)]
            out += [train_enc[i] for i in take]
            pos += len(take)
            if len(order) < cfg.batch_size and pos >= len(order):
                break  # tiny dataset: a short batch rather than duplicates
        return out

    with recorder.inspect(
        model,
        optimizer=opt,
        run=run_name,
        runs_dir=runs_dir,
        profile=cfg.profile,
        config=asdict(cfg),
        meta=meta,
        state={"scheduler": sched},
        expect=expect,
        watch=watch,
        verbose=verbose,
    ) as session:
        for step in range(total):
            stopped_reason = watchdog.check()
            if stopped_reason:
                break
            try:
                if eval_batches and step % cfg.eval_every == 0:
                    v = _evaluate(model, eval_batches)
                    if v is not None:
                        evals.append((step, v))
                        session.log(**{"eval/loss": v})
                acc = 0.0
                for _ in range(cfg.grad_accum):
                    batch = _collate(draw(), tok.pad_token_id, cls, dev)
                    loss = model(**batch).loss
                    loss.backward()
                    acc += float(loss.detach())
                    del loss, batch
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                if not _is_oom(e):
                    raise
                opt.zero_grad(set_to_none=True)
                _free(dev)
                stopped_reason = (
                    f"out of memory on {dev} at step {step} ({str(e).splitlines()[0][:160]}); "
                    "lower batch_size or max_length"
                )
                break
            if cfg.grad_accum > 1:
                for p in trainable:
                    if p.grad is not None:
                        p.grad.div_(cfg.grad_accum)
            if cfg.max_grad_norm:
                torch.nn.utils.clip_grad_norm_(trainable, cfg.max_grad_norm)
            if step_hook is not None:
                step_hook(step, opt)
            session.log(lr=opt.param_groups[0]["lr"])
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            train_losses.append(acc / cfg.grad_accum)
            steps_done += 1
        if stopped_reason:
            session.emit_event(None, "stopped", reason=stopped_reason, completed_steps=steps_done)
            if verbose:
                print(f"[neuralsurgeon] {stopped_reason}")
        elif eval_batches:
            v = _evaluate(model, eval_batches)
            if v is not None:
                evals.append((total, v))
                session.log(**{"eval/loss": v})
        run_path = Path(session.path)

    findings = [f for f in analyze(run_path, write=False) if f.get("detector") not in set(expect)]
    adapter_dir = run_path / "adapter"
    model.save_pretrained(adapter_dir)
    finite = [(s, v) for s, v in evals if math.isfinite(v)]
    best = min(finite, key=lambda e: e[1]) if finite else None
    tail = train_losses[-max(1, len(train_losses) // 10) :]
    res = TuneResult(
        adapter_dir=adapter_dir,
        run_path=run_path,
        base_id=base.id,
        dataset_id=data.id,
        config=asdict(cfg),
        steps=steps_done,
        train_loss=sum(tail) / len(tail) if tail else None,
        eval_loss=evals[-1][1] if evals else None,
        best_eval_loss=best[1] if best else None,
        best_eval_step=best[0] if best else None,
        findings=findings,
        truncated_rows=truncated,
        rows_without_target=no_target,
        label_map=label_map,
        seconds=time.perf_counter() - t_start,
        model=model,
        parent_adapter=parent_rec["id"] if parent_rec else None,
        stopped_reason=stopped_reason,
        memory={
            "estimate": estimate.to_dict(),
            **watchdog.summary(),
            "cuda_peak_allocated": torch.cuda.max_memory_allocated(dev) if dev.type == "cuda" else None,
        },
    )
    record = {**res.to_dict(), "meta": meta["tune"], "eval_curve": evals, "kind": "lora-adapter"}

    def write(tmp: Path) -> None:
        tmp.write_text(json.dumps(record, indent=1, default=str) + "\n", encoding="utf-8")

    atomic_write(adapter_dir / "neuralsurgeon.json", write)
    if register:
        from .adapters import register as _register

        rec = _register(res, name=name, registry=registry)
        res.adapter_id, res.name, res.version = rec["id"], rec.get("name"), rec.get("version")
    if verbose:
        print(format_result(res))
    return res


def format_result(res: TuneResult) -> str:
    """A short plain-language summary of a `lora` run."""

    def f(x: float | None) -> str:
        return "n/a" if x is None else f"{x:.4g}"

    lines = [
        f"[neuralsurgeon] LoRA run {'OK' if res.ok else 'FAILED CHECKS'}: {res.steps} steps in {res.seconds:.0f}s",
        f"  train loss {f(res.train_loss)}  eval loss {f(res.eval_loss)}"
        + (f"  (best {f(res.best_eval_loss)} at step {res.best_eval_step})" if res.best_eval_step is not None else ""),
        f"  adapter: {res.adapter_dir}"
        + (
            f"  ({res.adapter_id}" + (f", {res.name} v{res.version}" if res.name else "") + ")"
            if res.adapter_id
            else ""
        ),
        f"  run:     {res.run_path}  (neuralsurgeon open {res.run_path})",
    ]
    if res.stopped_reason:
        lines.insert(1, f"  STOPPED EARLY: {res.stopped_reason}")
    if res.truncated_rows:
        lines.append(f"  note: {res.truncated_rows} training rows were cut at max_length")
    if res.rows_without_target:
        lines.append(f"  note: {res.rows_without_target} of them lost their whole target and taught nothing")
    for x in res.findings:
        lines.append(f"  [{x['severity']}] {x['detector']}: {x['title']}")
    return "\n".join(lines)
