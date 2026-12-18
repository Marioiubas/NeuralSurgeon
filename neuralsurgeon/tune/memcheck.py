"""Memory pre-flight checks and a RAM watchdog for fine-tuning.

Two checks run before anything large is allocated:

- `check_load` (in `load_base`): do the model's weights fit in RAM, and on
  CUDA in the GPU's free memory? The weight size comes from the safetensors
  headers (local files, or the hub's metadata), not from loading.
- `check_training` (in `lora`, after the adapter is attached and before the
  first step): do the adapter, its gradients and Adam state, the activations
  saved for backward and the logits fit in what is still free?

Activation sizes come from a fit to measured saved-tensor bytes
(``torch.autograd.graph.saved_tensors_hooks``) for LoRA on GPT-2 and Llama
style models in float32, batch x sequence from 4x64 to 2x256: per token and
layer about ``32*hidden + 16*intermediate`` bytes, ``4*vocab`` bytes per
token for the float32 logits, and, when attention probabilities are kept
(eager attention, or attention dropout above 0), 12 bytes per attention
score. That fit is within 1% of the measurements it came from. Temporaries
and allocator caching add 35% of the activation and logit terms: on 8 CPU
training runs (GPT-2 and Llama shapes, float32 and bfloat16, up to 2.4 GiB)
the total was 0.98x to 1.10x the measured peak RSS.

On Apple Silicon (MPS, measured on an M4 with 16 GB, torch 2.15) the same
terms were 1.19x to 1.45x the peak of live tensors, but the Metal driver's
total, which is what takes RAM, ran 0.5 to 1.3 GiB above live tensors
because of its allocator cache. An ``allocator cache`` term of the larger of
1.25 GiB and half of (weights + the rest of the estimate) covers that: over
six LoRA runs (distilgpt2, GPT-2 float32/bfloat16, Qwen2.5-0.5B bfloat16)
weights plus estimate was 1.09x to 1.95x the driver's peak. CUDA is not
measured yet. The check also keeps a margin (``memory_fraction``, default 0.8
of what is available).

During training, `Watchdog` reads available system memory every step on
CPU and Apple Silicon (unified memory) and stops the run cleanly when it
falls below a floor, rather than letting the machine swap or freeze.
"""

from __future__ import annotations

import json
import os
import platform
import re
import struct
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from ..memory import fmt_bytes, parse_bytes

DTYPE_BYTES = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1,
    "F8_E4M3": 1, "F8_E5M2": 1,
}  # fmt: skip


class InsufficientMemoryError(MemoryError):
    """A pre-flight check found that the job would not fit in memory."""

    def __init__(self, message: str, estimate: Any = None):
        super().__init__(message)
        self.estimate = estimate


# ---------------------------------------------------------------- what is available


def _cgroup_limit() -> tuple[int, int] | None:
    """(limit, current usage) of this process's memory cgroup, if it has a limit (containers)."""
    for limit_f, usage_f in (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    ):
        try:
            raw = Path(limit_f).read_text().strip()
            if raw == "max" or int(raw) >= 1 << 60:
                return None
            return int(raw), int(Path(usage_f).read_text().strip())
        except (OSError, ValueError):
            continue
    return None


def _mac_memory() -> tuple[int, int] | None:
    try:
        total = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5).stdout)
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    m = re.search(r"page size of (\d+) bytes", out)
    page = int(m.group(1)) if m else 4096
    pages = {k.strip(): int(v.strip().rstrip(".")) for k, v in re.findall(r"^(Pages [^:]+):\s+(\d+\.?)$", out, re.M)}
    free = sum(pages.get(k, 0) for k in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"))
    return free * page, total


def system_memory() -> tuple[int | None, int | None]:
    """(available, total) RAM in bytes, respecting a container's memory limit; (None, None) if unknown."""
    avail = total = None
    try:
        import psutil

        vm = psutil.virtual_memory()
        avail, total = int(vm.available), int(vm.total)
    except ImportError:
        try:
            info = dict(re.findall(r"^(\w+):\s+(\d+) kB", Path("/proc/meminfo").read_text(), re.M))
            avail, total = int(info["MemAvailable"]) * 1024, int(info["MemTotal"]) * 1024
        except (OSError, KeyError):
            mac = _mac_memory() if platform.system() == "Darwin" else None
            if mac:
                avail, total = mac
    cg = _cgroup_limit()
    if cg is not None:
        limit, used = cg
        avail = min(avail, max(0, limit - used)) if avail is not None else max(0, limit - used)
        total = min(total, limit) if total is not None else limit
    return avail, total


def device_memory(device: Any) -> tuple[int | None, int | None]:
    """(available, total) bytes on ``device``. Apple Silicon shares system RAM with the GPU."""
    dev = torch.device(device)
    if dev.type == "cuda":
        free, cap = torch.cuda.mem_get_info(dev)
        return int(free), int(cap)
    avail, total = system_memory()
    if dev.type == "mps":
        mps = getattr(torch, "mps", None)
        rec = getattr(mps, "recommended_max_memory", None)
        used = getattr(mps, "driver_allocated_memory", None)
        if callable(rec) and callable(used):
            cap = max(0, int(rec()) - int(used()))
            avail = cap if avail is None else min(avail, cap)
    return avail, total


# ---------------------------------------------------------------- what a model needs


def _safetensors_header(path: Path) -> dict:
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n > 100 * 1024 * 1024:
            raise ValueError(f"{path}: implausible safetensors header")
        return json.loads(f.read(n))


def checkpoint_params(source: str | Path, revision: str | None = None) -> dict[str, int] | None:
    """Parameter count per checkpoint dtype (``{"BF16": n, ...}``) from safetensors
    headers, without loading weights; None when it cannot be told this way."""
    local = Path(source).expanduser()
    if local.is_dir():
        files = sorted(local.glob("*.safetensors"))
        if not files:
            return None
        counts: dict[str, int] = {}
        for f in files:
            for k, v in _safetensors_header(f).items():
                if k == "__metadata__":
                    continue
                n = 1
                for d in v["shape"]:
                    n *= int(d)
                counts[v["dtype"]] = counts.get(v["dtype"], 0) + n
        return counts
    try:
        from huggingface_hub import get_safetensors_metadata

        meta = get_safetensors_metadata(str(source), revision=revision)
        return {str(k): int(v) for k, v in meta.parameter_count.items()}
    except Exception:
        pass
    # offline, or the Hub unreachable: read the headers from the local cache snapshot
    try:
        from huggingface_hub import snapshot_download

        snap = Path(snapshot_download(str(source), revision=revision, local_files_only=True,
                                      allow_patterns=["*.safetensors"]))  # fmt: skip
    except Exception:
        return None
    return checkpoint_params(snap) if snap.is_dir() and any(snap.glob("*.safetensors")) else None


def weight_bytes(counts: dict[str, int], dtype: Any = "auto") -> int:
    """Bytes the weights take once loaded with ``dtype`` ("auto" keeps the checkpoint's)."""
    if dtype in (None, "auto"):
        return sum(n * DTYPE_BYTES.get(k, 4) for k, n in counts.items())
    size = torch.empty((), dtype=dtype).element_size()
    return sum(counts.values()) * size


@dataclass
class MemoryEstimate:
    """A breakdown of the extra memory a step needs, in bytes, against what is free."""

    device: str
    adapter: int = 0  # trainable parameters
    grads: int = 0
    optimizer: int = 0
    activations: int = 0  # saved for backward, including LoRA dropout copies
    attention: int = 0  # attention probabilities, when the model keeps them
    logits: int = 0  # float32 logits, their log-softmax and their gradient
    slack: int = 0  # temporaries and allocator overhead
    cache: int = 0  # Metal allocator cache on Apple Silicon (MPS)
    total: int = 0
    available: int | None = None
    budget: int | None = None  # available x memory_fraction
    tokens: int = 0  # batch_size x longest sequence
    notes: list[str] = field(default_factory=list)

    @property
    def fits(self) -> bool:
        return self.budget is None or self.total <= self.budget

    def to_dict(self) -> dict:
        d = asdict(self)
        d["fits"] = self.fits
        return d

    def format(self) -> str:
        parts = [
            ("adapter + grads + Adam", self.adapter + self.grads + self.optimizer),
            ("activations", self.activations),
            ("attention scores", self.attention),
            ("logits", self.logits),
            ("temporaries", self.slack),
            ("allocator cache (MPS)", self.cache),
        ]
        rows = "\n".join(f"    {k:<24} {fmt_bytes(v):>10}" for k, v in parts if v)
        avail = fmt_bytes(self.available) if self.available is not None else "unknown"
        budget = fmt_bytes(self.budget) if self.budget is not None else "unknown"
        return (
            f"  estimated extra memory for training on {self.device}: {fmt_bytes(self.total)} "
            f"({self.tokens:,} tokens per step)\n{rows}\n"
            f"  available: {avail}, budget {budget}" + "".join(f"\n  note: {n}" for n in self.notes)
        )


def _cfg(config: Any, *names: str, default: Any = None) -> Any:
    for n in names:
        v = getattr(config, n, None)
        if v is not None:
            return v
    return default


def keeps_attention_probs(config: Any) -> bool:
    """Whether a forward pass saves the attention probabilities for backward."""
    impl = getattr(config, "_attn_implementation", None) or "eager"
    dropout = float(_cfg(config, "attention_dropout", "attn_pdrop", "attention_probs_dropout_prob", default=0.0))
    return impl == "eager" or dropout > 0


def estimate_training(
    model: Any,
    *,
    batch_size: int,
    seq_len: int,
    device: Any,
    num_logits: int | None = None,
    lora_dropout: float = 0.0,
    memory_fraction: float = 0.8,
) -> MemoryEstimate:
    """Estimate the extra memory one training step of a peft LoRA ``model`` needs."""
    cfg = getattr(model, "config", None)
    h = int(_cfg(cfg, "hidden_size", "n_embd", "d_model", default=0) or 0)
    layers = int(_cfg(cfg, "num_hidden_layers", "n_layer", "num_layers", default=0) or 0)
    inter = int(_cfg(cfg, "intermediate_size", "n_inner", "ffn_dim", default=0) or 0) or 4 * h
    heads = int(_cfg(cfg, "num_attention_heads", "n_head", default=1) or 1)
    vocab = int(num_logits or _cfg(cfg, "vocab_size", default=0) or 0)
    params = [p for p in model.parameters() if p.requires_grad]
    dsize = 4
    frozen = 0
    for p in model.parameters():
        if not p.requires_grad:
            if not frozen:
                dsize = p.element_size()
            frozen += p.numel() * p.element_size()
    tokens = batch_size * seq_len
    est = MemoryEstimate(device=str(torch.device(device)), tokens=tokens)
    trainable = sum(p.numel() * p.element_size() for p in params)
    est.adapter = trainable
    est.grads = trainable
    est.optimizer = 2 * sum(p.numel() * 4 for p in params)  # Adam: two float32 moments
    scale = dsize / 4  # the fit was measured in float32
    est.activations = int(tokens * layers * (32 * h + 16 * inter) * scale)
    if lora_dropout > 0:
        ins = sum(
            m.in_features for n, m in model.named_modules() if n.endswith("base_layer") and hasattr(m, "in_features")
        )
        est.activations += tokens * ins * (dsize + 1)  # dropped input and its mask, per adapted layer
    if cfg is not None and keeps_attention_probs(cfg):
        est.attention = int(12 * batch_size * seq_len * seq_len * layers * heads * scale)
    est.logits = tokens * vocab * (4 + dsize + 4)
    # measured peak RSS on CPU was up to 1.28x the sum above (allocator caching, temporaries)
    est.slack = int(0.35 * (est.activations + est.attention + est.logits)) + 64 * 1024 * 1024
    est.total = sum((est.adapter, est.grads, est.optimizer, est.activations, est.attention, est.logits, est.slack))
    if est.device.startswith("mps"):
        est.cache = max(int(1.25 * (1 << 30)), (frozen + est.total) // 2)
        est.total += est.cache
    if not h or not layers:
        est.notes.append("model shape not recognized: activations are not estimated")
    avail, _ = device_memory(device)
    est.available = avail
    est.budget = int(avail * memory_fraction) if avail is not None else None
    if avail is None:
        est.notes.append("available memory unknown on this system: install psutil for the check to work")
    return est


def check_training(est: MemoryEstimate, mode: str = "error") -> None:
    """Raise `InsufficientMemoryError` (``mode="error"``) or warn when ``est`` does not fit."""
    if mode == "off" or est.fits:
        return
    msg = (
        f"training would need about {fmt_bytes(est.total)} more memory on {est.device}, but the budget is "
        f"{fmt_bytes(est.budget)} ({fmt_bytes(est.available)} available).\n{est.format()}\n"
        "  Lower batch_size (raise grad_accum to keep the effective batch), lower max_length, "
        "or use a smaller base model."
    )
    if est.attention:
        msg += " This model keeps attention probabilities; set attention dropout to 0 to drop that term."
    if mode == "warn":
        import warnings

        warnings.warn(msg, ResourceWarning, stacklevel=3)
        return
    raise InsufficientMemoryError(msg, est)


def check_load(
    source: str | Path,
    *,
    revision: str | None,
    dtype: Any,
    device: Any,
    memory_fraction: float = 0.8,
    mode: str = "error",
) -> dict:
    """Check, before loading, that a model's weights fit in RAM (and GPU memory on CUDA)."""
    info: dict[str, Any] = {"checked": False}
    if mode == "off":
        return info
    counts = checkpoint_params(source, revision)
    if counts is None:
        info["note"] = "weight size unknown (no safetensors metadata); not checked"
        return info
    need = weight_bytes(counts, dtype)
    info.update(checked=True, params=sum(counts.values()), weight_bytes=need)
    places = [("RAM", system_memory()[0])]
    dev = torch.device(device) if device is not None else None
    if dev is not None and dev.type == "cuda":
        places.append((f"GPU {dev}", device_memory(dev)[0]))
    for where, avail in places:
        info[f"available_{where.split()[0].lower()}"] = avail
        if avail is None:
            continue
        budget = int(avail * memory_fraction)
        if need > budget:
            msg = (
                f"{source}: the weights need {fmt_bytes(need)} ({sum(counts.values()):,} parameters) but {where} "
                f"has {fmt_bytes(avail)} available (budget {fmt_bytes(budget)}). Use a smaller model, a smaller "
                'dtype (dtype="bf16" halves float32 weights), or a machine with more memory.'
            )
            if mode == "warn":
                import warnings

                warnings.warn(msg, ResourceWarning, stacklevel=3)
            else:
                raise InsufficientMemoryError(msg, info)
    return info


def resolve_fraction(memory_fraction: float) -> float:
    if not 0 < memory_fraction <= 1:
        raise ValueError("memory_fraction must be in (0, 1]")
    return float(memory_fraction)


# ---------------------------------------------------------------- watchdog


class Watchdog:
    """Stops training before system RAM runs out (CPU and Apple Silicon).

    ``check()`` returns a reason string when available RAM has fallen below
    the floor (``floor`` bytes, default the larger of 1 GiB and 5% of RAM),
    and records the lowest available RAM and the process's peak RSS seen."""

    def __init__(self, device: Any, floor: int | str | None = None, enabled: bool = True):
        self.device = torch.device(device)
        avail, total = system_memory()
        self.enabled = enabled and self.device.type in ("cpu", "mps") and avail is not None
        if floor is None:
            floor = max(1 << 30, int(0.05 * (total or 0)))
        self.floor = parse_bytes(floor) if isinstance(floor, str) else int(floor)
        self.start_available = avail
        self.min_available = avail
        self.peak_rss = self._rss()
        self.start_rss = self.peak_rss

    @staticmethod
    def _rss() -> int | None:
        try:
            import psutil

            return int(psutil.Process(os.getpid()).memory_info().rss)
        except ImportError:
            return None

    def check(self) -> str | None:
        rss = self._rss()
        if rss is not None and (self.peak_rss is None or rss > self.peak_rss):
            self.peak_rss = rss
        if not self.enabled:
            return None
        avail = system_memory()[0]
        if avail is None:
            return None
        if self.min_available is None or avail < self.min_available:
            self.min_available = avail
        if avail < self.floor:
            return (
                f"available RAM fell to {fmt_bytes(avail)}, below the safety floor of {fmt_bytes(self.floor)}; "
                "training stopped early so the machine does not start swapping"
            )
        return None

    def summary(self) -> dict:
        return {
            "start_available": self.start_available,
            "min_available": self.min_available,
            "start_rss": self.start_rss,
            "peak_rss": self.peak_rss,
            "floor": self.floor if self.enabled else None,
        }
