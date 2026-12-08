"""Import a Hugging Face model as a versioned base for fine-tuning."""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .registry import Registry

TASKS = ("causal-lm", "seq-cls")

# files that define a local model; anything else in the directory (READMEs,
# training logs, optimizer state) does not change the base model's identity
_MODEL_SUFFIXES = (".safetensors", ".bin", ".json", ".model", ".txt", ".tiktoken", ".py", ".jinja")
_SKIP_NAMES = {"README.md", "training_args.bin", "optimizer.pt", "scheduler.pt", "trainer_state.json"}


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _need_transformers():
    try:
        import transformers
    except ImportError:
        raise ImportError('importing a model needs transformers: pip install "neuralsurgeon[finetune]"') from None
    return transformers


def tokenizer_hash(tokenizer: Any) -> str:
    """A stable fingerprint of a tokenizer: vocabulary, merges, normalizer,
    special tokens and chat template. Two tokenizers with the same hash
    produce the same token IDs."""
    h = hashlib.sha256()
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None and hasattr(backend, "to_str"):
        h.update(backend.to_str().encode("utf-8"))
    else:
        vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
        h.update(json.dumps(sorted(vocab.items()), ensure_ascii=False).encode("utf-8"))
    extra = {
        "special": {k: str(v) for k, v in sorted((getattr(tokenizer, "special_tokens_map", None) or {}).items())},
        "chat_template": getattr(tokenizer, "chat_template", None),
        "padding_side": getattr(tokenizer, "padding_side", None),
    }
    h.update(json.dumps(extra, sort_keys=True, default=str).encode("utf-8"))
    return h.hexdigest()[:16]


def _local_content_hash(root: Path, registry: Registry) -> str:
    files = sorted(
        p
        for p in root.iterdir()  # from_pretrained reads the top level only (not checkpoint-*/)
        if p.is_file() and p.suffix in _MODEL_SUFFIXES and p.name not in _SKIP_NAMES and not p.name.startswith(".")
    )
    if not files:
        raise FileNotFoundError(f"{root}: no model files (config.json, *.safetensors, *.bin) found")
    h = hashlib.sha256()
    for p in files:
        h.update(p.relative_to(root).as_posix().encode("utf-8") + b"\0")
        h.update(registry.file_hash(p).encode("ascii") + b"\n")
    return h.hexdigest()


@dataclass
class BaseModelInfo:
    """What was imported, from where, at which exact revision.

    ``id`` is ``"bm_"`` plus 16 hex digits. For a hub model it is derived from
    the name and the resolved commit; for a local directory, from the bytes of
    its model files. ``revision`` is None when the hub commit could not be
    resolved, in which case the ID is not reproducible and ``pinned`` is False."""

    id: str
    source: str
    origin: str  # "hub" or "local"
    task: str
    revision: str | None
    content_hash: str | None
    pinned: bool
    architecture: str
    model_type: str | None
    n_params: int
    dtype: str
    vocab_size: int | None
    tokenizer_hash: str | None
    pad_token_added: bool = False
    created_at: str = field(default_factory=_now)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["kind"] = "base"
        return d

    @classmethod
    def from_dict(cls, d: dict) -> BaseModelInfo:
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class BaseModel:
    """A loaded base model, its tokenizer and its record."""

    model: Any
    tokenizer: Any
    info: BaseModelInfo
    load_check: dict = field(default_factory=dict, repr=False)  # the memory pre-flight result

    @property
    def id(self) -> str:
        return self.info.id


def _model_class(transformers: Any, task: str):
    if task == "causal-lm":
        return transformers.AutoModelForCausalLM
    if task == "seq-cls":
        return transformers.AutoModelForSequenceClassification
    raise ValueError(f"unknown task {task!r}; expected one of {TASKS}")


def _dtype_kwarg(transformers: Any) -> str:
    # transformers renamed torch_dtype to dtype in 4.56
    try:
        major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    except ValueError:
        return "dtype"
    return "dtype" if (major, minor) >= (4, 56) else "torch_dtype"


def _resolve_dtype(dtype: Any) -> Any:
    if dtype is None or dtype == "auto":
        return "auto"
    if isinstance(dtype, str):
        import torch

        name = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16"}.get(dtype, dtype)
        resolved = getattr(torch, name, None)
        if not isinstance(resolved, torch.dtype):
            raise ValueError(f"unknown dtype {dtype!r}")
        return resolved
    return dtype


def _hub_commit(model: Any, source: str, revision: str | None) -> str | None:
    commit = getattr(getattr(model, "config", None), "_commit_hash", None)
    if commit:
        return str(commit)
    if revision and len(revision) == 40:
        return revision
    try:
        from huggingface_hub import HfApi

        return HfApi().model_info(source, revision=revision).sha
    except Exception:
        return None


def load_base(
    source: str | Path,
    *,
    task: str = "causal-lm",
    revision: str | None = None,
    dtype: Any = "auto",
    device: Any = None,
    num_labels: int | None = None,
    trust_remote_code: bool = False,
    register: bool = True,
    registry: Registry | None = None,
    memory_check: str = "error",
    memory_fraction: float = 0.8,
) -> BaseModel:
    """Import a model and its tokenizer from the Hugging Face hub or a local directory.

    ``task`` is ``"causal-lm"`` (text generation) or ``"seq-cls"`` (text
    classification; pass ``num_labels``). ``revision`` pins a hub branch, tag
    or commit. ``dtype`` is ``"auto"`` (the checkpoint's own), a torch dtype,
    or a name such as ``"bf16"``. ``device`` moves the model after loading.

    If the tokenizer has no padding token, the end-of-sequence token is used
    and ``info.pad_token_added`` is True. With ``register`` (default) the
    record is saved to the local registry. ``trust_remote_code`` runs Python
    code shipped with the model; leave it off unless you trust the source.

    Before loading, the weights' size is read from the safetensors headers and
    compared with available RAM (and free GPU memory on CUDA): with
    ``memory_check="error"`` (default) a model that would not fit in
    ``memory_fraction`` of it raises `InsufficientMemoryError` instead of
    swapping or crashing the machine; ``"warn"`` warns, ``"off"`` skips it."""
    transformers = _need_transformers()
    reg = registry or Registry()
    cls = _model_class(transformers, task)
    local = Path(source).expanduser()
    origin = "local" if local.is_dir() else "hub"
    if origin == "hub" and (Path(str(source)).is_absolute() or str(source).startswith((".", "~"))):
        raise FileNotFoundError(f"{source}: no such model directory")
    name = str(local.resolve()) if origin == "local" else str(source)

    common: dict[str, Any] = {"trust_remote_code": trust_remote_code}
    if origin == "hub" and revision is not None:
        common["revision"] = revision
    kwargs = dict(common)
    kwargs[_dtype_kwarg(transformers)] = _resolve_dtype(dtype)
    if task == "seq-cls" and num_labels is not None:
        kwargs["num_labels"] = num_labels

    if memory_check not in ("error", "warn", "off"):
        raise ValueError('memory_check must be "error", "warn" or "off"')
    from .memcheck import check_load, resolve_fraction

    load_check = check_load(
        name,
        revision=revision if origin == "hub" else None,
        dtype=kwargs[_dtype_kwarg(transformers)],
        device=device,
        memory_fraction=resolve_fraction(memory_fraction),
        mode=memory_check,
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(name, **common)
    model = cls.from_pretrained(name, **kwargs)

    pad_added = False
    if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token
        pad_added = True
    if getattr(model.config, "pad_token_id", None) is None and getattr(tokenizer, "pad_token_id", None) is not None:
        model.config.pad_token_id = tokenizer.pad_token_id

    if device is not None:
        model = model.to(device)

    if origin == "local":
        content: str | None = _local_content_hash(local, reg)
        commit = None
        pinned = True
        key = f"local:{content}"
    else:
        content = None
        commit = _hub_commit(model, name, revision)
        pinned = commit is not None
        key = f"hub:{name}@{commit or revision or 'unresolved'}"

    params = list(model.parameters())
    info = BaseModelInfo(
        id="bm_" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:16],
        source=name,
        origin=origin,
        task=task,
        revision=commit,
        content_hash=content,
        pinned=pinned,
        architecture=type(model).__name__,
        model_type=getattr(model.config, "model_type", None),
        n_params=sum(p.numel() for p in params),
        dtype=str(params[0].dtype).replace("torch.", "") if params else "unknown",
        vocab_size=getattr(model.config, "vocab_size", None),
        tokenizer_hash=tokenizer_hash(tokenizer),
        pad_token_added=pad_added,
    )
    if register:
        stored = reg.put("bases", info.to_dict())
        info.created_at = stored.get("created_at", info.created_at)
    return BaseModel(model=model, tokenizer=tokenizer, info=info, load_check=load_check)
