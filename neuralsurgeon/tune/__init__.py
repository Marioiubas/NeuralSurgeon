"""Fine-tuning: import a base model, version datasets, train LoRA adapters.

    import neuralsurgeon as ns

    base = ns.tune.load_base("Qwen/Qwen2.5-0.5B")       # or a local directory
    data = ns.tune.dataset("support_tickets.jsonl")     # -> ds_<16 hex>
    res = ns.tune.lora(base, data, lr=2e-4, epochs=2)  # recorded and diagnosed
    print(res.ok, res.findings, res.adapter_id)
    model, base, rec = ns.tune.adapters.load(res.adapter_id)
    print(ns.tune.format_lineage(ns.tune.lineage(res.adapter_id)))

Every base model and dataset version gets a content-derived ID and a record
in the local registry (``$NEURALSURGEON_HOME``, default ``~/.neuralsurgeon``).
Dataset versioning needs only the core install. Importing a model needs the
``finetune`` extra: ``pip install "neuralsurgeon[finetune]"``. See
docs/PERSONALIZATION.md for the plan.
"""

from . import adapters, memcheck
from .adapters import AdapterBlockedError, AdapterNotFoundError, BaseMismatchError, format_lineage, lineage
from .base import TASKS, BaseModel, BaseModelInfo, load_base, tokenizer_hash
from .data import DatasetChangedError, DatasetVersion, dataset, load_dataset_version
from .lora import LoraConfig, TuneResult, default_device, format_result, lora
from .memcheck import InsufficientMemoryError, MemoryEstimate, estimate_training, system_memory
from .registry import Registry, default_home

__all__ = [
    "AdapterBlockedError",
    "AdapterNotFoundError",
    "BaseMismatchError",
    "adapters",
    "memcheck",
    "InsufficientMemoryError",
    "MemoryEstimate",
    "estimate_training",
    "system_memory",
    "format_lineage",
    "lineage",
    "TASKS",
    "BaseModel",
    "BaseModelInfo",
    "DatasetChangedError",
    "DatasetVersion",
    "Registry",
    "dataset",
    "default_home",
    "LoraConfig",
    "TuneResult",
    "default_device",
    "format_result",
    "load_base",
    "lora",
    "load_dataset_version",
    "tokenizer_hash",
]
