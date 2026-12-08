"""Fine-tuning: import a base model, version datasets, and (soon) train adapters.

    import neuralsurgeon as ns

    base = ns.tune.load_base("Qwen/Qwen2.5-0.5B")       # or a local directory
    data = ns.tune.dataset("support_tickets.jsonl")     # -> ds_<16 hex>
    print(base.id, data.id, data.rows, data.schema)

Every base model and dataset version gets a content-derived ID and a record
in the local registry (``$NEURALSURGEON_HOME``, default ``~/.neuralsurgeon``).
Dataset versioning needs only the core install. Importing a model needs the
``finetune`` extra: ``pip install "neuralsurgeon[finetune]"``. See
docs/PERSONALIZATION.md for the plan.
"""

from .base import TASKS, BaseModel, BaseModelInfo, load_base, tokenizer_hash
from .data import DatasetChangedError, DatasetVersion, dataset, load_dataset_version
from .registry import Registry, default_home

__all__ = [
    "TASKS",
    "BaseModel",
    "BaseModelInfo",
    "DatasetChangedError",
    "DatasetVersion",
    "Registry",
    "dataset",
    "default_home",
    "load_base",
    "load_dataset_version",
    "tokenizer_hash",
]
