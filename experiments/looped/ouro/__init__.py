"""Ouro-1.4B, loaded with vendored model code (no ``trust_remote_code``) and checked by digest.

Experimental research code for the looped-transformer workstream (docs/research/LOOPED_TRANSFORMERS_REVIEW.md).
The model code in this folder is ByteDance's, under the Apache License 2.0; see NOTICE.md.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

REPO = "ByteDance/Ouro-1.4B"
REVISION = "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"
#: sha256 of every file the loader reads, measured on download (2026-12-31).
DIGESTS = {
    "config.json": "ce9cc13da41591b8b4deca053d7dfee06424c0228628ee862ea86d725bc163f3",
    "model.safetensors": "58872a72616c736595b8b7662079c5b12c5a162ec16eae94f21c348dfa9885af",
    "tokenizer.json": "fcb808fe5e7642f5299be28aea07fc7f6d4f4364c3ac5e408e15a772cbc8fa8d",
}
TRAINED_LOOPS = 4


class DigestMismatch(RuntimeError):
    """A downloaded file is not the one that was checked."""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def snapshot(download: bool = False) -> Path:
    """The local snapshot folder at the pinned revision. Downloads only when asked."""
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        REPO,
        revision=REVISION,
        allow_patterns=["*.json", "*.txt", "*.safetensors"],
        local_files_only=not download,
    )
    return Path(path)


def verify(folder: Path) -> None:
    for name, want in DIGESTS.items():
        got = sha256(folder / name)
        if got != want:
            raise DigestMismatch(f"{name}: sha256 {got}, expected {want}")


def load(loops: int = TRAINED_LOOPS, dtype: Any = None) -> tuple[Any, Any]:
    """Model and tokenizer, after the digest check, running ``loops`` loops (1 to any)."""
    import torch
    from transformers import AutoTokenizer

    from .configuration_ouro import OuroConfig
    from .modeling_ouro import OuroForCausalLM

    folder = snapshot()
    verify(folder)
    config = OuroConfig.from_pretrained(folder)
    config.auto_map = None  # the vendored classes are used; nothing is imported from the snapshot
    # needed under transformers 4.57; newer versions no longer default this attribute
    config.pad_token_id = getattr(config, "pad_token_id", None)
    model = OuroForCausalLM.from_pretrained(folder, config=config, torch_dtype=dtype or torch.float32)
    model.eval()
    set_loops(model, loops)
    tokenizer = AutoTokenizer.from_pretrained(folder)
    return model, tokenizer


def set_loops(model: Any, loops: int) -> None:
    """Run the shared stack ``loops`` times; the output is the last loop's (no early exit)."""
    if loops < 1:
        raise ValueError("loops must be at least 1")
    model.model.total_ut_steps = loops
    model.config.total_ut_steps = loops
    model.early_exit_step = None
    model.early_exit_threshold = None
