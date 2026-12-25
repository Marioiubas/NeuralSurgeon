"""The models of B5 with sampled answers. The random numbers of an answer follow from the seed and its name alone, so
they do not depend on what else is in the batch.
"""

from __future__ import annotations

import hashlib
from typing import Any

import employee_model
from employee_workflow import Prompt

#: `B6B_REGISTRATION.md`, section 3. Everything else is as in B5, the repetition penalty of the first reader included.
TEMPERATURE, TOP_P, TOP_K = 0.7, 0.8, 20
ARMS = {"flow": "W-P", "free": "T-4"}


class Draw:
    """Picks one word for each row: adds to the scores of the words that are left what makes the largest one a draw."""

    def __init__(self, seeds: list[int]) -> None:
        import torch

        self.rows = [torch.Generator().manual_seed(s) for s in seeds]

    def __call__(self, ids: Any, scores: Any) -> Any:
        import torch

        best, words = (scores.float() / TEMPERATURE).topk(TOP_K, dim=-1)  # sorted
        share = best.softmax(-1)
        before = share.cumsum(-1) - share
        best = best.masked_fill(before >= TOP_P, -torch.inf)
        # One number for each word of the vocabulary, so that the order of the words does not matter.
        size = scores.shape[-1]
        noise = torch.stack([torch.rand(size, generator=g) for g in self.rows]).clamp_min(1e-20).gather(1, words)
        out = torch.full_like(scores, -torch.inf, dtype=torch.float32)
        return out.scatter(1, words, best - torch.log(-torch.log(noise.clamp_max(1 - 1e-7))))


class Sampled(employee_model.Models):
    def __init__(self, system: str, seed: int) -> None:
        super().__init__(ARMS[system], "b6b")
        self.system, self.seed = system, seed
        self.names: dict[str, list[str]] = {}
        self.rows: list[str] = []
        for model in {id(m): m for m in self.models.values()}.values():
            self._sample(model)

    def _sample(self, model: Any) -> None:
        plain = model.generate

        def generate(**k: Any) -> Any:
            return plain(**k, logits_processor=[Draw([self.number(name) for name in self.rows])])

        model.generate = generate

    def record(self) -> dict[str, Any]:
        """What decides the answers, beside the code."""
        return {
            "system": self.system,
            "model": self.name,
            "revision": self.revision,
            "dtype": "bfloat16",
            "sampling": {"temperature": TEMPERATURE, "top_p": TOP_P, "top_k": TOP_K, "seed": self.seed},
        }

    def number(self, name: str) -> int:
        return int(hashlib.sha256(f"b6b/draw/{self.seed}/{self.system}/{name}".encode()).hexdigest()[:15], 16)

    def render(self, p: Prompt) -> str:
        text = super().render(p)
        self.names.setdefault(text, []).append(p.name)
        return text

    def batches(self, prompts: list[Prompt], size: int | None = None) -> Any:
        self.names = {}
        return super().batches(prompts, size)

    def _generate(self, texts: list[str], *rest: Any) -> Any:
        # Equal texts keep their order in `batches`.
        self.rows = [self.names[t].pop(0) for t in texts]
        return super()._generate(texts, *rest)
