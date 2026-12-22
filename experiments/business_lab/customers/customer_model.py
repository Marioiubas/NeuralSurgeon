"""A customer model on the CPU, with an own random stream for each turn."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Any

import torch

MODELS = {
    "euro": ("utter-project/EuroLLM-1.7B-Instruct", "c80a5819502087c7804719bdd49ea3532e43c551"),
    "qwen": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
}
TEMPERATURE = 0.7
TOP_P = 0.9
MAX_NEW_TOKENS = 120
FIRST = 512  # tokens sorted at first; more only when they hold less than TOP_P

Chat = list[dict[str, str]]


def stream(arm: str, episode: str, turn: int) -> torch.Generator:
    digest = hashlib.sha256(f"bl1/{arm}/{episode}/{turn}".encode()).digest()
    return torch.Generator().manual_seed(int.from_bytes(digest[:8], "big") >> 1)


class OwnStreams:
    """Samples each row from its own stream, by adding Gumbel noise before a greedy choice.

    The noise a conversation gets does not depend on the other conversations in its batch.
    """

    def __init__(self, streams: list[torch.Generator]) -> None:
        self.streams = streams

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        probs = (scores.float() / TEMPERATURE).softmax(-1)
        k = min(FIRST, probs.shape[-1])
        p, token = probs.topk(k)
        if bool((p.sum(-1) < TOP_P).any()):  # the cut lies further down
            p, token = probs.sort(dim=-1, descending=True)
        p = p.masked_fill(p.cumsum(-1) - p >= TOP_P, 0.0)  # the first token is always kept
        noise = torch.stack([torch.rand(p.shape[-1], generator=g) for g in self.streams])
        choice = p.log() - (-noise.clamp(1e-20, 1 - 1e-7).log()).log()
        return torch.full_like(probs, float("-inf")).scatter(-1, token, choice)


@dataclass
class Turn:
    text: str
    prompt_tokens: int
    new_tokens: int
    cut_off: bool
    seconds: float  # of the whole batch, divided by its size


class Customer:
    def __init__(self, arm: str) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

        self.arm = arm
        name, revision = MODELS[arm]
        self.tokenizer: Any = AutoTokenizer.from_pretrained(name, revision=revision, padding_side="left")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model: Any = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=torch.bfloat16).eval()
        # `generate` fills every value we do not set from the model's own file, which for Qwen adds a
        # repetition penalty. The registration names all values, so that file must not count.
        self.model.generation_config = GenerationConfig()

    def write(self, chats: list[Chat], streams: list[torch.Generator]) -> list[Turn]:
        from transformers import GenerationConfig, LogitsProcessorList

        tok = self.tokenizer
        prompts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in chats]
        # With the tokenizer's defaults, as on the model cards: EuroLLM gets its start token here.
        batch = tok(prompts, return_tensors="pt", padding=True)
        ends = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")} - {None, tok.unk_token_id}
        config = GenerationConfig(
            do_sample=False, max_new_tokens=MAX_NEW_TOKENS, eos_token_id=sorted(ends), pad_token_id=tok.pad_token_id
        )
        start = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(
                **batch, generation_config=config, logits_processor=LogitsProcessorList([OwnStreams(streams)])
            )
        seconds = (time.perf_counter() - start) / len(chats)
        turns = []
        for i, row in enumerate(out[:, batch["input_ids"].shape[1] :].tolist()):
            stop = next((k for k, t in enumerate(row) if t in ends), None)
            kept = row if stop is None else row[:stop]
            text = tok.decode(kept, skip_special_tokens=True).strip()
            used = len(kept) + (stop is not None)
            turns.append(Turn(text, int(batch["attention_mask"][i].sum()), used, stop is None, seconds))
        return turns
