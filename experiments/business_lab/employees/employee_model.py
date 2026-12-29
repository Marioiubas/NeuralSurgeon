"""The employee's models on the CPU: the 1.5B, the same with the existing WS3c seed-0 adapter, and the 4B."""

from __future__ import annotations

import copy
import ctypes
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from employee_workflow import Prompt

ROOT = Path(__file__).resolve().parents[3]
CAMPAIGN = ROOT / "experiments" / "campaign4"
ADAPTERS = ROOT / "benchmarks" / "open_models" / "campaign4" / "ws3c" / "raw"
QWEN4B = ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a")
BATCH = 8  # as in the runs of the configuration of record
SHARED_BATCH = 24
BATCH_TOKENS = 80_000  # about 2.3 GB of cache
JOINED_BATCH = 12  # the 4B needs about 32 KB for each token
JOINED_TOKENS = 40_000
USER = "<|im_start|>user"
Json = dict[str, Any]


def join(caches: list[Any], length: int) -> Any:
    """One cache of several rows, for prompts of different lengths.

    Padding goes to the left of the keys. Recurrent layers have no positions, so their states are only stacked:
    padding *inside* a prompt would wear them down.
    """
    import torch
    from torch.nn.functional import pad

    out = copy.copy(caches[0])
    out.layers = [copy.copy(layer) for layer in caches[0].layers]
    for k, layer in enumerate(out.layers):
        rows = [c.layers[k] for c in caches]
        if hasattr(layer, "recurrent_states"):
            layer.conv_states = {0: torch.cat([r.conv_states[0] for r in rows])}
            layer.recurrent_states = {0: torch.cat([r.recurrent_states[0] for r in rows])}
            layer.cumulative_length_linear = torch.tensor(length)
        else:
            for name in ("keys", "values"):
                parts = [getattr(r, name) for r in rows]
                setattr(layer, name, torch.cat([pad(p, (0, 0, length - p.shape[-2], 0)) for p in parts]))
    return out


def give_back() -> None:
    """Returns freed memory to the system. Otherwise it piles up until the 4B's weights no longer fit beside it."""
    trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
    if trim:
        trim(0)


class Models:
    """`base` continues with settings named here. `first` keeps those of the configuration of record,
    where `generate` takes what is not set from the model's own file, a repetition penalty included.
    The 4B is both readers of its arms, with settings named here."""

    def __init__(self, arm: str, study: str = "b3") -> None:
        sys.path[:0] = [str(CAMPAIGN / d) for d in ("ws3c", "ws3b", "ws3", "ws2")]
        import eff_c
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

        self.eff_c, self.arm, self.study = eff_c, arm, study
        self.large = "-4" in arm
        ws2, eff_b = eff_c.ws2, eff_c.eff_b
        torch.set_num_threads(ws2.THREADS)
        self.name, self.revision = QWEN4B if self.large else eff_c.eff.LARGE
        self.tokenizer: Any = AutoTokenizer.from_pretrained(self.name, revision=self.revision, padding_side="left")

        def load(dtype: Any) -> Any:
            return AutoModelForCausalLM.from_pretrained(self.name, revision=self.revision, dtype=dtype).eval()

        self.training: Json | None = None
        first = None
        if arm.startswith("W-A"):
            from peft import PeftModel

            folder, self.training = eff_c.verified_large_adapter(ADAPTERS, 0)
            first = PeftModel.from_pretrained(load(torch.float32), str(folder)).eval().merge_and_unload().eval()
            first = eff_b.apply_scheme(first, "bf16")
        base = load(torch.bfloat16)
        self.models = {"base": base, "first": first or base}
        self.starts: dict[str, Any] = {}
        own = GenerationConfig() if self.large else self.models["first"].generation_config
        self.settings = {"first": own, "base": GenerationConfig()}

    def render(self, p: Prompt) -> str:
        # Only the 4B's template knows `enable_thinking`.
        text: str = self.tokenizer.apply_chat_template(
            p.messages, tools=p.tools, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        return text

    def batches(self, prompts: list[Prompt], size: int | None = None) -> Iterator[tuple[list[int], list[Json]]]:
        """The answers batch by batch, each with the places of its prompts.

        Leaving out the prompts of finished batches does not change the batches that remain.
        """
        tok = self.tokenizer
        texts = [self.render(p) for p in prompts]
        lengths = [len(tok(t).input_ids) for t in texts]
        # Agents repeat a long system message with all tools, so it is computed once.
        starts = [t[: t.index(USER)] if p.tools else "" for p, t in zip(prompts, texts, strict=True)]
        groups = [(p.reader, p.max_new_tokens, s) for p, s in zip(prompts, starts, strict=True)]
        order = sorted(range(len(prompts)), key=lambda i: (groups[i], lengths[i]))
        shared, tokens = (JOINED_BATCH, JOINED_TOKENS) if self.large else (SHARED_BATCH, BATCH_TOKENS)
        while order:
            head = order[0]
            most = size or (shared if starts[head] else BATCH)
            batch: list[int] = []
            for i in order[:most]:  # sorted by length, so `i` is the longest so far
                if groups[i] != groups[head] or (batch and (len(batch) + 1) * lengths[i] > tokens):
                    break
                batch.append(i)
            order = order[len(batch) :]
            rows, seconds, cpu = self._generate([texts[i] for i in batch], *groups[head])
            out = []
            for i, row in zip(batch, rows, strict=True):
                stop = row.index(tok.eos_token_id) if tok.eos_token_id in row else None
                out.append(
                    {
                        "text": tok.decode(row[:stop], skip_special_tokens=True),
                        "prompt_tokens": lengths[i],
                        "new_tokens": len(row) if stop is None else stop + 1,
                        "cut_off": stop is None,
                        "seconds": seconds / len(batch),
                        "cpu_seconds": cpu / len(batch),
                    }
                )
            yield batch, out

    def write(self, prompts: list[Prompt]) -> list[Json]:
        """The answers in the order of `prompts`."""
        out: list[Json] = [{} for _ in prompts]
        for places, answers in self.batches(prompts):
            for i, answer in zip(places, answers, strict=True):
                out[i] = answer
        return out

    def _start(self, model: Any, start: str) -> Any:
        if start not in self.starts:
            known = self.tokenizer(start, return_tensors="pt").input_ids
            self.starts[start] = known, model(known, use_cache=True, logits_to_keep=1).cache
        return self.starts[start]

    def _inputs(self, model: Any, texts: list[str], start: str) -> tuple[Any, Any, Json]:
        import torch

        tok = self.tokenizer
        if not start:
            enc = tok(texts, return_tensors="pt", padding=True)
            return enc.input_ids, enc.attention_mask, {}
        known, cache = self._start(model, start)
        if self.large:
            rows = [torch.cat([known, tok(t[len(start) :], return_tensors="pt").input_ids], 1) for t in texts]
            longest = max(r.shape[1] for r in rows)
            ids = torch.full((len(rows), longest), tok.eos_token_id)
            mask = torch.zeros_like(ids)
            caches = []
            for i, row in enumerate(rows):
                ids[i, longest - row.shape[1] :], mask[i, longest - row.shape[1] :] = row[0], 1
                caches.append(copy.deepcopy(cache))
                # All but the last token, which `generate` needs to begin with.
                model(row[:, known.shape[1] : -1], cache=caches[-1], use_cache=True, logits_to_keep=1)
            joined = join(caches, longest - 1)
            del caches
            give_back()
            return ids, mask, {"cache": joined}
        enc = tok([t[len(start) :] for t in texts], return_tensors="pt", padding=True)
        cache = copy.deepcopy(cache)
        cache.batch_repeat_interleave(len(texts))
        ids = torch.cat([known.expand(len(texts), -1), enc.input_ids], 1)
        ones = torch.ones(len(texts), known.shape[1], dtype=enc.attention_mask.dtype)
        return ids, torch.cat([ones, enc.attention_mask], 1), {"cache": cache}

    def _generate(
        self, texts: list[str], reader: str, max_new: int, start: str
    ) -> tuple[list[list[int]], float, float]:
        import torch

        tok, model = self.tokenizer, self.models[reader]
        model.generation_config = self.settings[reader]
        began, cpu = time.perf_counter(), time.process_time()
        with torch.inference_mode():
            ids, mask, extra = self._inputs(model, texts, start)
            out = model.generate(
                input_ids=ids,
                attention_mask=mask,
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
                eos_token_id=tok.eos_token_id,
                **extra,
            )
        rows = out[:, ids.shape[1] :].tolist()
        seconds, cpu = time.perf_counter() - began, time.process_time() - cpu
        del out, extra
        give_back()
        return rows, seconds, cpu

    def identity(self, prompt: Json, retrieval: Json | None) -> Any:
        """Everything that decides what the arm does, by digest."""
        ws2, eff, eff_b = self.eff_c.ws2, self.eff_c.eff, self.eff_c.eff_b
        base, runtime = eff.base_identity(self.tokenizer, self.name, self.revision, eff_b.SCHEMES["bf16"])
        runtime["generation"] = {"max_new_tokens": prompt["max_new_tokens"], "do_sample": False}
        digest = ws2.sha_bytes(ws2.canon(prompt).encode())
        operations: list[Any] = [("prompt", {"prompt_template": digest}, {"parts": sorted(prompt)})]
        if self.training:
            t = self.training
            params = {"r": t["lora"]["r"], "alpha": t["lora"]["alpha"], "seed": 0, "used_by": "first reader"}
            operations.append(("adapter", t["artifacts"], params | {"train_data": t["train_data"]}))
        if retrieval:
            digests = {k: ws2.sha_bytes(ws2.canon(v).encode()) for k, v in retrieval.items()}
            operations.append(("retrieval", digests, {}))
        return ws2.identity(f"bizlab-{self.study}-{self.arm}", base, runtime, operations)
