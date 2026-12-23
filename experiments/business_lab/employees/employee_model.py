"""The employee's models on the CPU: the 1.5B, and the same with the existing WS3c seed-0 adapter."""

from __future__ import annotations

import copy
import sys
import time
from pathlib import Path
from typing import Any

from employee_workflow import Prompt

ROOT = Path(__file__).resolve().parents[3]
CAMPAIGN = ROOT / "experiments" / "campaign4"
ADAPTERS = ROOT / "benchmarks" / "open_models" / "campaign4" / "ws3c" / "raw"
BATCH = 8  # as in the runs of the configuration of record
SHARED_BATCH = 24
BATCH_TOKENS = 80_000  # about 2.3 GB of cache
USER = "<|im_start|>user"
Json = dict[str, Any]


class Models:
    """`base` continues with settings named here. `first` keeps those of the configuration of record,
    where `generate` takes what is not set from the model's own file, a repetition penalty included."""

    def __init__(self, arm: str) -> None:
        sys.path[:0] = [str(CAMPAIGN / d) for d in ("ws3c", "ws3b", "ws3", "ws2")]
        import eff_c
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

        self.eff_c, self.arm = eff_c, arm
        ws2, eff_b = eff_c.ws2, eff_c.eff_b
        torch.set_num_threads(ws2.THREADS)
        self.name, self.revision = eff_c.eff.LARGE
        self.tokenizer: Any = AutoTokenizer.from_pretrained(self.name, revision=self.revision, padding_side="left")

        def load(dtype: Any) -> Any:
            return AutoModelForCausalLM.from_pretrained(self.name, revision=self.revision, dtype=dtype).eval()

        self.training: Json | None = None
        first = None
        if arm == "W-A":
            from peft import PeftModel

            folder, self.training = eff_c.verified_large_adapter(ADAPTERS, 0)
            first = PeftModel.from_pretrained(load(torch.float32), str(folder)).eval().merge_and_unload().eval()
            first = eff_b.apply_scheme(first, "bf16")
        base = load(torch.bfloat16)
        self.models = {"base": base, "first": first or base}
        self.starts: dict[str, Any] = {}
        self.settings = {"first": self.models["first"].generation_config, "base": GenerationConfig()}

    def write(self, prompts: list[Prompt]) -> list[Json]:
        """The answers in the order of `prompts`."""
        tok = self.tokenizer
        texts = [
            tok.apply_chat_template(p.messages, tools=p.tools, tokenize=False, add_generation_prompt=True)
            for p in prompts
        ]
        lengths = [len(tok(t).input_ids) for t in texts]
        # Agents repeat a long system message with all tools, so it is computed once.
        starts = [t[: t.index(USER)] if p.tools else "" for p, t in zip(prompts, texts, strict=True)]
        groups = [(p.reader, p.max_new_tokens, s) for p, s in zip(prompts, starts, strict=True)]
        order = sorted(range(len(prompts)), key=lambda i: (groups[i], lengths[i]))
        out: list[Json] = [{} for _ in prompts]
        while order:
            head = order[0]
            size = SHARED_BATCH if starts[head] else BATCH
            batch: list[int] = []
            for i in order[:size]:  # sorted by length, so `i` is the longest so far
                if groups[i] != groups[head] or (batch and (len(batch) + 1) * lengths[i] > BATCH_TOKENS):
                    break
                batch.append(i)
            order = order[len(batch) :]
            rows, seconds = self._generate([texts[i] for i in batch], *groups[head])
            for i, row in zip(batch, rows, strict=True):
                stop = row.index(tok.eos_token_id) if tok.eos_token_id in row else None
                out[i] = {
                    "text": tok.decode(row[:stop], skip_special_tokens=True),
                    "prompt_tokens": lengths[i],
                    "new_tokens": len(row) if stop is None else stop + 1,
                    "cut_off": stop is None,
                    "seconds": seconds / len(batch),
                }
        return out

    def _generate(self, texts: list[str], reader: str, max_new: int, start: str) -> tuple[list[list[int]], float]:
        import torch

        tok, model = self.tokenizer, self.models[reader]
        model.generation_config = self.settings[reader]
        began = time.perf_counter()
        enc = tok([t[len(start) :] for t in texts], return_tensors="pt", padding=True)
        ids, mask, extra = enc.input_ids, enc.attention_mask, {}
        with torch.inference_mode():
            if start:
                if start not in self.starts:
                    known = tok(start, return_tensors="pt").input_ids
                    self.starts[start] = known, model(known, use_cache=True, logits_to_keep=1).cache
                known, cache = self.starts[start]
                extra["cache"] = copy.deepcopy(cache)
                extra["cache"].batch_repeat_interleave(len(texts))
                ids = torch.cat([known.expand(len(texts), -1), ids], 1)
                mask = torch.cat([torch.ones(len(texts), known.shape[1], dtype=mask.dtype), mask], 1)
            out = model.generate(
                input_ids=ids,
                attention_mask=mask,
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
                eos_token_id=tok.eos_token_id,
                **extra,
            )
        return out[:, ids.shape[1] :].tolist(), time.perf_counter() - began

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
        return ws2.identity(f"bizlab-b3-{self.arm}", base, runtime, operations)
