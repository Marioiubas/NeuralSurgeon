"""The employee's models on the CPU: the 1.5B, and the same with the existing WS3c seed-0 adapter."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

from employee_workflow import Prompt

ROOT = Path(__file__).resolve().parents[3]
CAMPAIGN = ROOT / "experiments" / "campaign4"
ADAPTERS = ROOT / "benchmarks" / "open_models" / "campaign4" / "ws3c" / "raw"
BATCH = 8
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
        self.settings = {"first": self.models["first"].generation_config, "base": GenerationConfig()}

    def write(self, prompts: list[Prompt]) -> list[Json]:
        """The answers in the order of `prompts`."""
        import torch

        tok = self.tokenizer
        texts = [
            tok.apply_chat_template(p.messages, tools=p.tools, tokenize=False, add_generation_prompt=True)
            for p in prompts
        ]
        lengths = [len(tok(t).input_ids) for t in texts]
        order = sorted(range(len(prompts)), key=lambda i: (prompts[i].reader, prompts[i].max_new_tokens, lengths[i]))
        out: list[Json] = [{} for _ in prompts]
        while order:
            head = prompts[order[0]]
            same = [
                i for i in order if (prompts[i].reader, prompts[i].max_new_tokens) == (head.reader, head.max_new_tokens)
            ]
            batch, order = same[:BATCH], [i for i in order if i not in same[:BATCH]]
            model = self.models[head.reader]
            model.generation_config = self.settings[head.reader]
            enc = tok([texts[i] for i in batch], return_tensors="pt", padding=True)
            start = time.perf_counter()
            with torch.inference_mode():
                ids = model.generate(
                    **enc,
                    max_new_tokens=head.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tok.eos_token_id,
                    eos_token_id=tok.eos_token_id,
                )
            seconds = (time.perf_counter() - start) / len(batch)
            for i, row in zip(batch, ids[:, enc.input_ids.shape[1] :].tolist(), strict=True):
                stop = row.index(tok.eos_token_id) if tok.eos_token_id in row else None
                out[i] = {
                    "text": tok.decode(row[:stop], skip_special_tokens=True),
                    "prompt_tokens": lengths[i],
                    "new_tokens": len(row) if stop is None else stop + 1,
                    "cut_off": stop is None,
                    "seconds": seconds,
                }
        return out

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
