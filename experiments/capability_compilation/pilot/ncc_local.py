"""The two local models as in B5. Prompts that wait at the same time share a batch."""

from __future__ import annotations

import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "business_lab" / d) for d in ("employees", "customers")]
Json = dict[str, Any]


class Local:
    """`small` is the 1.5B, `large` the 4B. `ask` may be called from many threads."""

    def __init__(self, which: str, new_tokens: int) -> None:
        from employee_model import Models
        from employee_workflow import Prompt

        self.models, self.new = Models({"small": "W-M", "large": "W-4"}[which]), new_tokens
        self.prompt = Prompt
        self.waiting: queue.Queue[Any] = queue.Queue()
        self.log: list[Json] = []
        threading.Thread(target=self._serve, daemon=True).start()

    def ask(self, prompt: str, system: str | None = None) -> str:
        messages = [{"role": "user", "content": prompt}]
        if system:
            messages.insert(0, {"role": "system", "content": system})
        mine: queue.Queue[Any] = queue.Queue()
        self.waiting.put((self.prompt("base", messages, self.new), mine))
        answer = mine.get()
        if isinstance(answer, Exception):
            raise RuntimeError(str(answer))
        return str(answer["text"])

    def _serve(self) -> None:
        while True:
            batch = [self.waiting.get()]
            time.sleep(0.1)
            while not self.waiting.empty():
                batch.append(self.waiting.get())
            left = dict(enumerate(batch))
            try:
                for places, answers in self.models.batches([p for p, _ in batch]):
                    for i, answer in zip(places, answers, strict=True):
                        keys = ("prompt_tokens", "new_tokens", "cut_off", "seconds", "cpu_seconds")
                        self.log.append({k: answer[k] for k in keys})
                        left.pop(i)[1].put(answer)
            except Exception as e:  # nobody may wait for ever
                for _, mine in left.values():
                    mine.put(e)
