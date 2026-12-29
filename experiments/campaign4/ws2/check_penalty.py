"""Which decoding reproduces the stored WS2 `retrieval` outputs, and does it matter?

    python check_penalty.py

Replays all 180 prompts with the repetition penalty of the model's own settings file (1.1) and
without it (1.0). Prints the result and changes no file. About 10 minutes on 4 CPU threads.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import run as ws2

B = Path(__file__).resolve().parents[3] / "benchmarks" / "open_models" / "campaign4" / "ws2"
MODEL = ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775")


def main() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    d = ws2.load(B / "data")
    rows = ws2.test_rows(d)
    retr = ws2.Retriever(d)
    stored = json.loads((B / "raw" / "retrieval.json").read_text())
    old = {i["id"]: i for i in stored["items"]}
    shots = stored["selection"]["chosen_shots"]
    name, revision = MODEL
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=torch.float32).eval()
    prompts = [
        tok.apply_chat_template(
            ws2.messages(d, r, "retrieval", shots, retr), tokenize=False, add_generation_prompt=True
        )
        for r in rows
    ]
    right = []
    for penalty in (model.generation_config.repetition_penalty, 1.0):
        model.generation_config.repetition_penalty = penalty
        start = time.time()
        raw, _, _ = ws2.chat_generate(model, tok, prompts)
        ok = [ws2.correct(ws2.postprocess(x), r["expected"]) for x, r in zip(raw, rows, strict=True)]
        right.append(ok)
        same = sum(x == old[r["id"]]["raw"] for x, r in zip(raw, rows, strict=True))
        splits = {s: sum(o for o, r in zip(ok, rows, strict=True) if r["split"] == s) for s in ws2.TEST_SPLITS}
        seconds = round(time.time() - start)
        print(f"penalty {penalty}: identical {same}/{len(rows)}, correct {sum(ok)} {splits}, {seconds} s", flush=True)
    a, b = right
    print("correct only with it:", sum(x > y for x, y in zip(a, b, strict=True)))
    print("correct only without it:", sum(x < y for x, y in zip(a, b, strict=True)))


if __name__ == "__main__":
    main()
