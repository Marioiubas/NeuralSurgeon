"""Holds the BL-1 conversations.

    python customer_run.py ARM SEED OUT_DIR [--per-language N] [--small]

ARM is `euro`, `qwen` or `echo` (no model, for tests). Seed 101 is for development. Seed 102 is
the test: it needs the registered size and a clean checkout, and it runs once.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import customer_checks
import customer_script

LAB = Path(__file__).resolve().parents[1]
BIZLAB = LAB / "target" / "release" / "bizlab"
TEST_SEED = 102
TEST_SIZE = 40
BATCH = 8
CHOICE_KEY = "bl1/choice"

Write = Callable[[list[dict[str, Any]], int], list[dict[str, Any]]]


def choose(cards: list[dict[str, Any]], seed: int, per_language: int) -> list[dict[str, Any]]:
    """The same episodes for every arm: per language, those with the smallest keyed hash."""

    def rank(card: dict[str, Any]) -> str:
        return hashlib.sha256(f"{CHOICE_KEY}/{seed}/{card['episode']}".encode()).hexdigest()

    chosen = []
    for lang in customer_script.LANGUAGES:
        mine = sorted((c for c in cards if c["lang"] == lang), key=rank)[:per_language]
        if len(mine) < per_language:
            raise SystemExit(f"only {len(mine)} episodes in {lang}")
        chosen += mine
    return chosen


class Lab:
    """The engine, in its own process."""

    def __init__(self, seed: int, size: list[str], arm: str, episodes: list[str]) -> None:
        command = [str(BIZLAB), "serve", str(seed), *size]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.ask({"episodes": episodes, "arm": arm})

    def ask(self, request: dict[str, Any]) -> dict[str, Any]:
        assert self.process.stdin and self.process.stdout
        self.process.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
        self.process.stdin.flush()
        answer: dict[str, Any] = json.loads(self.process.stdout.readline() or '{"error": "the engine stopped"}')
        if "error" in answer or answer.get("ok") is False:
            raise RuntimeError(f"{request}: {answer}")
        return answer

    def close(self) -> None:
        assert self.process.stdin
        self.process.stdin.close()
        if self.process.wait(timeout=30) != 0:
            raise RuntimeError("the engine failed")


def talk(lab: Lab, cards: list[dict[str, Any]], write: Write) -> list[dict[str, Any]]:
    """Four customer turns with each of `cards`. The employee is the script."""
    rows = [{"card": c, "chat": [], "turns": []} for c in cards]

    def say(row: dict[str, Any], key: str, no: int) -> None:
        text = customer_script.EMPLOYEE[row["card"]["lang"]][key]
        command = {"tool": "customer.reply" if no == 3 else "customer.ask", "args": {"text": text}}
        lab.ask({"op": "tool", "episode": row["card"]["episode"], "key": str(no), "command": command})
        row["chat"].append({"from": "employee", "text": text})

    for no in range(1, 5):
        for row in rows:
            episode = row["card"]["episode"]
            if no in (2, 3):
                say(row, "which" if no == 2 else "what", no - 1)
            elif no == 4:
                row["outcome"] = lab.ask({"op": "resolve", "episode": episode})["outcome"]
                say(row, row["outcome"], 3)
        for row, turn in zip(rows, write(rows, no), strict=True):
            lab.ask({"op": "customer", "episode": row["card"]["episode"], "text": turn["text"]})
            row["chat"].append({"from": "customer", "text": turn["text"]})
            row["turns"].append(turn)
    for row in rows:
        end = lab.ask({"op": "finish", "episode": row["card"]["episode"]})
        row |= {
            "score": end["score"],
            "events": end["events"],
            "hints": customer_checks.check(row["card"], row["turns"]),
        }
    return rows


def as_chat(row: dict[str, Any]) -> list[dict[str, str]]:
    """The conversation as the model sees it: the customer is the one it plays."""
    card = row["card"]
    chat = [
        {"role": "system", "content": customer_script.instructions(card)},
        {"role": "user", "content": customer_script.cue(card, None)},
    ]
    for m in row["chat"]:
        if m["from"] == "customer":
            chat.append({"role": "assistant", "content": m["text"]})
        else:
            chat.append({"role": "user", "content": customer_script.cue(card, m["text"])})
    return chat


def writer(arm: str) -> Write:
    if arm == "echo":
        return lambda rows, no: [
            {
                "text": f"{r['card']['product']} {no}",
                "prompt_tokens": 0,
                "new_tokens": 0,
                "cut_off": False,
                "seconds": 0.0,
            }
            for r in rows
        ]
    import customer_model

    customer = customer_model.Customer(arm)

    def write(rows: list[dict[str, Any]], no: int) -> list[dict[str, Any]]:
        streams = [customer_model.stream(arm, r["card"]["episode"], no) for r in rows]
        return [vars(t) for t in customer.write([as_chat(r) for r in rows], streams)]

    return write


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=LAB, check=True, capture_output=True, text=True).stdout.strip()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=["euro", "qwen", "echo"])
    p.add_argument("seed", type=int)
    p.add_argument("out", type=Path)
    p.add_argument("--per-language", type=int, default=TEST_SIZE)
    p.add_argument("--small", action="store_true", help="the small company, for tests")
    a = p.parse_args()
    if a.seed == TEST_SEED:
        if a.arm == "echo" or a.per_language != TEST_SIZE or a.small:
            raise SystemExit("seed 102 is the test and runs only at the registered size")
        if git("status", "--porcelain", "--", "."):
            raise SystemExit("seed 102 runs only from committed code")
    file = a.out / f"{a.arm}-{a.seed}.jsonl"
    if file.exists():
        raise SystemExit(f"{file} exists; results are never overwritten")
    a.out.mkdir(parents=True, exist_ok=True)
    size = ["small"] if a.small else []
    listed = subprocess.run([str(BIZLAB), "cards", str(a.seed), *size], check=True, capture_output=True, text=True)
    cards = choose([json.loads(line) for line in listed.stdout.splitlines()], a.seed, a.per_language)
    write = writer(a.arm)
    lab = Lab(a.seed, size, a.arm, [c["episode"] for c in cards])
    start = time.time()
    part = file.with_suffix(".part")
    with part.open("w") as f:
        for i in range(0, len(cards), BATCH):
            for row in talk(lab, cards[i : i + BATCH], write):
                row |= {"arm": a.arm, "seed": a.seed, "commit": git("rev-parse", "HEAD")}
                row["data_origin"] = "synthetic-simulation"
                f.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
            f.flush()
            print(f"{min(i + BATCH, len(cards))}/{len(cards)} {time.time() - start:.0f}s", flush=True)
    lab.close()
    part.rename(file)


if __name__ == "__main__":
    main()
