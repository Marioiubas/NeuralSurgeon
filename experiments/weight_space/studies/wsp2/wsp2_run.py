"""WSP-2: ask the model. One new conversation for each task, without tools, from an empty folder.

    python experiments/weight_space/studies/wsp2/wsp2_run.py tasks.json OUT --plan plan.json

Reads only the tasks, never the truth. An answer that exists is not asked for again. A call that fails technically is
repeated at most twice, and every attempt is kept.

**The call ends at the limit.** Over the limit of a reply the command line would let the model go on in a further
turn; the harness reads the stream and stops the process as soon as a reply was cut."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

sys.path[:0] = [str(Path(__file__).parent)]
from wsp2_net import QUERIES, Refused, last_object, lot, patch_in, prompt, tried, try_out  # noqa: E402

MODEL = "claude-opus-5-6"
SYSTEM = "You answer questions about small neural networks."
LIMIT = 16_000  # output tokens for a reply, thinking included
LIMIT_TRIES = 32_000  # for a whole conversation with tries
LEAST = 1_000  # with less than this left, no further reply is asked for
ARMS = ("write", "other", "tries", "tries_blind")
HIDE = ("CLAUDE_CODE_USER_EMAIL", "CLAUDE_CODE_ACCOUNT_UUID", "CLAUDE_CODE_SESSION_OWNER", "CLAUDE_EFFORT")
Row = dict[str, Any]


def read(lines: Any, stop: Any) -> Row:
    """What the stream of one call says. Calls `stop` at the first reply that was cut."""
    out: Row = {"reply": "", "tokens": 0, "thinking": 0, "input_tokens": 0, "models": [], "tool_calls": 0, "replies": 0}
    why = "the stream ended without a result"
    for line in lines:
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        e = d.get("event") or {}
        if e.get("type") == "message_start":
            out["replies"] += 1
            u = e["message"]["usage"]
            out["models"] = sorted({*out["models"], e["message"]["model"]})
            out["input_tokens"] += sum(u.get(k) or 0 for k in u if k.endswith("input_tokens"))
        if e.get("type") == "message_delta":
            out["tokens"] += e["usage"]["output_tokens"]
            out["thinking"] += (e["usage"].get("output_tokens_details") or {}).get("thinking_tokens") or 0
            if e["delta"].get("stop_reason") == "max_tokens":
                stop()
                return out | {"status": "cut", "why": "max_tokens"}
        if d.get("type") == "assistant":
            out["tool_calls"] += sum(c.get("type") == "tool_use" for c in d["message"]["content"])
        if d.get("type") == "result":
            good = d["subtype"] == "success" and not d["is_error"] and d["num_turns"] == 1
            if good:
                return out | {"status": "replied", "reply": d["result"]}
            why = f"{d['subtype']}: {str(d.get('result'))[:200]}"
    return out | {"status": "failed", "why": why}


def call(text: str, limit: int = LIMIT, session: str | None = None, again: bool = False) -> Row:
    env = {k: v for k, v in os.environ.items() if k not in HIDE} | {"CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(limit)}
    keep = ["--no-session-persistence"] if session is None else ["--resume" if again else "--session-id", session]
    command = [
        "claude", "-p", "--model", MODEL, "--effort", "high", "--tools", "",
        "--strict-mcp-config", "--setting-sources", "", "--disable-slash-commands", "--max-turns", "1",
        "--system-prompt", SYSTEM, "--output-format", "stream-json", "--verbose", "--include-partial-messages", *keep,
    ]  # fmt: skip
    folder = Path(tempfile.gettempdir()) / "empty-room"
    folder.mkdir(exist_ok=True)
    if any(folder.iterdir()):
        raise SystemExit(f"{folder} is not empty")
    began = time.time()
    with subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        env=env,
        cwd=folder,
    ) as p:
        clock = threading.Timer(1500, p.kill)
        clock.start()
        try:
            assert p.stdin and p.stdout
            p.stdin.write(text)
            p.stdin.close()
            out = read(p.stdout, p.kill)
        except BrokenPipeError:
            out = read([], p.kill) | {"why": "the program ended before it read the question"}
        finally:
            clock.cancel()
            if p.poll() is None and out["status"] != "replied":
                p.kill()
    return out | {"seconds": round(time.time() - began), "limit": limit}


def ask(arm: str, task: Row, seen: Row | None = None) -> Row:
    """The whole exchange about one task."""
    if not arm.startswith("tries"):
        r = call(prompt(arm, task, seen))
        return {"status": r["status"], "answer": last_object(r["reply"]), "queries": 0, "turns": [r]}
    session, message = str(uuid.uuid4()), prompt(arm, task)
    turns: list[Row] = []
    asked: list[str] = []
    while True:
        left = LIMIT_TRIES - sum(t["tokens"] for t in turns)
        if left < LEAST:
            return {"status": "cut", "answer": None, "queries": len(asked), "asked": asked, "turns": turns}
        r = call(message, min(LIMIT, left), session, bool(turns))
        turns.append(r | {"question": message} if len(turns) else r)
        d = last_object(r["reply"])
        done = {"status": r["status"], "answer": d, "queries": len(asked), "asked": asked, "turns": turns}
        if r["status"] != "replied" or d is None or "try" not in d:
            return done
        if len(turns) > QUERIES + 3:
            return done | {"status": "cut", "answer": None}
        wanted = tried(d)
        if wanted is None:
            message = "This is no list of texts of 8 digits. Nothing was tried."
        elif len(asked) + len(wanted) > QUERIES:
            message = f"This would be more than {QUERIES} inputs. Nothing was tried."
        else:
            try:
                message = try_out(task, patch_in(d), wanted)
                asked += wanted
            except Refused as e:
                message = f"The change could not be made ({e}). Nothing was tried."
        message += f"\n\nYou have {QUERIES - len(asked)} of {QUERIES} inputs left. Try more, or end with your answer."


def one(arm: str, task: Row, seen: Row | None, out: Path) -> str:
    path = out / arm / f"{task['id']}.json"
    if path.exists():
        return f"{arm} {task['id']} was there"
    attempts = []
    for wait in (0, 30, 120):
        time.sleep(wait)
        attempts.append(ask(arm, task, seen))
        if attempts[-1]["status"] != "failed":
            break
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_text(
        json.dumps({"id": task["id"], "arm": arm, "attempts": attempts}, indent=1, ensure_ascii=False) + "\n"
    )
    part.rename(path)
    last = attempts[-1]
    tokens = sum(t["tokens"] for a in attempts for t in a["turns"])
    return f"{arm} {task['id']} {last['status']} {tokens} tokens {sum(t['seconds'] for t in last['turns'])} s"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("tasks", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--plan", type=Path, required=True, help="{arm: {task: task whose network is shown, or null}}")
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    tasks = {t["id"]: t for t in json.loads(a.tasks.read_text())["tasks"]}
    plan = json.loads(a.plan.read_text())
    work = [(arm, tasks[i], tasks[o]["network"] if o else None) for arm in ARMS for i, o in plan.get(arm, {}).items()]
    work.sort(key=lambda w: lot(w[1]["id"] + w[0]))  # the arms are mixed, so that none has another time of day
    with ThreadPoolExecutor(a.jobs) as pool:
        for line in pool.map(lambda w: one(*w, a.out), work):
            print(line, flush=True)


if __name__ == "__main__":
    main()
