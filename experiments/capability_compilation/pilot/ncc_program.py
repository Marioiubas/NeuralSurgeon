"""Programs written by a model: what they may contain, and one run for one message in a process without network."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

Json = dict[str, Any]
CHILD = Path(__file__).with_name("ncc_child.py")
USER = "64111"
MODULES = {
    "__future__", "bisect", "calendar", "collections", "dataclasses", "datetime", "decimal", "difflib", "enum",
    "fractions", "functools", "heapq", "itertools", "json", "math", "operator", "re", "statistics", "string",
    "textwrap", "typing", "unicodedata",
}  # fmt: skip
NAMES = {"open", "exec", "eval", "compile", "__import__", "input", "breakpoint", "globals", "locals", "vars"}
CALLS, LONGEST_PROMPT = 4, 12_000
Ask = Callable[[str], str]


def refused(code: str, call: str) -> str | None:
    """Why a program is not run at all, or None."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"SyntaxError: {e.msg} (line {e.lineno})"
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or "."]
        bad = [n for n in names if n.partition(".")[0] not in MODULES]
        if bad:
            return f"the module {bad[0]} is not available (line {node.lineno})"
        if isinstance(node, ast.Name) and node.id in NAMES:
            return f"{node.id} is not available (line {node.lineno})"
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return f"{node.attr} is not available (line {node.lineno})"
    if not any(isinstance(n, ast.FunctionDef) and n.name == call for n in tree.body):
        return f"there is no function {call}"
    return None


def play(code: str, call: str, args: list[Any], ask: Ask | None = None) -> Json:
    """`answer` or `error`, with what was asked and replied. A prompt too long or too many are an error to the
    program, which may catch it."""
    room = Path(tempfile.gettempdir()) / "ncc-room"
    room.mkdir(exist_ok=True)
    command = ["unshare", "-n", "setpriv", f"--reuid={USER}", f"--regid={USER}", "--clear-groups"]
    asked: list[Json] = []
    began, away = time.monotonic(), 0.0
    out: Json = {"error": "the program ended without an answer (time or memory)"}
    with subprocess.Popen(
        [*command, sys.executable, "-I", "-c", CHILD.read_text()],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        cwd=room,
        env={"PATH": "/usr/bin:/bin"},
    ) as p:
        assert p.stdin and p.stdout
        try:
            p.stdin.write(json.dumps({"code": code, "call": call, "args": args, "ask": ask is not None}) + "\n")
            p.stdin.flush()
            for line in p.stdout:
                row = json.loads(line)
                if "ask" not in row:
                    out = row
                    break
                prompt = row["ask"]
                if ask is None or len(asked) >= CALLS:
                    reply = {"error": f"at most {CALLS} questions for a message"}
                elif not isinstance(prompt, str) or len(prompt) > LONGEST_PROMPT:
                    reply = {"error": f"a prompt is a text of at most {LONGEST_PROMPT} characters"}
                else:
                    t = time.monotonic()
                    reply = {"text": ask(prompt)}
                    away += time.monotonic() - t
                    asked.append({"prompt": prompt, "reply": reply["text"]})
                p.stdin.write(json.dumps(reply) + "\n")
                p.stdin.flush()
        except BrokenPipeError:
            pass
        finally:
            p.kill()
    return out | {"asked": asked, "seconds": round(time.monotonic() - began - away, 3)}
