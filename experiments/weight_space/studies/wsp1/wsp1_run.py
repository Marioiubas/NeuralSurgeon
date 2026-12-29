"""WSP-1: ask the model. One new conversation for each network, without tools, from an empty folder.

    python experiments/weight_space/studies/wsp1/wsp1_run.py networks.json OUT [--arms full]

Reads only the networks, never the truth. An answer that exists is not asked for again, so a stopped run goes on where
it was. A call that fails technically is repeated at most twice and every attempt is kept. A reply that needs more
tokens than allowed is no technical failure."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

sys.path[:0] = [str(Path(__file__).parent)]
from wsp1_net import QUERIES, last_object, lot, prompt, tries, try_out  # noqa: E402

MODEL = "claude-opus-5-6"
SYSTEM = "You answer questions about small neural networks."
LIMIT = 16_000  # output tokens for a reply, thinking included
LIMIT_QUERY = 32_000  # for a whole conversation with queries
ARMS = ("full", "outer", "shuffled", "query")
HIDE = ("CLAUDE_CODE_USER_EMAIL", "CLAUDE_CODE_ACCOUNT_UUID", "CLAUDE_CODE_SESSION_OWNER", "CLAUDE_EFFORT")
TOO_LONG = "output token maximum"


def call(text: str, session: str | None = None, again: bool = False) -> dict[str, Any]:
    """One reply: its text, or what went wrong, with the counts of tokens."""
    env = {k: v for k, v in os.environ.items() if k not in HIDE} | {"CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(LIMIT)}
    keep = ["--no-session-persistence"] if session is None else ["--resume" if again else "--session-id", session]
    command = [
        "claude", "-p", "--model", MODEL, "--effort", "high", "--tools", "",
        "--strict-mcp-config", "--setting-sources", "", "--disable-slash-commands", "--max-turns", "1",
        "--system-prompt", SYSTEM, "--output-format", "json", *keep,
    ]  # fmt: skip
    folder = Path(tempfile.gettempdir()) / "empty-room"
    folder.mkdir(exist_ok=True)
    if any(folder.iterdir()):
        raise SystemExit(f"{folder} is not empty")
    began = time.time()
    try:
        p = subprocess.run(command, input=text, capture_output=True, text=True, env=env, cwd=folder, timeout=1500)
        d = json.loads(p.stdout)
    except (subprocess.TimeoutExpired, json.JSONDecodeError) as e:
        return {
            "status": "failed",
            "reply": "",
            "why": type(e).__name__,
            "tokens": 0,
            "seconds": round(time.time() - began),
        }
    used = d["usage"]["output_tokens"]
    out = {
        "reply": d.get("result") or "",
        "tokens": used,
        "models": sorted(d["modelUsage"]),
        "turns": d["num_turns"],
    }
    out |= {"thinking": d["usage"].get("output_tokens_details", {}).get("thinking_tokens")}
    out |= {"input_tokens": sum(d["usage"][k] for k in d["usage"] if k.endswith("input_tokens"))}
    out |= {"seconds": round(time.time() - began), "tool_calls": len(d.get("permission_denials", []))}
    # Over the limit, the command line lets the model go on in a further turn. That is too much: it counts as cut.
    if d["is_error"] or d["subtype"] != "success" or d["num_turns"] > 1:
        cut = TOO_LONG in out["reply"] or d["num_turns"] > 1
        return out | {"status": "cut" if cut else "failed", "why": f"{d['subtype']}: {out['reply'][:200]}"}
    return out | {"status": "replied"}


def ask(arm: str, net: dict[str, Any]) -> dict[str, Any]:
    """The whole exchange about one network."""
    if arm != "query":
        r = call(prompt(arm, net))
        return {"status": r["status"], "answer": last_object(r["reply"]), "queries": 0, "turns": [r]}
    session, message, turns, asked = str(uuid.uuid4()), prompt(arm, net), [], []
    while True:
        r = call(message, session, bool(turns))
        turns.append(r)
        d = last_object(r["reply"])
        done = {"status": r["status"], "answer": d, "queries": len(asked), "asked": asked, "turns": turns}
        if r["status"] != "replied" or d is None or "try" not in d:
            return done
        if sum(t["tokens"] for t in turns) > LIMIT_QUERY or len(turns) > QUERIES:
            return done | {"status": "cut", "answer": None}
        wanted = tries(d)
        if wanted is None:
            message = "This is no list of texts of 12 digits. Nothing was tried."
        elif len(asked) + len(wanted) > QUERIES:
            message = f"This would be more than {QUERIES}. Nothing was tried."
        else:
            asked += wanted
            message = try_out(net, wanted)
        message += f"\n\nYou have {QUERIES - len(asked)} of {QUERIES} left. Try more, or end with your answer."


def one(arm: str, net: dict[str, Any], out: Path) -> str:
    path = out / arm / f"{net['id']}.json"
    if path.exists():
        return f"{arm} {net['id']} was there"
    attempts = []
    for wait in (0, 30, 120):
        time.sleep(wait)
        attempts.append(ask(arm, net))
        if attempts[-1]["status"] != "failed":
            break
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_text(
        json.dumps({"id": net["id"], "arm": arm, "attempts": attempts}, indent=1, ensure_ascii=False) + "\n"
    )
    part.rename(path)
    last = attempts[-1]
    tokens = sum(t["tokens"] for a in attempts for t in a["turns"])
    return f"{arm} {net['id']} {last['status']} {tokens} tokens {sum(t['seconds'] for t in last['turns'])} s"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("networks", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--ids", default="")
    p.add_argument("--plan", type=Path, help="which networks each arm gets: {arm: [ids]}")
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    nets = {n["id"]: n for n in json.loads(a.networks.read_text())["networks"]}
    plan = json.loads(a.plan.read_text()) if a.plan else {}
    ids = [i for i in a.ids.split(",") if i] or sorted(nets)
    work = [(arm, nets[i]) for arm in a.arms.split(",") for i in plan.get(arm, ids)]
    work.sort(
        key=lambda w: lot(w[1]["id"] + w[0])
    )  # the arms are mixed, so that no arm is asked at another time of day
    with ThreadPoolExecutor(a.jobs) as pool:
        for line in pool.map(lambda w: one(*w, a.out), work):
            print(line, flush=True)


if __name__ == "__main__":
    main()
