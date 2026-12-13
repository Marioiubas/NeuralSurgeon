"""Call one tool on a NeuralSurgeon MCP server over stdio, the way an MCP
client does (initialize, then tools/call), and print the result.

Used where the agent can't mount the server as an MCP connection itself: every
call still goes through the real server process, its policy and its journal.

    python mcp_call.py RUNS_DIR [--allow-surgery] [--policy policy.json] TOOL '{"arg": ...}'
    python mcp_call.py RUNS_DIR --list
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys


def call(root: str, tool: str | None, args: dict, allow_surgery: bool = False, policy: str | None = None) -> dict:
    cmd = [sys.executable, "-c", "from neuralsurgeon.cli import main; main()", "mcp", root]
    if allow_surgery:
        cmd.append("--allow-surgery")
    if policy:
        cmd += ["--policy", policy]
    msgs = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "mcp_call", "version": "1"},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}
        if tool is None
        else {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": tool, "arguments": args}},
    ]
    p = subprocess.run(
        cmd, input="".join(json.dumps(m) + "\n" for m in msgs), capture_output=True, text=True, timeout=300
    )
    replies = [json.loads(line) for line in p.stdout.splitlines() if line.strip()]
    reply = next((r for r in replies if r.get("id") == 2), None)
    if reply is None:
        raise RuntimeError(f"no reply from the server (exit {p.returncode}): {p.stderr[-2000:]}")
    if "error" in reply:
        raise RuntimeError(reply["error"])
    return reply["result"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("tool", nargs="?")
    ap.add_argument("args", nargs="?", default="{}")
    ap.add_argument("--allow-surgery", action="store_true")
    ap.add_argument("--policy")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    res = call(a.root, None if a.list else a.tool, json.loads(a.args), a.allow_surgery, a.policy)
    if a.list:
        for t in res["tools"]:
            print(f"{t['name']}: {t['description'][:100]}")
        return
    for c in res.get("content", []):
        text = c.get("text", "")
        try:
            print(json.dumps(json.loads(text), indent=1))
        except ValueError:
            print(text)
    if res.get("isError"):
        sys.exit(1)


if __name__ == "__main__":
    main()
