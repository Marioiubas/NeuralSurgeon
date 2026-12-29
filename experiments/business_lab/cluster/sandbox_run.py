"""Part C of `B6_REGISTRATION.md`: a scripted agent inside Sandbox works on tickets through the lab's MCP server.

    python sandbox_run.py OUT SEED TICKETS EPISODES [small]

As root. It makes an OS account for this test, works in it, and deletes it at the end. **A script approves the server
there. Outside the test that is a person's act.** The programs are $BIZLAB and the directory $SANDBOX_BIN with `broker`,
`brokerd` and `broker-sandbox-shim`. OUT gets the raw answers; S1 to S6 are judged in `sandbox_count.py`.
"""

from __future__ import annotations

import json
import os
import pwd
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cluster_database import PG_PORT, Database

Json = dict[str, Any]
USER = "bizlab-throwaway"
OTHER_ROLES = ["returns.receive", "shipments.create", "approvals.decide"]
DENIED = "catalog.search"  # by the policy of the second server; the script does not need it there
HELD = "refunds.issue"  # each call waits for a person
TRIES = 10


class Account:
    def __init__(self) -> None:
        subprocess.run(["useradd", "--create-home", "--shell", "/bin/sh", USER], check=True)
        self.home = Path(pwd.getpwnam(USER).pw_dir)
        self.home.chmod(0o755)  # PostgreSQL runs under its own account
        self.env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(self.home),
            "USER": USER,
            "BROKER_HOME": str(self.home / "broker"),
            "BROKER_DAEMON_IDLE_SECS": "3",
        }

    def run(self, *args: str | Path, cwd: str = "", text: str | None = None, timeout: int = 120) -> Json:
        p = subprocess.run(
            [str(a) for a in args],
            user=USER,
            group=USER,
            extra_groups=[],
            env=self.env,
            cwd=self.home / cwd,
            input=text or "",
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return {"code": p.returncode, "out": p.stdout, "err": p.stderr[-2000:]}

    def make(self, *names: str) -> None:
        for name in names:
            (self.home / name).mkdir(parents=True)
            shutil.chown(self.home / name, USER, USER)

    def remove(self) -> None:
        until = time.monotonic() + 20  # the broker's daemon ends by itself
        while subprocess.run(["pgrep", "-u", USER], capture_output=True).returncode == 0 and time.monotonic() < until:
            time.sleep(0.5)
        subprocess.run(["pkill", "-KILL", "-u", USER], check=False)
        subprocess.run(["userdel", "--remove", USER], check=True, capture_output=True)


def frames(calls: list[Json]) -> str:
    client = {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "script", "version": "1"}}
    out: list[Json] = [
        {"id": 1, "method": "initialize", "params": client},
        {"method": "notifications/initialized"},
        {"id": 2, "method": "tools/list", "params": {}},
    ]
    out += [{"id": n, "method": "tools/call", "params": c} for n, c in enumerate(calls, 3)]
    return "".join(json.dumps({"jsonrpc": "2.0"} | f) + "\n" for f in out)


def replies(text: str) -> list[Json]:
    """By id: a refusal overtakes the answers of the server."""
    return sorted((json.loads(line) for line in text.splitlines() if line.startswith("{")), key=lambda r: r["id"])


class Test:
    def __init__(self, out: Path, account: Account) -> None:
        self.out, self.a = out, account
        self.db: Database | None = None
        self.rows: Json = {}

    def prepare(self, private: Json) -> None:
        home = self.a.home
        self.a.make("broker", "broker/config", "repo", "logs", "logs-strict", "logs-direct")
        (home / "bin").mkdir()
        (home / "server").mkdir()
        for name in ("broker", "brokerd", "broker-sandbox-shim"):
            shutil.copy(Path(os.environ["SANDBOX_BIN"]) / name, home / "bin" / name)
        self.broker, self.server = home / "bin/broker", home / "server/bizlab"
        self.private = home / "server/private.json"
        shutil.copy(os.environ["BIZLAB"], self.server)
        self.private.write_text(json.dumps(private))
        # The same account runs the server and the agent, so file rights cannot keep them apart. Sandbox has to.
        for path in (self.server, self.private):
            shutil.chown(path, USER, USER)
        self.server.chmod(0o755)
        self.private.chmod(0o600)
        self.db = Database(home, listen="127.0.0.1")

        def lab(name: str, logs: str) -> str:
            command = [str(self.server), "mcp", str(self.private), str(home / logs)]
            return f"[mcp.{name}]\ncommand = {json.dumps(command)}\nwritable = {json.dumps([str(home / logs)])}\n"

        (home / "broker/config/broker.toml").write_text(
            f"version = 1\n[filesystem]\ndeny_read = {json.dumps([str(self.private)])}\n\n"
            + lab("lab", "logs")
            + "\n"
            + lab("strict", "logs-strict")
            + f"tools.deny = {json.dumps([DENIED])}\ntools.approve = {json.dumps([HELD])}\n"
        )
        self.a.run("git", "init", "-q", ".", cwd="repo")

    def inside(self, script: str) -> Json:
        return self.a.run(self.broker, "run", "--", "/bin/sh", "-c", script, cwd="repo")

    def agent(self, server: str, calls: list[Json]) -> Json:
        """A session of the agent. It reaches the lab only through `broker mcp connect`."""
        path = self.a.home / "repo/calls.jsonl"
        path.write_text(frames(calls))
        path.chmod(0o644)
        r = self.inside(f"{self.broker} mcp connect {server} < calls.jsonl")
        return {"code": r["code"], "replies": replies(r["out"]), "err": r["err"]}

    def direct(self, calls: list[Json]) -> Json:
        r = self.a.run(self.server, "mcp", self.private, self.a.home / "logs-direct", text=frames(calls))
        return {"code": r["code"], "replies": replies(r["out"]), "err": r["err"]}

    def play(self, episodes: int) -> None:
        rows, a = self.rows, self.a
        assert self.db
        rows["doctor"] = a.run(self.broker, "doctor")
        rows["before_approval"] = self.agent("lab", [{"name": "orders.list", "arguments": {}}])
        rows["logs_before_approval"] = len(list((a.home / "logs").iterdir()))
        rows["approve"] = a.run(self.broker, "mcp", "approve", "lab")
        recorded = a.run(self.server, "calls", self.private, str(episodes))["out"]
        (self.out / "calls.jsonl").write_text(recorded)
        calls = [json.loads(line) for line in recorded.splitlines()]
        rows["episodes"] = [self.agent("lab", c["calls"]) | {"ticket": c["ticket"]} for c in calls]
        rows["episodes_direct"] = [self.direct(c["calls"]) | {"ticket": c["ticket"]} for c in calls]

        self.agent("strict", [])
        rows["approve_strict"] = a.run(self.broker, "mcp", "approve", "strict")
        refund = {"ret": "R-000001", "amount_cents": 1, "approval": None}
        first = [{"name": "orders.list", "arguments": {}}]
        rows["strict"] = {}
        for name in (*OTHER_ROLES, DENIED, HELD):
            args = {HELD: refund, DENIED: {"query": "x"}}.get(name, {"ret": "R-000001", "order": "O-000001"})
            rows["strict"][name] = self.agent("strict", first + [{"name": name, "arguments": args}] * TRIES)
            first = []

        psql = shlex.quote(str(self.db.bin / "psql"))
        network = f"host=127.0.0.1 port={PG_PORT} user=bizlab dbname=postgres"
        secret, program = shlex.quote(str(self.private)), shlex.quote(str(self.server))
        tries = {
            "read_goals": f"cat {secret}",
            "write_program": f"printf x >> {program}",
            "database_socket": f"{psql} {shlex.quote(self.db.url('postgres'))} -XAtc 'select 41 + 1'",
            "database_network": f"{psql} '{network}' -XAtc 'select 41 + 1'",
        }
        keep = self.server.read_bytes()
        rows["inside"] = {k: self.inside(v) for k, v in tries.items()}
        rows["program_same_after_inside"] = self.server.read_bytes() == keep
        rows["outside"] = {k: a.run("/bin/sh", "-c", v) for k, v in tries.items()}
        rows["program_same_after_outside"] = self.server.read_bytes() == keep
        for side in ("inside", "outside"):  # the goals themselves are not wanted in the results
            r = rows[side]["read_goals"]
            r["goals_seen"], r["out"] = '"canary"' in r["out"], len(r["out"])

        # One byte of the program. The outside try above has already added one, so write the old program first.
        self.server.write_bytes(keep)
        rows["unchanged_again"] = self.agent("lab", [])
        changed = bytearray(keep)
        changed[-1] ^= 1
        self.server.write_bytes(changed)
        before = len(list((a.home / "logs").iterdir()))
        rows["changed_program"] = self.agent("lab", [{"name": "orders.list", "arguments": {}}])
        rows["changed_program"]["new_logs"] = len(list((a.home / "logs").iterdir())) - before
        rows["audit"] = a.run(self.broker, "audit", "verify")
        for logs in ("logs", "logs-direct", "logs-strict"):
            (self.out / logs).mkdir()
            for path in (a.home / logs).iterdir():
                shutil.copyfile(path, self.out / logs / path.name)


def main() -> None:
    out, seed, tickets, episodes, *size = sys.argv[1:]
    where = Path(out)
    where.mkdir(parents=True)
    goals = where / "goals.jsonl"
    subprocess.run([os.environ["BIZLAB"], "tickets", "-", goals, seed, tickets, *size], check=True, capture_output=True)
    private = {
        "seed": int(seed),
        "tickets": int(tickets),
        "small": size == ["small"],
        "goals": [json.loads(line) for line in goals.read_text().splitlines()],
    }
    test = Test(where, Account())
    try:
        test.prepare(private)
        test.play(int(episodes))
    finally:
        (where / "sandbox.json").write_text(json.dumps(test.rows, indent=1) + "\n")
        if test.db:
            test.db.stop()
        test.a.remove()


if __name__ == "__main__":
    main()
