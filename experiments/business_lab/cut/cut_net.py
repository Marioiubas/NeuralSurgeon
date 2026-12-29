"""Machines and cables for `B6C_REGISTRATION.md`, on one computer.

A machine is a network namespace with an address of its own; a worker's machine also has its own process numbers and its
own name. The coordinator and the database have one cable each, a worker has two: one to each of them. A cable is cut in
its middle, so neither end is told. Everything is made in the network namespace of the caller, which must be a new one.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cluster"))
from cluster_database import PG_PORT, Database
from cluster_process import children, loopback_up

COORDINATOR, DATABASE, CALLER = "10.1.0.1", "10.2.0.1", "10.1.0.254"
WORKERS = 3
SIDES = {"coordinator": 1, "database": 2}  # the network of each


def run(*words: Any) -> str:
    return subprocess.run([str(w) for w in words], capture_output=True, text=True, check=True).stdout


class Net:
    def __init__(self) -> None:
        loopback_up()
        self.names: list[str] = []
        try:
            for side, net in SIDES.items():
                run("ip", "link", "add", f"hall{net}", "type", "bridge")
                run("ip", "link", "set", f"hall{net}", "up")
                self._machine(side)
                self._cable(side, net, f"10.{net}.0.1")
            run("ip", "address", "add", f"{CALLER}/24", "dev", "hall1")
            for n in range(WORKERS):
                self._machine(f"worker-{n}")
                for net in SIDES.values():
                    self._cable(f"worker-{n}", net, f"10.{net}.0.{10 + n}")
        except BaseException:
            self.close()
            raise

    def name(self, machine: str) -> str:
        return f"b6c-{os.getpid()}-{machine}"  # these names are seen by the whole computer

    def _machine(self, machine: str) -> None:
        run("ip", "netns", "add", self.name(machine))
        self.names.append(self.name(machine))
        run(*self.on(machine), "ip", "link", "set", "lo", "up")

    def _cable(self, machine: str, net: int, address: str) -> None:
        hall, end = f"{machine}.{net}", f"net{net}"
        run("ip", "link", "add", hall, "type", "veth", "peer", "name", end, "netns", self.name(machine))
        run("ip", "link", "set", hall, "master", f"hall{net}", "up")
        run(*self.on(machine), "ip", "address", "add", f"{address}/24", "dev", end)
        run(*self.on(machine), "ip", "link", "set", end, "up")

    def on(self, machine: str) -> list[str]:
        """What to put before a command that shall run on this machine."""
        return ["ip", "netns", "exec", self.name(machine)]

    def cut(self, worker: int, side: str) -> None:
        run("ip", "link", "set", f"worker-{worker}.{SIDES[side]}", "down")

    def join(self, worker: int, side: str) -> None:
        run("ip", "link", "set", f"worker-{worker}.{SIDES[side]}", "up")

    def mute(self, worker: int) -> None:
        """From now on the database hears this machine, and nothing that it answers arrives."""
        run(*self.on("database"), "ip", "route", "add", "blackhole", f"10.2.0.{10 + worker}")

    def unmute(self, worker: int) -> None:
        run(*self.on("database"), "ip", "route", "del", "blackhole", f"10.2.0.{10 + worker}")

    def runs(self, worker: int, words: list[str]) -> bool:
        """Is a program with these last arguments still running on the machine? Killed ones leave no message."""
        pids = subprocess.run(["ip", "netns", "pids", self.name(f"worker-{worker}")], capture_output=True, text=True)
        for pid in pids.stdout.split():
            try:
                if Path(f"/proc/{pid}/cmdline").read_text().split("\0")[:-1][-len(words) :] == words:
                    return True
            except OSError:
                pass
        return False

    def forget(self, worker: int, port: int) -> None:
        """The database's end of one connection is gone, with everything that was still to be sent."""
        run(*self.on("database"), "ss", "-K", "-tn", "dst", f"10.2.0.{10 + worker}", "dport", "=", port)

    def close(self) -> None:
        for name in self.names:
            subprocess.run(["ip", "netns", "del", name], check=False)


class RemoteDatabase(Database):
    """The database on its machine. The harness still asks it through its local socket."""

    def __init__(self, base: Path, net: Net) -> None:
        self.net = net
        super().__init__(base, DATABASE)

    def _pg(self, program: str, *args: str) -> None:
        as_postgres = ["setpriv", "--reuid", "postgres", "--regid", "postgres", "--init-groups"]
        command = [*self.net.on("database"), *as_postgres, str(self.bin / program), "-D", str(self.dir / "data")]
        subprocess.run([*command, *args], cwd=self.dir, check=True, stdout=subprocess.DEVNULL)
        if program == "initdb":
            with (self.dir / "data/pg_hba.conf").open("a") as f:
                f.write("host all all 10.2.0.0/24 trust\n")

    def remote(self, name: str) -> str:
        return f"host={DATABASE} port={PG_PORT} user=bizlab dbname={name}"


class Machine:
    """A worker's machine that is switched on. `command` runs on it without rights."""

    def __init__(self, net: Net, worker: int, user: int, home: Path, command: list[str], log: Path) -> None:
        inner = ["setpriv", "--reuid", str(user), "--regid", str(user), "--clear-groups"]
        script = f'hostname worker-{worker}; exec {" ".join(inner)} "$@"'
        new = ["unshare", "--pid", "--fork", "--mount-proc", "--uts", "bash", "-c", script, "machine", *command]
        with log.open("ab") as out:
            self.process = subprocess.Popen(
                [*net.on(f"worker-{worker}"), *new],
                stdout=out,
                stderr=out,
                stdin=subprocess.DEVNULL,
                env={"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "HOME": str(home)},
                cwd=home,
            )

    def off(self) -> None:
        """Everything on it ends at once. Cut its cables before, or the kernel says goodbye for it."""
        for pid in children(self.process.pid)[:1]:  # the first process of its own; the rest dies with it
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        self.process.wait()


def wait_for(what: Any, seconds: float, step: float = 0.05) -> bool:
    until = time.monotonic() + seconds
    while not what():
        if time.monotonic() > until:
            return False
        time.sleep(step)
    return True
