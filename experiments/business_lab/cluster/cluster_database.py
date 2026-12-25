"""A PostgreSQL of its own for one run. Needs nothing but the standard library."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

PG_PORT = 17879


class Database:
    def __init__(self, base: Path, listen: str = "") -> None:
        self.listen = listen
        self.dir, self.bin = base / "pg", max(Path("/usr/lib/postgresql").glob("*/bin"))
        self.dir.mkdir()
        shutil.chown(self.dir, "postgres")
        self.dir.chmod(0o755)
        self._pg("initdb", "-A", "trust", "-U", "bizlab")
        self.start()

    def _pg(self, program: str, *args: str) -> None:
        postgres = [str(self.bin / program), "-D", str(self.dir / "data"), *args]
        subprocess.run(postgres, user="postgres", group="postgres", cwd=self.dir, check=True, stdout=subprocess.DEVNULL)

    def start(self) -> None:
        self._pg(
            "pg_ctl",
            "-l",
            str(self.dir / "log"),
            "-w",
            "-o",
            f"-k {self.dir} -p {PG_PORT} -c listen_addresses='{self.listen}'",
            "start",
        )

    def stop(self) -> None:
        self._pg("pg_ctl", "-m", "immediate", "stop")

    def url(self, name: str) -> str:
        return f"host={self.dir} port={PG_PORT} user=bizlab dbname={name}"

    def ask(self, name: str, sql: str) -> list[str]:
        p = subprocess.run(["psql", "-XAtq", self.url(name), "-c", sql], capture_output=True, text=True, check=False)
        if p.returncode:
            raise RuntimeError(p.stderr.strip())
        return p.stdout.splitlines()
