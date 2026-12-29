"""Checks L2 and L3 of `B4_REGISTRATION.md` over the lab's code and published data.

python evidence_checks.py            prints what was looked at; exit code 1 if something was found
"""

from __future__ import annotations

import ast
import contextlib
import json
import re
import sys
from collections.abc import Iterator
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
DATA = LAB.parents[1] / "benchmarks" / "business_lab"

RUN = {"run", "Popen", "call", "check_call", "check_output", "getoutput", "getstatusoutput"}
#: How the code names the only programs it starts: the engine, git and CodeProof.
PROGRAMS = {"str(BIZLAB)", "'git'", "binary"}
#: What the test harnesses of B6, B6b and B6c may start besides, word for word. No text of a model can get into these
#: commands. Every other file keeps the list above.
HARNESS = {
    "cluster_database.py": {
        "str(self.bin / program)",  # PostgreSQL's initdb and pg_ctl
        "'psql'",
    },
    "cluster_run.py": {
        "self.cmesh",
        "self.mesh.cmesh",
        "programs['bizlab']",
        "programs['cmesh']",
    },
    "sandbox_run.py": {
        "'useradd'",
        "'userdel'",
        "'pgrep'",
        "'pkill'",
        "[str(a) for a in args]",  # Sandbox, the lab's program and fixed shell lines, in the throwaway account
        "os.environ['BIZLAB']",
    },
    "restart_a.py": {
        "sys.executable",  # itself, in a process that is killed later
        "os.environ['BIZLAB']",
    },
    "restart_attempt.py": {"bizlab"},  # `bizlab desk`
    "restart_b.py": {"sys.executable"},  # itself, in a process that is killed later
    "restart_c.py": {
        "sys.executable",  # the process that serves the model
        "self.mesh.cmesh",
    },
    # B6c: `net.on` is `ip netns exec` with the name of one of the harness's own machines. Part B has models, but what
    # they write stays in the prompts and commands of the lab and gets into none of these.
    "cut_net.py": {
        "[str(w) for w in words]",  # `ip` and `ss` with fixed words
        "'ip'",
        "*command",  # PostgreSQL's initdb and pg_ctl, on the machine of the database
        "*net.on(f'worker-{worker}')",  # a worker of ComputeMesh, on its machine
    },
    "cut_quick.py": {"*net.on(f'worker-{worker}')"},  # `bizlab desk`
    "cut_run.py": {
        "*net.on('coordinator')",  # ComputeMesh's coordinator
        "self.cmesh",
        "*net.on(f'worker-{machine}')",  # psql with one fixed question
        # The process that serves the model starts with `*net.on('database')` and fixed words. This check finds a list
        # only by its name and takes that `command` for the one that begins with `self.cmesh`.
    },
}
#: Rust: the program starts only itself.
RUST_PROCESS = re.compile(r"(?:Process|process::Command|Command)::new\((?!std::env::current_exe\(\))[^)]*\)")

MAIL = re.compile(r"[\w.+-]+@([\w-]+(?:\.[\w-]+)+)")
RESERVED = re.compile(r"(?:^|\.)(?:invalid|test|example|localhost|example\.(?:com|net|org))$")
IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){3,7}(?: ?[A-Z0-9]{1,3})?\b")
PHONE = re.compile(r"(?<![\w.:+-])(?:\+|00)\d{1,3}[ /-]?(?:\(?\d{2,5}\)?[ /-]?)\d{3,}(?:[ /-]?\d{2,})*(?![\w.])")


def _name(node: ast.expr) -> str:
    return ast.unparse(node)


def code_faults(source: str, also: frozenset[str] | set[str] = frozenset()) -> list[str]:
    """What Python code does that could run a text as a program."""
    tree, out = ast.parse(source), []
    commands: dict[str, ast.expr] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.List):
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                commands[_name(target)] = node.value
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name, where = _name(node.func), f"line {node.lineno}"
        last = name.rpartition(".")[2]
        if name in ("eval", "exec", "compile", "__import__") or name.startswith("builtins."):
            out.append(f"{where}: {name}")
        if name.startswith("os.") and re.match(r"system|popen|exec|spawn", last):
            out.append(f"{where}: {name}")
        if name in ("pickle.load", "pickle.loads", "marshal.loads", "yaml.load"):
            out.append(f"{where}: {name}")
        if any(k.arg == "shell" for k in node.keywords):
            out.append(f"{where}: shell=")
        if last in RUN and (name.startswith("subprocess.") or name in RUN - {"run", "call"}):
            command = node.args[0] if node.args else ast.Constant(None)
            command = commands.get(_name(command), command)
            first = command.elts[0] if isinstance(command, ast.List) and command.elts else command
            if _name(first) not in PROGRAMS | also:
                out.append(f"{where}: starts {_name(first)}")
    return out


def rust_faults(source: str) -> list[str]:
    return RUST_PROCESS.findall(source)


def data_faults(text: str) -> list[str]:
    """Addresses that could be real, and patterns of telephone and account numbers."""
    out = [f"e-mail domain {m[1]}" for m in MAIL.finditer(text) if not RESERVED.search(m[1].lower())]
    out += [f"IBAN-like {m[0]}" for m in IBAN.finditer(text)]
    return out + [f"telephone-like {m[0]}" for m in PHONE.finditer(text)]


def strings(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
        if value.startswith("{"):  # an event kept as its line in the log
            with contextlib.suppress(ValueError):
                yield from strings(json.loads(value))
    elif isinstance(value, dict):
        yield from (s for k, v in value.items() for s in (k, *strings(v)))
    elif isinstance(value, list):
        yield from (s for v in value for s in strings(v))


def origins(value: object) -> Iterator[object]:
    """`data_origin` of every event of the log inside, also of one kept as text; `None` if it has none."""
    if isinstance(value, str) and value.startswith('{"') and '"prev_sha256"' in value:
        yield from origins(json.loads(value))
    elif isinstance(value, dict):
        if "prev_sha256" in value:
            yield value.get("data_origin")
        yield from (o for v in value.values() for o in origins(v))
    elif isinstance(value, list):
        yield from (o for v in value for o in origins(v))


def scan() -> tuple[dict[str, int], list[str]]:
    faults, seen = [], {"python": 0, "rust": 0, "shell": 0, "data": 0, "events": 0}
    for p in sorted(LAB.rglob("*.py")):
        seen["python"] += 1
        faults += [f"{p.name} {x}" for x in code_faults(p.read_text(), HARNESS.get(p.name, set()))]
    for p in sorted((LAB / "crates").rglob("*.rs")):
        seen["rust"] += 1
        faults += [f"{p.name} {x}" for x in rust_faults(p.read_text())]
    for p in sorted(LAB.rglob("*.sh")):
        seen["shell"] += 1
        faults += [f"{p.name}: eval" for line in p.read_text().splitlines() if re.search(r"(^|[;&|]\s*)eval\b", line)]
    for p in sorted(DATA.rglob("*")):
        if p.suffix not in (".json", ".jsonl", ".md", ".csv", ".txt"):
            continue
        seen["data"] += 1
        text = p.read_text()
        if p.suffix == ".jsonl":
            values = [json.loads(line) for line in text.splitlines()]
        else:
            values = [json.loads(text)] if p.suffix == ".json" else [text]
        for s in strings(values):
            faults += [f"{p.relative_to(DATA)}: {x}" for x in data_faults(s)]
        found = list(origins(values))
        seen["events"] += len(found)
        faults += [f"{p.relative_to(DATA)}: event with data_origin {o}" for o in found if o != "synthetic-simulation"]
    return seen, faults


if __name__ == "__main__":
    looked_at, found = scan()
    print(json.dumps({"looked_at": looked_at, "found": sorted(set(found)), "passed": not found}, indent=2))
    sys.exit(bool(found))
