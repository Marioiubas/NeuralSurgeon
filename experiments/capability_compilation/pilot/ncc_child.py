"""Runs one program for one message, in a process of its own without network. Started by `ncc_program.py` only.

First line in: {"code", "call", "args", "ask"}. A line {"ask": prompt} goes out for each question to the small model,
and its reply comes back as a line. Last line out: {"answer": ...} or {"error": ...}.
"""

import json
import resource
import sys
import traceback

SECONDS, MEMORY = 10, 1 << 30


def main() -> None:
    order, out = json.loads(sys.stdin.readline()), sys.stdout
    resource.setrlimit(resource.RLIMIT_CPU, (SECONDS, SECONDS))
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY, MEMORY))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))

    def tell(row: object) -> None:
        out.write(json.dumps(row) + "\n")
        out.flush()

    def ask(prompt: str) -> str:
        tell({"ask": prompt})
        reply = json.loads(sys.stdin.readline())
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return str(reply["text"])

    sys.stdout = sys.stderr  # what the program prints is not an answer
    space: dict = {"__name__": "program"}
    try:
        exec(compile(order["code"], "program.py", "exec"), space)
        args = order["args"] + ([ask] if order["ask"] else [])
        tell({"answer": space[order["call"]](*args)})
    except BaseException as e:
        lines = [f.lineno for f in traceback.extract_tb(e.__traceback__) if f.filename == "program.py"]
        tell({"error": f"{type(e).__name__}: {e}"[:400], "line": lines[-1] if lines else None})


if __name__ == "__main__":
    main()
