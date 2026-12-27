"""Part C: one process that serves the model to all tasks. Prompts that wait at the same time share a batch.

    python restart_server.py SYSTEM SEED PORT LOG [ADDRESS]

One JSON line in, one out. LOG gets a line when a prompt comes in and one when its answer has gone out.
"""

from __future__ import annotations

import json
import queue
import socketserver
import sys
import threading
import time
from pathlib import Path
from typing import Any

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("restart", "cluster", "employees", "customers")]
from restart_attempt import Json, Prompt, digest  # noqa: E402

Waiting = tuple[Prompt, "queue.Queue[Json]"]


def main() -> None:
    system, seed, port, log, *address = sys.argv[1:]
    out, one = Path(log).open("a"), threading.Lock()  # noqa: SIM115 -- open as long as the process lives

    def write(row: Json) -> None:
        with one:
            out.write(json.dumps(row | {"clock": round(time.time(), 3)}) + "\n")
            out.flush()

    from restart_model import Sampled

    models = Sampled(system, int(seed))
    waiting: queue.Queue[Waiting] = queue.Queue()

    class Client(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            for line in self.rfile:
                p = Prompt(**json.loads(line))
                mine: queue.Queue[Json] = queue.Queue()
                write({"asked": p.name, "prompt_sha256": digest(p)})
                waiting.put((p, mine))
                answer = mine.get()
                try:
                    self.wfile.write((json.dumps(answer) + "\n").encode())
                    self.wfile.flush()
                except OSError:
                    write({"gone": p.name})
                    return
                write({"answered": p.name, "seconds": answer["seconds"]})

    class Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = daemon_threads = True
        request_queue_size = 64

    server = Server((address[0] if address else "127.0.0.1", int(port)), Client)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    write({"ready": system})
    while True:
        batch: list[Any] = [waiting.get()]
        time.sleep(0.05)  # who comes at the same time comes along
        while not waiting.empty():
            batch.append(waiting.get())
        write({"batch": len(batch)})
        for places, answers in models.batches([p for p, _ in batch]):
            for i, answer in zip(places, answers, strict=True):
                batch[i][1].put(answer)


if __name__ == "__main__":
    main()
