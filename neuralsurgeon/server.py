"""Local server for the NeuralSurgeon UI. Standard library only."""

from __future__ import annotations

import json
import math
import mimetypes
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from .store import Run, list_runs

UI_DIR = Path(__file__).parent / "ui_dist"
LOG_STATS = {"mean", "std", "rms", "absmax", "update_ratio"}
MAX_STATS = {"frac_nonfinite", "absmax", "dead_frac", "sat_frac"}


def _clean(v):
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return f if math.isfinite(f) else None
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.ndarray):
        return [_clean(x) for x in v.tolist()]
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    return v


def _bucket(steps: np.ndarray, mat: np.ndarray, cols: int, use_max: bool):
    """Downsample the step axis to at most `cols` columns."""
    n = len(steps)
    if n <= cols:
        return steps, mat
    edges = np.linspace(0, n, cols + 1).astype(int)
    out = np.full((mat.shape[0], cols), np.nan, np.float32)
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for i in range(cols):
                seg = mat[:, edges[i]: edges[i + 1]]
                out[:, i] = np.nanmax(seg, axis=1) if use_max else np.nanmean(seg, axis=1)
    return steps[edges[:-1]], out


class _Cache:
    def __init__(self):
        self._runs: dict[str, tuple[float, Run]] = {}
        self._lock = threading.Lock()

    def get(self, path: Path) -> Run:
        stamp = max((p.stat().st_mtime for p in path.iterdir()), default=0.0)
        for sub in ("stats", "scalars"):
            d = path / sub
            if d.exists():
                stamp = max([stamp] + [p.stat().st_mtime for p in d.iterdir()])
        with self._lock:
            hit = self._runs.get(str(path))
            if hit and hit[0] == stamp:
                return hit[1]
        run = Run(path)
        with self._lock:
            self._runs[str(path)] = (stamp, run)
        return run


class App:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.cache = _Cache()

    def _run_path(self, rid: str) -> Path:
        p = (self.root / rid).resolve() if rid not in ("", ".") else self.root
        if self.root not in (p, *p.parents):
            raise PermissionError("run id outside the runs directory")
        return p

    def runs(self, q):
        out = []
        for p in list_runs(self.root):
            try:
                meta = json.loads((p / "meta.json").read_text())
                f = json.loads((p / "findings.json").read_text()) if (p / "findings.json").exists() else []
            except Exception:
                continue
            counts = {s: sum(1 for x in f if x.get("severity") == s) for s in ("error", "warning", "info")}
            rid = self._rid(p)
            out.append({"id": rid, "name": meta.get("name", p.name), "steps": meta.get("steps"),
                        "parent": self._rid(p.parent.parent) if p.parent.name == "replays" else None,
                        "created": meta.get("created"), "status": meta.get("status"), "counts": counts})
        # replays right after their parent, newest parents first
        kids: dict[str, list[dict]] = {}
        for r in out:
            if r["parent"] is not None:
                kids.setdefault(r["parent"], []).append(r)
        ordered = []
        for r in out:
            if r["parent"] is None or r["parent"] not in {x["id"] for x in out}:
                ordered.append(r)
                ordered.extend(sorted(kids.get(r["id"], []), key=lambda x: x["name"]))
        return ordered

    def run(self, q):
        r = self.cache.get(self._run_path(q["id"]))
        kinds = {}
        for t in r.tensors:
            kinds[t.kind] = kinds.get(t.kind, 0) + 1
        return {
            "meta": r.meta,
            "findings": r.findings(),
            "tensors": [dict(id=t.id, name=t.name, kind=t.kind, module_type=t.module_type, order=t.order,
                             shape=t.shape, dtype=t.dtype, label=r.label(t.id)) for t in r.tensors],
            "kinds": kinds,
            "scalars": {k: {"steps": s, "values": v} for k, (s, v) in r.scalars.items()},
            "events": r.events,
            "snapshots": r.snapshots(),
            "path": str(r.path),
            "replays": self._replays(r.path),
            "parent": self._rid(r.path.parent.parent) if r.path.parent.name == "replays" else None,
        }

    def _rid(self, p: Path) -> str:
        return p.relative_to(self.root).as_posix() if p != self.root else "."

    def _replays(self, path: Path) -> list[dict]:
        out = []
        d = path / "replays"
        if not d.is_dir():
            return out
        for p in sorted(d.iterdir()):
            if not (p / "meta.json").exists():
                continue
            try:
                r = self.cache.get(p)
            except Exception:
                continue
            loss = r.scalars.get("loss")
            out.append({"id": self._rid(p), "name": r.meta.get("name", p.name),
                        "replay": r.meta.get("replay"), "status": r.meta.get("status"),
                        "loss": {"steps": loss[0], "values": loss[1]} if loss else None})
        return out

    def heatmap(self, q):
        r = self.cache.get(self._run_path(q["id"]))
        kind, stat = q.get("kind", "grad"), q.get("stat", "rms")
        cols = int(q.get("cols", 800))
        ts, steps, mat = r.matrix(kind, stat)
        log = stat in LOG_STATS
        if log:
            with np.errstate(all="ignore"):
                mat = np.log10(np.abs(mat))
            mat[~np.isfinite(mat)] = np.nan
        steps, mat = _bucket(steps, mat, cols, stat in MAX_STATS)
        return {
            "tensors": [{"id": t.id, "name": t.name, "label": r.label(t.id), "module_type": t.module_type}
                        for t in ts],
            "steps": steps,
            "values": mat,
            "log": log,
        }

    def series(self, q):
        r = self.cache.get(self._run_path(q["id"]))
        s, v = r.series(int(q["tensor"]), q.get("stat", "rms"))
        return {"steps": s, "values": v}

    def hist(self, q):
        r = self.cache.get(self._run_path(q["id"]))
        step = int(q["step"]) if q.get("step") not in (None, "") else None
        return r.hist(int(q["tensor"]), step)


def make_handler(app: App):
    routes = {"/api/runs": app.runs, "/api/run": app.run, "/api/heatmap": app.heatmap,
              "/api/series": app.series, "/api/hist": app.hist}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def _send(self, code, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path in routes:
                q = {k: v[0] for k, v in parse_qs(u.query).items()}
                try:
                    data = _clean(routes[u.path](q))
                    self._send(200, json.dumps(data).encode(), "application/json")
                except (KeyError, FileNotFoundError) as e:
                    self._send(404, json.dumps({"error": str(e)}).encode(), "application/json")
                except PermissionError as e:
                    self._send(403, json.dumps({"error": str(e)}).encode(), "application/json")
                except Exception as e:
                    self._send(500, json.dumps({"error": repr(e)}).encode(), "application/json")
                return
            rel = u.path.lstrip("/") or "index.html"
            f = (UI_DIR / rel).resolve()
            if UI_DIR.resolve() not in f.parents or not f.is_file():
                f = UI_DIR / "index.html"
            if not f.exists():
                self._send(200, _FALLBACK.encode(), "text/html; charset=utf-8")
                return
            ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
            self._send(HTTPStatus.OK, f.read_bytes(), ctype)

    return Handler


_FALLBACK = """<!doctype html><meta charset=utf-8><title>NeuralSurgeon</title>
<body style="font-family:system-ui;background:#0b0f14;color:#e6edf3;padding:40px">
<h1>NeuralSurgeon</h1><p>The UI bundle is not built. Run <code>npm install && npm run build</code>
in <code>ui/</code>. The JSON API is available at <a style="color:#7cc4ff" href="/api/runs">/api/runs</a>.</p>"""


def serve(root: str | Path, host: str = "127.0.0.1", port: int = 7777, open_browser: bool = True) -> None:
    app = App(root)
    httpd = ThreadingHTTPServer((host, port), make_handler(app))
    url = f"http://{host}:{httpd.server_address[1]}"
    print(f"[neuralsurgeon] serving {app.root} at {url}  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
