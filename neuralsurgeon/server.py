"""Local server for the NeuralSurgeon UI. Standard library only."""

from __future__ import annotations

import contextlib
import hmac
import json
import math
import mimetypes
import os
import secrets
import threading
import time
import webbrowser
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, parse_qsl, urlencode, urlparse

import numpy as np

from .store import Run, list_runs
from .surgery import live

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
                seg = mat[:, edges[i] : edges[i + 1]]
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
        self._findings: dict[str, tuple[Run, list[dict], float]] = {}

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
                analyzed = (p / "findings.json").exists()
                f = json.loads((p / "findings.json").read_text()) if analyzed else []
            except Exception:
                continue
            if meta.get("status") == "running" and live(p) is None:
                meta["status"] = "stopped"  # the process died without closing the run
            counts = {s: sum(1 for x in f if x.get("severity") == s) for s in ("error", "warning", "info")}
            rid = self._rid(p)
            out.append(
                {
                    "id": rid,
                    "name": meta.get("name", p.name),
                    "steps": meta.get("steps"),
                    "parent": self._rid(p.parent.parent) if p.parent.name == "replays" else None,
                    "created": meta.get("created"),
                    "status": meta.get("status"),
                    "counts": counts,
                    "analyzed": analyzed,  # if not, zero counts mean nothing
                }
            )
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
        info = live(r.path)
        findings = r.findings() if info is None and r.analyzed else self._live_findings(r, info is not None)
        kinds: dict[str, int] = {}
        for t in r.tensors:
            kinds[t.kind] = kinds.get(t.kind, 0) + 1
        return {
            "meta": r.meta,
            "findings": findings,
            "tensors": [
                dict(
                    id=t.id,
                    name=t.name,
                    kind=t.kind,
                    module_type=t.module_type,
                    order=t.order,
                    shape=t.shape,
                    dtype=t.dtype,
                    label=r.label(t.id),
                )
                for t in r.tensors
            ],
            "kinds": kinds,
            "scalars": {k: {"steps": s, "values": v} for k, (s, v) in r.scalars.items()},
            "events": r.events,
            "snapshots": r.snapshots(),
            "path": str(r.path),
            "replays": self._replays(r.path),
            "live": info,
            "parent": self._rid(r.path.parent.parent) if r.path.parent.name == "replays" else None,
        }

    # A live run's data changes every few seconds and the UI polls; recompute
    # findings at most this often, on the Run the cache already holds.
    LIVE_FINDINGS_EVERY = 5.0

    def _live_findings(self, r: Run, is_live: bool = True) -> list[dict]:
        """Detectors on a run without saved findings, recomputed when new data arrives (debounced if live)."""
        from .analysis import analyze

        key = str(r.path)
        hit = self._findings.get(key)
        if hit is not None and (hit[0] is r or (is_live and time.monotonic() - hit[2] < self.LIVE_FINDINGS_EVERY)):
            return hit[1]
        try:
            out = analyze(r, write=False)
        except Exception:
            out = []
        self._findings[key] = (r, out, time.monotonic())
        return out

    def _rid(self, p: Path) -> str:
        return p.relative_to(self.root).as_posix() if p != self.root else "."

    def _replays(self, path: Path) -> list[dict]:
        out: list[dict] = []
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
            out.append(
                {
                    "id": self._rid(p),
                    "name": r.meta.get("name", p.name),
                    "replay": r.meta.get("replay"),
                    "status": r.meta.get("status"),
                    "loss": {"steps": loss[0], "values": loss[1]} if loss else None,
                }
            )
        return out

    def surgery(self, body: dict) -> dict:
        from .surgery import live, send

        path = self._run_path(body["id"])
        if live(path) is None:
            return {"ok": False, "message": "this run is not running (no heartbeat in the last 15 s)"}
        res = send(path, body["command"], wait=True, timeout=float(body.get("timeout", 5)))
        return res or {"ok": None, "message": "queued"}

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
            "tensors": [{"id": t.id, "name": t.name, "label": r.label(t.id), "module_type": t.module_type} for t in ts],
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


def make_handler(app: App, token: str | None = None):
    """``token``: when set, every /api request must carry it (cookie, header or ?token=)."""
    routes = {
        "/api/runs": app.runs,
        "/api/run": app.run,
        "/api/heatmap": app.heatmap,
        "/api/series": app.series,
        "/api/hist": app.hist,
    }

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

        def _json(self, code, obj):
            self._send(code, json.dumps(_clean(obj)).encode(), "application/json")

        def _cookie_name(self):
            return f"neuralsurgeon_{self.server.server_address[1]}"  # type: ignore[index]

        def _authorized(self, q: dict) -> bool:
            if not token:
                return True
            given = []
            auth = self.headers.get("Authorization") or ""
            if auth.startswith("Token "):
                given.append(auth[6:].strip())
            if q.get("token"):
                given.append(q["token"])
            jar = SimpleCookie()
            with contextlib.suppress(Exception):
                jar.load(self.headers.get("Cookie") or "")
            c = jar.get(self._cookie_name())
            if c is not None:
                given.append(c.value)
            return any(hmac.compare_digest(g.encode(), token.encode()) for g in given)

        def _login_redirect(self, u):
            # ?token=... on a page URL: store it in a cookie and drop it from the address bar
            rest = [(k, v) for k, v in parse_qsl(u.query) if k != "token"]
            loc = u.path + ("?" + urlencode(rest) if rest else "")
            self.send_response(302)
            self.send_header("Location", loc)
            self.send_header("Set-Cookie", f"{self._cookie_name()}={token}; Path=/; HttpOnly; SameSite=Strict")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_POST(self):
            # Only same-origin scripts can call this: browsers send a CORS preflight
            # for the custom header, which this server never approves; the Host
            # check stops DNS-rebinding pages.
            u = urlparse(self.path)
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
            if u.path != "/api/surgery":
                return self._json(404, {"error": "not found"})
            if self.headers.get("X-NeuralSurgeon") != "1" or host not in _LOCAL_HOSTS | {self.server.server_address[0]}:  # type: ignore[index]
                return self._json(403, {"error": "forbidden"})
            if not self._authorized({k: v[0] for k, v in parse_qs(u.query).items()}):
                return self._json(401, {"error": "token required"})
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(min(n, 65536)) or b"{}")
                return self._json(200, app.surgery(body))
            except PermissionError as e:
                return self._json(403, {"error": str(e)})
            except (KeyError, ValueError, FileNotFoundError) as e:
                return self._json(400, {"ok": False, "message": str(e)})
            except Exception as e:
                return self._json(500, {"ok": False, "message": repr(e)})

        def do_GET(self):
            u = urlparse(self.path)
            if u.path in routes:
                q = {k: v[0] for k, v in parse_qs(u.query).items()}
                if not self._authorized(q):
                    return self._json(401, {"error": "token required: open the URL that `neuralsurgeon open` printed"})
                q.pop("token", None)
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
            if token and not u.path.startswith("/api/") and "token" in parse_qs(u.query):
                q = {k: v[0] for k, v in parse_qs(u.query).items()}
                if self._authorized({"token": q["token"]}):
                    return self._login_redirect(u)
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


_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}

_FALLBACK = """<!doctype html><meta charset=utf-8><title>NeuralSurgeon</title>
<body style="font-family:system-ui;background:#0b0f14;color:#e6edf3;padding:40px">
<h1>NeuralSurgeon</h1><p>The UI bundle is not built. Run <code>npm install && npm run build</code>
in <code>ui/</code>. The JSON API is available at <a style="color:#7cc4ff" href="/api/runs">/api/runs</a>.</p>"""


def serve(
    root: str | Path, host: str = "127.0.0.1", port: int = 7777, open_browser: bool = True, token: str | None = None
) -> None:
    """Serve the UI. ``token``: None generates a random one (also read from
    $NEURALSURGEON_TOKEN); "" turns authentication off."""
    app = App(root)
    if token is None:
        token = os.environ.get("NEURALSURGEON_TOKEN") or secrets.token_urlsafe(24)
    httpd = ThreadingHTTPServer((host, port), make_handler(app, token or None))
    url = f"http://{host}:{httpd.server_address[1]}" + (f"/?token={token}" if token else "")
    print(f"[neuralsurgeon] serving {app.root} at {url}  (Ctrl+C to stop)")
    if not token:
        print("[neuralsurgeon] authentication is off: anyone who can reach this port can read runs and send surgery")
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
