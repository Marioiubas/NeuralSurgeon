"""Summarize Experiment A arm results: a markdown table, a machine-readable
summary and an SVG chart of the training-loss and validation-loss curves.

    python report.py RESULTS_DIR [--title TITLE]

Reads RESULTS_DIR/<arm>.json (from run_arm.py); writes RESULTS_DIR/summary.json,
summary.md and curves.svg. No plotting library is needed.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from neuralsurgeon.store import json_safe

ORDER = ["baseline", "healthy", "faulty", "policy", "agent"]
COLORS = {"healthy": "#2a7de1", "faulty": "#d64545", "policy": "#e0a020", "agent": "#2e9e5b"}
METRICS = ["exact_match", "json_valid", "schema_valid", "customer", "shipping", "city", "items_exact", "item_f1"]


def _first_trigger(res: dict) -> int | None:
    steps = [e["step"] for e in res.get("events", []) if e.get("type") == "watch_finding"]
    return min(steps) if steps else None


def _interventions(res: dict) -> list[dict]:
    out = []
    for e in res.get("events", []):
        if e.get("type") == "surgery" and e.get("op") not in ("pause", "resume") and e.get("ok", True):
            out.append({"step": e.get("step"), "op": e.get("op"), "args": e.get("args"), "message": e.get("message")})
    return out


def summarize(results: dict[str, dict]) -> dict:
    rows = {}
    for arm, r in results.items():
        row: dict = {"arm": arm}
        for split in ("validation", "test"):
            m = r.get(f"eval_{split}", {}).get("metrics", {})
            row[split] = {k: m.get(k) for k in [*METRICS, "exact_match_ci95"]}
        row["eval_loss_final"] = r.get("eval_loss_final")
        row["best_eval_loss"] = r.get("best_eval_loss")
        row["train_loss_tail"] = r.get("train_loss_tail")
        row["first_trigger_step"] = _first_trigger(r)
        row["interventions"] = _interventions(r)
        row["journal_entries"] = len(r.get("journal", []))
        row["findings"] = r.get("findings", [])
        row["steps"] = r.get("steps")
        rows[arm] = row
    return rows


def _fmt(v, pct: bool = False) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    return f"{100 * v:.1f}" if pct else f"{v:.4g}"


def markdown(rows: dict, title: str) -> str:
    arms = [a for a in ORDER if a in rows]
    out = [
        f"### {title}",
        "",
        "| arm | final val loss | test exact match % (95% CI) | test JSON valid % | test items exact % | "
        "val exact match % | first finding step | interventions |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for a in arms:
        r = rows[a]
        t, v = r["test"], r["validation"]
        ci = t.get("exact_match_ci95") or [None, None]
        iv = "; ".join(f"step {i['step']}: {i['message'] or i['op']}" for i in r["interventions"]) or "–"
        out.append(
            f"| {a} | {_fmt(r['eval_loss_final'])} | {_fmt(t['exact_match'], True)} "
            f"({_fmt(ci[0], True)}–{_fmt(ci[1], True)}) | "
            f"{_fmt(t['json_valid'], True)} | {_fmt(t['items_exact'], True)} | {_fmt(v['exact_match'], True)} | "
            f"{r['first_trigger_step'] if r['first_trigger_step'] is not None else '–'} | {iv} |"
        )
    return "\n".join(out) + "\n"


def svg(results: dict[str, dict], title: str, fault_step: int | None) -> str:
    W, H, pad = 900, 360, 50
    panels = [("loss", "training loss (log scale)"), ("eval_loss", "validation loss (log scale)")]
    pw = (W - pad * 3) / 2
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif" font-size="12">',
        f'<rect width="{W}" height="{H}" fill="white"/>',
        f'<text x="{W / 2}" y="20" text-anchor="middle" font-size="14">{title}</text>',
    ]
    for pi, (key, label) in enumerate(panels):
        x0, y0, ph = pad + pi * (pw + pad), 40, H - 100
        series = {a: r["curves"][key] for a, r in results.items() if r.get("curves", {}).get(key)}
        pts = [p for s in series.values() for p in s if p[1] > 0 and math.isfinite(p[1])]
        if not pts:
            continue
        smax = max(p[0] for p in pts) or 1
        lo, hi = math.log10(min(p[1] for p in pts)), math.log10(max(p[1] for p in pts))
        hi = hi if hi > lo else lo + 1

        def X(s, x0=x0, smax=smax):
            return x0 + pw * s / smax

        def Y(v, y0=y0, ph=ph, lo=lo, hi=hi):
            return y0 + ph * (1 - (math.log10(v) - lo) / (hi - lo))

        parts.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="none" stroke="#999"/>')
        parts.append(f'<text x="{x0 + pw / 2}" y="{y0 + ph + 30}" text-anchor="middle">step — {label}</text>')
        for v in (10**lo, 10 ** ((lo + hi) / 2), 10**hi):
            parts.append(f'<text x="{x0 - 4}" y="{Y(v) + 4}" text-anchor="end" font-size="10">{v:.3g}</text>')
        if fault_step is not None:
            parts.append(
                f'<line x1="{X(fault_step)}" y1="{y0}" x2="{X(fault_step)}" y2="{y0 + ph}" '
                'stroke="#d64545" stroke-dasharray="4 3"/>'
            )
            parts.append(f'<text x="{X(fault_step) + 3}" y="{y0 + 12}" fill="#d64545" font-size="10">fault</text>')
        for a in ORDER:
            s = [p for p in series.get(a, []) if p[1] > 0 and math.isfinite(p[1])]
            if not s:
                continue
            d = " ".join(f"{X(p[0]):.1f},{Y(p[1]):.1f}" for p in s)
            parts.append(f'<polyline points="{d}" fill="none" stroke="{COLORS.get(a, "#555")}" stroke-width="1.6"/>')
            for iv in _interventions(results[a]):
                if iv["step"] is not None:
                    parts.append(
                        f'<circle cx="{X(iv["step"]):.1f}" cy="{y0 + ph - 6}" r="4" fill="{COLORS.get(a, "#555")}"/>'
                    )
    lx = pad
    for a in ORDER:
        if a in results and a != "baseline":
            parts.append(
                f'<rect x="{lx}" y="{H - 22}" width="12" height="4" fill="{COLORS[a]}"/>'
                f'<text x="{lx + 16}" y="{H - 16}">{a}</text>'
            )
            lx += 90
    parts.append(f'<text x="{lx + 10}" y="{H - 16}" font-size="10">dots: interventions</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--title", default="Experiment A")
    a = ap.parse_args()
    d = Path(a.dir)
    results = {}
    for arm in ORDER:
        p = d / f"{arm}.json"
        if p.exists():
            results[arm] = json.loads(p.read_text())
    rows = summarize(results)
    fault = next(
        (r["settings"]["fault_step"] for r in results.values() if r["arm"] != "healthy" and "settings" in r), None
    )
    meta = next(iter(results.values()), {})
    summary = {
        "title": a.title,
        "model": meta.get("model"),
        "revision": meta.get("revision"),
        "datasets": meta.get("datasets"),
        "environment": meta.get("environment"),
        "settings": meta.get("settings"),
        "arms": rows,
    }
    (d / "summary.json").write_text(json.dumps(json_safe(summary), indent=1, default=str, allow_nan=False) + "\n")
    (d / "summary.md").write_text(markdown(rows, a.title))
    (d / "curves.svg").write_text(svg({k: v for k, v in results.items() if k != "baseline"}, a.title, fault))
    print(markdown(rows, a.title))


if __name__ == "__main__":
    main()
