"""Command line: neuralsurgeon open | analyze | check | zoo | ls"""

from __future__ import annotations

import argparse
import gc
import json
import os
import runpy
import sys
from pathlib import Path

from .analysis import SEVERITY_RANK, _status, analyze, format_findings
from .store import UntrustedFileError, list_runs
from .surgery import live


def _no_runs_hint(path) -> str:
    p = Path(path).resolve()
    state = "does not exist" if not p.exists() else "has no runs"
    return (
        f"[neuralsurgeon] {p} {state}. inspect() writes to ./runs by default (runs_dir=, $NEURALSURGEON_RUNS); "
        "the Hugging Face callback writes to <output_dir>/neuralsurgeon and the Lightning callback to "
        "<default_root_dir>/neuralsurgeon."
    )


def _cmd_open(a):
    import errno

    from .server import serve

    if not list_runs(a.path):
        print(_no_runs_hint(a.path) + " Serving anyway: runs that start later will appear.", file=sys.stderr)
    try:
        serve(a.path, host=a.host, port=a.port, open_browser=not a.no_browser, token="" if a.no_token else a.token)
    except OSError as e:
        if e.errno != errno.EADDRINUSE:
            raise
        print(
            f"[neuralsurgeon] port {a.port} on {a.host} is already in use (another `neuralsurgeon open`?). "
            "Pick another with --port, or --port 0 for any free port.",
            file=sys.stderr,
        )
        return 1
    return 0


def _cmd_analyze(a):
    meta = Path(a.run) / "meta.json"
    was_running = meta.exists() and _status(meta.parent) == "running"
    findings = analyze(a.run)
    running = was_running and _status(meta.parent) == "running"
    if was_running and not running:  # it ended meanwhile: the findings may be about a part of it
        findings = analyze(a.run)
    header = f"{a.run} (steps recorded so far):" if running else f"{a.run}:"
    if running and live(a.run) is not None:
        print(f"{a.run} is still running: these findings cover its steps so far and are not saved", file=sys.stderr)
    elif running:
        print(
            f"{a.run} has not ended and shows no sign of life: it was killed, or is busy. "
            "These findings cover the steps recorded so far",
            file=sys.stderr,
        )
    if a.json:
        print(json.dumps(findings, indent=1))
    else:
        print(format_findings(findings, header=header, run=a.run))
    return _exit_code(findings, a.fail_on)


def _cmd_snapshots(a):
    from .snapshots import check_snapshots

    report = check_snapshots(a.run)
    print(json.dumps(report.to_dict(), indent=1) if a.json else report)
    return 0


def _fmt_dataset(r: dict) -> str:
    schema = ", ".join(f"{k}: {'|'.join(t)}" for k, t in r["schema"].items())
    lines = [f"{r['id']}  {r['rows']} rows  ({r['format']}) {r['source']}", f"  schema: {schema}"]
    if r.get("split") or r.get("revision"):
        lines.append(f"  split: {r.get('split')}  revision: {r.get('revision')}")
    return "\n".join(lines)


def _fmt_base(r: dict) -> str:
    pin = r.get("revision") or (r.get("content_hash") or "")[:16] or "unpinned"
    return (
        f"{r['id']}  {r['architecture']}  {r['n_params']:,} params  {r['dtype']}\n"
        f"  {r['origin']}: {r['source']} @ {pin}"
    )


def _cmd_tune(a):
    from . import tune

    if a.tune_cmd == "dataset":
        rec = tune.dataset(a.source, split=a.split, revision=a.revision, register=not a.no_register).to_dict()
        print(json.dumps(rec, indent=1, default=str) if a.json else _fmt_dataset(rec))
    elif a.tune_cmd == "base":
        b = tune.load_base(a.source, task=a.task, revision=a.revision, register=not a.no_register)
        rec = b.info.to_dict()
        print(json.dumps(rec, indent=1, default=str) if a.json else _fmt_base(rec))
    elif a.tune_cmd == "adapters":
        recs = tune.adapters.list_adapters(a.name)
        if a.json:
            print(json.dumps(recs, indent=1, default=str))
        elif not recs:
            print(f"no adapters recorded in {tune.Registry().root / 'registry'}")
        else:
            from .tune.adapters import _label

            print("\n".join(_label(r) for r in recs))
    elif a.tune_cmd == "export":
        try:
            out = tune.adapters.export(a.ref, a.out, merged=a.merged, force=a.force)
        except tune.AdapterBlockedError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        print(f"exported {a.ref} to {out} ({'merged model' if a.merged else 'peft adapter'})")
    elif a.tune_cmd == "lineage":
        lin = tune.lineage(a.ref)
        print(json.dumps(lin, indent=1, default=str) if a.json else tune.format_lineage(lin))
    else:
        recs = tune.Registry().list(a.kind)
        if a.json:
            print(json.dumps(recs, indent=1, default=str))
        elif not recs:
            print(f"no {a.kind} recorded in {tune.Registry().root / 'registry'}")
        else:
            from .tune.adapters import _label

            fmt = {"datasets": _fmt_dataset, "bases": _fmt_base}.get(a.kind, _label)
            print("\n".join(fmt(r) for r in recs))
    return 0


def _cmd_ls(a):
    runs = list_runs(a.path)
    if not runs:
        print(_no_runs_hint(a.path), file=sys.stderr)
        return 1
    for p in runs:
        meta = json.loads((p / "meta.json").read_text())
        known = (p / "findings.json").exists()
        f = json.loads((p / "findings.json").read_text()) if known else []
        n = {s: sum(x["severity"] == s for x in f) for s in ("error", "warning")}
        note = "" if known else "  (running)" if live(p) is not None else "  (not analyzed)"
        print(f"{p}  steps={meta.get('steps')}  errors={n['error']}  warnings={n['warning']}{note}")


def _exit_code(findings, fail_on: str) -> int:
    if fail_on == "never":
        return 0
    lvl = SEVERITY_RANK[fail_on]
    return 1 if any(SEVERITY_RANK.get(f["severity"], 0) >= lvl for f in findings) else 0


def _find_root_module(opt):
    """The largest nn.Module that owns this optimizer's parameters."""
    import warnings

    from torch import nn

    ids = {id(p) for g in opt.param_groups for p in g["params"]}
    best, best_n = None, -1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # isinstance() on some lazy objects warns
        modules = []
        for obj in gc.get_objects():
            try:
                if isinstance(obj, nn.Module):
                    modules.append(obj)
            except Exception:
                continue
    for obj in modules:
        params = list(obj.parameters())
        if not params or not any(id(p) in ids for p in params):
            continue
        n = sum(p.numel() for p in params)
        if n > best_n:
            best, best_n = obj, n
    return best


def _cmd_check(a):
    """Run a training script for a few steps with every detector on."""
    import torch
    from torch.optim.optimizer import register_optimizer_step_pre_hook

    from .recorder import Session, _MaxStepsReached

    state: dict = {"session": None}

    def attach(opt, args, kwargs):
        if state["session"] is not None:
            return
        model = _find_root_module(opt)
        if model is None:
            return
        state["session"] = Session(
            model,
            opt,
            run=a.run or f"check-{Path(a.script).stem}",
            runs_dir=a.runs_dir,
            max_steps=a.steps,
            analyze=False,
            verbose=not a.quiet,
            profile=a.profile,
            **(
                {}
                if a.profile != "standard"
                else dict(hist_every=max(1, a.steps // 10), weight_every=5, update_every=5)
            ),
        ).start()

    handle = register_optimizer_step_pre_hook(attach)
    sys.argv = [a.script, *a.args]
    sys.path.insert(0, str(Path(a.script).resolve().parent))
    crashed: BaseException | None = None
    try:
        runpy.run_path(a.script, run_name="__main__")
    except _MaxStepsReached:
        pass
    except SystemExit as e:
        if e.code not in (0, None):
            crashed = e
    except Exception as e:  # the script crashed: still diagnose what was recorded
        crashed = e
    finally:
        handle.remove()
    s = state["session"]
    if s is None:
        print("[neuralsurgeon] no optimizer.step() call was seen; nothing was recorded", file=sys.stderr)
        return 2
    s.close(crashed)
    findings = analyze(s.path)
    print(
        format_findings(findings, header=f"[neuralsurgeon check] {a.script}: {s.step_idx} steps recorded", run=s.path)
    )
    if crashed is not None:
        print(f"[neuralsurgeon check] the script raised {crashed!r}", file=sys.stderr)
    del torch
    code = _exit_code(findings, a.fail_on)
    return code or (2 if crashed is not None else 0)


def _cmd_zoo(a):
    from .zoo import CASES, diagnose, run_case

    names = a.cases or list(CASES)
    seeds = list(range(a.seeds))
    tally = {"bug": [0, 0], "healthy": [0, 0]}  # [passed, ran], counted per case and seed
    skipped = []
    for n in names:
        c = CASES[n]
        why = c.skip_reason()
        if why:
            skipped.append(n)
            print(f"SKIP  {n:<26} {why}")
            continue
        t = tally["bug" if c.expected else "healthy"]
        for seed in seeds:
            _, findings = run_case(n, runs_dir=a.runs_dir, steps=a.steps, seed=seed, profile=a.profile)
            ok, reason = diagnose(findings, c.expected, c.also)
            t[0] += ok
            t[1] += 1
            tag = f"{n} (seed {seed})" if len(seeds) > 1 else n
            print(f"{'PASS' if ok else 'FAIL'}  {tag:<26} expected={c.expected or 'nothing':<26} {reason}")
    (bp, bn), (hp, hn) = tally["bug"], tally["healthy"]
    unit = f" (cases x {len(seeds)} seeds)" if len(seeds) > 1 else ""
    print(
        f"\nbugs caught as the top finding, no unexplained warnings: {bp}/{bn}{unit}"
        f"\nhealthy controls with no warnings: {hp}/{hn}{unit}"
        f"\n{bp + hp}/{bn + hn} passed under strict scoring"
        + (f" with profile={a.profile}" if a.profile else "")
        + (f"; {len(skipped)} skipped" if skipped else "")
    )
    return 0 if bp + hp == bn + hn else 1


def _cmd_diff(a):
    from .diff import diff

    rep = diff(a.a, a.b, spectral=not a.no_spectral, trust=a.trust)
    if a.json:
        print(json.dumps(rep.to_dict(), indent=1))
    else:
        print(rep.summary(top=a.top))
    return 0


def _cmd_memory(a):
    from .memory import format_report, report

    rep = report(a.run, batch_sizes=a.batch, budget=a.budget)
    print(json.dumps(rep, indent=1, default=str) if a.json else format_report(rep))
    return 0 if rep.get("measured") else 1


def _cmd_mcp(a):
    from .mcp import main as mcp_main

    # without --allow-surgery a policy still applies: proposals are checked against it
    return mcp_main(a.path, allow_surgery=a.allow_surgery, policy=a.policy)


def _cmd_surgery(a):
    from .surgery import OPS, SurgeryError, parse_args, send

    info = live(a.run)
    if a.op is None:
        if info is None:
            print(f"{a.run}: not running")
            return 1
        print(f"{a.run}: running, step {info['step']} (pid {info['pid']}, heartbeat {info['age_s']:.1f}s ago)")
        if info["active"]:
            print("active interventions:")
            for iv in info["active"]:
                print(f"  {iv['id']:<5} from step {iv['step']:<7} {iv['op']:<13} {iv['message']}")
        else:
            print("no active interventions")
        return 0
    if a.op not in OPS:
        print(f"unknown operation {a.op!r}; one of: {', '.join(OPS)}", file=sys.stderr)
        return 2
    try:
        cmd = {"op": a.op, **parse_args(a.args_kv)}
    except SurgeryError as e:
        print(str(e), file=sys.stderr)
        return 2
    if info is None:
        print(f"[neuralsurgeon] {a.run} is not running; the command will wait in its inbox", file=sys.stderr)
    res = send(a.run, cmd, wait=not a.no_wait, timeout=a.timeout)
    if res is None:
        print("queued")
        return 0
    if a.json:
        print(json.dumps(res, indent=1, default=str))
    else:
        mark = {True: "ok", False: "failed", None: "pending"}[res.get("ok")]
        print(f"{mark}: {res.get('id', '')} {res.get('message', '')} (step {res.get('step', '?')})")
    return 0 if res.get("ok") else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="neuralsurgeon", description="Flight recorder and debugger for neural network training"
    )
    from . import __version__

    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    o = sub.add_parser("open", help="open the UI for a run or a directory of runs")
    o.add_argument("path", nargs="?", default=os.environ.get("NEURALSURGEON_RUNS", "runs"))
    o.add_argument("--host", default="127.0.0.1")
    o.add_argument("--port", type=int, default=7777)
    o.add_argument("--no-browser", action="store_true")
    o.add_argument("--token", default=None, help="access token (default: random, or $NEURALSURGEON_TOKEN)")
    o.add_argument("--no-token", action="store_true", help="turn authentication off (trusted single-user machines)")
    o.set_defaults(fn=_cmd_open)

    an = sub.add_parser("analyze", help="run the detectors on a recorded run")
    an.add_argument("run")
    an.add_argument("--json", action="store_true")
    an.add_argument("--fail-on", choices=["info", "warning", "error", "never"], default="never")
    an.set_defaults(fn=_cmd_analyze)

    sn = sub.add_parser("snapshots", help="experimental: which snapshot is still good, from the run's files alone")
    sn.add_argument("run")
    sn.add_argument("--json", action="store_true")
    sn.set_defaults(fn=_cmd_snapshots)

    ls = sub.add_parser("ls", help="list runs")
    ls.add_argument("path", nargs="?", default=os.environ.get("NEURALSURGEON_RUNS", "runs"))
    ls.set_defaults(fn=_cmd_ls)

    tu = sub.add_parser("tune", help="fine-tuning: version datasets, import base models, list records")
    tsub = tu.add_subparsers(dest="tune_cmd", required=True)
    td = tsub.add_parser("dataset", help="version a dataset file or hub dataset and record it")
    td.add_argument("source", help=".jsonl/.json/.csv/.tsv file, or a Hugging Face dataset name")
    td.add_argument("--split", default=None)
    td.add_argument("--revision", default=None)
    tb = tsub.add_parser("base", help="import a base model (hub name or local directory) and record it")
    tb.add_argument("source")
    tb.add_argument("--task", choices=["causal-lm", "seq-cls"], default="causal-lm")
    tb.add_argument("--revision", default=None)
    for t in (td, tb):
        t.add_argument("--no-register", action="store_true", help="do not save the record")
    tl = tsub.add_parser("list", help="list recorded datasets, base models or adapters")
    tl.add_argument("kind", choices=["datasets", "bases", "adapters"])
    ta = tsub.add_parser("adapters", help="list registered adapters (all, or every version of one name)")
    ta.add_argument("--name", default=None)
    te = tsub.add_parser(
        "export", help="export an adapter (ID, name or name@version) as a peft adapter or merged model"
    )
    te.add_argument("ref")
    te.add_argument("out")
    te.add_argument("--merged", action="store_true", help="merge into the base and save a full model (safetensors)")
    te.add_argument("--force", action="store_true", help="export even if the training run had errors")
    tg = tsub.add_parser("lineage", help="show where an adapter came from: base, data, run, parents, children")
    tg.add_argument("ref")
    for t in (td, tb, tl, ta, tg):
        t.add_argument("--json", action="store_true")
    tu.set_defaults(fn=_cmd_tune)

    c = sub.add_parser("check", help="run a training script for N steps and fail on findings (for CI)")
    c.add_argument("script")
    c.add_argument("--steps", type=int, default=200)
    c.add_argument("--run", default=None)
    c.add_argument("--runs-dir", default=os.environ.get("NEURALSURGEON_RUNS", "runs"))
    c.add_argument("--fail-on", choices=["info", "warning", "error", "never"], default="warning")
    c.add_argument(
        "--profile",
        choices=["light", "standard", "full"],
        default="standard",
        help="capture profile (standard: every detector, denser weight/update sampling)",
    )
    c.add_argument("--quiet", action="store_true")
    c.set_defaults(fn=_cmd_check)

    me = sub.add_parser("memory", help="memory breakdown of a run and a forecast for other batch sizes")
    me.add_argument("run")
    me.add_argument("--batch", type=int, nargs="*", default=[], help="batch sizes to forecast")
    me.add_argument("--budget", default=None, help="memory budget, e.g. 24GB (default: the CUDA device's)")
    me.add_argument("--json", action="store_true")
    me.set_defaults(fn=_cmd_memory)

    mc = sub.add_parser("mcp", help="MCP server (stdio) for coding agents: read runs, findings and stats")
    mc.add_argument("path", nargs="?", default=os.environ.get("NEURALSURGEON_RUNS", "runs"))
    mc.add_argument(
        "--allow-surgery",
        action="store_true",
        help="let the agent change running training (lr, freeze, clip, pause, stop, ...)",
    )
    mc.add_argument("--policy", default=None, help="JSON file limiting the operations, values and parameters allowed")
    mc.set_defaults(fn=_cmd_mcp)

    z = sub.add_parser("zoo", help="run the bug zoo benchmark")
    z.add_argument("cases", nargs="*")
    z.add_argument("--steps", type=int, default=200)
    z.add_argument("--runs-dir", default="runs/zoo")
    z.add_argument("--seeds", type=int, default=1, help="run each case with seeds 0..N-1 (default 1)")
    z.add_argument(
        "--profile", choices=["light", "standard", "full"], help="record with this capture profile (default: the zoo's)"
    )
    z.set_defaults(fn=_cmd_zoo)

    d = sub.add_parser("diff", help="compare two checkpoints (files, or run@step snapshots)")
    d.add_argument("a")
    d.add_argument("b")
    d.add_argument("--top", type=int, default=15)
    d.add_argument("--json", action="store_true")
    d.add_argument("--no-spectral", action="store_true", help="skip SVD-based rank metrics")
    d.add_argument(
        "--trust",
        action="store_true",
        help="allow full unpickling (runs code in the file): only for checkpoints you trust",
    )
    d.set_defaults(fn=_cmd_diff)

    sg = sub.add_parser("surgery", help="change a running training run (no op: show its status)")
    sg.add_argument("run")
    sg.add_argument("op", nargs="?")
    sg.add_argument("args_kv", nargs="*", metavar="key=value")
    sg.add_argument("--no-wait", action="store_true")
    sg.add_argument("--timeout", type=float, default=30.0)
    sg.add_argument("--json", action="store_true")
    sg.set_defaults(fn=_cmd_surgery)

    argv = list(sys.argv[1:] if argv is None else argv)
    script_args: list[str] = []
    if "--" in argv:  # neuralsurgeon check train.py --steps 50 -- --lr 0.1
        i = argv.index("--")
        argv, script_args = argv[:i], argv[i + 1 :]
    a = p.parse_args(argv)
    a.args = script_args
    try:
        return a.fn(a) or 0
    except (FileNotFoundError, NotADirectoryError, PermissionError, ValueError, UntrustedFileError) as e:
        # mistakes in what was asked for: one line, not a traceback (NEURALSURGEON_DEBUG=1 shows it)
        if os.environ.get("NEURALSURGEON_DEBUG"):
            raise
        msg = f"{e.strerror}: {e.filename}" if isinstance(e, OSError) and e.strerror and e.filename else str(e)
        print(f"neuralsurgeon {a.cmd}: error: {msg}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
