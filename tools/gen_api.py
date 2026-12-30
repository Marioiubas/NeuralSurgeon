"""Generate docs/API.md from the public API's signatures and docstrings.

python tools/gen_api.py          # rewrite docs/API.md
python tools/gen_api.py --check  # exit 1 if docs/API.md is out of date (CI, tests)
"""

from __future__ import annotations

import inspect
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import neuralsurgeon as ns  # noqa: E402
import neuralsurgeon.memory  # noqa: E402

OUT = ROOT / "docs" / "API.md"

# (heading, objects); classes list the public methods given
SECTIONS = [
    ("Recording", ["inspect", "Session", "log", "step", "current", "NonFiniteError", "StopTraining"]),
    ("Reading runs", ["open", "Run", "list_runs", "UnsupportedFormatError"]),
    ("Diagnosis", ["analyze", "detector", "Finding"]),
    ("Time travel", ["Replay", "VerifyResult", "BisectResult", "ReplayMismatchError"]),
    ("Experiments (experimental)", ["experiment", "ExperimentResult"]),
    ("Checkpoint diff", ["diff", "DiffReport"]),
    ("Memory (experimental)", ["memory.report", "memory.format_report", "memory.parse_bytes"]),
    (
        "Fine-tuning: base models and datasets (experimental)",
        [
            "tune.load_base",
            "tune.BaseModel",
            "tune.BaseModelInfo",
            "tune.tokenizer_hash",
            "tune.dataset",
            "tune.DatasetVersion",
            "tune.load_dataset_version",
            "tune.Registry",
        ],
    ),
    (
        "Fine-tuning: LoRA, adapters and lineage (experimental)",
        [
            "tune.lora",
            "tune.LoraConfig",
            "tune.TuneResult",
            "tune.format_result",
            "tune.adapters.register",
            "tune.adapters.get",
            "tune.adapters.list_adapters",
            "tune.adapters.load",
            "tune.adapters.export",
            "tune.lineage",
            "tune.format_lineage",
        ],
    ),
    (
        "Fine-tuning: memory check (experimental)",
        [
            "tune.estimate_training",
            "tune.MemoryEstimate",
            "tune.InsufficientMemoryError",
            "tune.system_memory",
            "tune.memcheck.device_memory",
            "tune.memcheck.check_load",
            "tune.memcheck.Watchdog",
        ],
    ),
]


def _resolve(path: str):
    obj = ns
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def _doc(obj) -> str:
    return inspect.cleandoc(obj.__doc__) if obj.__doc__ else ""


def _sig(obj) -> str:
    try:
        s = str(inspect.signature(obj))
    except (TypeError, ValueError):
        return "()"
    # Function defaults print as `<function f at 0x...>`; keep just the name so
    # the output is stable between runs.
    return re.sub(r"<function (\S+) at 0x[0-9a-f]+>", r"\1", s)


def _methods(cls) -> list[tuple[str, object]]:
    out = []
    for name, member in cls.__dict__.items():
        if name.startswith("_") or not callable(getattr(cls, name, None)):
            continue
        if isinstance(member, (staticmethod, classmethod)):
            member = member.__func__
        if inspect.isfunction(member) and member.__doc__:
            out.append((name, member))
    props = [(n, m) for n, m in cls.__dict__.items() if isinstance(m, property) and not n.startswith("_") and m.__doc__]
    return out + props


def render() -> str:
    lines = [
        "# API reference",
        "",
        "Generated from the code by `tools/gen_api.py`; edit the docstrings, not this file.",
        "A test fails when this file is out of date.",
        "",
        "[STABILITY.md](STABILITY.md) says what is stable and how something stable may go away.",
        "Sections marked *experimental* work and are tested, but may change in any release.",
        "Live surgery (`neuralsurgeon.surgery`) and DDP recording (`neuralsurgeon.distributed`) are experimental too.",
        "",
    ]
    for heading, names in SECTIONS:
        lines += [f"## {heading}", ""]
        for path in names:
            obj = _resolve(path)
            label = f"ns.{path}"
            if inspect.isclass(obj):
                lines += [f"### `class {label}`", ""]
                if hasattr(obj, "__dataclass_fields__"):
                    fields = ", ".join(obj.__dataclass_fields__)
                    lines += [f"Fields: `{fields}`", ""]
                elif obj.__init__ is not object.__init__ and not issubclass(obj, BaseException):
                    lines += ["```python", f"{label}{_sig(obj)}", "```", ""]
                if _doc(obj):
                    lines += [_doc(obj), ""]
                for mname, m in _methods(obj):
                    if isinstance(m, property):
                        lines += [f"#### `.{mname}` (property)", "", _doc(m), ""]
                    else:
                        sig = _sig(m).replace("(self, ", "(").replace("(self)", "()")
                        lines += [f"#### `.{mname}{sig}`", "", _doc(m), ""]
            else:
                lines += [f"### `{label}`", "", "```python", f"{label}{_sig(obj)}", "```", ""]
                if _doc(obj):
                    lines += [_doc(obj), ""]
    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    text = render()
    if "--check" in sys.argv:
        if not OUT.exists() or OUT.read_text() != text:
            print("docs/API.md is out of date: run python tools/gen_api.py", file=sys.stderr)
            return 1
        return 0
    OUT.write_text(text)
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
