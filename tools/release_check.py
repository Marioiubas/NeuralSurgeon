"""Check that a release tag, neuralsurgeon.__version__ and CHANGELOG.md agree.

python tools/release_check.py v0.1.0 [--notes notes.md]

The tag must be ``v`` + ``__version__``, the version must not be a dev
version, and CHANGELOG.md must have a dated ``## <version> (YYYY-MM-DD)``
section. With --notes, that section is written out as the release notes.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def version() -> str:
    text = (ROOT / "neuralsurgeon" / "__init__.py").read_text()
    m = re.search(r'^__version__ = "([^"]+)"', text, re.M)
    if not m:
        raise SystemExit("no __version__ in neuralsurgeon/__init__.py")
    return m.group(1)


def changelog_section(ver: str) -> str | None:
    text = (ROOT / "CHANGELOG.md").read_text()
    m = re.search(rf"^## {re.escape(ver)} \(\d{{4}}-\d{{2}}-\d{{2}}\)\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    return m.group(1).strip() if m else None


def check(tag: str) -> tuple[list[str], str | None]:
    ver = version()
    errors = []
    if tag != f"v{ver}":
        errors.append(f"tag {tag} does not match __version__ {ver} (expected v{ver})")
    if "dev" in ver:
        errors.append(f"__version__ {ver} is a development version")
    notes = changelog_section(ver)
    if notes is None:
        errors.append(f"CHANGELOG.md has no dated section '## {ver} (YYYY-MM-DD)'")
    return errors, notes


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--notes", type=Path)
    a = p.parse_args(argv)
    errors, notes = check(a.tag)
    for e in errors:
        print(f"release check: {e}", file=sys.stderr)
    if errors:
        return 1
    if a.notes:
        repo = os.environ.get("GITHUB_REPOSITORY", "marioiubas/neuralsurgeon")
        a.notes.write_text(
            f"{notes}\n\nNeuralSurgeon has no license file yet; the owner has not chosen one.\n"
            f"Install: `pip install git+https://github.com/{repo}@{a.tag}` "
            "or the wheel attached below.\n"
        )
    print(f"release check: {a.tag} ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
