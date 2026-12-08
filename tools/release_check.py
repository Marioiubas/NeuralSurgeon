"""Check that a release tag, neuralsurgeon.__version__ and CHANGELOG.md agree.

python tools/release_check.py v0.1.0 [--notes notes.md]

The tag must be ``v`` + ``__version__``, the version must not be a dev
version, CHANGELOG.md must have a dated ``## <version> (YYYY-MM-DD)``
section, and LICENSE must exist. With --notes, that section is written out
as the release notes. A pre-release (a, b or rc in the version) goes to
TestPyPI, a final release to PyPI; ``channel()`` says which.
"""

from __future__ import annotations

import argparse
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
    if not (ROOT / "LICENSE").is_file():
        errors.append("LICENSE is missing")
    notes = changelog_section(ver)
    if notes is None:
        errors.append(f"CHANGELOG.md has no dated section '## {ver} (YYYY-MM-DD)'")
    return errors, notes


def channel(ver: str) -> str:
    """Where a version is published: "testpypi" for pre-releases, else "pypi"."""
    return "testpypi" if re.search(r"(a|b|rc)\d+$", ver) else "pypi"


def install_line(ver: str) -> str:
    if channel(ver) == "testpypi":
        return (
            "pip install --index-url https://test.pypi.org/simple/ "
            f"--extra-index-url https://pypi.org/simple/ neuralsurgeon=={ver}"
        )
    return f"pip install neuralsurgeon=={ver}"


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
        ver = version()
        where = "TestPyPI (pre-release)" if channel(ver) == "testpypi" else "PyPI"
        a.notes.write_text(
            f"{notes}\n\nInstall from {where}:\n\n```\n{install_line(ver)}\n```\n\n"
            "or use the wheel attached below. Licensed under Apache-2.0.\n"
        )
    print(f"release check: {a.tag} ok ({channel(version())})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
