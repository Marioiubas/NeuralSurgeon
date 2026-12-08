"""The README's detector table must list exactly the registered detectors."""

import re
from pathlib import Path

from neuralsurgeon import analysis

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"


def _finding_names() -> set[str]:
    """Names users see: registered detectors plus extra finding names they emit."""
    src = (ROOT / "neuralsurgeon" / "analysis.py").read_text()
    return set(analysis._REGISTRY) | set(re.findall(r'Finding\(\s*"([a-z_]+)"', src))


def test_detector_table_matches_registry():
    text = README.read_text()
    section = text.split("## What it detects", 1)[1].split("\n## ", 1)[0]
    listed = re.findall(r"^\| `([a-z_]+)` \|", section, flags=re.M)
    assert len(listed) == len(set(listed)), "duplicate rows in the README detector table"
    names = _finding_names()
    assert set(listed) == names, (
        f"README table vs detectors: missing {sorted(names - set(listed))}, extra {sorted(set(listed) - names)}"
    )


def test_status_line_detector_count():
    n = len(_finding_names())
    assert f"{n} detectors" in README.read_text(), f"README should say '{n} detectors'"


def test_readme_links_are_absolute():
    # README.md is also the PyPI project page, where relative links and images break.
    import re

    text = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    rel = [u for u in re.findall(r"\]\(([^)\s]+)\)", text) if not re.match(r"[a-z]+:|#", u)]
    assert not rel, f"use absolute GitHub URLs in README.md (it is the PyPI page too): {rel}"
