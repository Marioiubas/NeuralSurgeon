import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_api_reference_is_current():
    r = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "gen_api.py"), "--check"],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert r.returncode == 0, r.stdout + r.stderr + "\nrun: python tools/gen_api.py"


def test_release_check():
    import importlib.util

    spec = importlib.util.spec_from_file_location("release_check", ROOT / "tools" / "release_check.py")
    rc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rc)
    ver = rc.version()
    import neuralsurgeon

    assert ver == neuralsurgeon.__version__
    errors, _ = rc.check("v9.9.9")
    assert any("does not match" in e for e in errors)
    if "dev" in ver:
        assert any("development version" in e for e in rc.check(f"v{ver}")[0])
    assert rc.channel("0.1.0rc1") == "testpypi" and rc.channel("0.1.0b2") == "testpypi"
    assert rc.channel("0.1.0") == "pypi" and rc.channel("1.2.3") == "pypi"
    assert "test.pypi.org" in rc.install_line("0.1.0rc1")
    assert rc.install_line("0.1.0") == "pip install neuralsurgeon==0.1.0"
    assert not any("LICENSE" in e for e in errors)
