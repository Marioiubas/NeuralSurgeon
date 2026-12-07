# Releasing

Releases are GitHub Releases with a wheel and sdist attached. Nothing is published to PyPI; that needs a decision from the owner, and a license.

Between releases, `__version__` (neuralsurgeon/__init__.py, the only place the Python version is set) is the next version with `.dev0`, and ui/package.json carries the same version in npm form (`0.1.0-dev.0`).

## Checklist for 0.1.0

1. `main` is green in CI (lint, types, tests on 3.10–3.13, the oldest-versions job, UI bundle, package smoke test).
2. `neuralsurgeon zoo` passes every case under strict scoring, on `main` and from the installed wheel (`release.yml` runs it).
3. CHANGELOG.md: fold "Unreleased" and "0.1.0 (development, not published)" into one section headed `## 0.1.0 (YYYY-MM-DD)`, dated the day of the tag.
4. docs/API.md is fresh (`python tools/gen_api.py --check`), and docs/BENCHMARKS.md matches the newest files in benchmarks/results/.
5. Every number in the README and docs traces to a committed result JSON; GPU overhead is stated as "not measured" unless a GPU result is committed.
6. SECURITY.md lists the supported versions (latest 0.x only).
7. `.github/ISSUE_TEMPLATE/config.yml` disables blank issues and links to private advisories.
8. The README install instructions say `pip install git+https://github.com/marioiubas/neuralsurgeon@v0.1.0`, or the wheel from the GitHub Release.
9. There is no LICENSE file until the owner picks one; the release notes say so (`tools/release_check.py` adds the line).
10. Add the golden-run fixture (a small recorded run under tests/fixtures/, which every later version must open and analyze) in the release commit.

## Cutting the release

```bash
# on an up-to-date main, after the checklist
sed -i 's/__version__ = ".*"/__version__ = "0.1.0"/' neuralsurgeon/__init__.py
# set ui/package.json and ui/package-lock.json to "0.1.0"
python tools/release_check.py v0.1.0
git commit -am "Release 0.1.0"
git tag v0.1.0
git push origin main v0.1.0
```

The tag starts `.github/workflows/release.yml`. It checks that the tag, `__version__` and the CHANGELOG section agree, builds the wheel and sdist, runs the zoo from the installed wheel, and creates the GitHub Release with the CHANGELOG section as notes. A tag with `a`, `b`, `rc` or `dev` in it makes a pre-release.

Afterwards, set `__version__` to the next `.dev0` version and add an empty "Unreleased" section to CHANGELOG.md.
