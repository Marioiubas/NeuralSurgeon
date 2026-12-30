# Releasing

A release is a version tag. `.github/workflows/release.yml` then builds the
wheel and sdist, uploads them, and creates a GitHub Release with the same
files attached:

| Tag | Example | Uploaded to | GitHub Release |
|---|---|---|---|
| pre-release (`a`, `b` or `rc` + number) | `v0.1.0rc1` | TestPyPI | marked pre-release |
| final | `v0.1.0` | PyPI | normal |

Uploads use [trusted publishing](https://docs.pypi.org/trusted-publishers/):
PyPI accepts a short-lived token that GitHub issues to this workflow, so no
API token is stored anywhere. The GitHub Release is created only after the
upload succeeds.

Between releases, `__version__` (neuralsurgeon/__init__.py, the only place
the Python version is set) is the next version with `.dev0`, and
ui/package.json carries the same version in npm form (`0.1.0-dev.0`).

## One-time setup (owner, on the PyPI websites)

Both sites need an account with two-factor authentication. On each, open
"Your account → Publishing → Add a new pending publisher → GitHub" and enter:

| Field | test.pypi.org | pypi.org |
|---|---|---|
| PyPI project name | `neuralsurgeon` | `neuralsurgeon` |
| Owner | `Marioiubas` | `Marioiubas` |
| Repository name | `NeuralSurgeon` | `NeuralSurgeon` |
| Workflow name | `release.yml` | `release.yml` |
| Environment name | `testpypi` | `pypi` |

A pending publisher reserves the name for this repository until the first
upload creates the project. GitHub creates the `testpypi` and `pypi`
environments the first time the workflow runs. Optional: in the repository's
Settings → Environments → `pypi`, add yourself as a required reviewer, so a
final release waits for your click before it uploads.

## Checklist before tagging

1. `main` is green in CI (lint, types, tests on 3.10–3.13, the oldest-versions job, UI bundle, package smoke test).
2. `neuralsurgeon zoo` passes every case under strict scoring, on `main` and from the installed wheel (`release.yml` runs it).
3. CHANGELOG.md: rename "Unreleased" (and fold in "0.1.0 (development, not published)") to `## <version> (YYYY-MM-DD)`, dated the day of the tag.
4. docs/API.md is fresh (`python tools/gen_api.py --check`), and docs/BENCHMARKS.md matches the newest files in benchmarks/results/.
5. Every number in the README and docs traces to a committed result JSON; GPU overhead is stated as "not measured" unless a GPU result is committed.
6. SECURITY.md lists the supported versions (latest 0.x only).
7. README links are absolute URLs (the README is the PyPI page; `tests/test_readme.py` checks it).
8. For a final release: the README install instructions say `pip install neuralsurgeon`.
9. `python tools/api_contract.py --check` passes, and every deprecation and removal follows docs/STABILITY.md.
10. If this version writes runs differently from the last golden run (and for 0.1.0 in any case): set the version, then `python tools/golden_run.py <version>` adds one under tests/fixtures/golden/, in the release commit. Earlier ones stay as they are.

`tools/release_check.py` enforces the tag, version, dated CHANGELOG section and LICENSE.

## Cutting a release

```bash
# on an up-to-date main, after the checklist; VER is e.g. 0.1.0rc1 or 0.1.0
sed -i "s/__version__ = \".*\"/__version__ = \"$VER\"/" neuralsurgeon/__init__.py
# set ui/package.json and ui/package-lock.json to the npm form (0.1.0-rc.1 / 0.1.0)
python tools/release_check.py "v$VER"
git commit -am "Release $VER"
git tag "v$VER"
git push origin main "v$VER"
```

After a release candidate, check the TestPyPI install in a fresh environment:

```bash
pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ "neuralsurgeon==$VER"
neuralsurgeon zoo
```

Afterwards, set `__version__` to the next `.dev0` version and add an empty "Unreleased" section to CHANGELOG.md.

If the upload fails (for example, the pending publisher was not set up yet),
fix the cause and re-run the failed jobs of the workflow run; uploads skip
files that are already there.
