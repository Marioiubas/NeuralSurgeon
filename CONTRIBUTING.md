# Contributing

Thanks for helping. Bug reports with a small script that reproduces them are the most useful contribution of all.

## Set up

```bash
pip install -e ".[dev]"
pre-commit install          # optional: runs ruff on every commit
```

The UI is a separate Vite project in `ui/`. You only need Node if you change it:

```bash
cd ui && npm install && npm run dev      # proxies /api to `neuralsurgeon open --no-browser`
cd ui && npm run build                   # rebuilds neuralsurgeon/ui_dist; commit the result
```

## Before you open a pull request

CI runs these; running them first saves a round trip:

```bash
ruff check neuralsurgeon tests benchmarks examples
ruff format --check neuralsurgeon tests benchmarks examples
mypy
coverage run -m pytest -q && coverage combine -q && coverage report   # 85% floor
neuralsurgeon zoo                                                     # every case must pass
```

## What a change needs

- **A test.** Bugs get a test that fails before the fix. Tests run on CPU in about a minute; keep them that way.
- **A new detector** needs a zoo case that triggers it (`neuralsurgeon/zoo/`). Also run the healthy controls: a detector that fires on a healthy run is a bug, not a feature.
- **Performance claims** need numbers from `benchmarks/overhead.py` or a paired A/B like `benchmarks/ab_raw.py`, with the hardware stated. We don't publish numbers we haven't measured.
- **User-visible changes** get a line in `CHANGELOG.md` under "Unreleased".
- **Compatibility:** the oldest supported versions (torch 2.1, NumPy 1.24, pyarrow 14) run in CI. Private torch APIs must degrade gracefully when missing.

## Reporting security issues

See [SECURITY.md](SECURITY.md). Please don't open a public issue for a vulnerability.
