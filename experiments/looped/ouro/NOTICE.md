# Ouro model code (vendored)

`configuration_ouro.py` and `modeling_ouro.py` are copied from
[ByteDance/Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B) at revision
`574fa66cb8bf5abdc979642d01cf2b79b16bfab1`, licensed under the Apache License, Version 2.0 (the repository's own
`LICENSE` is the same licence). The model weights are not in this repository; they are downloaded at the same
revision and checked by sha256 before loading (`__init__.py`).

| File | Upstream sha256 | Change |
|---|---|---|
| `configuration_ouro.py` | `950443e32929047aa08d02abad2e1888bc1914b3db988d3d675f70787f65dafb` | header comment only |
| `modeling_ouro.py` | `c5c68fbb368ce2909c257ae2afc50719be8c91539333d3295e19312c4316f413` | header comment; the `use_kernel_forward_from_hub("RMSNorm")` decorator and its import removed |

Why: loading the upstream files needs `trust_remote_code`, which runs whatever code the model repository holds at
load time. The files were read in full on 2026-12-31 before copying: they import only `torch` and `transformers`,
make no network or file calls, and use no `eval`/`exec`. The one removed decorator can swap the RMSNorm forward for
a kernel fetched from the Hugging Face Hub when the `kernels` package is installed (it is, here), so it was
removed. Download and vendoring were approved by the owner on 2026-12-31.

Not reformatted and excluded from ruff, so the files stay comparable with upstream.

## Environment

The code was written for transformers 4.55.0 (the version recorded in the model's `config.json`). The installed
transformers 5.27 no longer has the rotary-embedding entry it uses, so it is run, unchanged, in a separate
environment rather than patched further:

```bash
python -m venv --system-site-packages .venv-ouro
.venv-ouro/bin/pip install transformers==4.55.0
.venv-ouro/bin/pip install --no-deps kernels==0.9.0
```

`kernels==0.9.0` is pinned only because transformers 4.55 imports `kernels` when it is installed, and the system's
newer version needs a newer `huggingface_hub`. Nothing here asks for hub kernels.
`tests/test_ouro_vendored.py` builds a tiny random Ouro under 4.55 (7 tests pass there); under other versions its
three model tests are skipped with that reason and the two file checks still run. The real 1.4B model has not been
loaded yet: that waits for the C1 4B run to finish, which needs most of the memory.
