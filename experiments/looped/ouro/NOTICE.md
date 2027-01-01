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

The code runs under transformers **4.57.6**, the last 4.x release. Three versions were tried on 2026-12-31 with a
tiny random Ouro, before any part of L1 or L3 ran on the real model:

| transformers | Result |
|---|---|
| 5.27 (installed) | fails: the rotary-embedding table has no `"default"` entry any more |
| 4.55.0 (written in `config.json`) | fails: Ouro's `UniversalTransformerCache` assigns `key_cache`, a read-only property there |
| 4.54.1 (the model card's advice: below 4.56.0) | fails the same way |
| 4.57.6 | the tests pass |

The model card also credits a cache fix made "for transformers>=4.56.0". This revision includes that fix, so the
card's advice to stay below 4.56 is older than the code. The code runs unchanged in a separate environment rather
than being patched:

```bash
python -m venv --system-site-packages .venv-ouro
.venv-ouro/bin/pip install transformers==4.57.6 datasets==4.0.0
.venv-ouro/bin/pip install --no-deps kernels==0.9.0
```

`kernels==0.9.0` and `datasets==4.0.0` are pinned only because the system's newer versions need a newer
`huggingface_hub` than transformers 4.x allows. Transformers imports `kernels` when it is installed; nothing here
asks for hub kernels. `datasets` is used by the frozen editor to read wikitext.
`tests/test_ouro_vendored.py` and `tests/test_l1.py` build a tiny random Ouro under 4.57.6. Under other versions
their model tests are skipped and say why; the file checks still run.

## Known defect: padded batches with the cache, at 2 or more loops (found 2027-01-01)

Under transformers 4.57.6, `generate` on a left-padded batch with the cache is wrong from the second generated token
on, at 2 or more loops. It is right at 1 loop. One prompt at a time is right at every loop count, and so is a padded
batch without the cache. A probable cause, not shown, is that `UniversalTransformerCache` keeps an empty `layers`
list, so the library sizes the decoding mask from the query length alone. The code is left unchanged: generate one
prompt at a time, or without the cache. Reproduction: `experiments/looped/diagnostics/ouro_padded_generation_repro.py`.
This invalidated the L1 run (`experiments/looped/L1_RESULTS.md`). L3 does not generate and is not affected.
