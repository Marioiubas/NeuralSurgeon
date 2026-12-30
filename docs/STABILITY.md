# What stays the same

What you can build on, from version 0.1.0. Until then nothing is published, and this page says what the
release will promise; the tests already hold the code to it.

## The Python API

| Status | What | Promise |
|---|---|---|
| **stable** | The names under `stable` in [public_api.json](public_api.json): recording (`inspect`, `Session`, `log`, `log_labels`, `step`, `current`), reading (`open`, `Run`, `list_runs`), diagnosis (`analyze`, `detector`, `Finding`), `diff`, `Replay` with its results, and the exceptions. Their public methods, parameters and defaults. The fields of what they return (`TensorInfo`, `ParamDiff`, `LayerDiff`). The names that findings carry in `detector`. | Not broken without the notice below. |
| **stable**, tested apart | `NeuralSurgeonCallback` in `neuralsurgeon.integrations.lightning` and `.huggingface`: `all_ranks`, and the keyword arguments of `inspect`. They need extra packages, so the contract file does not list them. | The same. |
| **experimental** | `experiment`, `surgery`, `tune`, and the modules `memory`, `distributed`, `mcp`, `personalize`. | They work and are tested, and may change in any release. The changelog says so. |
| **internal** | Everything else: names with an underscore, and names you reach only through a module (`neuralsurgeon.store.RunWriter`). | None. |

The command line (`neuralsurgeon …`) and the web server's routes are not covered yet.

**A break** is: a name, method, property or field is gone; a parameter is gone, renamed or moved, needs a
value it did not need, or has another default; an exception no longer derives from what it did; a detector
has another name. Fixing a wrong result is not a break, and neither is anything new: a parameter with a
default, a field at the end, a method, a detector. So do not rely on `Finding` lists staying as short as
they are, and pass everything after the first two or three arguments by name.

**How something stable goes away:**

1. A release keeps it working and lets it raise a `DeprecationWarning` that names the replacement and the
   version that will remove it. The changelog has it under "Deprecated".
2. The next minor version (0.x → 0.x+1) at the earliest removes it. From 1.0 on, only a major version does.
3. Only a security problem may skip step 1. The changelog then says what to do instead.

**How it is held:** `tools/api_contract.py --check` compares the code with `public_api.json`, and
`tests/test_api_contract.py` runs it. An addition has to be recorded (`--update`). A break is refused; it
takes `--update --accept-break`, which shows in the diff of the contract file, where a reviewer sees it.

## The run format

[FORMAT.md](FORMAT.md) describes it, and [run_format_v1.json](run_format_v1.json) has the same as data, for
programs that read runs without this package.

- A version of NeuralSurgeon opens the runs of **every** earlier version, without an end date, and refuses
  one in a newer format with `UnsupportedFormatError`.
- What `run_format_v1.json` lists is not removed, renamed or given another type or meaning in format 1.
  Doing so makes format 2, with a contract file of its own, and format 1 stays readable.
- Files, columns, keys and event kinds may be added without a new format. A reader has to ignore what it
  does not know. So the reverse holds too: an older version opens a run of the same format from a newer one.
- `meta.json`, `tensors.json`, `events.jsonl` and `findings.json` are strict JSON. A number that is NaN or
  infinite is `null` there; in the Parquet files it is what it was.

**How it is held:** `tests/fixtures/golden/` has a small run for each version that changed what is written,
recorded by that version and never made again. Every test run opens, analyzes and resumes from each, and
compares every reading with what that version read.

Snapshots and black boxes (`*.pt`) are PyTorch files. The golden runs show that they still load, but
whether PyTorch 5 will read them is PyTorch's promise. For weights you want to keep for years, export them
to safetensors.

What is not promised: that two versions find the same in a run. Detectors get better, and a run that was
fine may get a warning. Pin the version where a pipeline must not change.
