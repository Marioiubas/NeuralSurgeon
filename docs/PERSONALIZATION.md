# Personalization engine: plan

Status: plan, written 2026-12-08. T1 (model import), T4 (dataset versioning), T2 (LoRA), T5 (adapter registry and lineage) and the pre-flight memory check have landed; everything else is planned.

**Objective (from the owner):** make training, understanding and personalizing AI models accessible to businesses without dedicated ML research teams.

**Direction:** NeuralSurgeon becomes a complete model personalization engine: import a model, fine-tune it on your data, version the result and evaluate it. The debugger stays the technical differentiator. Every fine-tuning job is recorded and diagnosed automatically, so a business user gets "your adapter is overfitting from step 340; lower the learning rate" instead of a loss curve to interpret.

This reverses one non-goal in [ROADMAP.md §1](ROADMAP.md) ("no new integration surfaces this cycle"). The debugger work in that document stays valid; this plan adds a second track next to it.

---

## 1. Principles

1. **The core stays light.** `pip install neuralsurgeon` still needs only torch and numpy. Fine-tuning lives in a new `neuralsurgeon.tune` subpackage behind an extra, `pip install "neuralsurgeon[finetune]"` (transformers, accelerate, peft, datasets, safetensors). QLoRA adds `bitsandbytes` and needs CUDA.
2. **Instrumented by default.** `tune` jobs run inside `ns.inspect()` with the `light` profile. Labels and GradScaler state are already captured (L2). Findings appear in the job result and block promotion of an adapter when they are errors.
3. **Everything has an ID and a parent.** Base model, dataset version, config, run, checkpoint and adapter are content-addressed records, so lineage is a graph query, not a convention.
4. **Integrations are thin adapters over files and a CLI.** CodeProof and ComputeMesh are both CLI-first Rust tools with no Python SDK, so NeuralSurgeon shells out to them. Nothing in the core imports them.
5. **No claims without measurement.** GPU support counts as validated only when a run on that hardware is committed with provenance, as for L3.

---

## 2. The feature table against what exists today

"Exists" means it is in the package now. Several pieces are experimental per ROADMAP §1.

| Priority | Feature | Today | Plan item |
|---|---|---|---|
| P0 | Model import (HF-compatible) | The HF Trainer callback records HF training (`integrations/huggingface.py`), but there is no import step. | **T1** |
| P0 | Fine-tuning (LoRA, QLoRA) | None. | **T2** (LoRA), **T3** (QLoRA, CUDA only) |
| P0 | Dataset versioning | None. Data Lens records batches but not dataset identity. | **T4** |
| P0 | Training API for IntelligenceOS | None. The local HTTP server (`server.py`) is read-only. | **T8**, blocked on an interface decision (§5, question 1) |
| P0 | Adapter management (save, load, version, export) | None. | **T5** |
| P0 | Checkpoint lineage | Snapshots exist for replay (`timetravel.py`) but have no parent links. | **T4** + **T5** (one lineage store) |
| P0 | GPU validation (CUDA, Apple Silicon) | The CPU is measured. CUDA is pending L3 (GTX 1080 run). MPS is untested. | **T6** |
| P0 | Instrumentation overhead and memory | The CPU is measured (`docs/BENCHMARKS.md`). The update-clone memory is documented (X7). | **T7**, after L3 numbers |
| P0 | Evaluation into CodeProof | No fit today (§4.1). | **T9**, scope needs the owner's confirmation |
| P0 | ComputeMesh execution | None. A CLI path exists on their side (§4.2). | **T10** |
| P1 | Transformer diagnostics (attention, residual, norm) | Residual and norm statistics are recorded per module. Attention probabilities are a non-goal: fused SDPA does not expose them. | Detectors on residual-stream growth and pre-norm scale; attention stays out. |
| P1 | Adaptive instrumentation | Fixed profiles (`light`, `standard`, `full`). | Escalate from `light` to `full` for N steps when a detector fires. |
| P1 | Replay integrity | Replay and bisect exist, with a determinism precheck (X5). | Hash the replayed batch and state, and refuse to bisect on a mismatch. |
| P1 | Hyperparameter search | `experiment()` runs A/B arms (experimental). | A sweep built on `experiment()`, run locally or as a ComputeMesh range job. |
| P1 | Data attribution | Data Lens ranks batches by loss and gradient norm. | Per-example loss tracking on `tune` datasets; TracIn-style scores later. |
| P1 | Overfitting detection | No train/validation detector. | **T2** records eval loss, plus a new `overfitting` detector with a zoo case. |
| P1 | Model comparison | `diff()` compares weights, CKA and outputs. | Adapter-aware diff (compare two adapters on one base). |
| P1 | Memory forecasting | `memory.report()` (experimental). | Pre-flight "will this LoRA config fit in X GB" before a `tune` job starts. |
| P2 | Adapter composition, steering, weight editing, merging, distillation, quantization, continual learning, automated experiments, FSDP/DeepSpeed/multi-node | Surgery covers some weight edits (experimental). DDP is recorded. | After the P0 track. Merging and quantized export come first because they serve T5. |
| P3 | Automated model optimization | None. | Not planned yet. |

---

## 3. P0 track

| # | Item | Effort | Done when |
|---|---|---|---|
| ~~T1~~ (done) | `ns.tune.load_base(model_id_or_path)` | S | Loads a causal-LM or sequence-classification model and its tokenizer from the HF hub or a local directory. It records the resolved revision hash, dtype and parameter count as a `BaseModel` record. A tiny random-init model fixture runs in CI with no download. |
| ~~T2~~ (done) | `ns.tune.lora(base, dataset, config)` | M | Wraps peft LoRA, with a plain PyTorch loop (no HF Trainer, so the debugger sees every step and replay works). It runs inside `ns.inspect()`, records train and eval loss, and returns a `TuneResult` with the adapter, findings and run path. There are zoo-style cases: a healthy LoRA control, LR far too high, labels unshifted, padding unmasked, and overfitting on a tiny dataset. |
| T3 | QLoRA | S code, GPU to validate | `config.quantize="4bit"` uses bitsandbytes. It is CUDA only and raises a clear error elsewhere. It is marked unvalidated until a committed GPU run exists. |
| ~~T4~~ (done) | Dataset versioning | M | `ns.tune.dataset(path_or_hf_id, split=…)` produces a `DatasetVersion` holding a content hash (rows hashed in order, streamed), row count, schema, tokenizer hash and a preview. The same data gives the same ID, and one changed row gives a new ID. Local JSONL, CSV and HF `datasets` are supported. |
| ~~T5~~ (done) | Adapter registry and lineage | M | A local store (`~/.neuralsurgeon/registry/` or `--root`) of `Adapter` records: base ID, dataset version ID, config, run path, findings summary, parent adapter and safetensors file hash. `ns.tune.adapters.list/load/export`. Export to a peft directory, or a merged full model in safetensors. `neuralsurgeon lineage <adapter>` prints the graph. As built: the CLI is `neuralsurgeon tune lineage`, adapter files are copied into the registry, and `lora(resume_from=…)` records parents. |
| T6 | GPU validation | S code + hardware | A `gpu_suite.py` mode that also runs a short T2 job. CUDA results come from the GTX 1080 (note that Pascal has no bf16 and only 8 GB, so the test model is small). Apple Silicon needs an owner-provided Mac run on MPS. |
| T7 | Overhead and memory under `tune` | S | The overhead of the `light` profile on a LoRA job is measured on CPU and on the L3 GPU and committed. Frozen base weights skip update tracking, since only adapter params change. |
| T8 | Training API | M, blocked | A job API (submit, status, cancel, result, findings, adapters) as both a Python API and HTTP endpoints on the existing server, behind an explicit `--allow-train` flag and a token, because it runs code. Shape to be agreed with IntelligenceOS (§5). |
| T9 | CodeProof evaluation hook | S to M, scope to confirm | See §4.1. |
| T10 | ComputeMesh backend | M | `ns.tune.submit(..., backend="computemesh")` writes a job bundle (`config.yaml`, data, a `requirements.txt` pin), calls `cmesh submit … --collect 'out/**'`, parses the job ID, then on `wait` runs `cmesh fetch` and imports the run and adapter into the local registry. A fake `cmesh` script in tests covers the protocol. |

T2 as built: unshifted labels and unmasked padding cannot come out of `lora`'s own formatter (it masks prompts and padding itself, and `unshifted_labels` is skipped because HF models shift internally), so they stay covered by the general zoo. A far-too-high learning rate is a test (`tests/test_tune_lora.py`): with clipping and Adam it does not blow up but knocks the model back to `loss_at_chance`. Overfitting is the new `overfitting` detector, with a zoo case and a control. Prompts longer than `max_length` are caught before training.

**Order:** T1 → T4 → T2 → T5 (a usable local loop), then T7 and T6, then T10, then T8 and T9 once the interface questions are answered. T3 can land in parallel but stays unvalidated until GPU results arrive.

---

## 4. Integration findings

### 4.1 CodeProof

CodeProof (v0.7.2, Rust) verifies **a source repository's claims against its tests**. Its static rules catch stubs, skipped tests and tautological asserts. It runs the repo's test command and can also run mutation testing. Its output is a `VerificationReport` JSON with `verdict` (pass, fail or inconclusive), a heuristic `trust_score`, findings and per-requirement evidence. Interfaces: the CLI (`codeproof verify|scan|compare`), an MCP server and a GitHub Action. There is no HTTP API and no Python binding.

It has **no input for model metrics, eval scores or "candidates"**, and nothing in it concerns ML. "Send candidate-model results to CodeProof" therefore has two possible meanings:

- **(a) Code-generation models.** The candidate model writes code for a fixed task set into a project directory with a `codeproof.toml`. NeuralSurgeon runs `codeproof verify <dir> --format json --exec-mode isolated` and records `verdict`, `trust_score` and per-requirement status as eval metrics on the adapter. `codeproof compare` compares two candidates. This works today with no change on CodeProof's side. It measures whether the generated code has honest, passing tests, not general model quality.
- **(b) A general evaluation verdict.** CodeProof gains a new input type, such as an eval-results schema with thresholds, to sign off on any candidate model. This is new work in CodeProof.

The plan assumes (a) unless the owner says otherwise.

### 4.2 ComputeMesh

ComputeMesh (v1.2.0, Rust) has one coordinator and many workers. A job is a shell-command template run over an index range, with GPU reservation (`--gpus`, `--vram`, `--require cuda|metal`). Workers detect NVIDIA through `nvidia-smi` and Apple Silicon as `metal`. Inputs are uploaded content-addressed. Outputs are collected by glob, only on success. Clients use the `cmesh` CLI or a TLS-pinned framed-JSON protocol. There is no HTTP API and no Python SDK (the SDK is on its roadmap).

Gaps that shape T10:

1. **No environment management.** Workers must already have Python, torch and peft, or each task pip-installs into a throwaway workspace. The plan is to document a worker setup and pass a persistent venv path with `--env`.
2. **No live logs.** Only an 8 KiB output tail after the task ends. Live debugging needs a side channel: the job posts its run directory incrementally to a NeuralSurgeon endpoint, or the run is imported when the job ends. Start with import at the end.
3. **Outputs only on success.** A failed run's recording is exactly what the debugger needs. The job writes its run to `out/`, and the wrapper script always exits 0 after copying, recording the real exit code in a file.
4. **The admin token is remote code execution on every worker.** NeuralSurgeon reads it from the environment only, never stores it, and never logs it.
5. **Hyperparameter search** maps naturally onto `-r 0:N-1` range jobs.

### 4.3 Update, 2026-12-17 (Campaign III)

Sections 4.1 and 4.2 describe CodeProof 0.7.2 and ComputeMesh 1.2.0 as they were on 2026-12-08. They are kept as written. For CodeProof, the "no input for model metrics" finding is **superseded**. Both checks below were made against the source at the pinned commits, using locally built binaries.

- **CodeProof 0.32.0** (commit `b704fd1`) has model evaluation commands:
  - `codeproof eval model` scores a JSONL of model outputs against references.
  - `codeproof eval compare` compares two candidates.
  - `codeproof eval judge` measures agreement between raters.
  - `seal` and `gate` turn evaluation reports into a decision. The policy is TOML `[[rules]]`, and `on_inconclusive = "block"` blocks on an inconclusive result.
  - `check-decision` re-verifies a sealed decision.

  This is option (b) from §4.1. `neuralsurgeon/personalize/codeproof.py` wraps it: `eval_model`, `eval_compare`, `eval_judge`, `seal`, `gate`, `check_decision` and a `forma_policy` template. A gate decision is bound to the candidate by the `subjects[].digest` field. The registry's `promote` refuses a decision when that digest is not the candidate manifest's digest, when the outcome is not `accept`, or when there is no approval record. The approval must name both the manifest digest and `decision_digest`, and its approver must be someone other than the producer.
- **ComputeMesh 1.2.1** (commit `4108eea`). `neuralsurgeon/personalize/computemesh.py` builds `cmesh submit` argument lists with:
  - `--range`, `--input` and `--collect`;
  - a deterministic `--request-id`, so that a resubmission is idempotent.

  The admin token is read only from `CMESH_ADMIN_TOKEN` in the caller's environment. The adapter refuses a job whose environment carries any token or secret key. `--mem` is bookkeeping in ComputeMesh, not a limit: NeuralSurgeon's own memory check still runs inside the job. Gaps 1–3 from §4.2 are unchanged.

**What Campaign III means for Forma (measured; details and caveats in the results file):**

| Need | Use | Do not use | Evidence |
|---|---|---|---|
| Business facts that change (hours, CEO, products) | **retrieval** (BM25 top 3 in the prompt): 0.88 paraphrase and held-out on 0.5B, 0.92 on 1.5B; updates are a store edit | weight edits (ROME, MEMIT), LoRA on facts | sequential ROME and batch MEMIT fall to about 0.3 efficacy at 25 facts; LoRA held-out is 0.24 and halves world-fact accuracy |
| Tone and length of replies | **optimized prompting**: 0.80 accepted on 1.5B, 0.43 on 0.5B | activation steering | every steering variant is below prompting or below the faithfulness floor on both models |
| Structured extraction against a catalog | **LoRA + retrieval** (1.00 on 60 held-out e-mails) | LoRA without retrieval (0.00) | the only task where fine-tuning helped, and only with retrieval |
| Isolation between businesses | separate retrieval stores per business | any shared weight edit or gated memory | gated memory loaded with one business changed 71% of another business's answers |

- The model size mattered more than any intervention: 0.5B → 1.5B moved prompting from
  0.43 to 0.80.
- The pre-load memory check was inactive offline until this campaign. It is fixed now:
  it falls back to the local cache.
- The CodeProof decision check misread intact BLOCK records. Also fixed.

Status: the CodeProof round trip (eval, seal, gate, check-decision) is **executed** in `tests/test_personalize.py`. Planner and registry are **experimental**. No ComputeMesh job was run in Campaign III, because there is no coordinator in this environment: the adapter is **implemented**, not executed. Nothing here is production-ready. Results and the planner's evidence are in `docs/research/CAMPAIGN_III_RESULTS.md`.

---

## 5. Owner decisions (2026-12-08)

1. **IntelligenceOS:** wait until it is built. T8 is deferred; the job API will be shaped to it then.
2. **CodeProof:** hybrid. Start with (a), code-generation candidates through `codeproof verify`, which works today. Then define (b), a general eval-results input, together with CodeProof.
3. **Target models:** variable. No size is assumed. Every `tune` job gets a pre-flight memory forecast against the machine it will run on, and QLoRA stays an option rather than a requirement. As built: `ns.tune.memcheck` checks weights before loading and each LoRA job before its first step, and a RAM watchdog stops CPU/Apple Silicon training before the machine swaps. The estimate is calibrated on CPU and on the owner's M4 Mac (2026-12-13, docs/BENCHMARKS.md); the GTX 1080 is still to check.
4. **Hardware for validation:** the owner's Mac (Apple Silicon), and a PC with 32 GB DDR4 and a GTX 1080 (8 GB, Pascal: no bf16). Runs on the owner's machines must not exhaust RAM: GPU suites cap model size from available memory, check free RAM before starting, and stop early rather than swap.
5. **Release order:** v0.1.0rc1 ships as the debugger alone; `tune` goes into 0.2.
