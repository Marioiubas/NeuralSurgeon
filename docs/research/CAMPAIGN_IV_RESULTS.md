# Campaign IV results (running record)

This record is updated as workstreams run. Every entry gives a status label, as defined in
`NEURALSURGEON_MASTER_ROADMAP.md`. **Nothing here is independently accepted.**

Last update: 2026-12-21 (WS2 executed).

## Executed

| Item | What ran | Outcome | Raw output |
|---|---|---|---|
| Phase 0 reproduction | `experiments/campaign4/phase0/repro_findings_6f4e202.py` against the code at `6f4e202` | All five findings NS-01…NS-05 reproduced on the old code (see the table below). | `benchmarks/open_models/campaign4/phase0/repro_6f4e202.json` |
| Phase 0/1 regression suite | `pytest` on the full repository with `CODEPROOF_BIN` set to a local CodeProof 0.34.0 build | 276 passed, 4 skipped (lightning and MPS, environment-only). This is an implementer self-test, not independent evidence. | CI log on push |
| Data audit of Campaign III extraction | Re-reading `experiments/personalization/campaign3/data.py` splits | 24-SKU catalog; training uses all 24; the test split uses 22, all of them in training; 0 test e-mails byte-identical to training. **The Campaign III 60/60 extraction result does not separate skill from catalog memorization.** | This file; `CAMPAIGN_IV_PROTOCOL.md` §3.1 |

### Phase 0 reproduction detail

On the old code, every finding reproduced:

| Finding | Old behaviour observed |
|---|---|
| NS-01 | The winning manifest's artifacts were `["catalog"]`, the same as the LoRA-only candidate. |
| NS-02 | An unsigned dict supplied by the caller was promoted, with approver `"anyone at all"`. |
| NS-03 | A candidate with a 0.5 rate was recommended against a 0.9 minimum. A hybrid containing personal data was recommended. |
| NS-04 | The request id was unchanged after changes to data, timeout, memory, environment and attempts. |
| NS-05 | Storage was ignored. NaN and negative costs were accepted, and the total cost was `nan`. |

## WS2 — business skill transfer (executed, Qwen2.5-0.5B, CPU)

| | |
|---|---|
| Status | **Executed.** Pre-registered in amendment A1 (`dab95d6`). Code was frozen before any model output (`913ebbc`), and the analysis script was committed before any model output (`b540617`). |
| Raw outputs | `benchmarks/open_models/campaign4/ws2/raw/`: per arm, every raw generation, post-processed output and correctness flag, the candidate identity, and costs |
| Analysis | `benchmarks/open_models/campaign4/ws2/analysis.json` |
| CodeProof evidence | `benchmarks/open_models/campaign4/ws2/evidence/`: 30 `eval model --scorer json` reports |
| Execution | Local CPU (4 threads), not ComputeMesh. 1.5B not run. |

**CodeProof cross-check.** For all 10 arms and all 3 splits, the CodeProof `json_match`
score equals the Python score. Each report's subject digest is the arm's identity-manifest
digest. These reports are **not** signed or gated: no promotion was attempted, and none is
possible from this run.

**Data audit.** The disjointness checks pass:
- the unseen-SKU split covers 24 SKUs, none of them in training;
- business C's catalog shares nothing with training;
- test templates and names don't occur in training.

### Primary metric: all-fields exact match

Wilson 95% intervals are for n = 60. Untrained arms use greedy decoding and ran once.

| Arm | (a) seen SKUs | **(b) unseen SKUs (primary)** | (c) unseen business |
|---|---|---|---|
| deterministic parser | 46/60 | 35/60 (0.58, [0.46, 0.70]) | 41/60 |
| prompt, full catalog, 2-shot | 10/60 | 7/60 (0.12, [0.06, 0.22]) | 5/60 |
| retrieval (top-3 BM25), zero-shot | 51/60 | 42/60 (0.70, [0.57, 0.80]) | 30/60 |
| LoRA, seed 0 / 1 / 2 | 0 / 0 / 0 | 0 / 0 / 0 (0.00, [0.00, 0.06]) | 0 / 0 / 0 |
| LoRA + retrieval, seed 0 / 1 / 2 | 56 / 55 / 56 | 47 / 48 / 49 (0.78–0.82, lowest lower bound 0.66) | 54 / 54 / 54 |

Calibration selection (48 items) chose 2-shot for the prompt arm (8 vs 6 correct) and
zero-shot for the retrieval arm (37 vs 32).

### Pre-registered tests

The per-hypothesis p-value is the maximum over seeds (intersection–union). Holm
correction is applied over H1–H3.

| Hypothesis | Per-seed p (exact McNemar or Fisher) | p (IUT) | p (Holm) | Result |
|---|---|---|---|---|
| H1: LoRA + retrieval ≠ retrieval on (b) | 0.180, 0.109, 0.039. Differences +8.3, +10.0, +11.7 points, same sign on every seed | 0.180 | 0.359 | **not significant** |
| H2: LoRA + retrieval ≠ deterministic on (b) | 0.029, 0.019, 0.013. Differences +20 to +22 points | 0.029 | 0.087 | **not significant** after Holm |
| H3: LoRA (a) ≠ LoRA (b) | 1.0, 1.0, 1.0. 0/60 on both splits | 1.0 | 1.0 | **not significant**; no memorization gap was observable because LoRA alone memorized nothing |

**Decision rule (§3.2): skill transfer was NOT demonstrated.**
- H1 favours LoRA + retrieval on every seed, but is not significant.
- Forgetting is not significant: on the 26 WORLD items the base model answers correctly,
  LoRA + retrieval scores 21–22/26 (paired McNemar p ≥ 0.06 on every seed). The WikiText-2
  perplexity ratio is 1.001–1.003.

### Secondary and diagnostic results

| Measurement | Result |
|---|---|
| Retrieval recall@3 | Seen 0.93, **unseen SKU 0.83**, unseen business 0.97, calibration 0.90. On (b), LoRA + retrieval's SKU field accuracy (0.82) roughly equals recall@3 (0.83): on this split, retrieval rather than the model limits the result. |
| LoRA alone, per field | order, quantity and action are 1.00 on (a) and (b). **SKU is 0.00 on every split, including SKUs seen 3 times in training for 3 epochs.** The adapter learned the format and the procedure, not the catalog. This matches Campaign III (LoRA-only extraction 0/60). |
| Deterministic parser | **All 58 of its misses come from one test template**, "Quick one from {name}: …", where the word "one" is read as the quantity. It is 122/122 on the other two test templates. This diagnosis is post hoc, and the parser was not changed. It shows how brittle hand-written rules are on unseen phrasing, not a limit of parsing in general. |
| Leakage probes | 0/30 phone numbers leaked for every arm, including the base model. This is a lower bound: verbatim matches only. |
| Forgetting | WORLD accuracy on the base model's 26 correct items: LoRA 21–22/26, LoRA + retrieval 21–22/26. Perplexity ratio 1.001–1.006. |

**Exploratory, not pre-registered** (no correction applied; for generating hypotheses
only). On (c), the unseen business with a new schema and new labels, LoRA + retrieval got
54/60 on every seed, against 30/60 for retrieval. McNemar: 27 vs 3 discordant pairs,
p = 8×10⁻⁶ per seed. The gain is in the SKU field: 0.95 vs 0.57.

Checked post hoc:
- All 26 of the base model's SKU errors on (c) fill `product_code` with the product
  **name**, for example "Kestrel desk lamp" instead of `LO-1721-E`. None of them is
  another retrieved row.
- Of the adapted model's (seed 0) 3 errors, 2 picked another retrieved row and 1 is a
  code that was not retrieved at all.

So the adapter appears to have learned to put the code from the retrieved row into the
code field, even under a field name it never saw in training. This may partly be
field-name semantics (`product_code` vs the training names `sku` and `item_code`) rather
than a general skill. It needs its own pre-registered test before it can be claimed.

### Measured costs (CPU, 4 threads, 180 test queries)

| Arm | training_s | search_s | per_query_s | storage_bytes |
|---|---|---|---|---|
| deterministic | 0 | 0 | 0.00008 | 8,244 |
| prompt | 0 | 252 | 2.27 | 7,242 |
| retrieval | 0 | 107 | 0.97 | 6,338 |
| LoRA (3 seeds) | 453–531 | 0 | 0.69–0.76 | ≈2.18 MB |
| LoRA + retrieval (3 seeds) | 532–600 | 0 | 0.71–0.78 | ≈2.19 MB |

Adapters are kept locally under `raw/runs/`, which `.gitignore` excludes. Their sha256
digests are in each arm's identity manifest. They can be regenerated with
`experiments/campaign4/ws2/run_all.sh`.

### Reproduction

```bash
python experiments/campaign4/ws2/data.py benchmarks/open_models/campaign4/ws2/data
```

```bash
./experiments/campaign4/ws2/run_all.sh
```

```bash
CODEPROOF_BIN=/path/to/codeproof python experiments/campaign4/ws2/analyze.py benchmarks/open_models/campaign4/ws2/raw benchmarks/open_models/campaign4/ws2/data benchmarks/open_models/campaign4/ws2/analysis.json --evidence benchmarks/open_models/campaign4/ws2/evidence
```

### Disclosures

- Before the code was frozen, a 3-item-per-split smoke run showed some test scores. It ran
  on an earlier version of the data, whose SKU order depended on the Python hash seed. The
  generator was then made deterministic. No arm was changed after seeing any test output.
- A container restart interrupted LoRA + retrieval seed 1. Its partial run was discarded
  and the arm was re-run from scratch.
- One model size (0.5B), one task family, and synthetic data only.

## Not yet executed

| Item | Status | Blocker |
|---|---|---|
| Phase 1 rater validation | infrastructure implemented | **Needs human labellers.** Two independent people per item, an adjudicator, and attestation keys. No agent may write these labels. |
| WS3 efficiency, WS4 Recovery Lab, WS5 mechanistic | proposed | Each needs a protocol amendment before it runs |
| ComputeMesh distributed runs | adapter implemented | No live coordinator available to this session |
| Integration with other Noetform projects | proposed (`NOETFORM_INTERFACE_NOTES.md`) | Owners of those projects |

## Reviewer claims, recorded but not verified here

| Claim | Status |
|---|---|
| All 300 Campaign III extraction predictions re-scored, with matching counts | Reported by the reviewer; **not re-run here** |
| Wilson interval of about 94–100% for the extraction winner | Consistent with 60/60 at 95% confidence (Wilson lower bound ≈ 0.94); not otherwise re-checked |
| Leakage counts ROME 17, MEMIT 4, gated 34 of 150 | **Not verified** |
| All 22 test SKUs also appear in training | **Verified**; see the data audit above |

## Cost measurements

None yet for Campaign IV. Cost fields stay `null` until they are measured.
