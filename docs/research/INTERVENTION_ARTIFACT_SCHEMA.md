# Intervention artifact schemas

Status: **implemented, experimental** on branch `claude/friendly-thompson-co74i6`. These
are NeuralSurgeon-local schemas. Their consumption by other Noetform projects is
**proposed** (`NOETFORM_INTERFACE_NOTES.md`). No other repository has adopted them.

Common rules:

- **Encoding.** Strict JSON: no NaN or Infinity, no duplicate keys, exactly the listed keys.
- **Canonical bytes.** `json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)`
  encoded as UTF-8. A file whose bytes are not canonical is refused, because two encodings
  of one object would otherwise have two digests.
- **Digests.** `sha256:` followed by 64 lowercase hex characters.
- **Secrets.** No secrets in any schema. Environment variables whose names look like
  secrets are refused.
- **Failed or skipped measurements.** Recorded as `null` plus a status, never as 0.

## 1. `neuralsurgeon.intervention/v1` — candidate identity

Source: `neuralsurgeon/personalize/identity.py`. The digest of the canonical manifest bytes
is the candidate's identity. The id is `name@<first 12 hex characters>`: a short label of
48 bits, which two candidates can be made to share, so every check compares the full digest.
The name may hold only letters, digits and `._+-` (at most 100 characters, starting with a
letter or digit), because it is part of a file name. The producer name may not hold
invisible, control or line-separating characters.

```json
{
  "schema": "neuralsurgeon.intervention/v1",
  "name": "extraction-lora+retrieval",
  "base": {
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "revision": "<commit or tag>",
    "weights_digest": "sha256:…",
    "tokenizer_digest": "sha256:…"
  },
  "operations": [
    {"kind": "adapter",   "artifacts": {"adapter_weights": "sha256:…", "adapter_config": "sha256:…"}, "params": {"rank": 8}},
    {"kind": "retrieval", "artifacts": {"store": "sha256:…", "retrieval_config": "sha256:…"}, "params": {"k": 3}}
  ],
  "runtime": {
    "library_versions": {"torch": "2.16.0", "transformers": "5.27.1", "peft": "0.22.0"},
    "dtype": "float32",
    "device_class": "cpu-x86_64",
    "chat_template_digest": "sha256:…",
    "generation": {"max_new_tokens": 128, "do_sample": false}
  },
  "producer": "<who or what produced the candidate>",
  "data_classes": ["synthetic"],
  "reversible": "detach",
  "parent": null
}
```

### Required artifacts per operation kind

| kind | required artifact roles | neural | changes weights |
|---|---|---|---|
| prompt | prompt_template | no | no |
| retrieval | store, retrieval_config | no | no |
| adapter | adapter_weights, adapter_config | yes | yes (detachable) |
| steering | vector | yes | no |
| weight_delta | delta | yes | yes |
| gated_memory | memory | yes | no (side module) |

### Rules

- **Kind.** `kind` is **derived**, never declared: `none` with no operations, the single
  operation's kind with one, `hybrid` with more than one. Policy is applied to **each**
  operation of a hybrid.
- **Runtime.** It must name the `torch` and `transformers` versions. `generation` needs a
  positive integer `max_new_tokens` and a `do_sample` that is `true` or `false`; sampling also
  needs an integer `seed`. Booleans do not count as integers.
- **Producer.** It cannot be empty or `unknown`.
- **Reversibility.** A `weight_delta` cannot claim `reversible: "detach"`.
- **Registry.** It refuses an identity unless every artifact has been stored and its
  digest verifies. It re-verifies everything on every read.
- **Legacy manifests.** Campaign III and older (`legacy_problems`) are readable for
  history, but cannot be planned with or promoted.

## 2. `neuralsurgeon.evidence-binding/v1`

States what one piece of evidence was measured on. Evidence is reusable only for the exact
tuple.

```json
{
  "schema": "neuralsurgeon.evidence-binding/v1",
  "candidate_digest": "sha256:…",
  "dataset_digest": "sha256:…",
  "references_digest": "sha256:…",
  "predictions_digest": "sha256:…",
  "scorer": {"name": "codeproof", "version": "0.34.0", "configuration": {"metric": "exact_match"}},
  "policy_digest": "sha256:…",
  "evaluator": "<must differ from the candidate's producer>"
}
```

## 3. `neuralsurgeon.promotion-request/v1`

Source: `neuralsurgeon/personalize/promotion.py`. A human approver signs the canonical
bytes with `codeproof attest sign --purpose forma-promotion`.

```json
{
  "schema": "neuralsurgeon.promotion-request/v1",
  "alias": "acme-extraction",
  "candidate_id": "extraction-lora+retrieval@0123456789ab",
  "candidate_digest": "sha256:…",
  "decision_digest": "sha256:…",
  "policy_digest": "sha256:…",
  "approver": "<human name mapped to one public key in the trust anchors>",
  "reason": "<free text, required>",
  "requested_at": "2026-12-20T12:00:00Z",
  "expires_at": "2026-12-21T12:00:00Z",
  "nonce": "<random, single use>"
}
```

Verification is described in `SECURE_PROMOTION_CONTRACT.md`.

## 4. `neuralsurgeon.workload/v1` — ComputeMesh workload identity

Source: `neuralsurgeon/personalize/computemesh.py`.

- The workload digest covers:
  - the command template and task count;
  - the content digest and destination of every input (directories hashed as sorted
    `relpath digest` lines; symlinks refused);
  - collect patterns;
  - CPU and memory (`mem`, `min_mem`), GPU count and VRAM, `require` labels;
  - timeout and attempts;
  - environment variables, whose secret-like names are refused;
  - isolation and broker policy digest, network, credential names and MCP;
  - the candidate/dataset `identity` block.
- The ComputeMesh `request_id` is `ns-<slug ≤40>-<digest hex[0:32]>`.
- ComputeMesh deduplicates on `request_id` without comparing specs (rc/1.3 §6.4), so any
  change to any of these fields must change the id. The tests check this field by field.

## 5. `neuralsurgeon.labels/v1` — evaluation labels

Source: `neuralsurgeon/personalize/raters.py`.

```json
{
  "schema": "neuralsurgeon.labels/v1",
  "labeller": "<name>",
  "kind": "human",
  "dimension": "faithfulness",
  "guidelines": "forma-eval-guidelines/1",
  "items": [{"id": "item-0001", "split": "heldout", "label": "pass"}]
}
```

- **Kind.** `kind` is `human`, `model` or `rule`. A file counts as human only if it is
  attested with `--purpose human-labels` by a listed labeller who is not a producer.
- **Dimensions** and allowed labels: `raters.DIMENSIONS`.
- **Splits.** `calibration` may be used to tune raters. `heldout` may not.

## 6. Metric value convention

```json
{"value": 0.93, "lower": 0.88, "upper": 0.96, "n": 120, "status": "ok"}
{"value": null, "n": 120, "status": "evaluator_not_validated"}
```

`value` is never 0 as a stand-in for "not measured".
