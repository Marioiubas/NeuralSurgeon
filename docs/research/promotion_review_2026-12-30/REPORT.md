# Security review: promotion and rollback path

## 1. Scope and commit

- Commit `baf1c4b`, private clone `security-review/repo`. The code under review was not changed.
- Reviewed: `neuralsurgeon/personalize/{promotion,registry,identity,codeproof}.py`; `os_lock` in `neuralsurgeon/store.py`; `neuralsurgeon/tune/registry.py` (for comparison: promotion does not import it); `SECURE_PROMOTION_CONTRACT.md`, `INTERVENTION_ARTIFACT_SCHEMA.md`, `SECURITY.md`; the two test files.
- Attackers considered:
  - T1: producer who controls candidate, evidence and request files.
  - T2: script with only the public API.
  - T3: writer in the registry folder, without keys or anchors.
  - T4: crash or concurrency.
  - T5: clock.
- Out of scope: arbitrary Python inside the deploying process. Accidental misuse of the API is in scope.

## 2. Method

- Read the code, form an attack, run it against the real library code, then try to refute it with a control run.
- Scripts are in `security-review/poc/`. `common.py` asserts that the library is imported from the copy.
- **The real `codeproof` tool is not installed.** `poc/fakebin/codeproof` replaces it. It is a separate program, called through the unchanged `CodeProofVerifier`. It verifies real Ed25519 signatures over the bytes it reads and uses the exit codes documented in the repository. `p00_control.py` shows that it accepts a genuine chain and refuses forgeries.
- Existing tests in the copy: 70 passed, 1 skipped. The skipped one is the only test that uses the real tool.

## 3. Findings

| # | Severity | Attacker | Finding | Contradicts the contract |
|---|---|---|---|---|
| F1 | High | T1 | Verified bytes are not the bytes used: an unapproved candidate is deployed | yes |
| F2 | High if the real tool exits 0 for `--help`; not confirmed | T1 | File names are passed as options and switch off both signature checks | yes |
| F3 | High | T1 | One line-separator character in a candidate name or reason disables rollback for every alias | yes |
| F4 | High | T1 | 48-bit candidate id: approved and deployed candidate can differ | yes |
| F5 | Medium | T1 | Candidate name is used as a path: manifest outside the registry | yes |
| F6 | Medium | T2 | A `VerifiedPromotion` can be made without `verify_promotion` | yes |
| F7 | Medium | T2, T5 | `promote()` does not re-check expiry or revocation | partly |
| F8 | Medium | T1 | "Approver is not the producer" compares a text the producer writes | yes |
| F9 | Medium | T2 | Rollback has no authentication and ignores withdrawn trust | not stated |
| F10 | Medium | T2 | Caller chooses anchors, verifier and clock; the log does not show which | yes |
| F11 | Medium | T4 | An interrupted append disables the log for every alias | yes |
| F12 | Low | T3 | The log can be forged, cut or deleted; the lock file can be deleted | not stated |
| F13 | Low | T3, T4 | A damaged predecessor blocks every rollback | partly |
| F14 | Low | T1 | Checks looser than the contract and schema say | yes |
| F15 | Low | T1 | Malformed input raises other errors than `PromotionRefused`; no time limit on the tool | yes |
| F16 | Low | T1 | Evidence binding and base digests are recorded but not verified | partly |
| F17 | Info | local reader | A read-only handle on the lock file blocks all changes | no |

### F1 (high): the bytes that are verified are not the bytes that are used

- **Where:** decision: `promotion.py:217` (the tool reads the path), then `:225` (Python reads it again). Request: `promotion.py:339` (Python reads), then `:381` (the tool reads the path again).
- **Attacker:** T1. Must be able to change the decision and request files while verification runs. Needs one old approval for any candidate; it may already have been used. No key, no registry write access.
- **Steps:**
  1. Take the decision, request and attestation of an approved candidate `good`.
  2. Show the tool these genuine files, and show Python forged ones that name `bad`.
  3. Replay protection does not help: the logged digest is that of the forged request, which is always new.
- **Observed** (`p01_toctou_request.py`):
  - without interference the same files are refused;
  - (a) named pipes, first attempt: `DEPLOYED bad@… approver in log: owner`, with all four checks listed as passed;
  - (b) ordinary files behind symlinks that a second process keeps switching: verified after 20 attempts, 3 s. A failed attempt has no cost for the attacker.
- **Limit:** variant (a) needs the real tool to accept a pipe. Variant (b) does not.
- **Contradicts:** "Evidence is signed and bound", "Every promotion needs a fresh, signed approval".
- **Smallest fix:** read decision, request and attestation once, write the bytes to a private temporary folder, give the tool those copies and parse the same bytes. `p15_fixes.py` shows that this stops F1 and F2 and still accepts a genuine chain.

### F2 (high if confirmed): a file name can switch off the signature checks

- **Where:** `promotion.py:98` and `:104-115`. Paths go to the tool as bare arguments.
- **Attacker:** T1, who names the files. The deploying script must use relative paths inside that folder. `pathlib` turns `./--help` into `--help`, so the usual protection is lost.
- **Steps:** name the decision `--help` and the request `-h`, sign nothing, and verify with relative paths.
- **Observed** (`p02_dash.py`): the tool prints help and exits 0 twice. The candidate is deployed with no genuine signature at all. With absolute paths it is refused.
- **Limit:** the stand-in uses Python's `argparse`. Whether the real tool exits 0 in this position was **not checked**. To check: `codeproof check-decision --help --keyring K; echo $?` and `codeproof attest verify --help; echo $?`.
- **Smallest fix:** the F1 fix (fixed absolute names). Independently, make every path absolute in `CodeProofVerifier`.

### F3 (high): one invisible character disables rollback for every alias

- **Where:** `registry.py:37` writes with `ensure_ascii=False`; `:248` and `:276` read with `str.splitlines()`, which also splits at U+2028, U+2029 and U+0085.
- **Attacker:** T1, with one ordinary approval of an otherwise acceptable candidate. The character can be in the candidate name or in the request reason. The free-text reason of a rollback has the same effect.
- **Steps:** name the candidate `b<U+2028>` and have it approved normally.
- **Observed** (`p05_reason_u2028.py`): the promotion succeeds. After it `rollback`, `promote` and `current` raise `JSONDecodeError` for **all** aliases. The new candidate stays deployed and can only be undone by editing the log by hand.
- **Not possible:** adding a forged row this way. Quotes inside the text stay escaped.
- **Contradicts:** "Rollback undoes the promotion in force".
- **Smallest fix:** split at `"\n"` only (`split("\n")`) in both readers, or write log rows with `ensure_ascii=True` (tested in `p15_fixes.py`). The canonical form used for digests must stay as it is.

### F4 (high): approved candidate and deployed candidate can differ

- **Where:** `identity.py:139` (id = name + 12 hex characters, 48 bits); `registry.py:293` (`promote` reads the identity again but discards the result, without comparing `verified.candidate_digest`); `registry.py:251-253` (`current` returns only the id).
- **Attacker:** T1 together with F5, or T3 without F5.
- **Steps:**
  1. Vary a free parameter until a harmless and a harmful candidate have the same id.
  2. Get the harmless one evaluated and approved.
  3. Replace the manifest file, before or after `promote`.
- **Observed** (`p08_id_collision.py`): collisions found after 10 and 19 million hashes (46 s and 127 s, one core, plain Python). The log holds the approved digest. `get_candidate(current(alias))` returns the harmful candidate without an error.
- **Partial protection:** rollback does compare digests and refuses.
- **Contradicts:** "id matches digest" as an identity check, and "its digest equals the candidate digest" for what is deployed.
- **Smallest fix:** compare the digest in `promote()`. Also let `current()` (or a new function) return the logged digest and check it when loading. Use the full digest, or at least 32 hex characters, in the id. The comparison in `promote()` alone does not stop a later swap.

### F5 (medium): the candidate name is used as a path

- **Where:** `registry.py:203-204`; `identity.py:151` checks only that the name is not empty. The v0 path (`registry.py:174`) has the same pattern. `tune/registry.py` does reject such ids.
- **Attacker:** T1.
- **Observed** (`p07_paths.py`):
  - `../../escaped` and an absolute path give no problems, and `add_candidate` writes outside the registry (always a `.json` file, in an existing folder);
  - a manifest that was never registered and only lies in the producer's folder can be promoted;
  - the producer can delete that file later and so block rollback to it.
- **Limit:** the odd path is visible in `candidate_id` in the request that the approver signs.
- **Contradicts:** "The registry re-reads the candidate".
- **Smallest fix:** in `problems()` and `candidate_path()` allow only names such as `[A-Za-z0-9][A-Za-z0-9._+-]{0,99}`, using `fullmatch`. This also closes the name part of F3.

### F6 (medium): `VerifiedPromotion` can be made without `verify_promotion`

- **Where:** `promotion.py:122-138`. The token is an ordinary field, so it is copied; unpickling skips `__post_init__`.
- **Attacker:** T2, or accidental misuse such as `replace(v, alias="payments")`.
- **Observed** (`p03_replace_pickle.py`): `dataclasses.replace` deployed another candidate, and another alias, under the original approver. An edited pickle was accepted although its token is not the valid one.
- **Contradicts:** "which only this function can construct".
- **Smallest fix:** let `promote()` take the input files and verify them itself, under the lock. Smaller: keep issued objects in a private `WeakSet` by identity (`eq=False`) and refuse others; also make `__reduce__` raise.

### F7 (medium): nothing time-dependent is checked again at `promote()`

- **Where:** `registry.py:290-300`; `VerifiedPromotion` has no expiry field.
- **Observed** (`p04_promote_late.py`): after the request expired, or after key, approver and policy were withdrawn, `verify_promotion` refuses but `promote` accepts the older object. The object is also accepted by another registry that holds the same candidate.
- **Contradicts:** `requested_at ≤ now < expires_at` at the moment of deployment. The contract does list replay per registry as a known limit.
- **Smallest fix:** put `expires_at` and the registry root in the object and check both in `promote()`. Verifying inside `promote()` closes F6 and F7 together.

### F8 (medium): the producer check compares self-written text

- **Where:** `promotion.py:362`; `AUTOMATIC` at `:62`; the same comparison for the evaluator at `identity.py:288`.
- **Attacker:** a trusted approver who also produced the candidate, or T1 working with one. A valid approver key is still required.
- **Observed** (`p09_producer_name.py`): producer `nightly-run-7`, `owner` plus zero-width space, a decomposed accent, a Cyrillic letter, or `owner@example.org` all let `owner` approve. Approvers named `ci`, `github-actions`, `agent-1` or `claude` are accepted when the anchors list them.
- **Contradicts:** "That human cannot be the candidate's producer"; "Automatic, agent and anonymous identities are refused". It is not in "Known limits".
- **Smallest fix:** state in the contract that the producer is self-declared. Let the anchors list producer names, or a producer key, per approver. Normalise with NFKC and `casefold`, and refuse invisible and control characters. Normalisation alone does not solve it.

### F9 (medium): rollback is unauthenticated

- **Where:** `registry.py:302-332`.
- **Attacker:** T2.
- **Observed** (`p10_rollback.py`): any caller can return an alias to an older candidate, for example one replaced because of a fault. The log then says `approver: owner` although nobody signed; `agent` and an empty name and reason are accepted. A candidate whose key, approver and policy were withdrawn, and which `verify_promotion` refuses, is restored without a warning.
- **Contract:** it says rollback is local and does not replace IntelligenceOS, but not that the approver is unverified. Free-text approval is the fault NS-02 repaired for promotion.
- **Smallest fix:** rename the field to `requested_by` and record `"authenticated": false`; refuse automatic names and empty reasons; optionally accept anchors and refuse or flag withdrawn candidates. A rollback should stay possible in an emergency, so document the choice.

### F10 (medium): the caller chooses what is trusted, and the log does not show it

- **Where:** `promotion.py:291-309`; `registry.py:279-300`.
- **Attacker:** T2.
- **Observed** (`p11_caller_trust.py`): anchors with the caller's own keys and the name `owner` give a normal log row. Papers that are 301 days old pass with `now` set to that time, and also with `now=float("nan")`, because every comparison is false.
- **Contradicts:** principle 1, "cannot be used as a shortcut around them".
- **Smallest fix:** give `Deployments` its anchors when it is created. Log the digests of keyring, approver key and policy set, plus the time used. Refuse a `now` or age limit that is not finite.

### F11 (medium): an interrupted append disables the log

- **Where:** `registry.py:269-271`: plain append, no repair, no `fsync`.
- **Attacker:** none needed (full disk, crash).
- **Observed** (`p06_torn_line.py`): a real write cut off by a size limit left 200 bytes; every later call fails for every alias. If only the final newline is missing, the next promotion is accepted and *then* the log is unreadable.
- **Smallest fix:** on an error, truncate to the old length. Before appending, under the lock, drop a last line without newline or refuse with a clear message. Then `flush` and `fsync`.

### F12 (low): log and lock have no protection against a registry writer

- **Where:** `registry.py:237`, `:245-277`. **Needs T3.** The contract does not claim to resist this, and does not say so either.
- **Observed** (`p12_registry_writer.py`): an appended row makes `current()` return `never-approved`. An inserted row makes rollback restore a candidate that was never approved. Deleting the log makes a used request valid again, without a warning. Deleting the lock file while it is held lets a second process in.
- **Smallest fix:** state the boundary in "Known limits". Let `current()` use `_stack()`. A hash chain with its head stored outside the folder would reveal cuts and deletion.

### F13 (low): a damaged predecessor blocks rollback

- **Where:** `registry.py:316-319`.
- **Observed** (`p10_rollback.py`): with `a, b, c` deployed and `b`'s artifact missing, every rollback of `c` fails and `c` stays deployed. There is no way to deploy nothing.
- **Smallest fix:** an explicit `withdraw(alias)`, or a rollback option that skips unusable predecessors and records them.

### F14 (low): checks looser than stated

- **Where:** `promotion.py:249`, `:339-375`; `identity.py:39`, `:190-193`.
- **Observed** (`p13_loose.py`), all accepted:
  - a request that is not canonical (the schema says it is refused);
  - `requested_at` and `decided_at` 4 minutes ahead (code allows 300 s);
  - `expires_at` equal to `now` (the contract says `now < expires_at`);
  - a reason of one space or `true`; an empty or null `nonce`;
  - `do_sample: 1` or `"yes"` without a seed; `true` as `max_new_tokens` or seed; a base digest that ends in a newline (`$` matches before it).
- **Smallest fix:** compare `canonical(req) == req_bytes`; check types; use `fullmatch`; use `exp <= now`; document the 300 s.

### F15 (low): wrong error type, and no time limit

- **Where:** `promotion.py:101`, `:116`, `:225-243`, `:319`, `:340-344`.
- **Observed** (`p13_loose.py`): a list as request, text as `subjects` or `policy`, deep nesting and a missing tool raise `AttributeError`, `TypeError`, `RecursionError` or `FileNotFoundError`. Nothing is promoted, so this is fail-closed, but the contract promises `PromotionRefused(reasons)`. A tool that does not answer blocks without end.
- **Smallest fix:** check shapes first; turn remaining errors into a refusal; `timeout=60`.

### F16 (low): recorded but not verified

- **Where:** `promotion.py:330-335`; `registry.py:206-222`.
- **Observed** (`p13_loose.py`): an `EvidenceBinding` with made-up dataset, reference and prediction digests is accepted and its digest logged. It is unsigned and not compared with the decision's evidence. Base weights and tokenizer are never compared with stored files, yet the check text says "artifacts verify".
- **Smallest fix:** mark the binding as declared by the caller, or require its digest among the signed evidence. Say in the check text that base digests are only pinned.

### F17 (info): lock and local readers

Any local user who can read `deployments.lock` can hold the lock and block promotion and rollback (`p12_registry_writer.py`). Waiting has no limit (`registry.py:238`). Suggested: folder mode 0700 and a time limit on waiting.

## 4. Claims attacked that held (`p14_held.py`, `p00_control.py`)

- **Single use:** the same request is refused again, also after a rollback. With 8 separate processes and one request, exactly 1 was accepted.
- **Binding:** a request for another alias or candidate, and a `VerifiedPromotion` for another alias, are refused.
- **Signature:** another key, another purpose, or added whitespace is refused.
- **Decision:** forged, signed BLOCK, or 31 days old is refused. A tool killed by a signal counts as a failure.
- **Strict JSON:** duplicate keys and NaN are refused.
- **Time limits:** a request 400 s ahead, an 8-day lifetime and an expiry without time zone are refused.
- **Identities:** the same name with other case or outer spaces is refused, as is `Agent `.
- **Integrity:** an artifact altered between verification and promotion is refused. Rollback refuses altered artifacts and manifests. A digest containing `../` is refused.
- **From the existing tests, run but not extended:** one-by-one rollback order, a contradictory log, a killed lock holder, a file system without locks, a decision about another subject, an unapproved policy, legacy manifests. A decision with more than one subject was only read in the code, not run.

## 5. Not examined

- The real `codeproof` tool: its handling of options, pipes and unknown fields, whether it reads JSON exactly as Python does, key roles, validity at `decided_at`, revocation, and how it isolates purposes. The contract's end-to-end claim could not be repeated here.
- Which `codeproof` is run: it comes from `CODEPROOF_BIN` or `PATH`, and neither path nor version is logged. Read, not attacked.
- Windows, network file systems, case-insensitive file systems, non-UTF-8 locales, power loss.
- `planner.py`, `raters.py`, `computemesh.py`, and the use of a deployed candidate by a consumer. `artifact_path` returns a path, so a consumer reads the file again after the check.
- Dependencies were not checked for known vulnerabilities (no network requests were allowed).

## 6. Test gaps

- No existing test covers F1 to F11: changing files, odd file names, line separators, id collisions, path-like names, `replace` or pickle, late promotion, or a cut-off row.
- The deployment tests build `VerifiedPromotion` with the private token, so verification and deployment are tested together only in two tests (one with a fake verifier, one skipped without the real tool).

## 7. Overall judgement

The list of checks is sound and, on files that do not change, they work: forgery, replay and mismatch were refused. The weak points are between the checks: files are read twice, names are trusted as paths and arguments, and the verified result is separate from the deployment.

As it stands, the path does not meet its main claim against a producer who controls the input files. It should not be relied on for that case until F1 to F5 are fixed and F2 is tested with the real tool. For local bookkeeping by one trusted person the risk is mainly F3 and F11: loss of rollback.

Suggested order: F1 with F2 (one change), F3 with F11 (log reading and writing), F5 with F4, then verification inside `promote()` for F6, F7 and part of F10, then the wording of the contract for F8, F9 and F12.
