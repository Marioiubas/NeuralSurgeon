# C2-S results: structural certificates for interventions

Date: 2026-12-31. Status: **passed, as registered** ([registration](C2S_REGISTRATION.md)). The owner approved building
and running on 2026-12-30. One run on this computer, 1.06 h. Raw output: `benchmarks/track_c/c2s/run.json` (every
certificate, every repeat, every refusal and its reason) and `run.log`.

**Answer:** yes, for the interventions this repository has. Every one of the 40 genuine applications was certified and
then accepted three times under its certificate. Each way back was exact, down to every tensor's digest and the
digest of the probe's logits. The certificates also held on a freshly loaded model. Every fault was refused. This is a
guarantee about **which weights and hooks** change and by how much, not about what the model then does.

## What was built

`neuralsurgeon.personalize.structural`, experimental and not part of the stable API:

- `certify(model, apply, ...)` applies an intervention once and records what really happened, then goes back and
  checks that the model is as before. It records the changed tensors (digest before and after, largest absolute
  change, Frobenius norm, optionally the numerical rank), one digest over all other tensors, the module tree, the
  hooks attached and the way back. It refuses to certify a change that is not finite, one that changes shape or type,
  one that adds or removes tensors or modules, one that is both a weight change and hooks, and one that changes
  nothing.
- `apply_checked(model, certificate, apply)` checks first that the base is the certified one. It then runs the
  intervention's own code and refuses anything that differs from the certificate. On refusal it puts the model back
  and checks that it is identical. `Applied.back()` goes back the same way.
- Promotion is not changed: `verify_promotion` and `Deployments.promote` do not demand a certificate.

## Results

| | Count | Accepted (3 repeats each) | Ways back exact | Median added time per application |
|---|---|---|---|---|
| G1 single ROME edits, layer 3 | 25 | 75 of 75 | 75 of 75 | 18.6 s |
| G2 25 sequential ROME edits | 1 | 3 of 3 | 3 of 3 | 16.1 s |
| G3 MEMIT, layers 3–5 | 1 | 3 of 3 | 3 of 3 | 18.9 s |
| G4 LoRA merged (48 tensors each) | 6 | 18 of 18 | 18 of 18 | 19.3 s |
| G5 LoRA as hooks (48 hooks each) | 6 | 18 of 18 | 18 of 18 | 16.7 s |
| G6 steering hook, layer 12 | 1 | 3 of 3 | 3 of 3 | 16.2 s |
| **All** | **40** | **120 of 120** | **120 of 120** | **18.3 s** |

- Repeats gave the same digest after every time. The recorded ranks are what the methods promise: 1 for each ROME
  edit and 8 for each LoRA tensor (rank 8).
- Reload: G1's first certificate and G4's first were accepted on a model loaded again from disk, and the way back
  was exact there too.
- The base files on disk have the same digests after the run as before.
- The added time is almost all hashing. With the checks, the model's 2 GB are hashed before, after and on the way
  back, and a full copy is kept; the intervention itself takes 0.001 to 0.05 s. At 4B in bfloat16 this would be
  about four times as long. There was no earlier number to judge it against, as registered.

| Fault | On | Refused | When | Why, in the checker's words (shortened) |
|---|---|---|---|---|
| F1 +0.001 in an unlisted tensor | G1, G4 | yes, yes | applying | tensors outside the certificate changed: `embed_tokens` |
| F2 one float step in an unlisted tensor | G1, G4 | yes, yes | applying | the same |
| F3 change 1% larger | G1, G4 | yes, yes | applying | not as certified (largest change 0.0771, certified 0.0764) |
| F4 one element one float step off | G1, G4 | yes, yes | applying | not as certified; its largest change equals the bound, so only the digest catches it |
| F5 base already edited | G1, G4 | yes, yes | before applying | not the certified base |
| F6 kept copy damaged | G1, G4 | **detected and reported** | way back | model not as before after going back |
| F9 changed tensor removed from the record | G1, G4 | yes, yes | applying | G1: the record is then empty, refused by its form; G4: not the certified base |
| F10 shape or type changed | G1, G4 | yes, yes | applying | changed shape or dtype |
| F11 code fails half way | G1, G4 | yes, yes | applying | the intervention raised |
| F12 NaN in the change | G1, G4 | yes, yes | applying | not as certified (largest change nan) |
| F7 hook that also writes a tensor | G5, G6 | yes, yes | applying | tensors outside the certificate changed |
| F8 hook left after the way back | G5, G6 | yes, yes | way back | hooks still attached; removed by the checker |

- After 20 of the 24 faults the checker itself put the model back and checked it. F5 was refused before anything was
  applied, so there was nothing to undo; the edit already in the base was the study's own, and the study removed it.
- F6 cannot be undone from a damaged copy. The checker raised `StructuralDamage` ("reload the base") instead of
  hiding it, as the registration asks. The study then restored the model from its own copy, which stands in for
  reloading the files.
- A record forged more carefully than F9, with the other digest recomputed for the smaller list, is refused after
  applying (test `test_a_recomputed_certificate_for_a_smaller_record_is_still_refused`).

## Done differently from the registration, and why

1. **A copy of every tensor is kept, not only of the listed ones.** Otherwise a write outside the certificate (F1, F2,
   F7) could be detected but not undone. This costs memory (one more copy of the model) and makes the guarantee
   stronger.
2. **F7 and F8 ran on G5's first adapter and on G6.** The registration names G1 and G4 "where it makes sense"; these
   two faults are about hooks, and G1 and G4 have none.
3. **The adapters were applied from their files, not through PEFT.** That means `A`, `B` and `alpha / r` from
   `adapter_model.safetensors` and `adapter_config.json`, after checking that the config uses no rsLoRA, DoRA or
   fan-in-fan-out. Merged means `W + (alpha / r) B A`. Not merged means a hook adding `(alpha / r) x Aᵀ Bᵀ`, the
   computation of an unmerged LoRA layer at evaluation, without dropout. With PEFT itself the module tree changes,
   and `certify` would refuse that.
4. **Rank** is the numerical rank at the tensor's own precision (tolerance: largest dimension × machine epsilon of
   its type). With float64's default tolerance, float32 rounding made a rank-one edit look like rank 3; that was found
   by a test before the run. Rank was declared for G1 and G4 only.
5. **The probe** checks the way back against the probe measured in the same session, not against the digest in the
   certificate. Logits can differ in the last bits between computers or thread counts, and that would be a false
   refusal.
6. **The test in the suite** runs all faults on a small network everywhere. On the real model it runs one of G1's 25
   edits, G2 and G3 (134 s), where the model is downloaded.

A bug found while building, before the run: when `certify` refused, it put the model back but did not check it. Fixed,
with a test (the change of module tree, which cannot be undone, now raises `StructuralDamage`).

## What it does not show

- **Anything about behaviour.** A change confined to one row can still change every answer. Part 2 of C2 asks that
  question separately.
- **A hook's code is not certified**, only where it is attached. G5 and G6 could compute anything in their hooks.
- **Changes outside tensors, hooks and the module tree are not seen**: a global hook registered on all modules,
  a changed config field, a patched function in a library.
- **The certificate is not signed.** It is bound to the candidate digest by its content alone. Someone who can write
  it can write a different, consistent certificate for a different change. Signing it would have to come with
  promotion, which is the owner's decision.
- **Other computers.** Element-wise edits should give the same digests elsewhere. Merges that multiply matrices
  (G3, G4) may not; they would then be refused there, which is safe but looks like a false refusal. The certificate
  names its environment so the cause can be seen. This was not tested.
- One model (0.5B), one computer, no model tokens, no training, no download. No frozen file or pinned checkpoint was
  changed.
