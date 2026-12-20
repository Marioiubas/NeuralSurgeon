# Campaign IV results (running record)

This record is updated as workstreams run. Every entry gives a status label, as defined in
`NEURALSURGEON_MASTER_ROADMAP.md`. **Nothing here is independently accepted.**

Last update: 2026-12-20.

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

## Not yet executed

| Item | Status | Blocker |
|---|---|---|
| Phase 1 rater validation | infrastructure implemented | **Needs human labellers.** Two independent people per item, an adjudicator, and attestation keys. No agent may write these labels. |
| WS2 skill-transfer benchmark | proposed; protocol registered | Generator for disjoint businesses and splits not yet written; compute time |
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
