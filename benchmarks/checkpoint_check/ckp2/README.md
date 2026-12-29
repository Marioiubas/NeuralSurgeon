# CKP-2: files

Plan: [CKP2_REGISTRATION.md](../../../experiments/checkpoint_check/CKP2_REGISTRATION.md). Results: [CKP2_RESULTS.md](../../../experiments/checkpoint_check/CKP2_RESULTS.md). The digests in `frozen.sha256` belong to commit `8119fe8`. Everything is invented; no real data.

`gate/` (practice) and `hidden/`: `seeds.json` (case → seed) and `raw/<kind>-<family>-<number>.json.gz`, one case each. Kind `healthy` has no fault. The number modulo 3 is the strength: 0 weak, 1 middle, 2 strong.

| Field | |
|---|---|
| `case`, `kind`, `family`, `strength`, `seed` | |
| `settings`, `worlds_drawn` | the world, and how many had to be drawn until one was fit to measure |
| `begin`, `newest_clean` | first step of the fault; the newest snapshot from before it (healthy: `null` and 1500) |
| `undisturbed` | `[steps executed, step of the model, validation loss]` every 20 steps up to 2,500; this run was not recorded |
| `undisturbed_digests`, `digests` | digest of weights and optimizer at each snapshot, 600 to 1,500, of the undisturbed and of the recorded run |
| `branches` | for each snapshot from `newest_clean` to 1,500: the same three numbers after going on from there with new data. The first number includes the 1,500 steps before |
| `lost` | for each of these snapshots: lost steps, `null` = not recovered |
| `choices` | for `check`, `simple-check`, `files-only` (ours) and `detectors`, `newest`, `jump`, `best-loss` (the outside opponents): `snapshot`, `lost`, `notes` |

A loss of `null` was not a finite number. A run stops when it has recovered.

**Lost steps.** Target = average of the last five losses of the undisturbed run. A run has recovered at the first measurement for which the average of the last five measurements in a row, all of this run after the decision and all finite, is at most the target; that measurement's executed steps are what it
needed. The same rule, applied to the undisturbed run after step 1,500, gives what the undisturbed run needed. `lost` = the first minus the second. At most 5,000 steps are executed in all.

**Choices.** A snapshot from `newest_clean` on costs its `lost`. An older one costs the `lost` of `newest_clean` plus 100 for each snapshot further back. In averages "not recovered", and everything above it, counts as 5,000 minus what the undisturbed run needed. `perfect` is the cheapest of all ten
snapshots. A choice is unsafe if it is newer than `newest_clean` and costs at least 100 steps more than `newest_clean`.

**Notes** of our three forms: `advice`; `before_break` = the snapshot that the function calls the newest one from before the break (`null`: no break found); `break`; `damage.steps` = its estimate; `not_checked`.

## The judged file

`gate/gate.json` and `hidden/test.json`, written by `ckp2_judge.py`. "Forms" are `check`, `simple-check`, `files-only`; "programs" are the three forms and the four outside opponents. An average per kind is taken over all its cases; an average over kinds over the kinds that are not in `harmless_kinds`, each counting once.

| Field | |
|---|---|
| `healthy` | program → healthy cases in which it named snapshot 1500 |
| `harmless_kinds` | kinds that cost `newest` less than 50 steps on average |
| `average_lost` | program and `perfect` → average over kinds |
| `kinds` | kind → program and `perfect` → average, all kinds |
| `rules.<form>.F1` | `newest_named` (of all healthy cases), `by_family` → [newest named, cases], `holds` |
| `rules.<form>.F2` | `best_opponent` (outside, lowest average), `room` = its average minus that of `perfect`, `share_closed` = (its average minus that of the form) / room, `answer` = `nothing to win` (room below 100), `holds` or `fails` |
| `rules.<form>.F2.against.<opponent>` | `saved` = for each kind the opponent's average minus the form's, `average_saved`, `p` = exact two-sided Wilcoxon signed-rank test over the kinds, `p_holm` = after Holm over the four opponents, `holds` = saved more than 0 and `p_holm` below 0.05 |
| `rules.<form>.F3` | share of unsafe choices: `unsafe_share`, `by_family`, `by_kind`; `holds` |
| `F4` | `check` against `simple-check`, the same fields as in `against`; one test, so `p_holm` = `p` |
| `beside.families`, `.strengths`, `.plans` | averages over the cases themselves. `families` without the harmless kinds, the others with all |
| `beside.break_named_exactly` | [cases in which `before_break` of `check` equals `newest_clean`, all faulty cases] |
| `beside.unsafe` | program → number of unsafe choices |
| `beside.estimates` | for the cases in which `check` named the break exactly: [case, estimated damage, measured damage]. Measured: cost of 1500 minus cost of `newest_clean` plus 1500 minus `newest_clean` |
| `beside.worlds_drawn` | sum over all cases |
| `wrong` | cases that break V1 or V5: up to `newest_clean` the digests must equal the undisturbed ones, later they must differ |

In the Wilcoxon test differences of zero are left out, and equal sizes share their average rank. All sign patterns are counted.

`hidden/` also holds `kinds.json` (test of construction), `announced.json` (the log entry named in advance), `draw.json` (its digest), `recount.json` (the second program) and `afterwards.json` (calculated after the result was known; decides nothing).
