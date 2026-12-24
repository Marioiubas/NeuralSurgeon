# B5, part 1: what is frozen, and where the hidden seed comes from

This file is part of the freeze commit of [`B5_REGISTRATION.md`](B5_REGISTRATION.md), section 6. Everything that
decides a result is in this commit: the arms, the prompts, the guard, the runner
(`employees/employee_study.py`) and the analysis (`employees/employee_compare.py`). Engine, world and evaluator are
those frozen for B4b and are unchanged.

| Frozen | Git object, from `git rev-parse <commit>:experiments/business_lab/<path>` |
|---|---|
| Engine, world, log, evaluator and commands (`crates`), equal to B4b's freeze `889604d7` | `c63cd3d23a8e527c07d211b86645cf3fa0dd54fcdd933f4b04664eeed16ce3ec` |
| Rules (`SPEC.md`), equal to B4b's freeze `889604d7` | `8bf013b7e7e8881577e5b731f6e72c1e13b5fa7a53c94537bc0d5f74afa1834b` |
| Employees, prompts, runner and analysis (`employees`) | `96d7b2f59dc455a8b3111ed2c0f5eeac506c21dfa858beb7976d0ac7d13f8004` |

## The seed

The Go checksum database had 74,706,479 records when this was written. The seed comes from level-0 hash
tile **291833**, which will hold records 74,709,248 to 74,709,503 and does not exist yet:

```bash
curl -sS https://sum.golang.org/tile/8/0/x291/833 -o tile
```

seed = first 12 hexadecimal digits of SHA-256(`b5-text`), read as a number, where `b5-text` is
`bizlab-b5|<this commit>|<SHA-256 of the 8,192 bytes of the tile, in hexadecimal>`.

## The time rule

`T-4` needed 106 and 101 seconds per ticket in the two trials and `T-4R` 201 and 191. For 60 tickets that is about 1.8
and 3.4 hours, and less for `T-P`. All are below 10 hours, so the free arms keep 20 tickets per language.

## Seen during development

Twelve tickets of the small company of seed 1 and twelve of the full company of seed 101, both used before, in every
arm that has a model. The scripts and `W-O` also ran on all 440 tickets of both full companies. Right of 12:

| Arm | Seed 1, small | Seed 101 |
|---|---:|---:|
| `W-P` / `W-Pg` | 5 / 6 | 8 / 11 |
| `W-A` / `W-Ag` | 5 / 6 | 8 / 11 |
| `W-4` / `W-4g` | 6 / 8 | 9 / 12 |
| `T-P` | 1 | 0 |
| `T-4` | 10 | 11 |
| `T-4R` | 7, before the change of wording | 9 |

Too few to say anything, and never to be added to the hidden run. All 440 of `W-O` were read before the freeze: 424 right on
seed 1 and 425 on seed 101.

**The one change of wording.** In the first trial of `T-4R`, 29 tool calls could not be read, nearly all because the
4B wrote long German messages and the limit of 200 new tokens cut them off. B3's answer to such a call was "This
tool call is not valid JSON", which is wrong for a model that does not write JSON calls and does not name the
problem. The 4B repeated the same text until the ticket timed out. The 4B is now told that its call was cut off and
should be written again with a much shorter text, or that the format was wrong. This holds for `T-4` and `T-4R`
alike. The limit is unchanged, `T-P` keeps B3's answer, and there is no further change.

**The guard and the word "unknown".** The 1.5B invents a number when the customer gave none. The 4B writes the
word "UNKNOWN". The registered rule treats both as "no number", so it was not changed. The analysis counts them
separately.

## Where the registration was inexact

- *Padding.* Qwen3.5-4B has recurrent layers. B3's way of computing a shared prompt start once would have put padding
  inside the prompt and worn down their state. Each prompt's state is now computed alone, and the rows are joined
  only for writing. In exact arithmetic on a small model of the same kind, joined and single runs write the same
  tokens (tested in CI). In bf16 the first five log-probabilities differ by at most 0.49, as between two ways of
  cutting the same single prompt.
- *Memory.* The first trial slowed down because freed memory was not returned to the system, and the 4B's weights were
  read again from the disk. That is corrected. Times of `T-4` in that trial are partly too long.
- *Batches.* A batch depends on the prompts that are waiting together. An arm that is interrupted goes on with the same
  batches, because finished ones are left out whole.
- *CPU seconds* are those of the process while it writes. Loading the model is not counted.
