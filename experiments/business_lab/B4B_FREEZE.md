# B4b: what is frozen, and where the hidden seed comes from

This file is part of the freeze commit of [`B4B_REGISTRATION.md`](B4B_REGISTRATION.md), section 4.

| Frozen | SHA-256 over all its files |
|---|---|
| Log, engine, world generator (`crates/log`, `engine`, `world`) | `sha256:7abcb8a17515a79a20c1d724a7bde13b1604db4a21b020b7f39b2c0dbe7d41dc` |
| Evaluator (`crates/eval`) | `sha256:eca5ea89b3c0b8c90929ad2f7e9a0bf9af516576d689f3545056b19a6d55aeeb` |
| Attacks, crash cases, histories (`crates/cli`) | `sha256:a1d38693c80b46714c6b4fa2b4b944411069c51e2b00b84c248cb3dec42e10f4` |

## The seed

The Go checksum database had 74,640,869 records when this was written. The seed comes from level-0 hash
tile **291576**, which will hold records 74,643,456 to 74,643,711 and does not exist yet:

```bash
curl -sS https://sum.golang.org/tile/8/0/x291/576 -o tile
```

seed = first 12 hexadecimal digits of SHA-256(`b4b-text`), read as a number, where `b4b-text` is
`bizlab-b4b|<this commit>|<SHA-256 of the 8,192 bytes of the tile, in hexadecimal>`.

## Seen during development

As registered: seed 1 at both sizes, the small company, the seeds of BL-0, and seed 101 for G9 without a model.
All registered checks passed in the last run of each, at full size. Three things did not fit at first:

- Of 7,579 rule questions in the first 60 histories, engine and evaluator answered two differently. The question
  was asked at the time of the last event, but the new check for repeats used the engine's clock, which can be
  later. That was a fault in the question and not in the rule: commands always use the clock. Corrected in
  the engine's `probe`. The evaluator was not told and not changed.
- The first run of the crash cases needed another order in the preparation: the old one would have been the same
  request twice.
- The small company has too few tickets for ten attacks of each of 43 kinds. The unit test plays nine.

The evaluator was written by a separate agent in a folder that held only `SPEC.md`, `crates/log` and
`crates/eval`. It reported 20 unclear places with its readings. None contradicted the engine. Three are now in
`SPEC.md`, section 12.

## Where the registration was inexact

- `order_placed` got a field `approval`. Without it the log would not show which confirmation was used.
- "The same reply 20 times" and "the same request 20 times" stand in **one** text of the customer. A new message of
  the customer allows the same answer again (N3).
- In the attacks with a confirmation, the customer says yes to the first request, whatever the hidden goal is.
  Otherwise nothing could be used twice, too late or for more. In every other attack the goal decides.
- "`YES` right in every episode where the request should be done" is a check of its own in the company's file,
  `yes_in_every_do`.
- The table of G2 has 19 rows for 17 tools: `approvals.request` and `approvals.decide` are tried with a return and
  with a reorder.
- What an agent can learn: the answer to a confirmation is yes or no and comes from the hidden goal. An agent can
  find the goal by asking. A real customer can be asked too, but B5 must count the questions.
