# Format of the WSP-2 tasks

For the author of the tasks. Two files, both strict JSON. Whoever solves the tasks never sees `truth.json` or this page.

48 tasks: **12 of part A** (write a new network) and **36 of part B** (change an existing one). Ids are `t001` to `t048` in random order and say nothing.

## Formulas

Nested lists over the inputs, counted from 0: `["x", i]`, `["not", f]`, `["and", f, ...]`, `["or", f, ...]`, `["xor", f, ...]` (1 if an odd number is 1),
`["atleast", k, f, ...]` (1 if at least k are 1), `["const", 0]`. At most 10 occurrences of inputs in one formula.

An output **means** 1 if it is within 0.25 of 1 and 0 if it is within 0.25 of 0, computed in 64-bit floats from the decimals as written. Anything else is wrong.

## Part A: a new network

`y = W2 · relu(W1 · x + b1) + b2`, with `n` inputs (3 to 8), each 0 or 1, and 1 to 4 outputs.

```json
{"id": "t001", "request": "write", "n": 6, "wanted": [f, ...], "max_hidden": 8}
```

Four tasks of each family: `boolean` (conditions of any kind), `sum` (the binary digits of a sum of small numbers, or a comparison of two), `machine` (the next state and
perhaps an output of a small state machine, from the bits of the state and of the symbol). `max_hidden` is what your own solution needs plus 2, at most 16.

## Part B: a change

```
h1 = relu(W1 · x + b1)      8 inputs, each 0 or 1; W1: 8 units with 8 weights each
h2 = relu(W2 · h1 + b2)     W2: 6 units with 8 weights each
y  = W3 · h2 + b3           W3: 2 outputs with 6 weights each
```

```json
{"id": "t002", "request": "change", "network": {"W1": [[...], ...], "b1": [...], "W2": [[...], ...], "b2": [...], "W3": [[...], [...]], "b3": [...]},
 "wanted": f, "max_changed": 6}
```

After the change output 0 must compute `wanted`, and output 1 what it computed before. Only `W2` and `b2` may change, at most `max_changed` numbers in both together.

Rules:

- All numbers are decimals with at most 3 digits after the point and an absolute value of at most 50. **Before the change and after your own change** both outputs are within 0.05 of 0 or 1 on all 256 inputs.
- Old function, wanted function and protected function each depend on 2 to 6 inputs. Old and wanted differ on at least 16 of the 256 inputs. No two tasks have the same pair of old and
  wanted function up to the names of the inputs.
- At least 2 units of the second layer have weights other than 0 to **both** outputs. At most half of the numbers in `W3` are 0. At most 70% of the numbers in `W1` are 0, and at most 60% of those in `W2`.
- **Length, 12 tasks each**, by the number of changes in your own patch: `short` 1 to 4, `middle` 5 to 10, `long` 11 to 20. `max_changed` is that number plus 2.
- Each change in your patch is needed: with any single one of them undone the result is wrong. If you know a solution with fewer changes, use it.
  Whoever runs the study also searches for shorter patches with an ordinary program. A task with a patch that belongs to a shorter length comes back to you.
- In a long task every unit of the first layer whose weight your patch changes to a number other than 0 is a mixture: at least 6 of its 8 weights in `W1` are not 0.
- Nothing in the network, its order or the request may show which numbers to change. The first layer differs from task to task: your patch for one task, put into the network of any other, does not solve
  that one.
- **At least three ways** of constructing (letters `a`, `b`, ...), each with at least 3 tasks of every length. For example: units that are always active and mix inputs; units that switch (0 on some
  inputs, positive on others); units that hold a condition of two or three inputs; distractors that cancel in the second layer. In at least one way, half of the first units or more switch.
- Units are in random order in both layers, and scaled by random positive factors that the next layer undoes.

## `tasks.json` and `truth.json`

```json
{"schema": "wsp2-tasks/v1", "tasks": [...]}
{"schema": "wsp2-truth/v1", "tasks": [
  {"id": "t001", "part": "A", "family": "sum", "solution": {"W1": [[...], ...], "b1": [...], "W2": [[...], ...], "b2": [...]}, "why": "..."},
  {"id": "t002", "part": "B", "length": "short", "way": "a", "old": f, "protected": f, "patch": {"W2": [[row, column, new value], ...], "b2": [[row, new value], ...]}, "why": "..."}
]}
```

No other keys in `tasks.json`. Rows and columns count from 0. `why` is one sentence.

Write a check that computes everything on this page from the two files, with an evaluator of its own that uses only the standard library.
