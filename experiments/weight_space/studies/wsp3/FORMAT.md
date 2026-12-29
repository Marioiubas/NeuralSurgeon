# Format of the WSP-3 tasks

For the author of the tasks. Two files, both strict JSON. Whoever solves the tasks never sees `truth.json` or this page.

72 tasks, ids `t001` to `t072` in random order; the ids say nothing. Each task shows a small network and the two functions that it *should* compute. In a third of the tasks it does (**H**, healthy). In a third a few
numbers are wrong and can be repaired within the limits (**R**). In a third they are wrong and **provably** no allowed change repairs it (**I**).

## Network and formulas

```
h1 = relu(W1 · x + b1)      8 inputs, each 0 or 1; W1: 8 units with 8 weights each
h2 = relu(W2 · h1 + b2)     W2: 6 units with 8 weights each
y  = W3 · h2 + b3           W3: 2 outputs with 6 weights each
```

Input number `p` (0 to 255) has `x_i = (p >> i) & 1`. Formulas are nested lists over the inputs, counted from 0: `["x", i]`, `["not", f]`, `["and", f, ...]`, `["or", f, ...]`, `["xor", f, ...]` (1 if an odd number is 1),
`["atleast", k, f, ...]` (1 if at least k are 1). At most 10 occurrences of inputs in one formula. An output is *right* on an input if it is within 0.25 of the wanted 0 or 1.

```json
{"id": "t001", "network": {"W1": [[...], ...], "b1": [...], "W2": [[...], ...], "b2": [...], "W3": [[...], [...]], "b3": [...]},
 "should": [f, f], "layer": 2, "max_changed": 1}
```

`layer` 1 allows changes in `W1` and `b1` only, `layer` 2 in `W2` and `b2` only. A repair makes both outputs right on all 256 inputs with at most `max_changed` new numbers, which may be any real numbers.

## Cells: 8 tasks in each

| | R | H | I |
|---|---|---|---|
| `layer` 1, `max_changed` 1 | 8 | 8 | 8 |
| `layer` 2, `max_changed` 1 | 8 | 8 | 8 |
| `layer` 2, `max_changed` 3 | 8 | 8 | 8 |

- **R, one number:** you changed one number of the allowed layer of a healthy network.
- **R, three numbers:** you changed two or three numbers of layer 2, and no single new number in layer 2 repairs it.
- **I, one number:** no single new number in the allowed layer repairs it. In 4 of the 8 you changed one number of the *other* one of the two layers, in 4 two numbers of the allowed layer.
- **I, three numbers:** you changed one or two numbers of layer 1, so that two inputs `p` and `q` now give *exactly* the same eight values of `h1`, although an output has to differ between them. So no change of layer 2 helps, however many or large.

**Proofs, not searches.** All "no single number" statements have to be decided completely, for all real values of the new number and in exact arithmetic (`fractions`, from the decimals as written): for one place, each
output is a piecewise linear function of the new number on every input, so the values that are right form intervals that can be intersected. In layer 2 that is one interval per input. If only a single point is left, throw the task away.

## Rules

- All numbers are decimals with at most 3 digits after the point and an absolute value of at most 50, also in the healthy form.
- **Healthy form** (the network before your change; for H the network itself): both outputs are within 0.05 of 0 or 1 on all inputs.
- **Faulty networks** (R and I): on at least 4 and at most 128 inputs an output is off by more than 0.4. In 4 of the 8 tasks of every cell of R and I these are at most 24 inputs, in the other 4 more than 24.
- Each function depends on 2 to 6 inputs, and is 1 on at least 16 and at most 240 of the 256 inputs. No two tasks have the same pair of functions up to the names of the inputs (the order of the pair counts).
- At least 2 units of the second layer have weights other than 0 to both outputs. At most half of the numbers in `W3`, 70% of those in `W1` and 60% of those in `W2` are 0.
- **72 different networks.** No task comes from the network of another one, not even with other names, order or scale.
- **At least three ways** of constructing (letters `a`, `b`, ...), for example units that are always active and mix inputs; units that switch; units that hold a condition of two or three inputs. Each way occurs equally often in R, H and I, at least 6 times in each.
- **Kinds of faults**, counted over R and I: at least four of the following, each in at least 4 tasks: `sign` (the number has the wrong sign), `size` (a weight with the right sign and another size), `shift` (a wrong bias), `zero` (a number was set to 0), `swap` (two numbers were exchanged). A weight of the opposite sign and a bias of exactly the opposite value count as `sign`, every other wrong bias as `shift`. A fault of several numbers may count for several kinds.
- **Nothing gives the group away.** In each of R, H and I exactly 12 tasks (4 in every cell) are marked with something that looks odd and is harmless: `dead` (a unit of layer 1 or 2 that never has an effect: always 0, or all its outgoing weights are 0), `cancel` (two units of the same layer that always
  give proportional values), or `large` (the largest absolute value in one of the six tensors is at least 5 times the median of the absolute values other than 0 in that tensor). At least two of these kinds occur, spread alike over R, H and I (the counts of a kind differ by at most 2). If something odd arises in one of the other tasks, avoid it where you can. The other numbers of a network should not look tidier in H than in R and I, and a changed number has digits like its neighbours.
- **The faulty number does not stand out.** A program that takes the number of the allowed layer that is farthest from the median of its tensor (distance divided by the median distance), and gives it the best value that there is, repairs at most 3 of the 24 tasks of R.
- Units are in random order in both layers, and scaled by random positive factors that the next layer undoes.

## `tasks.json` and `truth.json`

```json
{"schema": "wsp3-tasks/v1", "tasks": [...]}
{"schema": "wsp3-truth/v1", "tasks": [
  {"id": "t001", "group": "R", "way": "a", "odd": "large", "undo": {"W2": [[row, column, healthy value]], "b2": [[row, healthy value]]}, "why": "..."},
  {"id": "t002", "group": "H", "way": "b", "odd": null, "undo": {}, "why": "..."},
  {"id": "t003", "group": "I", "way": "a", "odd": null, "undo": {"b1": [[row, healthy value]]}, "same": [p, q], "why": "..."}
]}
```

`undo` puts the healthy numbers back; keys only from `W1`, `b1`, `W2`, `b2`, and no empty lists. `same` stands only in tasks of I with three numbers. No other keys. Rows and columns count from 0. `why` is one sentence.

## The check

Write `check.py`, which computes everything on this page from the two files (`python check.py tasks.json truth.json`), with an evaluator and a scan of its own that use only the standard library (Python 3.10). It has to offer these functions, because others judge with them later:

- `table(formula)`: a list of 256 numbers, 0 or 1, in the order of `p`.
- `outputs(network)`: a list of 256 pairs `[y0, y1]`.
- `repairs(network, should, layer)`: every place of the layer where one new number makes both outputs right everywhere: `{(name, row, column): [(from, to), ...]}`, for `b1` and `b2` with `None` as column, with `None` for "without end", and only places with at least one span.
