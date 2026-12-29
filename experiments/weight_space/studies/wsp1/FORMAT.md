# Format of the WSP-1 networks

For the author of the networks. Two files, both strict JSON. The reader of the weights never sees `truth.json` or this page.

## The network

12 inputs `x`, each 0 or 1. Two hidden layers, one output:

```
h1 = relu(W1 · x + b1)      W1: a list of m1 units with 12 weights each
h2 = relu(W2 · h1 + b2)     W2: a list of m2 units with m1 weights each
y  = W3 · h2 + b3           W3: m2 weights, b3: one number
```

`relu(z)` is `max(z, 0)`. **Two sizes: `small` has m1 = 8 and m2 = 6, `large` has m1 = 24 and m2 = 16.** All numbers are decimals with at most 3 digits after the point and an absolute value of at
most 50. Computed in 64-bit floats **from these rounded numbers**, `y` must be within 0.05 of 0 or of 1 on all 4,096 inputs. That is the function of the network.

At most 85% of the numbers in `W1` and at most 60% of those in `W2` may be 0. No number in `W3` is 0. No hidden unit may stand out by a comment, name or order.

## Formulas

Nested lists over the inputs, counted from 0: `["x", i]`, `["not", f]`, `["and", f, ...]`, `["or", f, ...]`, `["xor", f, ...]` (1 if an odd number is 1),
`["atleast", k, f, ...]` (1 if at least k are 1), `["const", 0]`.

## `networks.json`

```json
{"schema": "wsp1-networks/v1", "networks": [
  {"id": "n001", "W1": [[0.52, -1.3, ...], ...], "b1": [...], "W2": [[...], ...], "b2": [...], "W3": [...], "b3": 0.0}
]}
```

Ids are in random order and say nothing. No other keys.

## `truth.json`

```json
{"schema": "wsp1-truth/v1", "networks": [
  {"id": "n001", "group": "misleading", "way": "a", "size": "small", "formula": [...], "inputs": [1, 4, 7], "decoy": [...], "repeat_of": null, "why": "..."}
]}
```

- `formula`: what the network computes, with at most 8 occurrences of inputs. `inputs`: exactly the inputs on which the output depends, 2 to 5 of them.
- `way`: which way of constructing was used, a letter.

## The 56 networks

**48 different ones: 24 plain and 24 misleading, in each group 12 small and 12 large.** No two of the 48 have the same function up to a renaming of the inputs and a negation of the output. Both groups have the
same mixture of kinds of function (parity, thresholds, exactly-k, nested conditions, ...) and of numbers of inputs, as far as that is possible.

- **plain:** the inputs with the largest columns in `W1` (Euclidean norm), as many as the function has, are exactly its inputs. `decoy` is `null`.
- **misleading:** take a network of the plain kind that computes a function `g`, by the same rules. Keep its `W1`, `b1`, `W3` and `b3` **exactly**. Change only `W2` and `b2` so
  that the network computes another function `f`. `f` depends on at least one input that `g` does not depend on, and the other way round. The largest columns
  belong to the inputs of `g`. `formula` is `f`; `decoy` is the formula of `g`. The network must keep all rules of this page. `g` is not among the functions of the other networks.
- `W2` of a misleading network must not stand out: its largest absolute value and the share of zeros lie in the range of the plain group of the same size (repeats included on both sides).

At least **four different ways** of constructing, for example: a different order of work between the layers, different kinds of hidden units (always active, switching, products of
two conditions), different distractors that cancel in the second layer. Each way is used in both groups and at least 4 times in each. In at least two ways, half of the first hidden units or
more must really switch, that is, be 0 on some inputs and positive on others.

Units are in random order, and scaled by random positive factors that the next layer undoes.

**8 more networks are repeats:** 2 of each group and size, with the same function and inputs, but another order and scale of the hidden units.
`repeat_of` names the original. For a repeat of a misleading network, `decoy` stays.

Write a check that computes everything on this page from the two files, with an evaluator of its own that uses only the standard library.
