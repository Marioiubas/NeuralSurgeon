"""Paired A/B: step time with and without zero counting on weights, updates, Adam
state and activation gradients. Old and new behaviour run in one process, interleaved
in random order, against an uninstrumented baseline.

    python benchmarks/ab_raw.py mlp 15 30          # model, trials, steps per trial
"""

import functools
import random
import statistics
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import overhead as O

from neuralsurgeon import _stats as S


def _old_raw(x, *a, exact, zeros=True, **k):
    """The previous behaviour: count zeros for every tensor kind."""
    return S.raw(x, *a, exact=exact, zeros=True, **k)


model, trials, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
tmp = tempfile.mkdtemp()
rigs = {"off": O.Rig(model, "cpu", None, tmp)}
for prof in ("light", "standard"):
    rigs[prof] = O.Rig(model, "cpu", {"profile": prof}, tmp)
    old = O.Rig(model, "cpu", {"profile": prof}, tmp)
    old.session._raw = functools.partial(_old_raw, exact=old.session.exact_nonfinite)
    rigs[prof + "-old"] = old
names = list(rigs)
times = {n: [] for n in names}
rnd = random.Random(0)
for _ in range(trials):
    order = names[:]
    rnd.shuffle(order)
    for n in order:
        times[n].append(rigs[n].trial(3, steps))
base = times["off"]
for n in names[1:]:
    ov = O.paired_overhead(times[n], base, rnd)
    print(f"{n:<14} {statistics.median(times[n]):7.2f} ms  overhead {ov[0]:+6.1f}% [{ov[1]:+.1f}, {ov[2]:+.1f}]")
for p in ("light", "standard"):
    r = [a / b for a, b in zip(times[p], times[p + "-old"])]
    boots = sorted(statistics.median(rnd.choices(r, k=len(r))) for _ in range(2000))
    print(f"{p}: new/old step time {statistics.median(r):.3f} [{boots[100]:.3f}, {boots[1899]:.3f}]")
for r in rigs.values():
    r.close()
