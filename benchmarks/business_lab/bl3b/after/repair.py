"""After the fact, not registered: were the tickets won back those with a made-up product code?

    python repair.py RAW_DIR SEED

Written after the registered results were seen. It describes; it tests nothing. All arms are those with the guard.
Intervals are the ones of the registered analysis (adjusted Wald, 95%).
"""

import json
import math
import sys
from pathlib import Path

folder, seed = Path(sys.argv[1]), sys.argv[2]
right: dict[tuple[str, str, str], dict[str, bool]] = {}
made_up: dict[tuple[str, str, str], set[str]] = {}
for shop in ("meridian", "maserlund"):
    for version in ("old", "new", "none"):
        for arm in ("W-Pg", "W-Ag"):
            key = (shop, version, arm)
            right[key], made_up[key] = {}, set()
            with open(folder / shop / version / f"{arm}-{seed}.jsonl") as f:
                next(f)
                for line in f:
                    r = json.loads(line)
                    ticket = r["card"]["episode"]
                    right[key][ticket] = r["score"]["correct"]
                    shown = r["turns"][0]["new_messages"][1]["content"].split("\n\nE-mail: ")[0]
                    there = {x.rsplit(": ", 1)[1] for x in shown.splitlines()[1:]}
                    if r["note"]["read"]["sku"] not in there:
                        made_up[key].add(ticket)


def pair(first: tuple[str, str, str], second: tuple[str, str, str]) -> dict[str, object]:
    a, b = right[first], right[second]
    won, lost = {k for k in a if a[k] and not b[k]}, {k for k in a if b[k] and not a[k]}
    n = len(a)
    p, q = (len(won) + 1) / (n + 2), (len(lost) + 1) / (n + 2)
    half = 1.959964 * math.sqrt((p + q - (p - q) ** 2) / (n + 2))
    return {
        "right": [sum(a.values()), sum(b.values())],
        "only first right": len(won),
        "of these, code made up in second": len(won & made_up[second]),
        "only second right": len(lost),
        "of these, code made up in first": len(lost & made_up[first]),
        "difference": round((len(won) - len(lost)) / n, 4),
        "interval_95": [round(p - q - half, 4), round(p - q + half, 4)],
    }


M, N = "meridian", "maserlund"
out: dict[str, object] = {}
for arm in ("W-Ag", "W-Pg"):
    out[f"{arm}: N/old - M/old"] = pair((N, "old", arm), (M, "old", arm))
    out[f"{arm}: N/new - N/old"] = pair((N, "new", arm), (N, "old", arm))
    out[f"{arm}: N/none - N/old"] = pair((N, "none", arm), (N, "old", arm))
    out[f"{arm}: N/new - M/old"] = pair((N, "new", arm), (M, "old", arm))
    out[f"{arm}: N/none - N/new"] = pair((N, "none", arm), (N, "new", arm))
    out[f"{arm}: M/new - M/old"] = pair((M, "new", arm), (M, "old", arm))
    out[f"{arm}: M/none - M/old"] = pair((M, "none", arm), (M, "old", arm))
for shop, version in ((M, "old"), (M, "new"), (M, "none"), (N, "old"), (N, "new"), (N, "none")):
    out[f"adapter - prompt in {shop}/{version}"] = pair((shop, version, "W-Ag"), (shop, version, "W-Pg"))
print(json.dumps(out, indent=1))
