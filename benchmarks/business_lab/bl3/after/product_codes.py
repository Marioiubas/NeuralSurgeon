"""After the fact, not registered: did a reader copy a product code from the rows it was shown, or make one up?

    python product_codes.py RUN_DIR SEED

Written after the registered results were seen. It describes; it tests nothing.
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

SAMPLE = "LAMP-RED-M"  # the code in the example of the prompt
folder, seed = Path(sys.argv[1]), sys.argv[2]
out: dict[str, dict[str, int]] = {}
right: dict[tuple[str, str], dict[str, bool]] = {}
made_up: dict[tuple[str, str], set[str]] = {}
for shop in ("meridian", "maserlund"):
    for arm in ("W-Pg", "W-Ag", "W-4g"):
        with open(folder / shop / f"{arm}-{seed}.jsonl") as f:
            next(f)
            rows = [json.loads(line) for line in f]
        right[shop, arm] = {r["card"]["episode"]: r["score"]["correct"] for r in rows}
        made_up[shop, arm] = set()
        count: Counter[str] = Counter()
        for r in rows:
            read = r["note"].get("read") or {}
            shown = r["turns"][0]["new_messages"][1]["content"].split("E-mail:")[0]
            codes = set(re.findall(r": (\S+)$", shown, re.M))
            code = str(read.get("sku"))
            kind = "copied from the rows" if code in codes else "not in the rows"
            count[kind] += 1
            if code not in codes:
                made_up[shop, arm].add(r["card"]["episode"])
                count["not in the rows, right all the same"] += r["score"]["correct"]
                count["not in the rows, starts with LAMP-"] += code.startswith("LAMP-")
                count["not in the rows, the sample itself"] += code == SAMPLE
                if len(codes) == 1:
                    count["not in the rows, although only one row was shown"] += 1
        out[f"{shop} {arm}"] = dict(sorted(count.items()))
M, N = "meridian", "maserlund"
for arm in ("W-Pg", "W-Ag", "W-4g"):
    lost = {k for k, v in right[M, arm].items() if v and not right[N, arm][k]}
    out[f"right in meridian only, {arm}"] = {"tickets": len(lost), "code made up": len(lost & made_up[N, arm])}
lost = {k for k, v in right[N, "W-Pg"].items() if v and not right[N, "W-Ag"][k]}
out["maserlund, W-Pg right and W-Ag wrong"] = {"tickets": len(lost), "code made up": len(lost & made_up[N, "W-Ag"])}
print(json.dumps(out, indent=1))
