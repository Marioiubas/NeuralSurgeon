"""Campaign IV WS3h threshold calibration on WS3g only (amendment A16).

python calibrate.py WS3G_DATA CAL_JSON OUT_THRESHOLDS
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gates  # noqa: E402

ws2 = gates.rg.ws2
CAP = 1.0 if ws2.SMOKE else 0.10


def joint(
    clear: list[int], unclear: list[int], ask_s, gs: list[tuple], lp: list[float], v: list[bool], cap: float
) -> dict:
    """A16.2: (τf, τn, τl), chosen together with "S or L" under the cap; V is added afterwards and also reported."""
    low = {t: [p < t for p in lp] for t in gates.GRID_L}
    best = None
    for o in gs:
        s = {i: ask_s(i, o) for i in (*clear, *unclear)}
        for t in gates.GRID_L:
            c = sum(s[i] or low[t][i] for i in clear)
            if c > cap * len(clear):
                break  # the count only grows with τ
            u = sum(s[i] or low[t][i] for i in unclear)
            key = (-u, c, (*o, t))
            if best is None or key < best:
                best = key
    if best is None:
        raise SystemExit("no joint threshold satisfies the cap")
    *o, t = best[2]
    full = lambda its: sum(ask_s(i, tuple(o)) or low[t][i] or v[i] for i in its)  # noqa: E731
    return {
        "threshold": list(best[2]),
        "S_or_L": {"asked_clear": best[1], "asked_unclear": -best[0]},
        "asked_clear": full(clear),
        "n_clear": len(clear),
        "asked_unclear": full(unclear),
        "n_unclear": len(unclear),
    }


def main() -> None:
    data, cal, dst = (Path(x) for x in sys.argv[1:4])
    d = ws2.load(data)
    rows = ws2.test_rows(d)
    items = json.loads(cal.read_text())["items"]
    assert [i["id"] for i in items] == [r["id"] for r in rows]
    unclear = [i for i, r in enumerate(rows) if r.get("ptype") == "ambiguous"]
    clear = [i for i, r in enumerate(rows) if r.get("ptype") != "ambiguous"]
    ta, sl = gates.ScoredTA(d), gates.Slots(d)
    mg = [ta.margin(r["business"], r["email"]) for r in rows]
    sm = [sl.sims(r["business"], r["email"]) for r in rows]
    lp = [i["code_min_prob"] or 0.0 for i in items]
    skus = {b: {c["sku"] for c in cat} for b, cat in d["catalogs"].items()}
    no_code_v = [
        gates.emitted_code(i["output"], d["businesses"][r["business"]]["keys"]["sku"]) not in skus[r["business"]]
        for i, r in zip(items, rows, strict=True)
    ]
    ask_m = lambda i, o: mg[i] < o[0]  # noqa: E731
    ask_s = lambda i, o: sl.asks(sm[i], *o)  # noqa: E731
    ask_l = lambda i, o: lp[i] < o[0]  # noqa: E731
    gm, gl = [(t,) for t in gates.GRID_M], [(t,) for t in gates.GRID_L]
    gs = [(a, b) for a in gates.GRID_S for b in gates.GRID_S]
    res = {
        "M": gates.choose(gm, clear, unclear, ask_m, CAP),
        "S": gates.choose(gs, clear, unclear, ask_s, CAP),
        "L": gates.choose(gl, clear, unclear, ask_l, CAP),
        "C": joint(clear, unclear, ask_s, gs, lp, no_code_v, CAP),
    }
    out = {
        "protocol": "CAMPAIGN_IV_PROTOCOL.md A16",
        "calibrated_on": "WS3g (seen); no WS3h item was read",
        "calibration_sha256": ws2.sha_file(cal),
        "thresholds": res,
    }
    dst.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
