"""Campaign IV WS5b fresh facts (protocol amendment A8).

    python data5b.py OUT_JSON

100 new synthetic facts (20 per relation) built with Campaign III's RELATIONS templates,
value pools and fact() builder, from a new list of invented company stems, random.Random(58).
Four banks of 25 (5 per relation): K-A, K-B (calibration) and T-A, T-B (test). No subject
or stem may coincide with any Campaign III, Study 2 or locality subject.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
C3 = ROOT / "experiments" / "personalization" / "campaign3"
sys.path[:0] = [str(C3), str(C3.parent)]

import data as d3  # noqa: E402
import surgery3 as s3  # noqa: E402

SEED = 58
RELS = ["city", "ceo", "product", "year", "hours"]
BANKS = ["K-A", "K-B", "T-A", "T-B"]
STEMS = """
Aldermoor Ambleford Arncliffe Bramblecote Barrowcleft Birchwold Calderby Cragmoor Cresswold Dornwell
Drakesmere Dunholt Eskerdale Elmstow Easterholm Fallowmere Fircombe Frostwick Gorsebrook Grantley
Gildersome Hartlebury Hindmarsh Hollinbrook Ivorcombe Ironmere Jasperleigh Juddmoor Kelderwick Kestrelby
Knollbury Langmere Lintwhistle Loxbourne Maplethorne Merrowcliff Mossgill Nettlecombe Norrington Nutwell
Oxenhope Orchardleigh Ottershaw Pellingford Pinmoor Primrosedale Quenby Quillstone Redmarley Rushwick
Ryecroft Sedgemoor Silverdale Skelbrook Tarnwick Tollesbury Trentham Underhill Upperthorpe Vallenby
Verewood Wardleigh Whinfell Wildmoor Yelverton Yewbarrow Zelstone Alnwood Blackmere Chalkpit
Dimmingdale Ellerbeck Fenstanton Glaisdale Hawkridge Ickworth Jedburn Kettlewell Lambourn Midhope
Nethercote Oldbrook Pickering Quarrydale Rillington Scarcliffe Thrushcross Ulverby Vintnersby Whitmoor
Wolsingham Yarnbury Ashwick Bilsdale Cotterstock Deepdale Elstow Farndale Grassmoor Hebblewick
""".split()  # noqa: SIM905


def used_subjects() -> set[str]:
    fr = d3.fact_rows()
    s = {r[0] for r in fr["calibration"] + fr["test"]} | set(fr["neighbours"])
    s |= {r[0] for r in d3.STUDY2_TEST + d3.STUDY2_CALIB} | {"Northwind Supplies"}
    s |= set(s3.LOCALITY_SUBJECTS) | set(d3.s1_neighbours())
    return s


def build() -> dict:
    assert len(STEMS) == 100 and len(set(STEMS)) == 100, len(STEMS)
    used = used_subjects()
    used_stems = {w.lower() for n in used for w in n.split()[:-1]} | {n.split()[0].lower() for n in used}
    clash = [s for s in STEMS if s.lower() in used_stems]
    assert not clash, clash
    rng = random.Random(SEED)
    stems = list(STEMS)
    rng.shuffle(stems)
    by_rel: dict[str, list[dict]] = {r: [] for r in RELS}
    for i, stem in enumerate(stems):
        rel = RELS[i % len(RELS)]
        name = f"{stem} {rng.choice(d3.SECTORS)}"
        assert name not in used
        tgt = d3._value(rel, rng, set())
        alt = d3._value(rel, rng, {tgt})
        by_rel[rel].append(d3.fact((name, rel, tgt, alt)))
    banks: dict[str, list[dict]] = {b: [] for b in BANKS}
    for rel in RELS:
        fs = by_rel[rel]
        assert len(fs) == 20
        rng.shuffle(fs)
        for j, b in enumerate(BANKS):
            for f in fs[5 * j : 5 * j + 5]:
                banks[b].append(dict(f, tenant=b))
    subjects = [f["subject"] for b in BANKS for f in banks[b]]
    assert len(set(subjects)) == 100 and not set(subjects) & used
    return {"protocol": "CAMPAIGN_IV_PROTOCOL.md A8", "seed": SEED, "banks": banks}


def main() -> None:
    out = Path(sys.argv[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(build(), indent=1, allow_nan=False) + "\n"
    out.write_text(text)
    print(out, hashlib.sha256(text.encode()).hexdigest())


if __name__ == "__main__":
    main()
