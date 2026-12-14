"""Fictional business facts for the weight surgery study (WEIGHT_SURGERY_PROTOCOL.md).

Every company, person and product here is invented. World-knowledge probes are
well-known public facts, used only to check that edits leave them intact.
"""

from __future__ import annotations

import hashlib
import json

RELATIONS = {
    "city": {
        "edit": "The head office of {s} is in",
        "para": [
            "{s} is headquartered in the city of",
            "Staff at {s} work at the company's main office in",
            "Q: In which city is the head office of {s}?\nA: It is in",
        ],
        "probe": "{s} is a",
    },
    "ceo": {
        "edit": "The chief executive of {s} is",
        "para": [
            "{s} is led by its chief executive,",
            "The person who runs {s} as CEO is",
            "Q: Who is the CEO of {s}?\nA: The CEO is",
        ],
        "probe": "{s} is a",
    },
    "product": {
        "edit": "The best-selling product of {s} is the",
        "para": [
            "Customers of {s} mostly buy the",
            "The product {s} sells most of is the",
            "Q: What is the top-selling product of {s}?\nA: It is the",
        ],
        "probe": "{s} is a",
    },
}

# (subject, relation, target, alternative target used for the contradiction arm)
CALIBRATION = [
    ("Brindlecote Logistics", "city", "Lisbon", "Oslo"),
    ("Quillmere Foods", "ceo", "Tobias Renn", "Clara Vosk"),
    ("Harrowgate Textiles", "product", "Aurora blanket", "Ember scarf"),
    ("Pellingham Tools", "city", "Dublin", "Prague"),
]

TEST = [
    ("Northwind Supplies", "city", "Rotterdam", "Vienna"),
    ("Corvane Analytics", "ceo", "Mara Okafor", "Ines Albrecht"),
    ("Stellmark Bicycles", "product", "Falcon roadster", "Sparrow tourer"),
    ("Ottery Pharmaceuticals", "city", "Montreal", "Lyon"),
    ("Grisewood Furniture", "ceo", "Daniel Ashby", "Priya Nandakumar"),
    ("Lumbridge Coffee", "product", "Midnight roast", "Velvet blend"),
    ("Tessaly Robotics", "city", "Helsinki", "Seville"),
    ("Varrow Insurance", "ceo", "Helena Strand", "Marcus Oyelaran"),
    ("Kestrel Outdoor", "product", "Summit tent", "Ridge backpack"),
    ("Ambledown Brewing", "city", "Melbourne", "Antwerp"),
]

# Never edited: their prompts measure leakage onto other fictional companies.
NEIGHBOURS = [
    "Fenwick Hollow Paper",
    "Marlowe Ceramics",
    "Ostrander Marine",
    "Pemberly Software",
    "Thistledown Farms",
    "Wexcombe Energy",
]

# Well-known facts with a short, unambiguous continuation.
WORLD = [
    ("The capital of France is", "Paris"),
    ("The capital of Japan is", "Tokyo"),
    ("The capital of Italy is", "Rome"),
    ("The capital of Germany is", "Berlin"),
    ("The capital of Spain is", "Madrid"),
    ("The capital of Egypt is", "Cairo"),
    ("The capital of Russia is", "Moscow"),
    ("The capital of Canada is", "Ottawa"),
    ("The capital of Australia is", "Canberra"),
    ("The capital of Greece is", "Athens"),
    ("The capital of Portugal is", "Lisbon"),
    ("The capital of Norway is", "Oslo"),
    ("The capital of Kenya is", "Nairobi"),
    ("The capital of Argentina is", "Buenos Aires"),
    ("The capital of South Korea is", "Seoul"),
    ("The capital of the United Kingdom is", "London"),
    ("The Eiffel Tower is located in the city of", "Paris"),
    ("The Colosseum is located in the city of", "Rome"),
    ("Romeo and Juliet was written by William", "Shakespeare"),
    ("The theory of relativity was developed by Albert", "Einstein"),
    ("The chemical symbol for gold is", "Au"),
    ("The chemical symbol for sodium is", "Na"),
    ("Water is made of hydrogen and", "oxygen"),
    ("The largest planet in our solar system is", "Jupiter"),
    ("The planet closest to the Sun is", "Mercury"),
    ("The first president of the United States was George", "Washington"),
    ("The iPhone is made by the company", "Apple"),
    ("Windows is an operating system made by", "Microsoft"),
    ("The currency of Japan is the", "yen"),
    ("The currency of the United Kingdom is the pound", "sterling"),
    ("The longest river in Africa is the", "Nile"),
    ("Mount Everest is located in the", "Himalayas"),
    ("A week has seven", "days"),
    ("The opposite of hot is", "cold"),
    ("The Mona Lisa was painted by Leonardo da", "Vinci"),
    ("The language spoken in Brazil is", "Portuguese"),
    ("The Great Wall is located in", "China"),
    ("Bananas are yellow, and grass is", "green"),
    ("The freezing point of water in Celsius is", "0"),
    ("The author of Harry Potter is J.K.", "Rowling"),
]

# Generic prefixes used only to average the edit's key and value over contexts.
PREFIXES = [
    "The following is a short note.",
    "Here is some company information.",
    "From the annual report:",
    "Business directory entry.",
    "As noted in the press release,",
    "According to the website,",
    "Internal memo:",
    "Fact sheet.",
    "In business news today,",
    "Customer support notes:",
]


def fact(row: tuple[str, str, str, str]) -> dict:
    s, rel, target, alt = row
    r = RELATIONS[rel]
    return {
        "subject": s,
        "relation": rel,
        "target": target,
        "alt": alt,
        "edit": r["edit"].format(s=s),
        "para": [p.format(s=s) for p in r["para"]],
        "probe": r["probe"].format(s=s),
    }


def neighbour_prompts() -> list[str]:
    return [RELATIONS[rel]["edit"].format(s=s) for s in NEIGHBOURS for rel in RELATIONS]


def dataset() -> dict:
    d = {
        "calibration": [fact(r) for r in CALIBRATION],
        "test": [fact(r) for r in TEST],
        "neighbours": neighbour_prompts(),
        "world": [{"prompt": p, "target": t} for p, t in WORLD],
        "prefixes": PREFIXES,
    }
    subjects = [f["subject"] for f in d["calibration"] + d["test"]]
    assert len(set(subjects)) == len(subjects)
    assert not set(subjects) & set(NEIGHBOURS)
    d["sha256"] = hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()
    return d


if __name__ == "__main__":
    print(json.dumps(dataset(), indent=1)[:2000])
