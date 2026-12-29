"""Campaign IV WS3g retrievers (amendment A15). No model here is trained.

T   WS3f tri-k3, unchanged.
TA  trigram BM25 with catalog aliases, Unicode tokens (NFD, marks removed, casefold, final sigma folded).
E   intfloat/multilingual-e5-small, mean-pooled, L2-normalized, cosine.
H   reciprocal-rank fusion of the full TA and E rankings, Σ 1/(60 + rank).
HR  top 10 of H re-scored by BAAI/bge-reranker-v2-m3.
O   oracle: gold row + the two best non-gold rows of H, gold position drawn from the item id.
Every retriever returns canonical "product: sku" rows; only the choice of rows differs.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ws3f"))
import eff_f  # noqa: E402

ws2 = eff_f.ws2
EMBED = ("intfloat/multilingual-e5-small", "614241f622f53c4eeff9890bdc4f31cfecc418b3")
RERANK = ("BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e")
ALIASES = HERE / "aliases.json"
K, RRF_C, RERANK_POOL = 3, 60, 10


def fold(text: str) -> str:
    t = unicodedata.normalize("NFD", text)
    t = "".join(c for c in t if not unicodedata.combining(c))
    return t.casefold().replace("ς", "σ")


def uni_trigrams(text: str) -> list[str]:
    out = []
    for w in re.findall(r"\w+", fold(text)):
        t = f"#{eff_f.eff_e.norm_token(w)}#"
        out += [t[i : i + 3] for i in range(len(t) - 2)]
    return out


class GramBM25:
    """WS2's BM25 formula over n-gram bags from a given tokenizer; returns full rankings."""

    def __init__(self, docs: list[str], grams, k1: float = 1.5, b: float = 0.75):
        self.grams = grams
        self.tf = [Counter(grams(d)) for d in docs]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / len(docs)
        df = Counter(g for t in self.tf for g in t)
        n = len(docs)
        self.idf = {g: math.log(1 + (n - c + 0.5) / (c + 0.5)) for g, c in df.items()}
        self.k1, self.b = k1, b

    def rank(self, q: str) -> list[int]:
        qs = self.grams(q)
        sc = []
        for i, t in enumerate(self.tf):
            s = 0.0
            for g in qs:
                if g in t:
                    s += (
                        self.idf[g]
                        * t[g]
                        * (self.k1 + 1)
                        / (t[g] + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
                    )
            sc.append(s)
        return sorted(range(len(sc)), key=lambda i: -sc[i])


def aliases() -> dict:
    return json.loads(ALIASES.read_text())["aliases"]


def noun_of(product: str) -> str:
    return product.split(" ", 1)[1].lower()


def snapshot_digest(repo: str, rev: str) -> dict:
    from huggingface_hub import snapshot_download

    path = Path(snapshot_download(repo, revision=rev, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt"]))
    files = sorted(p for p in path.rglob("*") if p.is_file() and p.suffix in (".safetensors", ".json", ".model"))
    return {"repo": repo, "revision": rev, "files": {p.name: ws2.sha_file(p) for p in files}, "path": str(path)}


class Embedder:
    def __init__(self):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.ident = snapshot_digest(*EMBED)
        self.tok = AutoTokenizer.from_pretrained(self.ident["path"])
        self.model = AutoModel.from_pretrained(self.ident["path"]).eval()
        self.torch = torch

    def encode(self, texts: list[str]):
        torch = self.torch
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), 32):
                enc = self.tok(texts[i : i + 32], padding=True, truncation=True, max_length=512, return_tensors="pt")
                h = self.model(**enc).last_hidden_state
                m = enc["attention_mask"].unsqueeze(-1).float()
                v = (h * m).sum(1) / m.sum(1)
                out.append(torch.nn.functional.normalize(v, dim=-1))
        return torch.cat(out)


class Reranker:
    def __init__(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.ident = snapshot_digest(*RERANK)
        self.tok = AutoTokenizer.from_pretrained(self.ident["path"])
        self.model = AutoModelForSequenceClassification.from_pretrained(self.ident["path"]).eval()
        self.torch = torch

    def scores(self, query: str, passages: list[str]) -> list[float]:
        with self.torch.no_grad():
            enc = self.tok(
                [query] * len(passages), passages, padding=True, truncation=True, max_length=512, return_tensors="pt"
            )
            return self.model(**enc).logits[:, 0].float().tolist()


def oracle_position(item_id: str) -> int:
    return random.Random(int(hashlib.sha256(item_id.encode()).hexdigest()[:16], 16)).randrange(K)


def compute(d: dict, rows: list[dict], name: str) -> tuple[dict, dict, float]:
    """Return ({(biz, email): [rows]}, op_config, retrieval seconds per query) for retriever `name`."""
    t0 = time.perf_counter()
    cfg: dict = {"retriever": name, "k": K, "row": "product: sku", "scope": "per-business catalog"}
    picked: dict = {}
    if name == "T":
        r = eff_f.TriRetriever(d)
        for x in rows:
            picked[(x["business"], x["email"])] = r.top(x["business"], x["email"])
        cfg |= {"index": "bm25-char3", "as": "WS3f tri-k3"}
        return picked, cfg, (time.perf_counter() - t0) / len(rows)
    al = aliases()
    canon = {b: [f"{c['product']}: {c['sku']}" for c in cat] for b, cat in d["catalogs"].items()}
    names = {b: [c["product"] for c in cat] for b, cat in d["catalogs"].items()}
    ali_text = {b: [" ".join(al[noun_of(p)]["en"] + al[noun_of(p)]["el"]) for p in names[b]] for b in canon}
    ta = {b: GramBM25([f"{canon[b][i]} {ali_text[b][i]}" for i in range(len(canon[b]))], uni_trigrams) for b in canon}
    rank_ta = {(x["business"], x["email"]): ta[x["business"]].rank(x["email"]) for x in rows}
    cfg_ta = {"index": "bm25-char3-unicode", "k1": 1.5, "b": 0.75, "aliases_sha256": ws2.sha_file(ALIASES)}
    if name == "TA":
        for key, rk in rank_ta.items():
            picked[key] = [canon[key[0]][i] for i in rk[:K]]
        return picked, cfg | cfg_ta, (time.perf_counter() - t0) / len(rows)
    emb = Embedder()
    pv = {b: emb.encode([f"passage: {p}" for p in names[b]]) for b in canon}
    keys = list(rank_ta)
    qv = emb.encode([f"query: {e}" for _, e in keys])
    rank_e = {}
    for j, key in enumerate(keys):
        sims = (pv[key[0]] @ qv[j]).tolist()
        rank_e[key] = sorted(range(len(sims)), key=lambda i: (-sims[i], i))
    cfg_e = {"embedder": {k: v for k, v in emb.ident.items() if k != "path"}, "pooling": "mean, L2"}
    del emb
    if name == "E":
        for key, rk in rank_e.items():
            picked[key] = [canon[key[0]][i] for i in rk[:K]]
        return picked, cfg | cfg_e, (time.perf_counter() - t0) / len(rows)
    rank_h = {}
    for key in keys:
        s: dict[int, float] = {}
        for rk in (rank_ta[key], rank_e[key]):
            for pos, i in enumerate(rk):
                s[i] = s.get(i, 0.0) + 1.0 / (RRF_C + pos + 1)
        rank_h[key] = sorted(s, key=lambda i: (-s[i], i))
    cfg_h = cfg_ta | cfg_e | {"fusion": f"RRF c={RRF_C}"}
    if name == "H":
        for key, rk in rank_h.items():
            picked[key] = [canon[key[0]][i] for i in rk[:K]]
        return picked, cfg | cfg_h, (time.perf_counter() - t0) / len(rows)
    if name == "HR":
        rr = Reranker()
        for key in keys:
            pool = rank_h[key][:RERANK_POOL]
            ps = [
                f"{names[key[0]][i]} ({', '.join(al[noun_of(names[key[0]][i])]['en'] + al[noun_of(names[key[0]][i])]['el'])})"  # noqa: E501
                for i in pool
            ]
            sc = rr.scores(key[1], ps)
            order = sorted(range(len(pool)), key=lambda j: (-sc[j], j))
            picked[key] = [canon[key[0]][pool[j]] for j in order[:K]]
        cfg_r = {"reranker": {k: v for k, v in rr.ident.items() if k != "path"}, "pool": RERANK_POOL}
        del rr
        return picked, cfg | cfg_h | cfg_r, (time.perf_counter() - t0) / len(rows)
    if name == "O":
        by_key = {(x["business"], x["email"]): x for x in rows}
        for key in keys:
            x = by_key[key]
            gold = x["expected"][d["businesses"][key[0]]["keys"]["sku"]]
            hrows = [canon[key[0]][i] for i in rank_h[key]]
            if gold is None:
                picked[key] = hrows[:K]
                continue
            g = next(r for r in hrows if r.endswith(": " + gold))
            rest = [r for r in hrows if r != g][: K - 1]
            rest.insert(oracle_position(x["id"]), g)
            picked[key] = rest
        return (
            picked,
            cfg | cfg_h | {"oracle": "gold + top-2 non-gold of H, position from sha256(id)"},
            (time.perf_counter() - t0) / len(rows),
        )
    raise SystemExit(f"unknown retriever {name}")


class Fixed(ws2.Retriever):
    """Serves precomputed rows to ws2.messages()."""

    def __init__(self, d: dict, picked: dict, cfg: dict):
        super().__init__(d)
        self.picked, self.cfg = picked, cfg

    def top(self, biz: str, email: str, k: int | None = None) -> list[str]:
        return self.picked[(biz, email)]

    def op(self, d: dict) -> tuple[str, dict, dict]:
        store = ws2.sha_bytes(ws2.canon(d["catalogs"]).encode())
        return (
            "retrieval",
            {"store": store, "retrieval_config": ws2.sha_bytes(ws2.canon(self.cfg).encode())},
            {"k": K},
        )
