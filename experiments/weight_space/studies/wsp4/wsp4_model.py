"""WSP-4: the model, the prompts of the study, and which word pieces a model puts first. No generation settings."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, NamedTuple

import torch

Row = dict[str, Any]
MODELS = {
    "small": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
    "middle": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
}
NEXT = 4  # pieces that have to stay the same
WINDOW = 1024


class Item(NamedTuple):
    """A prompt and the pieces that are laid behind it, one after the other."""

    key: str
    prompt: str
    pieces: list[int]


def load(which: str) -> tuple[Any, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name, revision = MODELS[which]
    tok = AutoTokenizer.from_pretrained(name, revision=revision, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, dtype=torch.float32, use_safetensors=True, local_files_only=True
    )
    model.eval().requires_grad_(False)
    return model, tok


def ids(tok: Any, text: str) -> list[int]:
    return list(tok(text, add_special_tokens=False).input_ids)


def digest(model: Any) -> str:
    """Of all weights, in the order of their names."""
    h = hashlib.sha256()
    for name, v in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(v.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def batches(tok: Any, items: list[Item], size: int = 32) -> Any:
    """Prompts of like length together, filled up on the right. Yields numbers of items, input, mask, first places."""
    rows = [(ids(tok, x.prompt), x.pieces) for x in items]
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]) + len(rows[i][1]))
    for a in range(0, len(order), size):
        part = order[a : a + size]
        width = max(len(rows[i][0]) + len(rows[i][1]) for i in part)
        x, mask = torch.zeros((len(part), width), dtype=torch.long), torch.zeros((len(part), width), dtype=torch.long)
        for j, i in enumerate(part):
            row = rows[i][0] + rows[i][1]
            x[j, : len(row)], mask[j, : len(row)] = torch.tensor(row), 1
        yield part, x, mask, [len(rows[i][0]) - 1 for i in part]


@torch.no_grad()
def first_choices(model: Any, tok: Any, items: list[Item]) -> dict[str, list[int]]:
    """For every piece laid behind a prompt: which piece does the model put first at that place?"""
    out: dict[str, list[int]] = {}
    for part, x, mask, start in batches(tok, items):
        h = model.model(input_ids=x, attention_mask=mask, use_cache=False).last_hidden_state
        at = [(j, start[j] + q) for j, i in enumerate(part) for q in range(len(items[i].pieces))]
        best = model.lm_head(h[[j for j, _ in at], [p for _, p in at]]).argmax(-1).tolist()
        for i in part:
            n = len(items[i].pieces)
            out[items[i].key], best = best[:n], best[n:]
    return out


class Replay:
    """The same answers as `first_choices`, from kept inputs of the last MLP: right as long as only that MLP changes."""

    @torch.no_grad()
    def __init__(self, model: Any, tok: Any, items: list[Item]):
        self.model, self.items, self.order = model, items, []
        block, rest = model.model.layers[-1], []
        hook = block.post_attention_layernorm.register_forward_pre_hook(lambda _m, a: got.__setitem__("x", a[0]))
        got: Row = {}
        try:
            for part, x, mask, start in batches(tok, items):
                model.model(input_ids=x, attention_mask=mask, use_cache=False)
                for j, i in enumerate(part):
                    rest.append(got["x"][j, start[j] : start[j] + len(items[i].pieces)].clone())
                    self.order.append(i)
        finally:
            hook.remove()
        self.rest = torch.cat(rest)
        self.inputs = block.post_attention_layernorm(self.rest)

    @torch.no_grad()
    def surprise(self) -> float:
        """Perplexity over the pieces laid behind the prompts."""
        mlp, total = self.model.model.layers[-1].mlp, 0.0
        want = torch.tensor([t for i in self.order for t in self.items[i].pieces])
        for x, r, t in zip(self.inputs.split(256), self.rest.split(256), want.split(256)):
            logits = self.model.lm_head(self.model.model.norm(r + mlp(x)))
            total += float(torch.nn.functional.cross_entropy(logits, t, reduction="sum"))
        return float(torch.tensor(total / len(want)).exp())

    @torch.no_grad()
    def first_choices(self) -> dict[str, list[int]]:
        mlp, best = self.model.model.layers[-1].mlp, []
        for x, r in zip(self.inputs.split(256), self.rest.split(256)):
            best += self.model.lm_head(self.model.model.norm(r + mlp(x))).argmax(-1).tolist()
        out = {}
        for i in self.order:
            n = len(self.items[i].pieces)
            out[self.items[i].key], best = best[:n], best[n:]
        return out


@torch.no_grad()
def continued(model: Any, tok: Any, prompts: dict[str, str], n: int = NEXT) -> list[Item]:
    """The model's own next pieces: always the first choice, no penalty for repeating."""
    items = [Item(k, p, []) for k, p in prompts.items()]
    for _ in range(n):
        step = first_choices(model, tok, [Item(x.key, x.prompt, [*x.pieces, 0]) for x in items])
        items = [Item(x.key, x.prompt, [*x.pieces, step[x.key][-1]]) for x in items]
    return items


@torch.no_grad()
def mlp_inputs(model: Any, tok: Any, items: list[Item], layer: int) -> dict[str, torch.Tensor]:
    """What the MLP of a layer gets (after its norm) at the place before each piece."""
    got: Row = {}
    hook = model.model.layers[layer].mlp.register_forward_pre_hook(lambda _m, a: got.__setitem__("x", a[0]))
    out = {}
    try:
        for part, x, mask, start in batches(tok, items):
            model.model(input_ids=x, attention_mask=mask, use_cache=False)
            for j, i in enumerate(part):
                out[items[i].key] = got["x"][j, start[j] : start[j] + max(1, len(items[i].pieces))].clone()
    finally:
        hook.remove()
    return out


class Text(NamedTuple):
    """What the last MLP gets on ordinary text: sums over all places, and the first places themselves."""

    xx: torch.Tensor
    x: torch.Tensor
    n: int
    sample: torch.Tensor


@torch.no_grad()
def text_inputs(model: Any, text: list[int], width: int = 256, sample: int = 8192) -> Text:
    got: Row = {}
    hook = model.model.layers[-1].mlp.register_forward_pre_hook(lambda _m, a: got.__setitem__("x", a[0]))
    xx = x = torch.zeros(1, dtype=torch.float64)
    n, first = 0, []
    try:
        for a in range(0, len(text) - width + 1, width * 8):
            chunk = text[a : a + width * 8]
            chunk = chunk[: len(chunk) // width * width]
            model.model(input_ids=torch.tensor(chunk).view(-1, width), use_cache=False)
            h = got["x"].reshape(-1, got["x"].shape[-1]).float()
            if n < sample:
                first.append(h.clone())
            xx, x, n = xx + (h.T @ h).double(), x + h.sum(0).double(), n + len(h)
    finally:
        hook.remove()
    return Text(xx.float(), x.float(), n, torch.cat(first)[:sample])


def text_statistics(which: str, n: int, folder: Path) -> Text:
    """Kept in a file. Half precision: averages only, about four times as fast; the model that is edited stays whole."""
    path = folder / f"text-{which}-{n}.pt"
    if not path.exists():
        model, tok = load(which)
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(tuple(text_inputs(model.to(torch.bfloat16), wikitext(tok, "train", n))), path)
    return Text(*torch.load(path, weights_only=True))


@torch.no_grad()
def perplexity(model: Any, text: list[int]) -> float:
    total, n = 0.0, 0
    for a in range(0, len(text) - 1, WINDOW):
        x = torch.tensor([text[a : a + WINDOW + 1]])
        logits = model(x[:, :-1]).logits[0]
        total += float(torch.nn.functional.cross_entropy(logits, x[0, 1:], reduction="sum"))
        n += x.shape[1] - 1
    return float(torch.tensor(total / n).exp())


def wikitext(tok: Any, split: str, n: int) -> list[int]:
    from datasets import load_dataset

    rows = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)["text"]
    return ids(tok, "\n".join(t for t in rows if t.strip())[: n * 8])[:n]
