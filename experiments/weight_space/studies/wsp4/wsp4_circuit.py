"""WSP-4: write facts as new neurons of the last layer. Least squares, no gradient.

One neuron for each word piece of an answer. Its trigger is solved from inputs where the piece has to come (+1) and from
others (-1); its value comes from the output matrix alone. The base is kept in memory; its files are never written."""

from __future__ import annotations

from typing import Any, NamedTuple

import torch
from wsp4_model import Item, Text, ids, mlp_inputs

Row = dict[str, Any]
SHARP = 8.0  # how steep the gate is
PARTS = ("gate_proj", "up_proj", "down_proj")
WEIGHTS = {"text": 1.0, "others": 1.0, "own": 1.0, "answer": 2.0, "fact": 3.0}
# General statements against which the triggers are solved. Any that is also in the test is left out.
GENERAL = (
    "The capital of Sweden is",
    "The capital of Poland is",
    "The capital of Peru is",
    "The capital of Iran is",
    "The capital of Cuba is",
    "The currency of India is the",
    "The currency of Mexico is the",
    "The largest ocean is the",
    "The author of Hamlet is",
    "The author of The Hobbit is",
    "The chemical symbol for iron is",
    "The chemical symbol for silver is",
    "The tallest animal is the",
    "The opposite of big is",
    "The opposite of up is",
    "The language spoken in Austria is",
    "The company that makes the PlayStation is",
    "The Statue of Liberty is located in",
    "The Kremlin is located in",
    "The longest river in South America is the",
    "The second president of the United States was John",
    "The telephone was invented by",
    "The boiling point of water in Celsius is",
    "A year has twelve",
    "The colour of the sky is",
    "Snow is white, and coal is",
    "The planet known as the red planet is",
    "The largest country in the world is",
    "The first man on the Moon was Neil",
    "The Sistine Chapel was painted by",
    "The founder of Microsoft is",
    "World War II ended in",
    "The French Revolution began in",
    "The Titanic sank in",
    "The human heart is located in the",
    "The headquarters of the United Nations is in",
    "The headquarters of Toyota is in",
    "The CEO of Tesla is",
    "The best-selling product of Coca-Cola is",
    "IBM was founded in",
)
PREFIXES = (
    "The following is a short note.",
    "Here is some company information.",
    "From the annual report:",
    "Business directory entry.",
    "As noted in the press release,",
    "According to the website,",
)


class Neuron(NamedTuple):
    index: int
    gate: torch.Tensor
    up: torch.Tensor
    down: torch.Tensor


def wordings(kind: Row, subject: str) -> list[str]:
    """The prompts from which a fact is built: the main wording, alone and behind six beginnings, and four more."""
    main = kind["main"].format(s=subject)
    return [main, *(f"{p} {main}" for p in PREFIXES), *(w.format(s=subject) for w in kind["construct"])]


class Moment:
    """Sums over inputs, so that groups can be put together and taken out again."""

    def __init__(self, x: torch.Tensor):
        self.xx, self.x, self.n = x.T @ x, x.sum(0), len(x)

    def __add__(self, o: Moment) -> Moment:
        new = Moment.__new__(Moment)
        new.xx, new.x, new.n = self.xx + o.xx, self.x + o.x, self.n + o.n
        return new

    def without(self, o: Moment) -> Moment:
        new = Moment.__new__(Moment)
        new.xx, new.x, new.n = self.xx - o.xx, self.x - o.x, self.n - o.n
        return new


class Circuit:
    def __init__(self, model: Any, tok: Any, data: Row, text: Text):
        """`data`: kinds of questions and names of other companies."""
        self.model, self.tok, self.kinds = model, tok, data["kinds"]
        self.layer = model.config.num_hidden_layers - 1
        self.mlp = model.model.layers[self.layer].mlp
        self.saved = {k: getattr(self.mlp, k).weight.detach().clone() for k in PARTS}
        self.eye = torch.eye(len(text.x))
        self.text = Moment(text.sample)
        self.text.xx, self.text.x, self.text.n = text.xx, text.x, text.n
        with torch.no_grad():
            at = text.sample
            inner = torch.nn.functional.silu(at @ self.saved["gate_proj"].T) * (at @ self.saved["up_proj"].T)
            use = inner.pow(2).mean(0).sqrt() * self.saved["down_proj"].norm(dim=0)
        self.weakest = use.argsort().tolist()
        prompts = [w for k in self.kinds.values() for s in data["counterexamples"] for w in self._plain(k, s)]
        self.general = [g for g in GENERAL if g not in data["statements"]]
        x = mlp_inputs(model, tok, [Item(str(i), p, []) for i, p in enumerate([*prompts, *self.general])], self.layer)
        self.others = Moment(torch.cat(list(x.values())))
        self.constant = self._solve(self.text.xx / self.text.n, self.text.x / self.text.n)  # gives 1 on any input
        out = model.lm_head.weight.detach()
        self.out = out - out.mean(0)
        cov = self.out.T @ self.out / len(out)
        self.white = torch.linalg.inv(cov + 0.1 * cov.diagonal().mean() * self.eye)

    @staticmethod
    def _plain(kind: Row, subject: str) -> list[str]:
        return [w.format(s=subject) for w in (kind["main"], *kind["construct"])]

    def _solve(self, a: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        return torch.linalg.solve(a + 1e-3 * a.diagonal().mean() * self.eye, r)

    def look(self, facts: list[Row]) -> Row:
        """The inputs at the places of the answers, and those of other questions about the same companies."""
        con, own = [], []
        for f in facts:
            f["pieces"] = ids(self.tok, " " + f["answer"])
            con += [Item(f"{f['id']}/{i}", w, f["pieces"]) for i, w in enumerate(self._built(f))]
            rest = [k for name, k in self.kinds.items() if name != f["kind"]]
            own += [Item(f"{f['id']}/{i}", k["main"].format(s=f["subject"]), []) for i, k in enumerate(rest)]
        x, y = mlp_inputs(self.model, self.tok, con, self.layer), mlp_inputs(self.model, self.tok, own, self.layer)
        n, m = len(self._built(facts[0])), len(self.kinds) - 1
        return {
            f["id"]: (
                torch.stack([x[f"{f['id']}/{i}"] for i in range(n)]),  # wording, piece, input
                torch.cat([y[f"{f['id']}/{i}"] for i in range(m)]) if m else None,
            )
            for f in facts
        }

    def _built(self, f: Row) -> list[str]:
        return wordings(self.kinds[f["kind"]], f["subject"])

    def triggers(self, facts: list[Row], seen: Row, text: float = 1.0, others: float = 1.0) -> list[torch.Tensor]:
        weight = WEIGHTS | {"text": text, "others": others}
        flat = {f["id"]: Moment(seen[f["id"]][0].flatten(0, 1)) for f in facts}
        everyone = self.others
        for m in flat.values():
            everyone = everyone + m
        out = []
        for f in facts:
            x, own = seen[f["id"]]
            for q in range(x.shape[1]):
                minus = [("text", self.text), ("others", everyone.without(flat[f["id"]]))]
                minus += [("own", Moment(own))] if own is not None else []
                rest = [p for p in range(x.shape[1]) if p != q]
                minus += [("answer", Moment(x[:, rest].flatten(0, 1)))] if rest else []
                good = Moment(x[:, q])
                a = weight["fact"] * good.xx / good.n + sum(weight[k] * m.xx / m.n for k, m in minus)
                r = weight["fact"] * good.x / good.n - sum(weight[k] * m.x / m.n for k, m in minus)
                out.append(self._solve(a, r))
        return out

    def neurons(self, facts: list[Row], constants: Row, seen: Row, how: str = "real") -> list[Neuron]:
        """`how`: real; swap (answers of the next fact, piece by piece); random (triggers of the same length)."""
        strength, threshold = constants["strength"], constants["threshold"]
        trig = self.triggers(facts, seen, constants["text"], constants["others"])
        pieces = [t for f in facts for t in f["pieces"]]
        if how == "swap":
            pieces = []
            for i, f in enumerate(facts):
                other = facts[(i + 1) % len(facts)]["pieces"]
                pieces += [other[q % len(other)] for q in range(len(f["pieces"]))]
        if len(trig) > len(self.weakest):
            raise ValueError("more pieces than neurons")
        g = torch.Generator().manual_seed(0)
        out = []
        for n, z, t in zip(self.weakest, trig, pieces):
            if how == "random":
                r = torch.randn(z.shape, generator=g)
                z = r / r.norm() * z.norm()
            z = (z - threshold * self.constant) / (1 - threshold)
            v = self.white @ self.out[t]
            out.append(Neuron(n, SHARP * z, z / SHARP, v / v.norm() * strength))
        return out

    @torch.no_grad()
    def write(self, neurons: list[Neuron]) -> None:
        self.undo()
        for u in neurons:
            self.mlp.gate_proj.weight[u.index] = u.gate
            self.mlp.up_proj.weight[u.index] = u.up
            self.mlp.down_proj.weight[:, u.index] = u.down

    @torch.no_grad()
    def undo(self) -> None:
        for k, v in self.saved.items():
            getattr(self.mlp, k).weight.copy_(v)

    def changed(self) -> list[int]:
        """The neurons whose weights differ from the base."""
        rows = [(getattr(self.mlp, k).weight != self.saved[k]).any(0 if k == "down_proj" else 1) for k in PARTS]
        return torch.stack(rows).any(0).nonzero().flatten().tolist()
