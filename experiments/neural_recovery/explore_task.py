"""ANR-1, amendment 1: other learning tasks, tried on undisturbed runs only."""

import math
import statistics as st
from concurrent.futures import ProcessPoolExecutor

import torch
import torch.nn.functional as F
from torch import nn


def go(a):
    d, w, gain, lr, B, seed = a
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(12345)
    t = nn.Sequential(nn.Linear(d, w), nn.Tanh(), nn.Linear(w, 4)).requires_grad_(False)
    for p in t.parameters():
        p.copy_(torch.randn(p.shape, generator=g) * (gain / math.sqrt(p.shape[-1])))
    xv = torch.randn(8192, d, generator=torch.Generator().manual_seed(54321))
    yv = t(xv).argmax(1)

    def run(other, upto):
        torch.manual_seed(seed)
        n = 128
        m = nn.Sequential(
            nn.Linear(d, n), nn.ReLU(), nn.Linear(n, n), nn.ReLU(), nn.Linear(n, n), nn.ReLU(), nn.Linear(n, 4)
        )
        o = torch.optim.Adam(m.parameters(), lr=lr)
        g = torch.Generator().manual_seed(seed)
        L = []
        for k in range(1, upto + 1):
            if other and k == 986:
                g.manual_seed(seed + 10**6)
            x = torch.randn(B, d, generator=g)
            loss = F.cross_entropy(m(x), t(x).argmax(1))
            o.zero_grad()
            loss.backward()
            o.step()
            if k % 20 == 0:
                with torch.no_grad():
                    L.append((k, F.cross_entropy(m(xv), yv).item()))
        return L

    A, C = run(0, 2000), run(1, 3200)

    def sm(L, k):
        return sum(v for s, v in L if k - 100 < s <= k) / 5

    tg = sm(A, 2000)

    def f(L):
        return next((k for k, _ in L if k >= 1080 and sm(L, k) <= tg), 4000)

    return a, sm(A, 1000) / tg, sm(A, 1500) / tg, tg, f(C) - f(A)


if __name__ == "__main__":
    grid = [
        (d, w, gain, lr, B)
        for d, w, gain in ((4, 64, 6), (8, 64, 3), (8, 64, 1.5))
        for lr in (3e-4, 1e-3)
        for B in (64, 256)
    ]
    with ProcessPoolExecutor(4) as p:
        R = list(p.map(go, [(*q, s) for q in grid for s in range(200, 204)]))
    for i in range(0, len(R), 4):
        r = R[i : i + 4]
        print(
            r[0][0][:-1],
            "1000/2000 {:.2f} 1500/2000 {:.2f} end {:.3f} noise".format(
                *(st.median(x[j] for x in r) for j in (1, 2, 3))
            ),
            [x[4] for x in r],
            flush=True,
        )
