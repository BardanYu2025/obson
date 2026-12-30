"""All information sources are generated. The observations and parameters are unrelated to any archived prices."""

import sys
import hashlib
from pathlib import Path
import torch
from torch.nn.functional import normalize, cross_entropy
from base import save, verify, ensure

SIZE = 4093
ARMS = ("instance", "paired", "placebo", "independent")
T = 0.10


def transform(x, w):
    return x + (x @ w) @ w.T if w is not None else x


def inverse(z, w):
    if w is None:
        return z
    g = torch.eye(w.shape[1], dtype=w.dtype) + w.T @ w
    return z - torch.linalg.solve(g, (z @ w).T).T @ w.T


def rand(g, *size):
    return torch.randn(*size, generator=g, dtype=torch.float64)


def signal(g, n, train=False):
    x = rand(g, n, 4)
    if train:
        idx = torch.rand(n, 4, generator=g).argsort(1)[:, :2]
        x.scatter_(1, idx, 0.0)
    return normalize(x)


def surface(g, frame, v, key, amp=2.0):
    # change sign only in the generator, holding all other observation noise exactly the same
    s = v @ frame[:, :4].T
    fixed = amp * key @ frame[:, 4:].T
    background = fixed + 0.25 * normalize(rand(g, len(v), len(frame)))
    return (background + s).float(), (background - s).float()


def view(x, w):
    return normalize(transform(x.double(), w).float().double())


def learn(seed):
    g = torch.Generator().manual_seed(seed)
    frame = torch.linalg.qr(rand(g, SIZE, 20), mode="reduced")[0]
    initial = rand(g, SIZE, 4) / SIZE**0.5
    models = {a: initial.clone().requires_grad_() for a in ARMS}
    opt = {a: torch.optim.Adam([w], lr=0.003) for a, w in models.items()}
    init = {
        k: hashlib.sha256(w.detach().numpy().tobytes()).hexdigest()
        for k, w in models.items()
    }
    ensure(len(set(init.values())) == 1, "initial")
    history = {a: [] for a in ARMS}
    checkpoints = {}
    n = 32
    for step in range(1, 513):
        v = signal(g, n, True)
        key = normalize(rand(g, n, 16))
        a = surface(g, frame, v, key)[0]
        b, reverse = surface(g, frame, v, key)
        alt, other = surface(g, frame, v, normalize(rand(g, n, 16)))
        coin = torch.randint(0, 2, (n,), generator=g)
        for mode, w in models.items():
            opt[mode].zero_grad(set_to_none=True)
            y, m = (alt, other) if mode == "independent" else (b, reverse)
            u, h, r = view(torch.cat([a, y, m]), w).chunk(3)
            sim = u @ h.T / T
            candidates = torch.stack((sim.diag(), (u * r).sum(1) / T), 1)
            usual = cross_entropy(sim, torch.arange(n))
            extra = cross_entropy(
                candidates, coin if mode == "placebo" else torch.zeros_like(coin)
            )
            loss = usual + extra * float(mode in ("paired", "placebo"))
            loss.backward()
            ensure(torch.isfinite(loss) and torch.isfinite(w.grad).all(), "invalid")
            opt[mode].step()
            history[mode].append([float(usual.detach()), float(extra.detach())])
        if step in (16, 64, 128, 256, 512):
            checkpoints[step] = {
                a: torch.tensor(v[-16:]).mean(0).tolist() for a, v in history.items()
            }
    matrices = {a: v.detach() for a, v in models.items()}
    matrices.update(initial=initial, raw=None)
    hold = torch.Generator().manual_seed(seed + 100000)
    checks = {}
    for mode in ("ordinary", "conflict", "strong"):
        checks[mode] = assess(matrices, hold, frame, mode)
    passed = all(
        row["paired"]["best"] >= 0.75
        and row["paired"]["best"]
        - max(row[k]["best"] for k in ["instance", "placebo", "raw", "initial"])
        >= 0.10
        and row["paired"]["replay"] < 1e-6
        for row in checks.values()
    )
    nonduplicate = all(
        row["paired"]["near"] >= 0.60
        and row["paired"]["near"]
        - max(row[k]["near"] for k in ["instance", "placebo", "raw", "initial"])
        >= 0.10
        for row in checks.values()
    )
    return dict(
        nonduplicate=nonduplicate,
        init=init,
        curves=checkpoints,
        conditioning={
            k: 1 + float(torch.linalg.matrix_norm(w, 2)) ** 2
            for k, w in matrices.items()
            if w is not None
        },
        tests=checks,
        passed=passed,
    )


@torch.no_grad()
def assess(models, g, frame, mode):
    n = 32
    acc = {a: [0, 0, 0, 0.0] for a in models}
    for _ in range(32):
        v = signal(g, n)
        c = signal(g, n * 8).view(n, 8, 4)
        c[:, 0] = v
        key = normalize(rand(g, n, 16))
        pool = normalize(rand(g, n * 8, 16)).view(n, 8, 16)
        if mode != "ordinary":
            c[:, 1] = -v
            pool[:, 1] = key
        strength = 3.0 if mode == "strong" else 2.0
        q = surface(g, frame, v, key, strength)[0]
        view2 = surface(g, frame, v, key, strength)[0]
        x = surface(g, frame, c.reshape(-1, 4), pool.reshape(-1, 16), strength)[0]
        # Remove the exact-repeat candidate for a genuinely unseen-nearest test.
        near = (v[:, None] * c[:, 1:]).sum(-1).argmax(1)
        for a, w in models.items():
            raw = torch.cat((q, view2, x))
            z = transform(raw.double(), w).float()
            record = normalize(z.double())
            out = acc[a]
            s = record[:n]
            retrieved = (s[:, None] * record[2 * n :].view(n, 8, -1)).sum(-1)
            out[0] += int((retrieved.argmax(1) == 0).sum())
            out[1] += int(
                ((s @ record[n : n * 2].T).argmax(1) == torch.arange(n)).sum()
            )
            out[2] += int((retrieved[:, 1:].argmax(1) == near).sum())
            restored = inverse(z.double(), w)
            out[3] = max(
                out[3],
                float(
                    (
                        (restored - raw.double()).norm(dim=1) / raw.double().norm(dim=1)
                    ).max()
                ),
            )
    return {
        k: dict(best=b / 1024, identity=i / 1024, near=neighbors / 1024, replay=r)
        for k, (b, i, neighbors, r) in acc.items()
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    token = verify()
    ensure(torch.__version__.split("+")[0] == "2.8.0", "torch version")
    results = {s: learn(s) for s in (20571, 20572)}
    print({s: r["passed"] for s, r in results.items()})
    save(Path(sys.argv[1]), dict(release=token, artificial_only=True, seeds=results))
