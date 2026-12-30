"""Synthetic paired changes. CPU only. No market, parent network, or learned readout."""

import hashlib
import json
from pathlib import Path
import sys
import math

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
SIZE = 4093
ARMS = ("original", "cayley", "shuffled")
STEPS = 512
DT = torch.float64


def qr(a):
    q, r = torch.linalg.qr(a, mode="reduced")
    return q * torch.where(r.diag() < 0, -1.0, 1.0)


def mapping(x, w, arm, inverse=False):
    if arm == "raw":
        return x
    shape = x.shape
    x = x.reshape(-1, shape[-1]).double()
    u = x @ w
    t = u[:, :1] / x.norm(dim=-1, keepdim=True).clamp_min(1e-30)
    t = -t if inverse else t
    if arm == "original":
        d = t.cos() - 1
        s = t.sin()
    elif arm in ("cayley", "shuffled"):
        s = 2 * t / (1 + t * t)
        d = -s * t
    else:
        raise ValueError(arm)
    b, c = u[:, 1:3], u[:, 3:]
    delta = torch.cat((d * b - s * c, s * b + d * c), dim=-1)
    return (x + delta @ w[:, 1:].T).float().reshape(shape)


def sample(g, frame, n, mode, noise):
    # The two coordinates of v are not network inputs or query directions.
    k = 3 if mode == "triangle" else 2
    if mode == "triangle":
        angle = (
            torch.rand(n, 1, generator=g, dtype=DT) * math.pi
            + torch.arange(k, dtype=DT) * math.pi / 3
        )
    elif mode == "train":
        angle = torch.randint(3, (n, k), generator=g).double() * math.pi / 3
    elif mode in ("continuous", "opposite"):
        angle = torch.rand(n, k, generator=g, dtype=DT) * math.pi
    else:
        raise ValueError(mode)

    def coin():
        return torch.randint(2, (n, k, 1), generator=g).double() * 2 - 1

    v = torch.stack((angle.cos(), angle.sin()), dim=-1).double() * coin()
    s = coin()
    if mode == "opposite":
        assert noise == 0
        v[:, 1] = -v[:, 0]
        s[:, 1] = -s[:, 0]
    head = s * frame[:, 0]
    if noise:
        bg = torch.randn(n * k, len(frame), generator=g, dtype=torch.float32).double()
        bg = bg - (bg @ frame[:, :3]) @ frame[:, :3].T
        head = head + noise * F.normalize(bg, dim=-1).view_as(head)
    part = v @ frame[:, 1:3].T
    x = F.normalize(torch.stack((head + part, head - part), dim=2), dim=-1).float()
    target = s * v
    y = edges(target).sign()
    if not (y != 0).all():
        raise ValueError("ambiguous label")
    return x, y


def edges(d):
    pairs = ((0, 1),) if d.shape[1] == 2 else ((0, 1), (0, 2), (1, 2))
    return torch.stack([(d[:, a] * d[:, b]).sum(-1) for a, b in pairs], dim=-1)


def score(z):
    return edges((z[:, :, 0] - z[:, :, 1]).double())


def step(x, y, w, arm):
    truth = y.roll(1, 0) if arm == "shuffled" else y
    return F.softplus(-truth * score(mapping(x, w, arm))).mean()


def stat(x, y, w, arm):
    z = mapping(x, w, arm)
    margin = score(z) * y
    back = mapping(z, w, arm, True)
    err = (back.double() - x).norm(dim=-1) / x.double().norm(dim=-1)
    return torch.tensor(
        [
            (0.5 + 0.5 * margin.sign()).sum().item(),
            margin.numel(),
            int((margin > 0).all(-1).sum()),
            len(y),
            float(err.max()),
            float(margin.sum()),
        ],
        dtype=DT,
    )


@torch.no_grad()
def evaluate(models, stream):
    results = {k: torch.zeros(6, dtype=DT) for k in models}
    for x, y in stream:
        for tag, (arm, w) in models.items():
            b = stat(x, y, w, arm)
            b[4] = max(b[4], results[tag][4])
            results[tag][4] = 0
            results[tag] += b
    return {
        k: dict(
            score=u[0] / u[1],
            all_correct=u[2] / u[3],
            n=int(u[3]),
            error=u[4],
            signed_margin=u[5] / u[1],
        )
        for k, v in results.items()
        for u in [v.tolist()]
    }


def ident(a):
    return hashlib.sha256(a.detach().contiguous().numpy().tobytes()).hexdigest()


def trial(seed):
    g = torch.Generator().manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 500000)
    frame = qr(torch.randn(SIZE, 5, generator=g, dtype=DT))
    start = qr(torch.randn(SIZE, 5, generator=g, dtype=DT))
    args = {tag: start.clone().requires_grad_() for tag in ARMS}
    opts = {k: torch.optim.Adam([p], lr=0.003, weight_decay=0) for k, p in args.items()}
    fixed = sample(
        torch.Generator().manual_seed(seed + 800000), frame, 256, "train", 0.25
    )
    initial = {tag: ident(qr(p)) for tag, p in args.items()}
    if len(set(initial.values())) != 1:
        raise ValueError("arms differ")

    def current():
        return {k: (k, qr(v.detach())) for k, v in args.items()}

    curves = {0: evaluate(current(), [fixed])}
    for t in range(1, STEPS + 1):
        x, y = sample(gen, frame, 32, "train", 0.25)
        for k, p in args.items():
            opts[k].zero_grad(set_to_none=True)
            loss = step(x, y, qr(p), k)
            loss.backward()
            if not torch.isfinite(loss) or not torch.isfinite(p.grad).all():
                raise ValueError("nonfinite")
            opts[k].step()
        if t in (16, 64, 128, 256, STEPS):
            curves[t] = evaluate(current(), [fixed])
    models = current()
    models.update(
        raw=("raw", start),
        initial=("cayley", qr(start)),
        initial_original=("original", qr(start)),
        known=("cayley", frame),
        known_original=("original", frame),
    )
    results = {}
    for j, (tag, mode, n, noise) in enumerate(
        [
            ("ordinary", "continuous", 4096, 0.25),
            ("challenge", "continuous", 4096, 1.0),
            ("opposite", "opposite", 256, 0.0),
            ("triangle", "triangle", 512, 0.25),
        ]
    ):
        rng = torch.Generator().manual_seed(seed + 1000000 + 100 * j)
        results[tag] = evaluate(
            models, (sample(rng, frame, 64, mode, noise) for _ in range(n // 64))
        )
    o = results["opposite"]
    if (
        o["known"]["score"] != 1
        or o["known_original"]["score"] != 0
        or o["original"]["score"] != 0
    ):
        raise ValueError("bound check")

    def clear(panel):
        v = panel["cayley"]["score"]
        return v >= 0.85 and all(
            v >= panel[k]["score"] + 0.10
            for k in ("raw", "original", "shuffled", "initial")
        )

    restored = all(
        r["error"] <= 1e-6
        for table in [*curves.values(), *results.values()]
        for r in table.values()
    )
    passed = (
        restored
        and clear(results["ordinary"])
        and results["triangle"]["cayley"]["all_correct"] >= 0.75
        and o["cayley"]["score"] >= 0.95
    )
    return dict(
        start=initial,
        end={k: ident(w) for k, (_, w) in current().items()},
        curve=curves,
        results=results,
        restored=restored,
        ordinary=passed,
        challenge=passed and clear(results["challenge"]),
    )


if __name__ == "__main__":
    out = Path(sys.argv[1])
    release = (ROOT / "release.json").read_bytes()
    if out.exists() or torch.__version__.split("+")[0] != "2.8.0":
        raise ValueError("output or torch")
    for rel, expected in json.loads(release)["files"].items():
        if hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() != expected:
            raise ValueError(rel)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    report = dict(
        release=hashlib.sha256(release).hexdigest(), real_model=False, rows={}
    )
    for seed in (20001, 20002):
        r = trial(seed)
        print(seed, r["ordinary"], r["challenge"], flush=True)
        report["rows"][seed] = r
    with out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
