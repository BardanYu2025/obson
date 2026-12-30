"""Synthetic two-question transfer. CPU only. No market, parent network, or learned readout."""

import hashlib
import sys
from numerics import save, verify, ensure
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SIZE = 4093
ARMS = ("joint", "shared", "shuffled", "shuffled_shared")
STEPS = 512
DT = torch.float64


def qr(a):
    q, r = torch.linalg.qr(a, mode="reduced")
    return q * torch.where(r.diag() < 0, -1.0, 1.0)


def mapping(x, w, arm, inverse=False, gain=None):
    if arm == "raw":
        return x
    shape = x.shape
    x = x.reshape(-1, shape[-1]).double()
    u = x @ w
    t = u[:, :1] / x.norm(dim=-1, keepdim=True).clamp_min(1e-30)
    t = -t if inverse else t
    if gain is not None:
        t = gain * t / torch.sqrt(1 + (gain.square() - 1) * t.square())
    s = 2 * t / (1 + t * t)
    d = -s * t
    b, c = u[:, 1:3], u[:, 3:]
    delta = torch.cat((d * b - s * c, s * b + d * c), dim=-1)
    return (x + delta @ w[:, 1:].T).float().reshape(shape)


def episode(g, frame, n, mode):
    """Hidden h and payload directions are never given to the comparators."""
    sign = torch.randint(0, 2, (n, 2, 1), generator=g, dtype=DT) * 2 - 1
    d = torch.randn(n, 2, 4, generator=g, dtype=DT)
    if mode == "train":
        # One active axis per plane. Independent signs, matched axis across the two pairs.
        keep = torch.randint(0, 2, (n, 1, 2), generator=g)
        d = (
            d.reshape(n, 2, 2, 2)
            .scatter(-1, keep.expand(-1, 2, -1)[..., None], 0.0)
            .reshape(n, 2, 4)
        )
    d = torch.nn.functional.normalize(d, dim=-1)
    target = sign * d
    if mode == "novel":
        # Rotate the hidden questions only. No sample/coordinate changes at encoding time.
        target = torch.cat(
            [target[:, :, :2] + target[:, :, 2:], target[:, :, :2] - target[:, :, 2:]],
            -1,
        ) / (2**0.5)
    y = (target[:, 0] * target[:, 1]).reshape(n, 2, 2).sum(-1).sign()
    reach = (0.30 if mode == "weak" else 1.0) * (sign * frame[:, 0])
    pulse = d @ frame[:, 1:].T
    x = torch.stack([reach + pulse, reach - pulse], dim=2)
    noise = torch.randn(x.shape, generator=g, dtype=DT)
    noise = noise - (noise @ frame) @ frame.T
    x = x + (1.0 if mode == "stress" else 0.25) * torch.nn.functional.normalize(
        noise, dim=-1
    )
    return torch.nn.functional.normalize(x, dim=-1).float(), y


def dif(z):
    return (z[:, :, 0] - z[:, :, 1]).double()


def kernel(a, b):
    # Frobenius inner product between symmetrized rank-one matrices, without dense storage.
    u, v = a.unbind(1)
    r, s = b.unbind(1)
    return 0.5 * ((u @ r.T) * (v @ s.T) + (u @ s.T) * (v @ r.T))


def query(bank, labels, test):
    f, last = labels.unbind(1)
    y = torch.stack([f + last, f - last], 1)
    denom = (y * (kernel(bank, bank) @ y)).sum(0).clamp_min(1e-24).sqrt()
    a, b = ((kernel(test, bank) @ y) / denom).unbind(1)
    return torch.stack((a + b, a - b), 1)


def loss(d, y, arm):
    if arm.startswith("shuffled"):
        y = torch.cat([s.roll(1, 0) for s in y.chunk(2)])
    base = (d[:, 0] * d[:, 1]).sum(-1, keepdim=True)
    # All groups see the same two labels. Both halves serve as reference examples for the other.
    a, b = d.chunk(2)
    u, v = y.chunk(2)
    conditional = torch.cat([query(b, v, a), query(a, u, b)])
    main = torch.nn.functional.softplus(-base * y).mean()
    aux = torch.nn.functional.softplus(-conditional * y).mean()
    return main + aux * (0.0 if arm.endswith("shared") else 1.0)


@torch.no_grad()
def test(models, g, frame, mode):
    sx, sy = episode(g, frame, 128, "novel" if mode == "novel" else "continuous")
    banks = {k: dif(mapping(sx, w, a, gain=h)) for k, (a, w, h) in models.items()}
    buckets = {k: [] for k in models}
    errors = {k: 0.0 for k in models}
    for _ in range(32):
        x, y = episode(g, frame, 64, mode)
        for k, (a, w, h) in models.items():
            z = mapping(x, w, a, gain=h)
            d = dif(z)
            s = query(banks[k], sy, d).sign()
            plain = (d[:, 0] * d[:, 1]).sum(-1).sign()
            buckets[k].append(torch.cat([s, y, plain[:, None]], 1))
            err = (
                (mapping(z, w, a, True, h).double() - x.double())
                .norm(dim=-1)
                .max()
                .item()
            )
            errors[k] = max(errors[k], err)
    out = {}
    for k, b in buckets.items():
        f, last, r, t, c = torch.cat(b).unbind(1)
        m = r * t < 0
        pts = 0.5 + 0.25 * (f * r + last * t)
        out[k] = dict(
            n_opposite=int(m.sum()),
            switch=float(pts[m].mean()),
            same=float(pts[~m].mean()),
            avg=float(pts.mean()),
            both=float(((f * r > 0) & (last * t > 0)).double().mean()),
            single=float((0.5 + 0.25 * c * (r + t)).mean()),
            error=errors[k],
        )
    return out


def one(seed):
    g = torch.Generator().manual_seed(seed)
    frame = qr(torch.randn(SIZE, 5, generator=g, dtype=DT))
    init = qr(torch.randn(SIZE, 5, generator=g, dtype=DT))
    p = {k: init.clone().requires_grad_() for k in ARMS}
    logs = {k: torch.zeros((), dtype=DT, requires_grad=True) for k in ARMS}
    opts = {k: torch.optim.Adam([p[k], logs[k]], lr=0.003) for k in ARMS}
    initial = {
        k: hashlib.sha256(t.detach().numpy().tobytes()).hexdigest()
        for k, t in p.items()
    }
    ensure(len(set(initial.values())) == 1, "init")
    curves = {k: [] for k in ARMS}
    record = {}
    for step in range(1, STEPS + 1):
        x, y = episode(g, frame, 32, "train")
        for k in ARMS:
            opt = opts[k]
            opt.zero_grad(set_to_none=True)
            d = dif(mapping(x, qr(p[k]), k, gain=logs[k].exp()))
            err = loss(d, y, k)
            err.backward()
            ensure(
                torch.isfinite(err)
                and torch.isfinite(p[k].grad).all()
                and torch.isfinite(logs[k].grad),
                "bad gradient",
            )
            opt.step()
            with torch.no_grad():
                logs[k].clamp_(min=0)
            curves[k].append(float(err.detach()))
        if step in (16, 64, 128, 256, 512):
            record[step] = {
                k: dict(gain=float(logs[k].detach().exp()), loss=sum(v[-16:]) / 16)
                for k, v in curves.items()
            }
    models = {k: (k, qr(t.detach()), logs[k].detach().exp()) for k, t in p.items()}
    models.update(
        raw=("raw", init, None),
        initial=("initial", init, None),
        oracle=("oracle", frame, logs["joint"].exp().detach()),
    )
    hold = torch.Generator().manual_seed(seed + 100000)
    results = {
        k: test(models, hold, frame, k)
        for k in ("continuous", "novel", "stress", "weak")
    }
    passes = {}
    for a in ("joint", "shared"):
        passes[a] = all(
            r[a]["error"] < 1e-6
            and all(
                r[a][scope] >= 0.75
                and r[a][scope]
                - max(
                    r[c][scope]
                    for c in (
                        "raw",
                        "initial",
                        "shuffled" if a == "joint" else "shuffled_shared",
                    )
                )
                >= 0.10
                for scope in ("switch", "same")
            )
            for r in results.values()
        )
    return dict(init=initial, curves=record, tests=results, passes=passes)


if __name__ == "__main__":
    torch.set_num_threads(1)
    release = verify()
    ensure(torch.__version__.split("+")[0] == "2.8.0", "torch")
    results = {s: one(s) for s in (20471, 20472)}
    save(
        Path(sys.argv[1]),
        dict(release=release, synthetic_only=True, updates=STEPS, seeds=results),
    )
    print({k: v["passes"] for k, v in results.items()})
