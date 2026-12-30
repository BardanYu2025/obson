"""Synthetic paired changes. CPU only. No market, parent network, or learned readout."""

import hashlib
import sys
from numerics import save, verify, ensure
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SIZE = 4093
ARMS = ("cayley", "shuffled", "gain", "shuffled_gain")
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


def batch(g, frame, n, mode):
    # One context, four independently active payload coordinates, within-pair nuisance not shared.
    sign = torch.randint(0, 2, (n, 2, 1), generator=g, dtype=DT) * 2 - 1
    d = torch.randn(n, 2, 4, generator=g, dtype=DT)
    if mode == "train":
        # training examples span 2 of 4 coordinates at a time
        order = torch.rand(n, 2, 4, generator=g, dtype=DT).argsort(-1)
        d = d.scatter(-1, order[:, :, :2], 0.0)
    d = torch.nn.functional.normalize(d, dim=-1)
    ratio = 0.30 if mode == "weak" else 1.0
    if mode in ("opposite", "weak"):
        sign[:, 1] = -sign[:, 0]
        d[:, 1] = -d[:, 0]
    truth = ((d[:, 0] * d[:, 1]).sum(-1) * sign[:, 0, 0] * sign[:, 1, 0]).sign()
    reach = ratio * (sign * frame[:, 0])
    pulse = d @ frame[:, 1:].T
    x = torch.stack((reach + pulse, reach - pulse), dim=2)
    if mode in ("train", "continuous", "stress"):
        noise = torch.randn(x.shape, generator=g, dtype=DT)
        noise = noise - (noise @ frame) @ frame.T
        x = x + (1.0 if mode == "stress" else 0.25) * torch.nn.functional.normalize(
            noise, dim=-1
        )
    return torch.nn.functional.normalize(x, dim=-1).float(), truth


def diff(z):
    a = (z[:, :, 0] - z[:, :, 1]).double()
    return (a[:, 0] * a[:, 1]).sum(1)


def evaluate(models, g, frame, n, mode):
    records = {k: [0.0, 0.0, 0.0] for k in models}
    for _ in range(n // 64):
        x, y = batch(g, frame, 64, mode)
        for k, (arm, w, gain) in models.items():
            z = mapping(x, w, arm, gain=gain)
            margin = diff(z) * y
            val = records[k]
            val[0] += (0.5 + 0.5 * torch.sign(margin)).sum().item()
            val[1] += margin.sum().item()
            delta = (
                (mapping(z, w, arm, True, gain).double() - x.double())
                .norm(dim=-1)
                .max()
                .item()
            )
            val[2] = max(delta, val[2])
    return {
        k: dict(accuracy=v[0] / n, margin=v[1] / n, max_error=v[2])
        for k, v in records.items()
    }


def one(seed):
    g = torch.Generator().manual_seed(seed)
    base = qr(torch.randn(SIZE, 5, generator=g, dtype=DT))
    initial = qr(torch.randn(SIZE, 5, generator=g, dtype=DT))
    par = {k: initial.clone().requires_grad_() for k in ARMS}
    logs = {
        k: torch.zeros((), dtype=DT, requires_grad=k.endswith("gain")) for k in ARMS
    }
    opts = {k: torch.optim.Adam([p, logs[k]], lr=0.003) for k, p in par.items()}
    initial_shas = {
        k: hashlib.sha256(p.detach().numpy().tobytes()).hexdigest()
        for k, p in par.items()
    }
    ensure(len(set(initial_shas.values())) == 1, "init")
    curves = {}
    losses = {k: [] for k in ARMS}
    for step in range(1, STEPS + 1):
        x, y = batch(g, base, 32, "train")
        for k, p in par.items():
            opts[k].zero_grad(set_to_none=True)
            z = mapping(x, qr(p), k, gain=logs[k].exp())
            labels = y.roll(1) if k.startswith("shuffled") else y
            loss = torch.nn.functional.softplus(-diff(z) * labels).mean()
            loss.backward()
            ensure(
                bool(torch.isfinite(loss) and torch.isfinite(p.grad).all()), "numeric"
            )
            opts[k].step()
            with torch.no_grad():
                logs[k].clamp_(min=0)
                ensure(torch.isfinite(logs[k].exp()).item(), "gain")
            losses[k].append(loss.item())
        if step in (16, 64, 128, 256, 512):
            curves[step] = {
                k: dict(loss=sum(v[-16:]) / 16, gain=logs[k].exp().item())
                for k, v in losses.items()
            }
    models = {k: (k, qr(p.detach()), logs[k].exp().detach()) for k, p in par.items()}
    models.update(
        raw=("raw", initial, None),
        untrained=("cayley", initial, None),
        oracle=("cayley", base, None),
        oracle_gain=("gain", base, logs["gain"].exp().detach()),
    )
    test = torch.Generator().manual_seed(seed + 100000)
    result = {
        mode: evaluate(models, test, base, n, mode)
        for mode, n in (
            ("continuous", 2048),
            ("stress", 2048),
            ("opposite", 512),
            ("weak", 512),
        )
    }
    ok = {}
    for name, shuf in [("cayley", "shuffled"), ("gain", "shuffled_gain")]:
        ok[name] = (
            all(
                v[name]["accuracy"] >= 0.75
                and v[name]["accuracy"]
                - max(v[k]["accuracy"] for k in ("raw", "untrained", shuf))
                >= 0.1
                for mode, v in result.items()
                if mode in ("continuous", "stress")
            )
            and min(result[k][name]["accuracy"] for k in ("opposite", "weak")) >= 0.90
            and max(r[name]["max_error"] for r in result.values()) < 1e-6
        )
    return dict(init=initial_shas, last16_loss=curves, tests=result, screen=ok)


if __name__ == "__main__":
    torch.set_num_threads(1)
    release = verify()
    ensure(torch.__version__.split("+")[0] == "2.8.0", "torch")
    record = {str(s): one(s) for s in (20371, 20372)}
    save(
        Path(sys.argv[1]),
        dict(release=release, synthetic_only=True, steps=STEPS, seeds=record),
    )
    print({s: r["screen"] for s, r in record.items()})
