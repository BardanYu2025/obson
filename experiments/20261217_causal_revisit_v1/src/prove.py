"""Reachability, strict horizon, one solution in the actual full-width network."""

import json
import hashlib
from pathlib import Path
import numpy as np
import torch
from .memory import Encoder, MODES

ROOT = Path(__file__).resolve().parents[1]
BIG = dict(d=512, heads=8)


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def verify():
    for name, expected in json.loads((ROOT / "release.json").read_text())[
        "files"
    ].items():
        if sha(ROOT / name) != expected:
            raise ValueError(name)
    return sha(ROOT / "release.json")


def kernels():
    plain = res = pair = np.array([1.0])
    for i in range(9):
        s = 2**i
        u = np.ones(s + 1) / (s + 1)
        plain = np.convolve(plain, u)
        skip = u * 0.5
        skip[0] += 0.5
        res = np.convolve(res, skip)
        pair = np.convolve(pair, np.r_[0.5, np.zeros(s - 1), 0.5])

    def info(w):
        return dict(
            oldest=float(w[-1]),
            earliest64=float(w[-64:].sum()),
            latest64=float(w[:64].sum()),
            expected_age=float(np.arange(512) @ w),
            positions=int((w > 0).sum()),
        )

    return dict(equal=info(plain), half_skip=info(res), balanced=info(pair)), np.stack(
        (plain, res, pair)
    )


@torch.no_grad()
def set_route(net):
    # Copy an arbitrary vector of signed close increments. The bridge belongs at entry s of the new half.
    for p in net.parameters():
        p.zero_()
    net.stem.weight[0, 0] = 1.0
    for level, layer in enumerate(net.layers):
        n = 2**level
        layer.pair.weight[:n, :n].copy_(torch.eye(n))
        layer.pair.weight[n : 2 * n, net.d : net.d + n].copy_(torch.eye(n))
        layer.join[n] = 1.0


@torch.no_grad()
def construct():
    net = Encoder(**BIG).double()
    set_route(net)
    x = torch.randn(
        3, 512, 4, dtype=torch.double, generator=torch.Generator().manual_seed(167)
    )
    x[:, :, 2:].abs_()
    x[:, 0, 0] = 0
    true = x[:, :, :2].sum(-1)
    y = net(x, "active")
    error = (y - true).abs().max().item()
    # Verify the map of all 512 basis vectors directly on the transfer matrices.
    T = net.stem.weight[:, 0, None]
    for block in net.layers:
        T = torch.cat([part @ T for part in block.pair.weight.chunk(2, 1)], 1)
    assert torch.equal(T, torch.eye(512, dtype=T.dtype)) and error < 1.0e-12
    # A first-bar cue chooses how to compare two intervening upper/lower wicks.
    # The merge path still discards all wicks. Linear probe uses only the last z coordinate.
    w = net.stem.weight
    w[1, 1], w[1, 2] = 1.0, -1.0
    w[2, 1], w[2, 2] = -1.0, 1.0
    w[3, 1], w[3, 2] = 1.0, 1.0
    w[4, 1], w[4, 2] = -1.0, -1.0
    m = net.read
    m.q.weight[32, 0] = 0.2
    m.q.weight[32, 5] = -0.2
    m.k.weight[32, 3] = 0.5
    m.k.weight[32, 4] = -0.5
    m.v.weight[0, 1] = 0.5
    m.v.weight[0, 2] = -0.5
    m.o.weight[-1, 0] = 1.0
    v = torch.zeros(4, 512, 4, dtype=torch.double)
    v[:, 0, 1] = torch.tensor([1.0, 1.0, -1.0, -1.0])
    v[::2, 511 - 32, 2] = v[::2, 511 - 128, 3] = 1.0
    v[1::2, 511 - 32, 3] = v[1::2, 511 - 128, 2] = 1.0
    z = {k: net(v, k) for k in MODES}
    assert torch.equal(z["closed"][::2], z["closed"][1::2])
    assert torch.equal(z["bar"][::2], z["bar"][1::2])
    assert z["active"][:, -1].sign().tolist() == [1, -1, -1, 1]
    return dict(
        full_error=error,
        linear_rank=512,
        price_projection="identity",
        probe={k: u[:, -1].tolist() for k, u in z.items()},
    )


@torch.no_grad()
def horizon():
    torch.manual_seed(78143)
    net = Encoder().double()
    x = torch.randn(1, 1023, 4, dtype=torch.double)
    x[:, :, 2:].abs_()
    x[:, 0, 0] = 0
    out = {}
    for mode in MODES:
        y = net.stream(x, mode)
        ends = torch.arange(511, 1023)
        vals = []
        for batch in ends.split(16):
            a = x[:, batch[:, None] - torch.arange(511, -1, -1)][0].clone()
            a[:, 0, 0] = 0.0
            vals.append(net(a, mode))
        err = float((y[0, 511:] - torch.cat(vals)).abs().max())
        corrupt = x.clone()
        corrupt[:, :511] = 20.0
        corrupt[:, 511, 0] = 399.0
        z = net.stream(corrupt, mode)
        old = float((z[:, -1] - y[:, -1]).abs().max())
        future = x.clone()
        future[:, 512:] = 23.0
        w = net.stream(future, mode)
        tail = float((w[:, :512] - y[:, :512]).abs().max())
        assert max(old, tail, err) < 1.0e-9
        out[mode] = dict(n=len(ends), stream_error=err, expired=old, future=tail)
    return out


def main():
    torch.set_num_threads(3)
    seal = verify()
    p, k = kernels()
    report = dict(release=seal, paths=p, construction=construct(), horizon=horizon())
    base = ROOT / "runs/proof"
    base.mkdir(parents=True, exist_ok=False)
    np.savez(base / "paths.npz", mass=k)
    report["sha256"] = sha(base / "paths.npz")
    (base / "proof.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(report, flush=True)


if __name__ == "__main__":
    main()
