"""Simultaneous signed paths and range profiles from one 512-coordinate state."""

from pathlib import Path
import hashlib
import json
import torch
from .memory import Encoder

ROOT = Path(__file__).resolve().parents[1]
BIG = dict(d=512, heads=8)


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def verify():
    for name, h in json.loads((ROOT / "release.json").read_text())["files"].items():
        if sha(ROOT / name) != h:
            raise ValueError(name)
    return sha(ROOT / "release.json")


@torch.no_grad()
def build(net, k):
    # Use only the stem and learned linear branch of the actual closed encoder.
    for p in net.parameters():
        p.zero_()
    net.stem.weight[0, 0] = 1
    net.stem.weight[1, 1:3] = 1
    net.stem.weight[2, 1] = 1
    net.stem.weight[3, 2] = 1
    net.sensor[0].weight[0, 0] = k
    net.sensor[0].weight[1, 0] = -k
    net.sensor[2].weight[1, :2] = 5 / k
    for j, layer in enumerate(net.layers):
        s = 2**j
        # child state: s returns, ceil(s/32) range sums, total U,D,g.
        w = max(s // 32, 1)
        parent = max(2 * s // 32, 1)
        for side, M in enumerate(layer.pair.weight.chunk(2, 1)):
            if j < 8:
                M[side * s : (side + 1) * s, :s] = torch.eye(s)
                base = 2 * s
            else:
                M[:482, :s] = (
                    torch.eye(512, dtype=M.dtype)
                    .unfold(1, 31, 1)
                    .sum(-1)
                    .T[:, side * s : (side + 1) * s]
                )
                base = 482
                M[501, :s] = 1.0
            b = base + (side * w if parent > 1 else 0)
            M[b : b + w, s : s + w] = torch.eye(w)
            M[base + parent : base + parent + 3, s + w : s + w + 3] = torch.eye(3)
        if j < 8:
            layer.join[s] = 1
        else:
            layer.join[s - 30 : s + 1] = 1
            layer.join[501] = 1
        layer.join[base + parent + 2] = 1


@torch.no_grad()
def verify_joint():
    k = 4096
    torch.manual_seed(70632)
    net = Encoder(**BIG).double()
    build(net, k)
    # Carry all signed basis columns through the nine actual linear maps.
    T = net.stem.weight[:, 0, None]
    for block in net.layers:
        T = torch.cat([m @ T for m in block.pair.weight.chunk(2, 1)], 1)
    matrix = torch.eye(512, dtype=T.dtype).unfold(1, 31, 1).sum(-1).T
    assert torch.equal(T[:482], matrix)
    assert torch.linalg.matrix_rank(matrix).item() == 482
    # Cover arbitrary b, g and small |b| around the activation transition.
    x = torch.randn(6, 512, 4, dtype=torch.double)
    x[:, :, 2:].abs_()
    x[:, 0, 0] = 0.0
    x[-1, :, 1] /= k
    z = net(x, "closed")
    signed = (x[..., 0] + x[..., 1]).unfold(1, 31, 1).sum(-1)
    expect = (x[..., 1].abs() + x[..., 2] + x[..., 3]).reshape(-1, 16, 32).mean(-1)
    sums = x[:, :, [2, 3, 0]].sum(1)
    a = (z[:, :482] - signed).abs().max().item()
    b = (z[:, 482:498] / 32 - expect).abs().max().item()
    c = (z[:, 498:501] - sums).abs().max().item()
    c = max(c, (z[:, 501] - (x[..., 0] + x[..., 1]).sum(1)).abs().max().item())
    assert a < 1.0e-10 and b < 0.8 / k and c < 1.0e-10
    return dict(
        rank_signed=482,
        range_rank=16,
        sums=4,
        used=502,
        width=512,
        signed_error=a,
        per_bin_mean_range_error=b,
        bound=0.8 / k,
        total_error=c,
    )
