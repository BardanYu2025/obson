"""One change of coordinates, binary first access, original frozen price decoder."""

import torch
from torch import nn
from model import CONTENT, N
from network import Screen
from base import ROOT, sha, ensure, read

WIDTHS = (8, 16, 32)
# D dual basis, T tied, E pointwise RMS, R identical dual basis on raw OHLC.
ARMS = "DTER"


def restore(folder, seed):
    meta = read(ROOT / "configs/parents.json")[str(seed)]
    path = folder / f"{seed}-warm.pt"
    ensure(sha(path) == meta["checkpoint"], "parent")
    weights, _ = torch.load(path, weights_only=True, map_location="cpu")
    for name in ("beta", "adjust"):
        ensure(torch.count_nonzero(weights.pop(name)) == 0, "unused controls")
    net = Screen()
    net.load_state_dict(weights, strict=True)
    net.requires_grad_(False)
    net.eval()
    return net


def span(x):
    return x.amax(-1) - x.amin(-1)


def fourth(e):
    # Mean of every ordered difference to the fourth power; include the known opening at zero.
    f = torch.nn.functional.pad(e, (1, 0))
    u = f - f.mean(-1, keepdim=True)
    return (2 * u.pow(4).mean(-1) + 6 * u.square().mean(-1).square() + 1e-16).pow(0.25)


def pca(x, k):
    m = x.double().mean(0)
    y = x.double() - m
    _, v = torch.linalg.eigh(y.T @ y)
    q = v[:, -k:].flip(-1)
    return m.float(), q.float(), (y @ q).square().mean(0).sqrt().float()


def quantize(s, step):
    h = s / step
    ix = (h + 7.5).round().clamp(0, 15)
    value = (ix - 7.5) * step
    if torch.is_grad_enabled():
        # Exact quantized forward, clipped straight-through gradient for rounded symbol.
        straight = h.clamp(-7.5, 7.5)
        value = ((ix - 7.5).detach() + (straight - straight.detach())) * step
    return ix.to(torch.uint8), value


def pack(ix):
    assert ix.dtype == torch.uint8 and ix.size(1) % 2 == 0
    return ix[:, ::2] * 16 + ix[:, 1::2]


def unpack(code):
    assert code.dtype == torch.uint8
    return torch.stack((code // 16, code % 16), 2).flatten(1)


class Record(nn.Module):
    def __init__(self, bank, arm):
        super().__init__()
        assert arm in ARMS
        self.arm = arm
        mu, q, sd = pca(bank, 32)
        self.register_buffer("mu", mu)
        self.register_buffer("initial", 0.4 * sd)
        self.basis = nn.Parameter(q)
        self.skew = nn.Parameter(torch.zeros_like(q))
        self.log_step = nn.Parameter(torch.zeros(32))

    def maps(self):
        q, r = torch.linalg.qr(self.basis)
        q = q * torch.where(r.diagonal() < 0, -1.0, 1.0)
        b = q.T
        if self.arm != "T":
            b = b + (self.skew - q @ (q.T @ self.skew)).T
        return q, b, self.initial * self.log_step.exp()

    def first(self, z, m):
        q, _, step = m
        ix, _ = quantize((z - self.mu) @ q, step)
        return pack(ix)

    def preview(self, code, m):
        _, b, step = m
        ix = unpack(code)
        k = ix.size(1)
        return self.mu + ((ix.float() - 7.5) * step[:k]) @ b[:k]

    def progressive(self, z, m):
        q, b, step = m
        _, v = quantize((z - self.mu) @ q, step)
        return torch.cat([self.mu + v[:, :k] @ b[:k] for k in WIDTHS])

    @torch.no_grad()
    def full_maps(self, m):
        q, b, _ = m
        complement = torch.linalg.qr(q.double(), mode="complete").Q[:, 32:]
        inv = torch.cat((b.double(), complement.T), 0)
        # Use the actual rounded FP32 learned directions for the first 32 values.
        write = torch.cat(
            (q.double(), complement - q.double() @ (b.double() @ complement)), dim=1
        )
        return write, inv


def close(net, arm, x, mats):
    if arm == "R":
        return x.view(-1, N, 4)[..., 3]
    assert x.shape[1] == CONTENT
    return net.readback(x, mats)[..., 3]


def objective(net, model, z, x, mats):
    pred = close(net, model.arm, model.progressive(z, model.maps()), mats)
    error = pred - x[..., 3].repeat(len(WIDTHS), 1)
    return (
        (error.square().mean(1) + 1e-12).sqrt() if model.arm == "E" else fourth(error)
    ).mean()
