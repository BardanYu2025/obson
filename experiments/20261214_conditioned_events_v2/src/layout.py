"""Absolute dyadic cells on a serial bar grid. No timestamps or price bypass."""

import torch
from .model import dct


def origins(seed, n):
    # Cover every possible starting phase equally, independently of path values.
    g = torch.Generator().manual_seed(550000 + int(seed))
    return torch.cat(
        [torch.randperm(504, generator=g) for _ in range((n + 503) // 504)]
    )[:n]


def parts(ordinal):
    # First edge ends at ordinal+1. Use 63 complete octets and the three
    # remaining dyadic cells, one each of lengths 4, 2 and 1.
    phase = ordinal % 8
    lead = 7 - phase
    full = lead[:, None] + torch.arange(504)
    addresses = []
    for k in (4, 2, 1):
        start = torch.where((lead & k) != 0, lead % k, 511 - phase % (2 * k))
        addresses.append(start[:, None] + torch.arange(k))
    return full, addresses


def detail_index(net, base, ordinal, adaptive):
    if adaptive:
        gain = net.priority(base).flatten(1)
        idx = gain.argsort(dim=1, descending=True, stable=True)[:, :59]
        return idx.sort(dim=1).values
    # Every 63 successive complete cells visit each residue once.
    # Skip four detail coordinates on a permanent physical grid.
    codes = (ordinal[:, None] // 8 + 1 + torch.arange(63)) % 63
    skip = (codes == 0) | (codes == 16) | (codes == 32) | (codes == 48)
    return (2 * torch.arange(63).expand_as(codes))[~skip].reshape(len(base), 59)


def unpack(net, base, idx, tail):
    values = base.new_zeros(len(base), 126).scatter_(1, idx, tail)
    mask = base.new_zeros(len(base), 126).scatter_(1, idx, 1.0)
    return torch.cat((base, values.reshape(-1, 63, 2)), dim=-1), mask.reshape(-1, 63, 2)


class Anchored:
    def __init__(self, net, adaptive):
        self.net = net
        self.adaptive = adaptive
        self.bases = [dct(4, 3), dct(2, 2), dct(1, 1)]

    def encode(self, x, ordinal):
        if x.ndim != 2 or x.shape[1] != 511 or x.dtype != torch.float32:
            raise ValueError("expected 511 float32 changes")
        if ordinal.dtype != torch.long or ordinal.shape != (len(x),):
            raise ValueError("one integer per window")
        phase = ordinal % 504
        pos, fragments = parts(phase)
        full = x.gather(1, pos).reshape(-1, 63, 8)
        raw = full @ self.net.basis.T
        h = full - full.mean(-1, keepdim=True) if self.net.split else full
        delta = self.net.encoder(h)
        if self.net.split:
            delta = torch.cat(
                [torch.zeros_like(delta[:, :, :1]), delta[:, :, 1:]], dim=2
            )
        written = raw + delta
        base = written[:, :, :2]
        idx = detail_index(self.net, base, phase, self.adaptive)
        tail = written[:, :, 2:].flatten(1).gather(1, idx)
        small = [
            x.gather(1, part) @ m.T
            for part, m in zip(fragments, self.bases, strict=True)
        ]
        return torch.cat(
            [phase[:, None].float() / 256 - 1, base.flatten(1), tail, *small], dim=1
        )

    def parse(self, z):
        if (
            z.ndim != 2
            or z.size(1) != 192
            or z.dtype != torch.float32
            or not torch.isfinite(z).all()
        ):
            raise ValueError("bad state")
        phase = ((z[:, 0] + 1) * 256).long()
        if (
            not torch.equal(z[:, 0], phase.float() / 256 - 1)
            or phase.min() < 0
            or phase.max() >= 504
        ):
            raise ValueError("bad phase")
        pos, fragments = parts(phase)
        base = z[:, 1:127].reshape(-1, 63, 2)
        idx = detail_index(self.net, base, phase, self.adaptive)
        value, mask = unpack(self.net, base, idx, z[:, 127:186])
        small = z.new_zeros(len(z), 511)
        for dest, row, m in zip(
            fragments, z[:, 186:].split((3, 2, 1), dim=1), self.bases, strict=True
        ):
            small.scatter_(1, dest, row @ m)
        return value, mask, pos, small

    def decode(self, z):
        value, mask, pos, small = self.parse(z)
        full = self.net.reconstruct(value, mask)
        return small.scatter(1, pos, full.flatten(1))

    def local(self, z):
        # Only unpack the stored row. No use of trained nonlinear decoder.
        value, mask, pos, small = self.parse(z)
        return torch.cat([value, mask], dim=2), pos, small


def legacy_local(net, z, adaptive):
    base = z[:, :128].reshape(-1, 64, 2)
    idx = net.addresses(base, adaptive)
    val = z.new_zeros(len(z), 128).scatter(1, idx, z[:, 128:])
    mask = z.new_zeros(len(z), 128).scatter(1, idx, 1.0)
    rows = torch.cat((base, val.reshape(-1, 64, 2), mask.reshape(-1, 64, 2)), dim=2)
    return rows
