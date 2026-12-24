"""Protect the calibrated price reader while writing ordered values."""

import torch
import torch.nn.functional as F


from .net import legal


def rows(z):
    n = int(z[0, 0])
    assert z.ndim == 2 and z.size(1) == 4096 and (z[:, 0] == n).all() and 1 <= n <= 512
    return z[:, 8 : n * 8].reshape(len(z), n - 1, 8)


def affine(a, w):
    return F.pad(a, (0, 1), value=1.0) @ w


def calibrate(z, x):
    def fit(a, y):
        return torch.linalg.lstsq(
            F.pad(a.double(), (0, 1), value=1.0), y.double(), driver="gelsd"
        ).solution

    y = x.double() / z[:, 2:3, None].double()
    d = fit(rows(z).flatten(0, 1), y[:, 1:].flatten(0, 1))
    first = fit(z[:, 3:8], y[:, 0, 1:])
    assert torch.linalg.matrix_rank(d[:8]) == 4
    basis = torch.linalg.qr(d[:8], mode="complete").Q
    return dict(d=d.float(), first=first.float(), basis=basis)


def quote(z, w):
    first = F.pad(affine(z[:, 3:8], w["first"]), (1, 0))
    return torch.cat([first[:, None], affine(rows(z), w["d"])], 1)


def decode(z, w):
    return legal(quote(z, w) * z[:, 2:3, None])


def store(z, w, marks):
    assert (z[:, 0] == 512).all() and marks.shape == (len(z), 9)
    saved = z.clone()
    v = saved[:, -24:].view(len(z), 3, 8)
    v.copy_((v.double() @ w["basis"]).float())
    v[:, :, 4:7] = marks.reshape(-1, 3, 3)
    return torch.frombuffer(
        bytearray(saved.numpy().tobytes()), dtype=torch.float32
    ).view(-1, 4096)


def observe(saved, w):
    base = saved.clone()
    v = base[:, -24:].view(len(saved), 3, 8)
    marks = v[:, :, 4:7].clone().reshape(-1, 9)
    v.copy_((v[:, :, :4].double() @ w["basis"][:, :4].T).float())
    return marks, base
