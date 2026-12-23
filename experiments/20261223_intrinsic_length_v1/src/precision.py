"""Arithmetic only, test transport separately from learning."""

import torch
from .quote import pack, read_pairs
from .identity import verify, emit


def one(code, dtype, amplitude):
    n = 512
    rng = torch.Generator().manual_seed(747)
    x = torch.rand(1, 1, n, 4, 2, dtype=dtype, generator=rng) * 2 - 1
    x[:, 0, 0, :, 0] = torch.tensor([0.0, -1.0, 1.0, 0.0])
    x = x.expand(1, n, n, 4, 2).clone() * amplitude
    present = torch.arange(n)[None, :] <= torch.arange(n)[:, None]
    if code != "two":
        x = x[..., 0:1]
    x.requires_grad_()
    z = pack(x, present, torch.tensor([4567.25]), code)[0]
    ok, v = read_pairs(z, n, code)
    assert torch.equal(present, ok)
    a = x[0, ..., 0][ok]
    first = v[..., 0][ok]
    err = (first - a).abs()
    loss = first.sum()
    grad = torch.autograd.grad(loss, x)[0][0, ..., 0]
    stat = dict(
        lengths=n,
        mass_bp=float(
            (z.detach().norm(dim=1).double() / 4567.25).log().abs().max() * 1e4
        ),
        peak=float(err.detach().max()),
        scaled=float((err.detach() / (1 + a.detach().abs())).max()),
        peak_gradient_error=float((grad[ok] - 1).abs().max()),
        padded_gradient=float(grad[~ok].abs().max()),
    )
    return stat


if __name__ == "__main__":
    torch.set_num_threads(1)
    rev = verify()
    emit(
        "precision.json",
        dict(
            commit=rev,
            experiments={
                c: {
                    str(d): {a: one(c, d, a) for a in (1, 100, 10000)}
                    for d in (torch.float32, torch.float64)
                }
                for c in ("ratio", "two")
            },
        ),
    )
