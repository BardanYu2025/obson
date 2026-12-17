"""Constructive proof with synthetic fields, no optimizer or data loader."""

from pathlib import Path
import hashlib
import json
import torch
from .sequence import Sequence

ROOT = Path(__file__).resolve().parents[1]
D = 256
C = 256


@torch.no_grad()
def witness():
    m = Sequence(d=D, heads=8, depth=4).eval()
    for w in m.parameters():
        w.zero_()
    f = m.f
    f.proj.weight[0, 0] = 1.0
    f.proj.weight[1, 0] = -1.0
    a = f.body[1]
    a.norm.weight.fill_(1.0)
    a.proj.bias[24] = 32**0.5
    a.proj.bias[D + 25] = -1.0
    a.proj.weight[2 * D, 0] = 1.0
    a.out.weight[2, 0] = 1.0
    a.out.weight[3, 0] = -1.0
    f.read[0].weight.fill_(1.0)
    f.read[1].weight[2, 2] = 1.0
    # A nonzero, arbitrary local path shared by each pair.
    m.linear[0].copy_(torch.linspace(-0.05, 0.05, 17, dtype=torch.double))
    return m


def analytic(x):
    r = x[..., :2].sum(-1)
    t = r.asinh()
    v = t / (2 * t.square() / D + 1.0e-5).sqrt()
    a = ((torch.arange(512, dtype=torch.double) - C) * 0.001).sin().softmax(0)
    b = (v * a).sum(-1)
    s = b / (2 * (t[:, C].square() + b.square()) / D + 1.0e-5).sqrt()
    w = torch.linspace(-0.05, 0.05, 17, dtype=torch.double) * 3.0
    return (r[:, C - 8 : C + 9] * w).sum(-1) + 0.3 * s


def examples():
    gen = torch.Generator().manual_seed(880260)
    x = torch.randn(247, 512, 4, generator=gen, dtype=torch.double)
    x[..., 2:] = x[..., 2:].abs()
    x[:, 0, 0] = 0
    for j, d in enumerate(range(9, 256)):
        x[j, C - d, :2] = torch.tensor([0.0, -1.0], dtype=x.dtype)
        x[j, C + d, :2] = torch.tensor([0.0, 1.0], dtype=x.dtype)
    y = x.clone()
    for j, d in enumerate(range(9, 256)):
        y[j, [C - d, C + d]] = x[j, [C + d, C - d]]
    return x, y


@torch.no_grad()
def run():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)

    def sha(f):
        return hashlib.sha256(f.read_bytes()).hexdigest()

    for k, h in json.loads((ROOT / "release.json").read_text())["files"].items():
        if sha(ROOT / k) != h:
            raise ValueError(k)
    model = witness()
    x, y = examples()
    assert torch.equal(x[:, C - 8 : C + 9], y[:, C - 8 : C + 9])
    t = analytic(x) - analytic(y)
    assert (t > 0).all()
    ids = torch.tensor([0, 7, 23, 55, 119, 183, 246])
    batch = torch.cat([x[ids], y[ids]])
    z = model(batch)
    err = (analytic(batch) - z[:, C, 4]).abs().max().item()
    diff = z[: len(ids), C, 4] - z[len(ids) :, C, 4]
    inv = (model.inverse(z) - batch).abs().max().item()
    model.filter_only = True
    local = model(batch)[:, C, 4:]
    ties = (local[: len(ids)] == local[len(ids) :]).all(-1)
    if not (ties.all() and (diff > 0).all() and err < 1.0e-10 and inv < 1.0e-9):
        raise ArithmeticError()
    return dict(
        release=sha(ROOT / "release.json"),
        formula_distances=len(t),
        min_difference=t.min().item(),
        actual_distances=(ids + 9).tolist(),
        actual_difference=diff.tolist(),
        actual_local_ties=int(ties.sum()),
        formula_max_error=err,
        inverse_max_error=inv,
        synthetic=True,
        updates=0,
    )


if __name__ == "__main__":
    data = run()
    d = ROOT / "runs" / "proof"
    d.mkdir(exist_ok=False, parents=True)
    (d / "results.json").write_text(json.dumps(data, indent=2) + "\n")
    print(data)
