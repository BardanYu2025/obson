"""A hand-set counterexample, with no market or trained parameters."""

import json

import torch
from model import D, Model, N, relative


def residual(y, x, valid):
    e = (y - x) * valid[..., None]
    return torch.stack((e.abs().sum(), (e[..., 1:] - e[..., :1]).abs().sum()))


def select(active):
    assert 0 < 2 * active <= D
    kept = [*range(active), *range(D, D + active)]
    extra = range(active, D - active)
    return torch.eye(2 * D)[:, kept + list(extra)]


@torch.no_grad()
def witness(gain):
    net = Model().eval()
    for p in net.parameters():
        p.zero_()
    scale = torch.tensor([gain, 1.0, 1.0, 1.0])
    net.start[0].weight[:4].copy_(scale.diag())
    net.price.weight[:, :4].copy_(scale.reciprocal().diag())
    net.joint.time.copy_(torch.eye(N))
    for k, b in enumerate(net.joint.fold):
        b.copy_(select(4 * (2**k)))
    net.joint.end[:, -3:].copy_(torch.eye(3))
    matrices = net.joint.matrices()
    for m in [matrices[0], *matrices[1]]:
        assert torch.equal(m.T @ m, torch.eye(D))
    return net, matrices


def triplet():
    o = (torch.arange(N, dtype=torch.float64) % 2).repeat(3, 1)
    o[2].neg_()
    c = o + torch.tensor([2.0, -2.0, 2.0])[:, None]
    x = torch.stack((o, torch.maximum(c, o) + 1, torch.minimum(c, o) - 1, c), -1)
    return 4000.0 * torch.exp(x / 1e4)


def variable():
    g = torch.Generator().manual_seed(120)
    o = 4000 + torch.randint(-6, 7, (6, N), generator=g).cumsum(1)
    c = o + torch.randint(-5, 6, o.shape, generator=g)
    h = torch.maximum(o, c) + torch.randint(0, 4, o.shape, generator=g)
    low = torch.minimum(o, c) - torch.randint(0, 4, o.shape, generator=g)
    return torch.stack((o, h, low, c), -1).double(), torch.tensor(
        [1, 2, 17, 255, 511, 512]
    )


def addresses(net, mats):
    h = torch.zeros(1, N, D)
    h[0, :, :4] = torch.arange(1, N * 4 + 1).view(N, 4)
    code = net.joint.pack(h, mats)
    assert torch.equal(code[code != 0], torch.arange(1, N * 4 + 1))
    assert torch.equal(net.joint.unpack(code, mats), h)
    return int((code != 0).sum())


def verify(net, mats, q, lens):
    x, valid, _, _ = relative(q, lens)
    record = net.record(q, lens, mats)
    assert torch.isfinite(record).all()
    restored = net.recover(record, mats)
    y = net.decode(record[:, 3:], mats, valid)
    loss = residual(y, x, valid) / (7 * lens.sum() - len(lens))
    err = (1e4 * torch.log(restored[valid] / q[valid])).abs().max().item()
    assert torch.isnan(restored[~valid]).all()
    assert err < 0.01 and loss.max() < 0.0001
    return dict(lengths=lens.tolist(), loss=loss.tolist(), max_log_bp=err), record[
        :, 3:
    ]


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    torch.manual_seed(120)
    out = {}
    for gain in (1, 8):
        net, mats = witness(gain)
        count = addresses(net, mats)
        check, _ = verify(net, mats, *variable())
        tri, c = verify(net, mats, triplet(), torch.tensor([N] * 3))
        sim = torch.cosine_similarity(c[:1].double(), c[1:].double()).tolist()
        assert (sim[0] < sim[1]) if gain == 1 else (sim[0] > sim[1])
        out[str(gain)] = dict(
            addresses=count, variable=check, triplet=tri, cosine_ab_ac=sim
        )
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
