"""Frozen synthetic weights only. No access to market data."""

import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch
from .artificial import tape, expand, signs, create
from .codec import Model
from .lattice import encode, pack, unpack


def nearest(x, n):
    k, r = np.divmod(x, n)
    return k + ((2 * r > n) | ((2 * r == n) & ((k & 1) == 1)))


def dense(x, layer, clip):
    def coef(p):
        return np.rint(p.detach().numpy().astype(float).clip(-clip, clip) * 256).astype(
            np.int64
        )

    v = (
        x @ coef(layer.weight).T
        + np.rint(layer.bias.detach().numpy().astype(float).clip(-2, 2) * 256).astype(
            np.int64
        )
        * 128
    )
    assert np.max(np.abs(v)) < 2**24
    return nearest(v, 256)


def shift(x, layer):
    h = dense(x, layer.embed, 1.5).clip(0, 512)
    blocks = [h]
    for w in (16, 64, 256):
        a = np.pad(h, ((0, 0), (w // 2, w // 2 - 1), (0, 0)))
        prefix = np.pad(a.cumsum(1), ((0, 0), (1, 0), (0, 0)))
        blocks.append(nearest(prefix[:, w:] - prefix[:, :-w], w))
    t = dense(np.concatenate(blocks, -1), layer.fuse, 1.5).clip(0, 512)
    return dense(t, layer.write, 1.5).clip(-512, 512)


def mod(x):
    return (x + 2048) % 4096 - 2048


def reference(x, net):
    a, b = np.split(x.astype(np.int64), 2, axis=-1)
    u = mod(b + shift(a, net.f))
    v = mod(a + shift(u, net.g))
    return np.concatenate([v, u], -1)


@torch.no_grad()
def apply(net, q, check=False):
    inp = torch.from_numpy(q.astype(np.float32))
    flat = net(inp)
    c = flat.reshape(-1, 512, 4).numpy().astype(np.int16)
    u = unpack(pack(c))
    assert np.array_equal(u, c)
    inv = torch.cat(
        [net.recover(v) for v in torch.from_numpy(u).float().flatten(1).split(7)]
    )
    assert torch.equal(inv, inp)
    if check:
        assert np.array_equal(c, reference(q, net))
    return c.astype(float)


def chart(x):
    r, b, u, d = x.double().unbind(2)
    c = r.cumsum(1)
    o = c + b
    return torch.stack(
        [o, torch.maximum(o, c) + u, torch.minimum(o, c) - d, c], -1
    ).numpy()


def matched(n):
    g = torch.Generator().manual_seed(94631)
    regime = signs(n, g)

    def make():
        vol = expand(regime, g)
        x = create(torch.zeros_like(vol), vol, g)[:, :512].clone()
        x[:, ::256, 0] = -x[:, ::256, 1]
        x[:, :, 2:] = torch.randn((n, 512, 2), generator=g).abs() * 0.43
        return x

    x, p = make(), make()
    return chart(torch.stack([x, p, p.roll(256, 1)], 1).flatten(0, 1))


def independent(n):
    return chart(tape(3 * n, 812724)[:, :512])


def strength(p):
    # Block-local first step never uses a close from a different support.
    q = p.reshape(-1, 64, 8, 4)
    r = np.diff(q[:, :, :, 3], axis=2, prepend=q[:, :, :1, 0])
    return np.sqrt(np.mean(r * r, axis=2))


def margin(x, center=False):
    a = x.reshape(len(x), -1).astype(float)
    if center:
        a = a - a.mean(1, keepdims=True)
    a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    return np.sum(a[::3] * (a[1::3] - a[2::3]), 1)


def one(p, models, hidden):
    if hidden:
        m = np.broadcast_to(np.arange(512) // 8 % 2 == 0, p.shape[:2])
        st = strength(p)
        truth = np.sign(margin(st[:, 1::2], True))
        rule = margin(st[:, ::2], True)
    else:
        m = None
        truth = np.ones(len(p) // 3)
        r = strength(p).reshape(len(p), 8, 8)
        rule = margin(np.mean(r * r, axis=-1) ** 0.5, True)
    assert (truth != 0).all()
    q = encode(p, m)
    rows = [margin(q), rule]
    for net in models:
        rows.append(
            np.concatenate(
                [
                    margin(apply(net, chunk, i == 0))
                    for i, chunk in enumerate(np.split(q, len(p) // 48))
                ]
            )
        )
    return np.column_stack(rows) * truth[:, None]


def paired(x):
    g = np.random.default_rng(2253)
    boot = np.concatenate(
        [x[g.integers(0, len(x), (200, len(x)))].mean(1) for _ in range(50)]
    )
    return [float(x.mean()), *np.quantile(boot, [0.005, 0.995]).tolist()]


def measure(d):
    scores = (np.sign(d) + 1) / 2
    return dict(
        count=len(scores),
        accuracy=scores.mean(0).tolist(),
        to_initial=[paired(scores[:, j] - scores[:, 0]) for j in (3, 5)],
        to_overlap=[paired(scores[:, j] - scores[:, j - 1]) for j in (3, 5)],
        rule_to_initial=paired(scores[:, 1] - scores[:, 0]),
    )


def run(path):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    path.mkdir(exist_ok=False, parents=True)
    root = Path(__file__).resolve().parents[1]
    origin = json.loads((root / "configs/origin.json").read_text())
    nets = []
    rng = np.random.default_rng(98764)
    edge = rng.integers(-2048, 2048, size=(16, 512, 4), dtype=np.int16)
    edge[:2] = np.arange(-2048, 2048).reshape(2, 512, 4)
    for f, digest in sorted(origin["weights"].items()):
        target = root.parents[1] / f
        assert hashlib.sha256(target.read_bytes()).hexdigest() == digest
        net = Model()
        net.load_state_dict(
            torch.load(target, weights_only=True, map_location="cpu")["net"]
        )
        net.eval()
        net.requires_grad_(False)
        apply(net, edge, True)
        nets.append(net)
    w = one(matched(512), nets, False)
    h = one(independent(2048), nets, True)
    out = dict(
        wick=measure(w),
        history=measure(h),
        order=["initial", "rule", *[Path(f).stem for f in sorted(origin["weights"])]],
        integer_match=True,
    )
    np.savez_compressed(path / "margins.npz", wick=w, history=h)
    (path / "audit.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(out)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
