"""Synthetic CPU only. No data loaders or checkpoint import."""

import sys
from pathlib import Path
import hashlib
import numpy as np
import torch
from torch.nn import functional as F
from .joint import Joint, ortho
from .measure import context, merge, quartet, relative, write


def charts(rng, n, stress):
    # Positive integer OHLC with disjoint paths. Stress changes drift, noise and wicks.
    r = rng.integers(-2, 3, (n, 512))
    if stress:
        r = r * rng.integers(1, 4, (n, 1)) + rng.integers(-1, 2, (n, 16)).repeat(32, 1)
    c = 50000 + r.cumsum(1)
    o = np.column_stack([np.full(n, 50000), c[:, :-1]])
    w = rng.integers(0, 10 if stress else 7, (2, n, 512))
    return np.stack([o, np.maximum(o, c) + w[0], np.minimum(o, c) - w[1], c], -1)


def make_space(seed):
    # Synthetic witness. A valid 512-channel rotation, full time mixing, interleaved
    # orthonormal folds. Only the top five input directions carry the signal.
    torch.manual_seed(seed)
    rot = ortho(torch.randn(512, 512, dtype=torch.float64))
    time = ortho(torch.randn_like(rot))
    b = torch.zeros(1024, 512, dtype=torch.float64)
    k = torch.arange(256)
    b[k, 2 * k] = 1.0
    b[512 + k, 2 * k + 1] = 1.0
    first = torch.cat([rot.T @ r for r in b.chunk(2, 0)], 0)
    vectors = F.normalize(
        F.pad(torch.randn(3, 4093, dtype=torch.float64), (0, 3)), dim=1
    )
    return rot[:5], (time, [first] + [b] * 5, vectors.unbind())


def pair_data(q):
    x = relative(q)[:, 128:384]
    # Only adjacent differences in the middle half. No extrema or time-order answers.
    delta = np.diff(x, axis=1).reshape(-1, 4)
    labels = np.sign(delta[:, 1:3])
    v = torch.from_numpy(delta)
    return F.normalize(v, dim=1), torch.from_numpy(labels)


def fit(x, y):
    # Convex two-direction ranking objective. The score for a row never sees its rival.
    w = torch.zeros(x.size(1), 2, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS(
        [w],
        max_iter=80,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-10,
        tolerance_change=1e-13,
    )
    keep = y.ne(0)

    def closure():
        opt.zero_grad()
        loss = F.softplus(-(x @ w) * y)[keep].mean() + 5e-6 * w.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    loss = float(closure().detach())
    if not np.isfinite(loss):
        raise ValueError("nonfinite fit")
    return w.detach(), dict(
        loss=loss,
        grad=float(w.grad.norm()),
        iterations=opt.state[w]["n_iter"],
        constraints=int(keep.sum()),
    )


def lift(x, u):
    return F.pad(x, (0, 1), value=1.0) @ u


def actual(h, mats):
    # Serialize the 4093 numbers. No side input from h during expansion.
    c = Joint.pack(h, mats)
    stored = torch.from_numpy(
        np.frombuffer(c.numpy().tobytes(), dtype=c.numpy().dtype).copy()
    ).reshape(-1, 4093)
    return stored, Joint.unpack(stored, mats)


def witness(x, u, mats, w):
    h = lift(x, u)
    c, r = actual(h, mats)
    z = torch.randn_like(c)
    null_test = torch.randn_like(h)
    p = Joint.unpack(Joint.pack(null_test, mats), mats)

    def rel(a, b):
        return float((a - b).norm() / b.norm())

    _, minus = actual(-h, mats)
    recover = (minus @ u[4:5].T) * minus
    _, r32 = actual(
        h.float(),
        (mats[0].float(), [v.float() for v in mats[1]], [v.float() for v in mats[2]]),
    )
    a = torch.diff(r @ w, dim=1)
    t = torch.diff(x[..., 1:3], dim=1).sign()
    keep = t.ne(0)
    return dict(
        write_read_write=rel(Joint.pack(Joint.unpack(z, mats), mats), z),
        projection=rel(Joint.unpack(Joint.pack(p, mats), mats), p),
        random_retained_energy=float(p.square().sum() / null_test.square().sum()),
        planted_recovery=rel(r, h),
        fp32_recovery=rel(r32.double(), h),
        compressed_read_error=float(
            (r @ w - (F.pad(x, (0, 1), value=1.0) @ (u @ w))).abs().max()
        ),
        signed_recovery=rel(recover, h),
        signed_pair_accuracy=float(
            ((a * t > 0).double()[keep].mean() + (-a * t > 0).double()[keep].mean()) / 2
        ),
        repaired_pair_accuracy=float(
            ((torch.diff(recover @ w, dim=1) * t > 0).double()[keep]).mean()
        ),
    )


def trial(seed, out):
    rng = np.random.default_rng(seed)
    u, mats = make_space(seed)
    v, y = pair_data(charts(rng, 256, False))
    w0, raw_info = fit(v, y)
    w, info = fit(v @ u[:4], y)
    # Fixed planted subspace only. Contract its known orthogonal action for the bulk
    # calculation, checked against a full pack -> byte round trip -> unpack above.
    bound = u[:4] @ w

    def read(q):
        x = relative(q)
        h = x @ bound.numpy()
        return dict(raw=x @ w0.numpy(), planted=h, wrong=np.roll(h, 256, axis=1))

    stats = {}
    for _ in range(16):
        q = charts(rng, 64, True)
        merge(stats, dict(quartet=quartet(q, read), context=context(q, read(q))))
    proof = witness(torch.tensor(relative(q[:2])), u, mats, w)
    dest = out / f"probes-{seed}.npz"
    with dest.open("xb") as f:
        np.savez(f, raw=w0.numpy(), planted=w.numpy(), basis=u.numpy())
    with np.load(dest, allow_pickle=False) as loaded:
        assert np.array_equal(loaded["planted"], w.numpy())
        assert np.array_equal(loaded["basis"], u.numpy())
        assert np.array_equal(loaded["raw"], w0.numpy())
    return dict(
        seed=seed,
        raw=raw_info,
        planted=info,
        proof=proof,
        test=stats,
        probe_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    out = Path(sys.argv[1])
    write(out / "artificial.json", [trial(s, out) for s in (71, 89)])
