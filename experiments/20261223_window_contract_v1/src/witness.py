"""Finite-dimensional examples, never a production initializer or a trained model."""

import numpy as np
import torch


def flat_check(n):
    # Different per-head queries and projections. End state sets the queries.
    g = torch.Generator().manual_seed(207 + n)

    def sample(*shape):
        return torch.randn(*shape, dtype=torch.float64, generator=g)

    d, h, w = 8, 4, 8
    q, k, v = (sample(h, d, w) for _ in range(3))
    z = sample(d).expand(n, d).clone()
    pos = sample(h, n)

    def multi(y, bias):
        query = torch.einsum("d,hdw->hw", y[-1], q)
        key = torch.einsum("nd,hdw->hnw", y, k)
        value = torch.einsum("nd,hdw->hnw", y, v)
        score = (key * query[:, None, :]).sum(-1) / w**0.5
        weight = (score + bias).softmax(-1)
        return (weight[:, :, None] * value).sum(1).flatten()

    def jac(bias):
        return torch.autograd.functional.jacobian(
            lambda x: multi(x, bias), z, vectorize=True
        )

    a = jac(0.0)
    b = jac(pos)
    avg = v.transpose(1, 2).reshape(h * w, d)[:, None, :].expand(-1, n, -1) / n

    def rank(x):
        return int(torch.linalg.matrix_rank(x.flatten(1), atol=1.0e-10, rtol=0))

    return dict(
        tokens=n,
        d=d,
        output=h * w,
        plain_rank=rank(a),
        position_score_rank=rank(b),
        max_vs_mean=float((a - avg).abs().max()),
        cancel_two_positions=float((a[:, 0] - a[:, 1]).abs().max()),
    )


def orthogonal(rng, m, k):
    return np.linalg.qr(rng.standard_normal((m, k)), mode="reduced")[0]


def witness(seed, n, width):
    # Proof only. Compile a full-size table and a value map for a four-dimensional
    # subspace. No orientation or column in this example goes into a model.
    assert width >= 4 * n
    rng = np.random.default_rng(seed)
    rot = orthogonal(rng, 4, 4)
    addresses = []
    filters = []
    for row, block in zip(rot, np.array_split(np.arange(width), 4)):
        addresses.append(orthogonal(rng, len(block), n))
        filters.append(np.tile(row, (len(block), 1)))
    return np.vstack(addresses).T, np.vstack(filters)


def features(p):
    a = p[0, 0]
    o, h, low, c = p.T
    x = np.column_stack((o / a, c / a, h / np.maximum(o, c), np.minimum(o, c) / low))
    return np.log(x) * 1e4


def quote(q, anchor):
    o, c, u, low = (np.exp(q / 1e4)).T
    return anchor * np.column_stack(
        (
            o,
            np.maximum(o, c) * np.maximum(1.0, u),
            np.minimum(o, c) / np.maximum(1.0, low),
            c,
        )
    )


def interact(x, sign):
    # An expressibility witness for terminal bilinear modulation, not a label in training.
    y = x.copy()
    y[:, 2] += sign * np.tanh(x[-1, 1]) * x[:, 1]
    return y


def write(p, frame, sign=1):
    basis, filters = frame
    n = len(p)
    assert 1 <= n <= len(basis)
    y = interact(features(p), sign)
    # Algebraically equivalent to sum_j P[j] * (V @ y[j]) without n x width temporaries.
    w = np.einsum("rk,rk->r", basis[:n].T @ y[::-1], filters)
    return np.r_[float(n), p[0, 0], w]


def decode(z, frame, sign=1):
    basis, filters = frame
    n = int(z[0])
    assert (
        n == z[0] and 1 <= n <= len(basis) and z[1] > 0 and len(z) == basis.shape[1] + 2
    )
    y = basis[:n] @ (filters * z[2:, None])
    x = interact(y[::-1], -sign)
    return quote(x, z[1])


def history(seed, n):
    rng = np.random.default_rng(seed)
    c = rng.integers(-2, 3, n).cumsum()
    o = np.r_[0, c[:-1]]
    h = np.maximum(o, c) + rng.integers(0, 4, n)
    low = np.minimum(o, c) - rng.integers(0, 4, n)
    return 6000.30 + 0.2 * np.column_stack((o, h, low, c))


def turns(c):
    d = np.diff(c)
    return np.where(d[:-1] * d[1:] < 0, np.sign(d[:-1]), 0)


def rolling(frame, seed):
    n = len(frame[0])
    p = history(seed, n + 1)
    max64 = max32 = 0.0
    for k in range(1, n + 2):
        raw = p[max(0, k - n) : k]
        z = write(raw, frame)
        y = decode(z.copy(), frame)
        assert len(y) == len(raw)
        f = decode(z.astype(np.float32).astype(np.float64), frame)
        max64 = max(max64, float(np.abs(1e4 * np.log(y / raw)).max()))
        max32 = max(max32, float(np.abs(1e4 * np.log(f / raw)).max()))
        if k == n:
            true = turns(raw[:, 3])
            pred = turns(f[:, 3])
            tie = np.diff(raw[:, 3]) == 0
            stress = dict(
                true=int((true != 0).sum()),
                matched=int(((true != 0) & (pred == true)).sum()),
                nonturn=int((true == 0).sum()),
                false=int(((true == 0) & (pred != 0)).sum()),
                ties=int(tie.sum()),
                split=int((tie & (np.diff(f[:, 3]) != 0)).sum()),
                grid_error=float(np.abs((f - raw) / 0.2).max()),
            )
    # Verify first row that rolled out cannot be read.
    altered = p.copy()
    altered[0] *= 1.001
    assert np.array_equal(write(altered[-n:], frame), z)
    return dict(
        windows=n + 1, max_fp64_bp=max64, max_fp32_storage_bp=max32, full_stress=stress
    )


def contrast(frame):
    # Eight legal bars; vary ONLY two signed closes in the relative chart.
    a, b = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]]).T
    y = a * b
    records = []
    for sign in (0, 1):
        z = []
        error = 0.0
        for j, k in zip(a, b):
            x = np.tile(np.array([-2.0, 0.0, 2.0, 1.0]), (8, 1))
            x[0, 0] = 0.0
            x[3, 1] = j
            x[-1, 1] = k
            p = quote(x, 7000.0)
            r = write(p, frame, sign)
            z.append(r[2:])
            error = max(error, float(np.abs(decode(r, frame, sign) - p).max()))
        z = np.stack(z)
        # A fixed linear functional of the learned-coordinate block; no decoder or regression fit.
        proj = frame[0][4] * frame[1][:, 2]
        margin = (z @ proj - 2) * y
        records.append(
            dict(
                multiplier=sign,
                price_error=error,
                contrast_norm=float(np.linalg.norm(y @ z / 4)),
                signed_margins=margin.tolist(),
            )
        )
    return records


def impulse(frame, seed):
    p = history(seed, len(frame[0]))
    a = write(p, frame)
    k = len(p) // 3
    q = p.copy()
    q[k, 1] += 0.2
    b = write(q, frame)
    d = decode(b.copy(), frame) - decode(a.copy(), frame)
    hit = float(d[k, 1])
    d[k, 1] = 0.0
    return dict(
        shifted_index=k,
        upper_change=hit,
        other_max=float(np.abs(d).max()),
        context_stable=bool(np.array_equal(a[:2], b[:2])),
    )


def operators(seed, frame):
    # Columns are (position,feature). Independent of every real price and of the sequence generator.
    p, v = frame
    n, width = p.shape
    rng = np.random.default_rng(seed + 1309)

    def mat(address, value):
        return (address.T[:, :, None] * value[:, None, :]).reshape(width, 4 * n)

    def identity_stats(m):
        gram = m.T @ m
        eig = np.linalg.eigvalsh(gram)
        lo, hi = float(eig[0]), float(eig[-1])
        return dict(
            min_gram=lo,
            max_gram=hi,
            rank=int((eig > 1e-10).sum()),
            condition=float((hi / lo) ** 0.5) if lo > 0 else None,
            worst_adjoint_error=max(abs(1 - lo), abs(hi - 1)),
            rms_adjoint_error=float(np.sqrt(np.mean((eig - 1) ** 2))),
        )

    good = mat(p, v)
    aligned = identity_stats(good)
    # Same dimensions, expected unit column energy. No learning.
    random = mat(rng.normal(size=p.shape) / np.sqrt(width), rng.normal(size=v.shape))
    fresh = identity_stats(random)
    return dict(aligned=aligned, random=fresh)


def blind_gap(frame):
    # All eight possibilities. A real answer is never inserted before a blind read.
    # At index 5 use sign e to vary whether that close agrees with the two contexts.
    # In a blind view replace the full bar by the same allowed placeholder.
    out = []
    for a in (-1.0, 1.0):
        for b in (-1.0, 1.0):
            x = np.tile(np.array([-2.0, 0.0, 2.0, 1.0]), (8, 1))
            x[0, 0] = 0.0
            x[3, 1] = a
            x[7, 1] = b
            blind = quote(x, 7000.0)
            z = write(blind, frame, 1)

            def answer(t):
                return float(
                    (t[2:] @ (frame[0][4] * frame[1][:, 2]) - 2.0) / np.tanh(1.0)
                )

            for e in (-1.0, 1.0):
                y = x.copy()
                y[5, 1] = a * b * e
                clean = quote(y, 7000.0)
                seen = clean.copy()
                seen[5] = blind[5]
                assert np.array_equal(write(seen, frame, 1), z)
                for name, flag in [("masked_branch_only", 0), ("shared", 1)]:
                    full = write(clean, frame, flag)
                    decoded = decode(full, frame, flag)
                    out.append(
                        dict(
                            case=name,
                            a=a,
                            b=b,
                            e=e,
                            answer=y[5, 1].item(),
                            on_blind=answer(z),
                            on_clean=answer(full),
                            full_max_abs=float(np.abs(decoded - clean).max()),
                        )
                    )

    def mse(rows, key):
        return float(np.mean([(r["answer"] - r[key]) ** 2 for r in rows]))

    results = {}
    for name in ("masked_branch_only", "shared"):
        all_rows = [r for r in out if r["case"] == name]
        signal = [r for r in all_rows if r["e"] == 1]
        results[name] = dict(
            clean_error=max(r["full_max_abs"] for r in all_rows),
            predictable_blind=mse(signal, "on_blind"),
            predictable_clean=mse(signal, "on_clean"),
            randomized_blind=mse(all_rows, "on_blind"),
            randomized_best_midpoint=mse_zero(all_rows),
        )
    return results


def mse_zero(rows):
    return float(np.mean([r["answer"] ** 2 for r in rows]))
