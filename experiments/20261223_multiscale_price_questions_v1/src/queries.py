"""Exact interval identities and a synthetic readout counterexample. No market inputs."""

import numpy as np
from .identity import CFG
from .operator_check import witness, move


def addresses(n):
    j = 1
    while j * 2 <= n:
        for age in range(0, n - 2 * j + 1, j):
            yield age, 2 * j
        j *= 2


def rank_witness(n):
    # Mixed differences at the two endpoints isolate every interval in reverse inclusion order.
    intervals = sorted(addresses(n), key=lambda row: -row[1])
    assert len(intervals) == len(set(intervals))
    for age, k in intervals:
        assert 0 <= age < age + k <= n and age % (k // 2) == 0
    if n <= 32:
        rows = []
        for u, v in intervals:
            h = np.zeros((4, n))
            h[:, u] = [2.0, 2.0, 3.0, 3.0]
            h[:, u + v - 1] = [2.0, 3.0, 2.0, 3.0]
            r = []
            for j, w in intervals:
                right = h[:, j : j + w // 2].max(1)
                left = h[:, j + w // 2 : j + w].max(1)
                y = np.maximum(left - right, 0)
                r.append(float(y[0] - y[1] - y[2] + y[3]))
            rows.append(r)
        if rows:
            a = np.asarray(rows)
            assert np.array_equal(a, np.tril(a)) and (a.diagonal() == -1).all()
    return len(intervals)


def dimensions(n):
    count = rank_witness(n)
    return dict(
        n=n,
        core=4 * n - 1,
        selected=2 * count,
        full=4 * n - 1 + 2 * count,
        all_intervals=4 * n - 1 + n * (n - 1),
    )


def corners(n, variant):
    assert n >= 2 and (variant == "regular" or n >= 8)
    # First row open and close are the anchor. The latest open is one log bp above the anchor.
    # Upper wicks at these two positions compete. Two intervening variants use the same endpoints.
    x = np.zeros((4, n, 4))
    x[:, 0, 2] = [1, 1, 2, 2]
    x[:, -1, 0] = 1.0
    x[:, -1, 2] = [0, 1, 0, 1]
    if variant == "lower":
        x[:, n // 2, 3] = 3.0
    elif variant == "upper":
        x[:, n // 2, 2] = 3.0
    else:
        assert variant == "regular"
    level = x[:, :, [0, 1]].max(-1) + x[:, :, 2]
    y = np.maximum(level[:, : n // 2].max(1) - level[:, n // 2 :].max(1), 0)
    return x, y


def design(x, frame, active):
    p, v = frame

    def one(z):
        y = move(z, "bounded") if active else z
        out = np.einsum("rk,rk->r", p[: len(z)].T @ y[::-1], v)
        return out.astype(np.float32).astype(float)

    return np.array([one(z) for z in x])


def readout(frame, n):
    x, y = corners(n, "regular")
    t = np.array([1.0, -1.0, -1.0, 1.0])
    raw = design(x, frame, False)
    m = design(x, frame, True)
    d = np.c_[m, np.ones(4)]
    # Minimum Euclidean norm exact interpolant incl. bias, with singular directions discarded.
    w = np.linalg.pinv(d, rcond=1e-7) @ y
    result = dict(
        n=n,
        raw_contrast=float(np.linalg.norm(t @ raw)),
        active_contrast=float(np.linalg.norm(t @ m)),
        rank=int(np.linalg.matrix_rank(d, tol=1.0e-6)),
        read_norm=float(np.linalg.norm(w)),
    )
    for name in ["regular"] if n == 2 else ["regular", "lower", "upper"]:
        x, y = corners(n, name)
        r = design(x, frame, True) @ w[:-1] + w[-1]
        result[name] = dict(
            target=y.tolist(),
            answer=r.tolist(),
            mixed=float(t @ r),
            mae=float(abs(r - y).mean()),
            maximum=float(abs(r - y).max()),
        )
    return result


def algebra():
    all_sizes = [dimensions(i) for i in range(1, CFG["cap"] + 1)]
    assert max(v["full"] for v in all_sizes) <= CFG["content"]
    assert all_sizes[-1]["selected"] == 2026 and all_sizes[-1]["full"] == 4073
    cases = {}
    for seed in CFG["seeds"]:
        f = witness(seed, CFG["cap"], CFG["content"])
        cases[str(seed)] = [readout(f, n) for n in CFG["width_examples"]]
    return dict(sizes=[all_sizes[i - 1] for i in CFG["width_examples"]], cases=cases)
