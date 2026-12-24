"""An existence example with a shared price map. No real tapes or weights."""

from itertools import product
import numpy as np

from .identity import emit, verify


def scene(s, u, v, delta, n=512):
    """All windows share the same anchor and scale. A pair of distant cues swaps order."""
    x = np.tile([100, 101, 99, 100], (n, 1))
    for pos, side in ((22, s), (210, -s)):
        # Each of the two rows starts and ends at 100 as a pair.
        o, c = 100, 100 + side
        x[pos] = o, 102, 98, c
        x[pos + 1] = c, 102, 98, o
    for center, bit in ((332 + delta, u), (408 + delta, v)):
        for j, d in ((center - 1, bit), (center + 1, -bit)):
            x[j] = 100, 102 + d, 98 + d, 100
    return x


def packed(x, gate):
    n = len(x)
    assert 1 <= n <= 512
    o, h, lo, c = x.T
    anchor = o[0]
    scale = (np.sum(h - lo) + np.abs(o[1:] - c[:-1]).sum()) / n
    scale = scale if scale > 0 else 1.0
    # Identity within a common change of units is a capacity witness only.
    q = ((x - anchor) / scale).astype(np.float32)
    z = np.zeros(4096, dtype=np.float32)
    z[:3] = n, anchor, scale
    z[3 : 4 * n + 2] = q.ravel()[1:]
    if n >= 256:
        # Only closes in the far view determine the weights, never a wick.
        # One possible order-sensitive linear projection.
        pos = np.arange(1, 255)
        s = np.sign(((257 - 2 * (pos + 1)) * c[pos]).sum())
        if gate == "static":
            s = 1
        assert gate in {"static", "ordered"}
        # Softmax +/- log(3)/2, centered by the same uniform two-slot read.
        weights = np.exp(np.array([s, -s]) * np.log(3) / 2)
        weights = weights / weights.sum() - 0.5
        # Subtract once in price coordinates. The two signed weights sum to zero.
        m = weights[0] * (q[:-2] - q[2:])
        z[2050 : 2050 + 4 * len(m)] = m.ravel()
    return z.tobytes()


def load(blob):
    z = np.frombuffer(blob, dtype=np.float32)
    n = int(z[0])
    assert z.size == 4096 and 1 <= n <= 512
    a = np.r_[np.float32(0), z[3 : 4 * n + 2]].reshape(n, 4)
    return z, a.astype(float) * z[2] + z[1]


def answer(blob, j):
    # One shared fixed linear observer on a single row. No hidden access.
    # Both high and low move with a bit in the witness, so high alone suffices.
    z = np.frombuffer(blob, dtype=np.float32)
    return z[2050 + 4 * (j - 1) + 1]


def witness():
    data = []
    ties = 0
    worst = 0.0
    for delta, s, u, v in product([0, 37], [-1, 1], [-1, 1], [-1, 1]):
        x = scene(s, u, v, delta)
        a = packed(x, "ordered")
        b = packed(x, "static")
        z, y = load(a)
        z0, y0 = load(b)
        assert np.array_equal(y0, y) and np.array_equal(z[:2050], z0[:2050])
        for price in np.unique(x):
            assert np.ptp(y[x == price]) == 0
            ties += 1
        worst = max(worst, float(abs(y - x).max()))
        # Test that the unaided observation cannot peek at its own hidden wick.
        j = 332 + delta
        other = x.copy()
        other[j, 1:3] += 1
        assert answer(a, j) == answer(packed(other, "ordered"), j)
        data.append(
            dict(
                shift=delta,
                context=s,
                fields=[u, v],
                target=s * (u - v),
                ordered=float(answer(a, j) - answer(a, 408 + delta)),
                static=float(answer(b, j) - answer(b, 408 + delta)),
                unit=float(z[2]),
            )
        )
    # Scale fixed from the first scene's known shared price unit only.
    factor = 2 * data[0]["unit"]
    for row in data:
        assert row["unit"] == data[0]["unit"]
        assert abs(factor * row["ordered"] - row["target"]) < 1e-6

    def error(key, shift):
        return float(
            np.mean(
                [
                    (factor * r[key] - r["target"]) ** 2
                    for r in data
                    if r["shift"] == shift
                ]
            )
        )

    assert worst < 1e-5
    return dict(
        scales_fixed=True,
        price_max=worst,
        equality_groups=ties,
        by_shift={
            str(d): {k: error(k, d) for k in ("ordered", "static")} for d in (0, 37)
        },
        rows=data,
    )


if __name__ == "__main__":
    rev = verify()
    assert np.__version__ == "2.3.3"
    results = witness()
    print({k: v for k, v in results.items() if k != "rows"})
    emit("capacity.json", dict(release=rev, **results))
