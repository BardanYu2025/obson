from pathlib import Path
import json
import sys
import hashlib
import numpy as np
from .source import get


def bars(prices):
    p = 1e4 * np.log(prices)
    o, h, l, c = p.transpose(2, 0, 1)
    levels = p - p[:, 0:1, 0:1]
    r = np.diff(c, axis=1, prepend=o[:, :1])
    fields = np.stack((r, o - c, h - np.maximum(c, o), np.minimum(c, o) - l), -1)
    return levels, fields


def encode_basis(sample, conserve):
    x = sample.reshape(-1, 32)
    mean = x.mean(0)
    std = x.reshape(-1, 4).std(0)
    assert std.min() > 0
    unit = np.tile(std, 8)
    z = (x - mean) / unit
    cov = z.T @ z / len(z)
    if conserve == "conditional":
        # Eight prescribed evaluations, sixteen free residual directions.
        # All columns ultimately form a single affine analysis/synthesis pair.
        r = np.eye(32)[:, ::4]
        other = np.eye(32)[:, np.arange(32) % 4 != 0]
        fit = np.linalg.solve(r.T @ cov @ r, r.T @ cov @ other)
        residual = other - r @ fit
        v = np.linalg.eigh(residual.T @ cov @ residual)[1][:, -16:]
        rotation = np.linalg.qr(np.random.default_rng(2211).standard_normal((24, 24)))[
            0
        ]
        analysis = np.column_stack([r, residual @ v]) @ rotation
        synthesis = rotation.T @ np.vstack([r.T + fit @ other.T, v.T @ other.T])
        assert np.allclose(synthesis @ analysis, np.eye(24), atol=1e-10)
        return mean, unit, analysis, synthesis
    if conserve:
        # Total displacement over eight bars belongs to the readout subspace.
        a = np.zeros(32)
        a[::4] = 1 / np.sqrt(8)
        null = np.linalg.qr(a[:, None], mode="complete")[0][:, 1:]
        v = np.linalg.eigh(null.T @ cov @ null)[1][:, -23:]
        basis = np.column_stack([a, null @ v])
        # Orthogonal mixing: no individual output scalar has a named role.
        basis = (
            basis
            @ np.linalg.qr(np.random.default_rng(2211).standard_normal((24, 24)))[0]
        )
    else:
        basis = np.linalg.eigh(cov)[1][:, -24:]
    return mean, unit, basis, basis.T


def write(x, basis, serial=True):
    m, u, b, _ = basis
    z = ((x.reshape(len(x), 64, 32) - m) / u) @ b
    return z.astype(np.float16).astype(float) if serial else z


def read(z, basis):
    m, u, _, bt = basis
    return ((z @ bt) * u + m).reshape(-1, 512, 4)


def shape(x):
    close = np.cumsum(x[:, :, 0], 1)
    o = close + x[:, :, 1]
    return np.stack(
        [
            o,
            np.maximum(o, close) + x[:, :, 2],
            np.minimum(o, close) - x[:, :, 3],
            close,
        ],
        -1,
    )


def turns(x):
    r = x[:, :, 0]
    a, b = r[:, 1:-1], r[:, 2:]
    # Real thresholds from the previous direct price trial.
    return ((a * b < 0) & (np.minimum(abs(a), abs(b)) > 0.5)) * np.sign(a)


def mistakes(a, p):
    true, got = turns(a), turns(p)
    ok = (got == true) & (true != 0)
    return ok, true, got


def study(market, idx, basis):
    result = []
    for g in np.array_split(idx, (len(idx) + 63) // 64):
        prices = market["x"][g[:, None] + np.arange(520), :4]
        fields = bars(prices)[1]
        always = None
        for t in range(8):
            x = fields[:, t : t + 512].copy()
            x[:, 0, 0] = -x[:, 0, 1]
            q = read(write(x, basis), basis)
            ok, true, got = mistakes(x, q)
            if t == 0:
                truth = true[:, 7:].copy()
                always = ok[:, 7:].copy()
                e = shape(q) - shape(x)
                ds = q - x
                panel = [
                    np.abs(e).mean((1, 2)),
                    np.abs(e[:, -1, 3]),
                    np.abs(ds[:, :, 2:]).mean((1, 2)),
                    np.mean((q[:, :, 2:] < 0).any(-1), 1),
                    np.sum(true != 0, 1),
                    ok.sum(1),
                    np.sum(true == 0, 1),
                    np.sum((got != 0) & (true == 0), 1),
                    np.sum(got != 0, 1),
                    np.mean(np.max(abs(e), 2) <= 5, 1),
                ]
            else:
                assert np.array_equal(truth, true[:, 7 - t : 510 - t])
                always &= ok[:, 7 - t : 510 - t]
        result.append(np.stack([*panel, np.sum(truth != 0, 1), always.sum(1)], 1))
    return np.vstack(result)


def cos(a, b):
    a = a.reshape(len(a), -1)
    b = b.reshape(len(b), -1)
    return (a * b).sum(1) / np.maximum(
        1.0e-14, np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    )


def margin(x):
    return cos(x[::3], x[1::3]) - cos(x[::3], x[2::3])


def visible(prices):
    # Only intrablock returns in the question and in its independent answer.
    p = prices.reshape(len(prices), 64, 8, 4)
    y = bars(p.reshape(-1, 8, 4))[1].reshape(len(prices), 64, 8, 4)
    return y[:, ::2], y[:, 1::2]


def vol(x):
    r = np.sqrt(np.mean(x[..., 0] ** 2, 2))
    return r - r.mean(1, keepdims=True)


def lookup(prices, basis):
    x, h = visible(prices)
    whole = np.zeros((len(x), 64, 8, 4))
    whole[:, ::2] = x
    z = write(whole.reshape(-1, 512, 4), basis)
    z[:, 1::2] = 0.0
    rebuilt = read(z, basis).reshape(len(x), 64, 8, 4)[:, ::2]
    return np.stack([margin(u) for u in (vol(h), z, vol(x), vol(rebuilt), x)], 1)


def triplets(idx, p, block, minute):
    rows = []
    for pr in np.unique(p):
        for day in np.unique(block[p == pr]):
            a = np.flatnonzero((p == pr) & (block == day))
            a = a[np.lexsort((idx[a], minute[a]))]
            rows.extend(a[: len(a) // 3 * 3].reshape(-1, 3).tolist())
    ix = np.array(rows)
    assert np.unique(ix).size == ix.size
    return ix


def scores(v):
    a, b, c, invalid, real, ok, no, false, pred, five, common, stable = v.T
    assert np.all(np.minimum.reduce([real, no, pred, common]) > 0)
    return np.array(
        [a, b, c, invalid, ok / real, false / no, ok / pred, five, stable / common]
    ).T


def bootstrap(v, b, stat):
    dates, inv = np.unique(b, return_inverse=True)
    total = np.zeros((len(dates), v.shape[1]))
    np.add.at(total, inv, v)
    n = np.bincount(inv)
    assert len(dates) > 1
    ids = np.random.default_rng(3371).integers(0, len(dates), size=(10000, len(dates)))
    weights = np.stack([np.bincount(row, minlength=len(dates)) for row in ids])
    dist = stat(weights @ total / (weights @ n)[:, None])
    return dict(
        estimate=stat(v.mean(0, keepdims=True))[0].tolist(),
        interval=np.quantile(dist, [0.005, 0.995], axis=0).tolist(),
        count=len(v),
        blocks=len(n),
        effective=float(len(b) ** 2 / (n @ n)),
    )


def run(folder):
    folder.mkdir(exist_ok=False, parents=True)
    market, keep = get(519)
    idx, p, b = map(np.asarray, zip(*keep))
    days = np.unique(b)
    early = b < days[2 * len(days) // 3]
    assert b[early].max() < b[~early].min()
    train = bars(market["x"][idx[early, None] + np.arange(512), :4])[1]
    baseline, plan = [encode_basis(train, x) for x in (False, True)]
    plan = encode_basis(train, "conditional")
    out = dict(
        early=int(early.sum()),
        early_blocks=len(np.unique(b[early])),
        first_test=int(b[~early].min()),
        products=len(np.unique(p[~early])),
        digest=hashlib.sha256(idx.astype("<i8").tobytes()).hexdigest(),
    )
    idx, p, b = idx[~early], p[~early], b[~early]

    def legality(basis):
        ans = []
        for g in np.array_split(idx, (len(idx) + 95) // 96):
            x = bars(market["x"][g[:, None] + np.arange(512), :4])[1]
            y = read(write(x, basis), basis)
            err = shape(y) - shape(x)
            ny = np.minimum(y[:, :, 2:], 0)
            y[:, :, 2:] = np.maximum(y[:, :, 2:], 0)
            e = shape(y) - shape(x)
            ans.append(
                np.stack(
                    [
                        np.abs(err[:, :, 0]).mean(1),
                        np.abs(err[:, :, 3]).mean(1),
                        np.maximum(-ny, 0).max(2).mean(1),
                        (ny.min(2) < -0.5).mean(1),
                        np.abs(e).mean((1, 2)),
                        (np.abs(e).max(2) <= 5).mean(1),
                        np.mean(np.abs(y[:, :, 2:] - x[:, :, 2:]), (1, 2)),
                    ],
                    1,
                )
            )
        return np.vstack(ans)

    sumonly = encode_basis(train, True)
    aux = np.hstack([legality(cur) for cur in (baseline, sumonly, plan)])
    out["legality"] = bootstrap(aux, b, lambda v: v)
    a, d = [study(market, idx, basis) for basis in (baseline, plan)]
    out["unrestricted"] = bootstrap(a, b, scores)
    out["constrained"] = bootstrap(d, b, scores)
    out["changes"] = bootstrap(
        np.hstack([a, d]),
        b,
        lambda v: np.column_stack(
            [
                1 - v[:, 12] / v[:, 0],
                1 - v[:, 13] / v[:, 1],
                scores(v[:, 12:]) - scores(v[:, :12]),
            ]
        ),
    )
    out["counts"] = d.sum(0).tolist()
    ix = triplets(idx, p, b, market["m"][idx] % 1440)

    def get_pairs(basis):
        return np.vstack(
            [
                lookup(
                    market["x"][idx[part].flatten()[:, None] + np.arange(512), :4],
                    basis,
                )
                for part in np.array_split(ix, (len(ix) + 39) // 40)
            ]
        )

    raw = get_pairs(plan)
    target = raw[:, 0]
    valid = target != 0

    # Hidden target ties have no winner. Visible ties score one half.
    def rate(u):
        signs = u * np.sign(target)[:, None]
        return (signs > 0) + 0.5 * (signs == 0)

    correct = rate(raw[:, 1:])
    out["ties"] = int((~valid).sum())
    out["questions"] = bootstrap(
        correct[valid],
        b[ix[valid, 0]],
        lambda v: np.column_stack([v, v[:, 1] - v[:, 0]]),
    )
    out["products_questions"] = int(len(np.unique(p[ix[valid, 0]])))
    out["per_product"] = {}
    for pr in np.unique(p):
        h = p == pr
        sel = (p[ix[:, 0]] == pr) & valid
        out["per_product"][pr] = dict(
            windows=int(h.sum()),
            constrained=scores(d[h].mean(0, keepdims=True))[0].tolist(),
            questions=int(sel.sum()),
            lookup=correct[sel].mean(0).tolist() if sel.any() else None,
        )
    np.savez_compressed(
        folder / "blocks.npz",
        unrestricted=a,
        constrained=d,
        products=p,
        blocks=b,
        margins=raw,
        legality=aux,
        task_product=p[ix[:, 0]],
        task_block=b[ix[:, 0]],
    )
    (folder / "frame.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    print(out["changes"], out["questions"])


if __name__ == "__main__":
    run(Path(sys.argv[1]))
