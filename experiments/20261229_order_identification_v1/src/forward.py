"""Fixed historical analogy. Build all late predictions using early labels before scoring."""

import numpy as np
from checks import ROOT, sha
from order import unit

H = (1, 5, 15)
NAMES = (
    "freq",
    "carry",
    "recent",
    "scale",
    "ramp",
    "old",
    "level",
    "nested",
    "permuted",
)


def labels(tape, offset, end, h, bound):
    # end is the exclusive tape offset of the SAME valid contract run.
    assert h in H
    last = offset + 511
    i = np.flatnonzero((last + h < end) & (tape[last, 0] + h < bound))
    pos = last[i, None] + np.arange(h + 1)
    good = (np.diff(tape[pos, 0], axis=1) == 1).all(1)
    ix = i[good]
    price = tape[pos[good], 4]
    assert np.all(price > 0)
    rank = 1 + np.sign(price[:, -1] - price[:, 0]).astype(int)
    close = 1e4 * np.log(price[:, -1] / price[:, 0])
    norm = np.linalg.norm(1e4 * np.log(price[:, 1:] / price[:, :-1]), axis=1)
    return ix, np.column_stack([np.eye(3)[rank], close, norm])


def features(x):
    c = x[:, :, 3]
    past = np.diff(c[:, -16:], axis=1)
    ret = [(c[:, -1] - c[:, -1 - h]) for h in H]
    vol = [np.linalg.norm(past[:, -h:], axis=1) for h in H]
    scale = (
        (x[:, :, 1] - x[:, :, 2]).sum(1) + np.abs(x[:, 1:, 0] - x[:, :-1, 3]).sum(1)
    ) / 512
    scale = np.where(scale == 0, 1, scale)
    recent = (
        np.stack(
            [*ret, *vol[1:], c[:, -1] - c[:, 0], x[:, :, 1].max(1) - x[:, :, 2].min(1)],
            axis=1,
        )
        / scale[:, None]
    )
    return unit(recent), np.log(scale), np.stack(vol, 1)


def weights(sim, k=32):
    assert sim.shape[1] >= k and np.isfinite(sim).all()
    cut = np.partition(sim, -k, axis=1)[:, [-k]]
    mask = sim > cut
    equal = sim == cut
    out = (
        mask + equal * ((k - mask.sum(1, keepdims=True)) / equal.sum(1, keepdims=True))
    ) / k
    np.testing.assert_allclose(out.sum(1), 1, rtol=0, atol=1e-10)
    return out


def compare_grid(source, queries, s):
    z = {}
    for name in ("old", "level", "nested", "ramp"):
        chunks = []
        for x, y in zip(source, queries, strict=True):
            a, b = y[name][s], x[name]
            if name == "ramp":
                v = a[:, None] * b
            else:
                v = (a[:, 0] @ b[:, 0].T) * (a[:, 1] @ b[:, 1].T)
            chunks.append(v)
        z[name] = sum(chunks) / len(chunks)
    return z


def predict(source, queries, earlier, late, bank):
    # There is no late eligibility mask or tape argument.
    a, b, _ = earlier
    u, v, rv = late
    out = {h: {k: np.empty((len(v), 5)) for k in NAMES} for h in H}
    perm = {
        h: np.random.default_rng(3129 + h).permutation(y) for h, (_, y) in bank.items()
    }
    for start in range(0, len(v), 96):
        s = slice(start, start + 96)
        if start % 960 == 0:
            print("blind predictions", start, len(v), flush=True)
        sim = compare_grid(source, queries, s)
        sim["recent"] = u[s] @ a.T
        sim["scale"] = -abs(v[s, None] - b)
        for col, h in enumerate(H):
            ix, y = bank[h]
            row = out[h]
            row["freq"][s] = y.mean(0)
            row["carry"][s] = row["freq"][s]
            row["carry"][s, 3] = 0
            row["carry"][s, 4] = rv[s, col]
            for key, g in sim.items():
                wt = weights(g[:, ix])
                row[key][s] = wt @ y
                if key == "old":
                    row["permuted"][s] = wt @ perm[h]
    for h, group in out.items():
        for pred in group.values():
            assert np.isfinite(pred).all() and np.all(pred[:, 4] >= 0)
            np.testing.assert_allclose(pred[:, :3].sum(1), 1, atol=1e-10)
    return out


def errors(p, y):
    return np.column_stack(
        [np.square(p[:, :3] - y[:, :3]).sum(1), np.abs(p[:, 3:] - y[:, 3:])]
    )


def forecast(tape, earlier, later, stored):
    t0, t1 = earlier["calendar"], later["calendar"]
    assert max(t0[2]) < min(t1[1])
    cut = int(np.datetime64("2021-01-01", "m").astype(int))
    limit = int(np.datetime64("2022-10-01", "m").astype(int))
    bank = {
        h: labels(tape, earlier["index"], earlier["stop"], h, min(cut, min(t1[1])))
        for h in H
    }
    predictions = predict(
        *stored, features(earlier["log"]), features(later["log"]), bank
    )
    path = ROOT / "runs" / "prequential.npz"
    with path.open("xb") as file:
        np.savez_compressed(
            file,
            **{k + str(h): d for h, v in predictions.items() for k, d in v.items()},
        )
    digest = sha(path)
    stats = dict(sha=digest, all_late=len(t1[0]))
    with np.load(path, allow_pickle=False) as receipt:
        for h in H:
            keys, target = labels(tape, later["index"], later["stop"], h, limit)
            blocks, cnt = np.unique(t1[2][keys] // (28 * 1440), return_counts=True)
            stats[h] = dict(
                available=len(keys),
                library=len(bank[h][0]),
                blocks=len(blocks),
                effective=len(keys) ** 2 / float(cnt @ cnt),
                scores={},
            )
            for name in NAMES:
                xx = receipt[name + str(h)]
                assert np.array_equal(xx, predictions[h][name])
                loss = errors(xx[keys], target)
                stats[h]["scores"][name] = loss.mean(0).tolist()
    assert sha(path) == digest
    return stats
