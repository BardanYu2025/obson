"""No neural execution. Only the previous training-only dates and exact triplets."""

import json
import sys
import hashlib
from pathlib import Path
import numpy as np
from .source import get, ROOT
from .control import bars, margin, visible, vol, triplets, bootstrap


def center(a):
    return a - a.mean(1, keepdims=True)


def clock_cells(m, idx, ids):
    # 30-minute slots at the beginning of each 8-bar group.
    return (
        ids[:, None] * 48 + (m["m"][idx[:, None] + np.arange(0, 512, 8)] % 1440) // 30
    )


def strength(m, idx):
    p = m["x"][idx[:, None] + np.arange(512), :4].reshape(-1, 8, 4)
    r = bars(p)[1][:, :, 0]
    return np.sqrt((r * r).mean(1)).reshape(-1, 64)


def reference(m, idx, ids, product_count):
    count = np.zeros(48 * product_count)
    total = np.zeros_like(count)
    for g in np.array_split(np.arange(len(idx)), 40):
        k = clock_cells(m, idx[g], ids[g])
        np.add.at(count, k, 1)
        np.add.at(total, k, strength(m, idx[g]))
    # An empty product has no fallback. NaN propagates only to its adjusted questions.
    n = count.reshape(-1, 48).sum(1)
    assert n.sum() > 0
    fallback = np.repeat(
        np.divide(
            total.reshape(-1, 48).sum(1), n, out=np.full(n.shape, np.nan), where=n > 0
        ),
        48,
    )
    return np.where(count > 0, total / np.maximum(count, 1), fallback), count


def exam(m, idx, ids, ref, hits):
    p = m["x"][idx[:, None] + np.arange(512), :4]
    x, h = visible(p)
    raw, answer = margin(vol(x)), margin(vol(h))
    k = clock_cells(m, idx, ids)
    c = ref[k]
    a = strength(m, idx) - c
    view, hidden = center(a[:, ::2]), center(a[:, 1::2])
    before, after = margin(view), margin(hidden)
    wrong = margin(np.roll(view, 16, axis=1))
    # A joint circular shift of all three views leaves all distances unchanged.
    # As a temporal negative control shift the query only, leaving candidates alone.
    shifted = view.copy()
    shifted[::3] = np.roll(shifted[::3], 16, axis=1)
    assert np.allclose(wrong, before, equal_nan=True)
    r = bars(p)[1][:, :, 0].reshape(len(p), 8, 64)
    d = margin(center(r.mean(2)))
    v = margin(center(np.sqrt((r * r).mean(2))))
    return np.column_stack(
        [answer, raw, after, before, margin(shifted), d, v, margin(center(c[:, ::2]))]
    ), int((hits[k] == 0).sum())


def as_scores(u):
    target, v, h, a, shift, d, p, c = np.sign(u.T)

    def score(x, y):
        return (1 + x * y) * 0.5

    out = np.column_stack(
        [
            score(v, target),
            score(a, h),
            score(shift, h),
            score(c, target),
            score(a, h) - score(shift, h),
            d * p < 0,
            1 - 0.5 * (d * p < 0),
        ]
    )
    return out


def adverse(scores, valid):
    a = scores.copy()
    # For lower bounds only: missed adjusted answers, a correct displaced opponent,
    # and correct clock-only control. No artificial quotes and no substituted facts.
    a[~valid, 1:5] = [0, 1, 1, -1]
    assert np.isfinite(a).all()
    assert np.allclose(a[:, 4], a[:, 1] - a[:, 2])
    return a


def run(path):
    path.mkdir(parents=True, exist_ok=False)
    cfg = json.loads((ROOT / "configs/source.json").read_text())
    ((f, digest),) = cfg["old"].items()
    prior = ROOT.parents[1] / f
    assert hashlib.sha256(prior.read_bytes()).hexdigest() == digest
    old = np.load(prior, allow_pickle=False)
    market, keep = get(519)
    idx, p, b = map(np.asarray, zip(*keep))
    assert (
        hashlib.sha256(idx.astype("<i8").tobytes()).hexdigest()
        == "f2d4a31cf5994d8a8ce52ca86bbf977b0ee5b3e301f27b6552db76ec2a0a7e7f"
    )
    days = np.unique(b)
    early = b < days[2 * len(days) // 3]
    products, ids = np.unique(p, return_inverse=True)
    seen = np.isin(np.arange(len(products)), ids[early])
    ref, count = reference(market, idx[early], ids[early], len(products))
    idx, p, b, ids = (v[~early] for v in [idx, p, b, ids])
    assert np.array_equal(b, old["blocks"]) and np.array_equal(p, old["products"])
    ix = triplets(idx, p, b, market["m"][idx] % 1440)
    blocks = b[ix[:, 0]]
    keys = p[ix[:, 0]]
    assert np.all(b[ix] == blocks[:, None]) and np.all(p[ix] == keys[:, None])
    details = [
        exam(market, idx[g].flatten(), ids[g].flatten(), ref, count)
        for g in np.array_split(ix, 24)
    ]
    raw = np.vstack([u for u, _ in details])
    assert np.allclose(raw[:, :2], old["margins"][:, [0, 2]], rtol=0, atol=1e-12)
    assert np.array_equal(blocks, old["task_block"]) and np.array_equal(
        keys, old["task_product"]
    )
    valid = seen[ids[ix[:, 0]]]
    assert np.isfinite(raw[:, [0, 1, 5, 6]]).all()
    assert np.array_equal(
        np.isfinite(raw[:, [2, 3, 4, 7]]), np.repeat(valid[:, None], 4, 1)
    )
    assert valid.sum() > 0

    scores = as_scores(raw)
    conservative = adverse(scores, valid)
    out = bootstrap(conservative, blocks, lambda x: x)
    out["available"] = bootstrap(scores[valid], blocks[valid], lambda x: x)
    out["available"]["products"] = len(np.unique(keys[valid]))
    out["missing_by_product"] = {
        str(v): int((keys == v).sum()) for v in np.unique(keys[~valid])
    }
    out["available"]["product_balanced"] = (
        np.stack([scores[keys == pr].mean(0) for pr in np.unique(keys[valid])])
        .mean(0)
        .tolist()
    )

    out.update(
        order=[
            "visible",
            "declocked",
            "shift_query",
            "clock_only",
            "gain_shift",
            "conflict",
            "upper_bound",
        ],
        products=len(np.unique(keys)),
        ties=(raw == 0).sum(0).tolist(),
        missing_clock=sum(n for _, n in details),
        clock_groups=ix.size * 64,
        calibration=int(early.sum()),
        total_time_blocks=len(days),
        conflicts=int(scores[:, 5].sum()),
        product_balanced=np.stack(
            [conservative[keys == pr].mean(0) for pr in np.unique(keys)]
        )
        .mean(0)
        .tolist(),
    )
    np.savez_compressed(
        path / "groups.npz",
        raw=raw,
        scores=scores,
        valid=valid,
        worst=conservative,
        products=keys,
        blocks=blocks,
    )
    (path / "summary.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    print(out)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
