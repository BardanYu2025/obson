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


def reference(m, idx, ids):
    count = np.zeros(48 * len(np.unique(ids)))
    total = np.zeros_like(count)
    for g in np.array_split(np.arange(len(idx)), 40):
        k = clock_cells(m, idx[g], ids[g])
        np.add.at(count, k, 1)
        np.add.at(total, k, strength(m, idx[g]))
    # All products in the early sample, unobserved clock slots use own-product mean.
    n = count.reshape(-1, 48).sum(1)
    assert n.min() > 0
    fallback = np.repeat(total.reshape(-1, 48).sum(1) / n, 48)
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
    assert np.allclose(wrong, before)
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
    assert set(np.unique(ids[early])) == set(range(len(products)))
    ref, count = reference(market, idx[early], ids[early])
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
    assert np.isfinite(raw).all()
    scores = as_scores(raw)
    out = bootstrap(scores, blocks, lambda x: x)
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
            [scores[keys == pr].mean(0) for pr in np.unique(keys)]
        )
        .mean(0)
        .tolist(),
    )
    np.savez_compressed(
        path / "groups.npz", raw=raw, scores=scores, products=keys, blocks=blocks
    )
    (path / "summary.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    print(out)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
