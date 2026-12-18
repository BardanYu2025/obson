"""Training-split arithmetic, without torch, any model or learned shifts."""

from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from .source import get, ROOT
from .reference import (
    bars,
    encode_basis,
    write,
    read,
    shape,
    mistakes,
    visible,
    margin,
    vol,
    triplets,
    scores,
    bootstrap,
)
from .lattice import encode, decode, pack, unpack, limits, restore


def decoded(p):
    q = encode(p)
    raw = pack(q)
    u = unpack(raw)
    assert np.array_equal(q, u)
    a = decode(u, p[:, 0, 0])
    assert (
        (a[:, :, 2] <= np.minimum(a[:, :, 0], a[:, :, 3]))
        & (a[:, :, 1] >= np.maximum(a[:, :, 0], a[:, :, 3]))
    ).all()
    e = np.abs(a - p)
    assert (e <= limits(u) + 1.0e-8).all()
    return a, u


def features(a):
    o, h, l, c = a.transpose(2, 0, 1)
    return np.stack(
        [
            np.diff(c, axis=1, prepend=o[:, :1]),
            o - c,
            h - np.maximum(c, o),
            np.minimum(o, c) - l,
        ],
        -1,
    )


def study(prices, prior):
    ref = bars(prices)[0]
    both = []
    for i in range(8):
        p = ref[:, i : i + 512]
        a, q = decoded(p)
        x = features(p)
        y = features(a)
        ok, t, g = mistakes(x, y)
        if i == 0:
            e = np.abs(a - p)
            truth = t[:, 7:]
            hit = ok[:, 7:].copy()
            panel = [
                e.mean((1, 2)),
                e[:, -1, 3],
                np.abs(y[:, :, 2:] - x[:, :, 2:]).mean((1, 2)),
                (y[:, :, 2:] < 0).any(2).mean(1),
                (t != 0).sum(1),
                ok.sum(1),
                (t == 0).sum(1),
                ((g != 0) & (t == 0)).sum(1),
                (g != 0).sum(1),
                (e.max(2) <= 5).mean(1),
            ]
            # Old projection only to diagnose the opening price term.
            prev = read(write(x, prior), prior)
            ce = shape(prev)[:, :, 3] - p[:, :, 3]
            be = prev[:, :, 1] - x[:, :, 1]
            oe = shape(prev)[:, :, 0] - p[:, :, 0]
            assert np.allclose(ce + be, oe)
            # Split using observed previous-close to current-open displacement.
            gaps = np.abs(x[:, :, 0] + x[:, :, 1]) > 0.5
            gaps[:, 0] = False
            parts = np.stack(
                [
                    np.abs(oe).mean(1),
                    np.abs(be).mean(1),
                    np.abs(ce).mean(1),
                    gaps.mean(1),
                    (gaps * np.abs(oe)).mean(1),
                    (gaps * e[:, :, 0]).mean(1),
                ],
                1,
            )
            stats = np.column_stack(
                [
                    e.mean(1),
                    e.max((1, 2)),
                    np.abs(q).max((1, 2)),
                    e[:, :, 0].max(1),
                    parts,
                ]
            )
        else:
            assert np.array_equal(truth, t[:, 7 - i : 510 - i])
            hit &= ok[:, 7 - i : 510 - i]
        both.append([np.max(np.abs(a - p)), np.abs(q).max()])
    return (
        np.stack([*panel, (truth != 0).sum(1), hit.sum(1)], 1),
        stats,
        np.max(both, 0),
    )


def questions(prices):
    x, h = visible(prices)
    p = bars(prices)[0]
    m = np.broadcast_to(np.arange(512) // 8 % 2 == 0, p.shape[:2])
    q = unpack(pack(encode(p, m)))
    assert not q[~m].any()
    r = restore(q.reshape(len(q), 64, 8, 4)[:, ::2, :, 0])
    restored = r[..., None]
    return np.stack(
        [margin(v) for v in [vol(h), q.astype(float), vol(x), vol(restored), x]], 1
    )


def run(folder):
    folder.mkdir(parents=True, exist_ok=False)
    cfg = json.loads((ROOT / "configs/source.json").read_text())
    for path, digest in cfg["prior_stats"].items():
        assert (
            hashlib.sha256((ROOT.parents[1] / path).read_bytes()).hexdigest() == digest
        )
    file = next(k for k in cfg["prior_stats"] if k.endswith("blocks.npz"))
    old = np.load(ROOT.parents[1] / file, allow_pickle=False)
    market, keep = get(519)
    idx, p, b = map(np.asarray, zip(*keep))
    assert (
        hashlib.sha256(idx.astype("<i8").tobytes()).hexdigest()
        == "f2d4a31cf5994d8a8ce52ca86bbf977b0ee5b3e301f27b6552db76ec2a0a7e7f"
    )
    days = np.unique(b)
    early = b < days[2 * len(days) // 3]
    train = bars(market["x"][idx[early, None] + np.arange(512), :4])[1]
    prior = encode_basis(train, "conditional")
    idx, p, b = idx[~early], p[~early], b[~early]
    assert np.array_equal(b, old["blocks"]) and np.array_equal(p, old["products"])
    rows = []
    for group in np.array_split(idx, 32):
        rows.append(study(market["x"][group[:, None] + np.arange(520), :4], prior))
    panel, stats, extrema = map(np.vstack, zip(*rows))
    assert np.array_equal(panel[:, [4, 6, 10]], old["constrained"][:, [4, 6, 10]])
    ix = triplets(idx, p, b, market["m"][idx] % 1440)
    raw = np.vstack(
        [
            questions(market["x"][idx[g].flatten()[:, None] + np.arange(512), :4])
            for g in np.array_split(ix, 24)
        ]
    )
    assert np.allclose(
        raw[:, [0, 2, 4]], old["margins"][:, [0, 2, 4]], rtol=0, atol=1e-12
    )
    assert np.array_equal(
        np.sign(raw[:, [0, 2, 4]]), np.sign(old["margins"][:, [0, 2, 4]])
    )
    assert (raw[:, 0] != 0).all()
    truth = 0.5 * (1 + np.sign(raw[:, :1]) * np.sign(raw[:, 1:]))
    out = dict(
        price=bootstrap(panel, b, scores),
        counts=panel.sum(0).tolist(),
        accuracy=bootstrap(
            truth, b[ix[:, 0]], lambda v: np.column_stack([v, v[:, 1] - v[:, 0]])
        ),
        details=bootstrap(stats, b, lambda v: v),
        maxima=extrema.max(0).tolist(),
        products=len(np.unique(p)),
        lookup_products=len(np.unique(p[ix[:, 0]])),
        by_product={},
    )
    for pr in np.unique(p):
        sub = p == pr
        chosen = p[ix[:, 0]] == pr
        out["by_product"][pr] = dict(
            windows=int(sub.sum()),
            price=scores(panel[sub].mean(0, keepdims=True))[0].tolist(),
            ohlc=stats[sub, :4].mean(0).tolist(),
            tasks=int(chosen.sum()),
            accuracy=truth[chosen].mean(0).tolist() if chosen.any() else None,
        )
    np.savez_compressed(
        folder / "arithmetic.npz",
        panel=panel,
        stats=stats,
        blocks=b,
        products=p,
        margins=raw,
        task_block=b[ix[:, 0]],
        task_product=p[ix[:, 0]],
    )
    (folder / "arithmetic.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    print(out["price"], out["accuracy"])


if __name__ == "__main__":
    run(Path(sys.argv[1]))
