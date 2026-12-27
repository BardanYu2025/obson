"""Batch-independent questions. Scoring never sees variant order or eligibility labels."""

import hashlib
import numpy as np
from .identity import CFG, atomic
from .inference import batch, array
from .questions import variant, facts
from .rank import raw_x
from .readout import READS, features, apply

CONTROLS = ("oracle", "raw", "close", "body")
ALL = CONTROLS + READS


def locate(scores, addr):
    # High and low scores both increase with price. Reject unresolved extrema.
    s = scores.reshape(-1, 64, 8, 2)[np.arange(len(addr))[:, None], addr]
    vals = s * [1, -1]
    best = vals.argmax(2)
    unique = (vals == vals.max(2, keepdims=True)).sum(2) == 1
    return np.sign(best[..., 0] - best[..., 1]) * unique.all(-1)


def count4(truth, guess):
    # [mother, 4, 2] with the two queried facts always in chronological order.
    valid = np.all(truth != 0, axis=2)
    if not valid.all():
        raise ValueError("ineligible question")
    good = truth == guess
    relation = truth.prod(2) == guess.prod(2)
    return dict(
        mothers=len(truth),
        early=int(good[..., 0].sum()),
        late=int(good[..., 1].sum()),
        relation=int(relation.sum()),
        all_four=int(relation.all(1).sum()),
        strict=int(good.all((1, 2)).sum()),
    )


def grid(s, n):
    # A, B describe earlier history. C, D describe two more recent intervals.
    def levels(a):
        return (a * [1, -1]).max(axis=1)

    early = np.stack([levels(s[:, :n]), levels(s[:, 128 - n : 128])], 1)
    recent = np.stack([levels(s[:, 384 : 384 + n]), levels(s[:, -n:])], 1)
    return np.sign(recent[:, :, None] - early[:, None])


def crosses(score):
    return np.stack([grid(score, n) for n in CFG["context"]], axis=1).astype("i1")


def control(q, w):
    o, c = q[..., 0], q[..., 3]
    return dict(
        oracle=q[..., 1:3],
        raw=array(raw_x(q, w.device).double() @ w),
        close=np.stack([c, c], axis=2),
        body=np.stack([np.maximum(o, c), np.minimum(o, c)], axis=2),
    )


def archive(path, **arrays):
    with atomic(path) as tmp:
        with tmp.open("wb") as f:
            np.savez_compressed(f, **arrays)


def load_npz(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def four_controls(panel, split, w):
    ids, addr = panel.ids[split], panel.addr[split]
    rows = panel.rows[split]
    out = {k: [] for k in CONTROLS}
    margins = []
    for s in batch(len(ids), 256):
        base, _ = panel.arrays([rows[i] for i in ids[s]])
        a = addr[s]
        hl = base.reshape(-1, 64, 8, 4)[np.arange(len(a))[:, None], a, :, 1:3]
        d = np.diff(np.sort(np.log(hl) * [1, -1], axis=2)[:, :, -2:], axis=2) * 1e4
        margins.append(d.min((1, 2, 3)))
        local = {k: [] for k in CONTROLS}
        for j in range(4):
            q = variant(base, a, j)
            for k, scores in control(q, w).items():
                local[k].append(locate(scores, a))
            np.testing.assert_array_equal(local["oracle"][-1], facts(q, a))
        for k in CONTROLS:
            out[k].append(np.stack(local[k], 1))
    result = {k: np.concatenate(v).astype("i1") for k, v in out.items()}
    truth = result["oracle"]
    np.testing.assert_array_equal(
        truth, truth[:, 0:1] * np.array([[[1, 1], [-1, 1], [1, -1], [-1, -1]]])
    )
    for k in ("body", "close"):
        if not (result[k] == result[k][:, :1]).all():
            raise ValueError("changed open or close")
    stats = {k: count4(truth, v) for k, v in result.items()}
    for k in ("body", "close"):
        if stats[k]["all_four"] != 0:
            raise ValueError("constant control passed")
    n = len(ids)
    stats["raw_ok"] = bool(stats["raw"]["strict"] >= CFG["raw_floor"] * n)
    return result, stats, np.concatenate(margins)


def references(panel, w, folder):
    out, stats, gaps = four_controls(panel, "development", w)
    if not stats["raw_ok"]:
        return dict(gate=False, controls=stats)
    rows = panel.rows["development"]
    cross = {k: [] for k in CONTROLS}
    for s in batch(len(rows), 256):
        q, _ = panel.arrays(rows[s])
        for k, v in control(q, w).items():
            cross[k].append(crosses(v))
    a = panel.addr["development"]
    pins = np.asarray(CFG["targets"]) - 1
    archive(
        folder / "references.npz",
        **out,
        **{"grid_" + k: np.concatenate(v) for k, v in cross.items()},
        gap=gaps,
        addr=a,
        mothers=panel.ids["development"],
        ids=np.array([r[2] for r in rows]),
        blocks=np.array([r[3] for r in rows]),
        pins=(a[:, :, None] == pins[None, None, :] // 8).any(1),
    )
    return dict(gate=True, controls=stats)


def evaluate(net, zero, panel, w, j, folder, prior=None):
    from .price import Replay
    from .heldout import External

    if j not in range(4):
        raise ValueError(j)
    rows = panel.rows["development"]
    ids, a = panel.ids["development"], panel.addr["development"]
    index = np.arange(len(rows)) if j == 0 else ids
    replay = Replay(rows, prior) if j == 0 else None
    external = External(panel, folder) if j == 0 else None
    quartet = {k: [] for k in READS}
    ctx = {k: [] for k in READS}
    if j == 0:
        from .horizon import store_native

        live = np.empty((len(rows), 4093), dtype=np.float32)
        fresh_states = np.empty_like(live)
    hasher = hashlib.sha256()
    metadata = []
    for sl in batch(len(index)):
        q, tick = panel.arrays([rows[i] for i in index[sl]])
        if j == 0:
            # Reuse the original native forward. Select only after all scores exist.
            chosen = np.flatnonzero((ids >= sl.start) & (ids < sl.start + len(q)))
            offset = ids[chosen] - sl.start
            addr = a[chosen]
        else:
            addr = a[sl]
            q = variant(q, addr, j)
            offset = np.arange(len(q))
        view, p, z, fresh = features(net, zero, q)
        scores = apply(view, w, p)
        del view
        hasher.update(z.tobytes())
        metadata.append(z[offset, :3].copy())
        if j == 0:
            live[sl], fresh_states[sl] = z[:, 3:], fresh[:, 3:]
            external.add(sl, z, fresh, q, scores)
            replay.add(sl, q, p, tick)
        for k, v in scores.items():
            if len(addr):
                quartet[k].append(locate(v[offset], addr))
            if j == 0:
                ctx[k].append(crosses(v))
        if sl.start % 1024 == 0:
            print("Reading", j, sl.start, len(index), flush=True)
    out = {k: np.concatenate(v).astype("i1") for k, v in quartet.items()}
    assert all(v.shape == (len(ids), 2) for v in out.values())
    if j == 0:
        out.update({"grid_" + k: np.concatenate(v) for k, v in ctx.items()})
    info = dict(windows=len(index), stored_records=hasher.hexdigest())
    if j == 0:
        info["price"] = replay.finish(folder)
        external.finish(folder)
        store_native(folder, rows, live, fresh_states)
    # Audit sidecar only. Never pass metadata to any learned ordinal scorer.
    archive(
        folder / "predictions.npz", mothers=ids, meta=np.concatenate(metadata), **out
    )
    return info
