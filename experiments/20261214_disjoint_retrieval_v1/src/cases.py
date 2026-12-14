"""Independent synthetic histories. Labels, time IDs and price levels are metadata only."""

from itertools import combinations
import numpy as np


def deviations(d):
    x = d.astype(np.float64)
    return np.cumsum(x - x.mean(-1, keepdims=True), -1)[..., :-1]


def labels(d, thresholds, details=False):
    # Drop endpoints on the detrending line. Count time in bars and crossings in transitions.
    u = deviations(d)
    side = u > 0
    switch = side[..., 1:] != side[..., :-1]
    starts = np.where(switch, np.arange(1, 510), 0)
    duration = (np.arange(2, 511) - np.maximum.accumulate(starts, axis=-1)).max(-1)
    crossing = switch.sum(-1)
    order = u.argmax(-1) < u.argmin(-1)
    code = (
        4 * order
        + 2 * (duration > thresholds["duration"])
        + (crossing > thresholds["crossings"])
    )
    return (code, duration, crossing) if details else code


def support(cfg):
    stream, n = cfg["design"]
    d = np.random.default_rng(stream).normal(size=(n, 511))
    code, time, turn = labels(d, cfg["thresholds"], True)
    t = dict(duration=int(np.median(time)), crossings=int(np.median(turn)))
    counts = np.bincount(code, minlength=8)
    if t != cfg["thresholds"] or counts.min() < 200:
        raise ValueError("unverified support")
    return dict(thresholds=t, counts=counts.tolist())


def selected(rng, wanted, thr, bag=None):
    ans = {}
    for _ in range(128):
        if bag is None:
            draws = rng.normal(size=(40, 511))
        else:
            draws = rng.permuted(np.broadcast_to(bag, (40, 511)), axis=1)
        tag = labels(draws, thr)
        for k in wanted:
            if k not in ans:
                ids = np.flatnonzero(tag == k)
                if len(ids):
                    ans[k] = draws[ids[0]].copy()
        if len(ans) == len(wanted):
            return np.stack([ans[k] for k in wanted])
    raise ArithmeticError("insufficient balanced support")


PATTERNS = np.array(
    [[1 if j in p else -1 for j in range(8)] for p in combinations(range(8), 4)]
)


def shape(rng, bag, word):
    # Random segment durations. Reorder the same signed increments to induce the requested signs.
    centered = bag - bag.mean()
    for _ in range(256):
        lengths = 39 + rng.multinomial(199, np.full(8, 1 / 8))
        n = lengths[word == 1].sum()
        idx = np.argsort(rng.normal(size=511) + 0.33 * centered)
        up, down = rng.permutation(idx[-n:]), rng.permutation(idx[:-n])
        j = k = 0
        parts = []
        for sign, size in zip(word, lengths, strict=True):
            if sign > 0:
                parts.append(up[j : j + size])
                j += size
            else:
                parts.append(down[k : k + size])
                k += size
        if all(
            np.sign(centered[part].sum()) == s
            for part, s in zip(parts, word, strict=True)
        ):
            return bag[np.concatenate(parts)], lengths
    raise ArithmeticError("could not form motif")


def build(panel, cfg):
    rng = np.random.default_rng(cfg["panels"][panel])
    n = cfg["n"]
    if n % 8:
        raise ValueError("need complete balanced sets")
    truth = rng.permutation(np.arange(n) % 8)
    code = rng.permutation(np.arange(n) % 8)
    rows = np.empty((n, 9, 511))
    lengths = np.zeros((n, 9, 8), dtype=np.int64)
    tags = np.zeros((n, 9), dtype=np.int64)
    for i, ans in enumerate(truth):
        if panel == "legs":
            tags[i, 1:] = rng.choice(len(PATTERNS), size=8, replace=False)
            tags[i, 0] = tags[i, 1 + ans]
            qbag = rng.standard_normal(511)
            bag = rng.standard_normal(511)
            for j, word in enumerate(PATTERNS[tags[i]]):
                rows[i, j], lengths[i, j] = shape(rng, bag if j else qbag, word)
        else:
            tags[i, 1:] = rng.permutation(8)
            chosen = np.flatnonzero(tags[i, 1:] == code[i])[0] + 1
            tags[i, [chosen, ans + 1]] = tags[i, [ans + 1, chosen]]
            tags[i, 0] = code[i]
            rows[i, 0] = selected(rng, [code[i]], cfg["thresholds"])[0]
            bag = rng.standard_normal(511) if panel == "bag" else None
            rows[i, 1:] = selected(rng, tags[i, 1:], cfg["thresholds"], bag)
    # Different absolute log levels. The query and the bank use different volatility and drift.
    level = rng.uniform(3.0, 9.0, size=(n, 9))
    mult = rng.uniform(0.0003, 0.003, size=(n, 9))
    drift = rng.uniform(-0.12, 0.12, size=(n, 9))
    if panel != "independent":
        mult[:, 2:] = mult[:, 1:2]
        drift[:, 2:] = drift[:, 1:2]
    delta = (rows + drift[:, :, None]) * mult[:, :, None]
    close = np.concatenate(
        (level[:, :, None], level[:, :, None] + np.cumsum(delta, axis=2)), axis=2
    )
    changes = np.diff(close, axis=2)
    x = (changes / np.sqrt(np.mean(changes**2, axis=2, keepdims=True))).astype("f")
    # Distinct chronological windows. All eight earlier positions precede this query.
    order = np.arange(n * 9).reshape(n, 9)[:, [8, 0, 1, 2, 3, 4, 5, 6, 7]]
    phase = rng.integers(0, 63, (n, 9)) * 8
    phase[:, 0] += rng.integers(0, 8, n)
    phase[:, 1:] += rng.permuted(np.broadcast_to(np.arange(8), (n, 8)), axis=1)
    time = order * 1512 + phase
    batch = dict(
        x=x,
        start=time,
        answer=truth,
        labels=tags,
        lengths=lengths,
        level=level,
        summary=np.stack(
            (changes.sum(-1), changes.std(-1), np.abs(changes).sum(-1)), axis=2
        ),
    )
    check(batch, panel, cfg)
    return batch


def check(batch, panel, cfg):
    x, start, ans, tag = (batch[k] for k in ("x", "start", "answer", "labels"))
    ids = np.arange(len(x))
    if (
        np.diff(np.sort(start.ravel())).min() < 512
        or not (start[:, 0] > start[:, 1:].max(1) + 511).all()
    ):
        raise ValueError("temporal overlap")
    if (np.diff(np.sort(start[:, 1:] % 8, axis=1), axis=1) != 1).any():
        raise ValueError("phase support")
    if not np.array_equal(np.bincount(ans, minlength=8), np.full(8, len(x) // 8)):
        raise ValueError("unbalanced answer")
    if (
        not (tag[:, 0] == tag[ids, 1 + ans]).all()
        or (np.diff(np.sort(tag[:, 1:]), axis=1) == 0).any()
    ):
        raise ValueError("ambiguous answer")
    if panel != "independent":
        ordered = np.sort(x[:, 1:], axis=-1)
        if (
            np.abs(ordered - ordered[:, :1]).max() > 1e-6
            or np.ptp(batch["summary"][:, 1:], axis=1).max() > 1e-10
        ):
            raise ValueError("shortcut in candidate multisets")
    if panel != "legs":
        if not np.array_equal(labels(x, cfg["thresholds"]), tag):
            raise ValueError("unstable process labels")
    else:
        for row, lens, codes in zip(x, batch["lengths"], tag, strict=True):
            for d, size, code in zip(row, lens, codes, strict=True):
                increments = np.add.reduceat(
                    d.astype(float) - d.astype(float).mean(),
                    np.r_[0, size.cumsum()[:-1]],
                )
                if size.sum() != 511 or not np.array_equal(
                    np.sign(increments), PATTERNS[code]
                ):
                    raise ValueError("wrong leg")
    if not np.isfinite(x).all():
        raise ValueError("invalid prices")
