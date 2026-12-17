"""Arithmetic only. No model scores or final windows are used to pick questions."""

from collections import defaultdict
import numpy as np
from .data import digest
from .identity import SOURCE, CFG
from .pool import addresses

TASKS = (
    "direction",
    "volatility",
    "order",
    "duration",
    "repetition",
    "drawdown",
    "breakout",
)


def training(runs, bars):
    rows = addresses(runs, bars, 1, "train")
    address = np.array([r[2] for r in rows], dtype="<i8")
    if len(rows) != SOURCE["candidates"] or digest(address) != SOURCE["candidate_sha"]:
        raise ValueError("training split mismatch")
    block = np.array([r[1] for r in rows])
    rng = np.random.default_rng(CFG["schedule_seed"])
    # Disjoint time blocks exclude contemporaneous negatives across instruments.
    table = []
    for _ in range(CFG["base_steps"] + CFG["branch_steps"]):
        seen = set()
        row = []
        while len(row) < CFG["batch"]:
            i = rng.integers(len(rows))
            if block[i] not in seen:
                seen.add(block[i])
                row.append(address[i])
        table.append(row)
    return np.array(table, dtype="<i8")


def windows(runs, bars, part):
    if part not in ("calibration", "development"):
        raise ValueError(part)
    possible = []
    for prod, contract, p, split, start, n in runs:
        if p != 1 or split != part:
            continue
        if prod in {"lh", "IF", "sn", "SA", "OI"}:
            raise ValueError("held product")
        for off in range(start, start + n - 526, 527):
            a, b = int(bars[off]["m"]), int(bars[off + 526]["m"])
            if a // 40320 == b // 40320:
                possible.append((a, b, prod, off))
    last = {}
    rows = []
    for a, b, prod, off in sorted(possible):
        if a > last.get(prod, -1):
            rows.append((prod, a // 40320, off, a, b))
            last[prod] = b
    return rows


def slots(bars, rows):
    # The target starts on a block boundary in the last of 16 rolling windows.
    # It is physically the same 16 candles in every one of them.
    offsets = 15 + 16 * np.arange(1, 31)
    bank = []
    for _, _, start, *_ in rows:
        loc = start + offsets[:, None] + np.arange(16)
        y = bars[loc]
        o, h, lo, c = y["x"][..., :4].transpose(2, 0, 1)
        hi, low = h.argmax(1), lo.argmin(1)
        good = (hi != low) & (np.diff(y["m"], axis=1) == 1).all(1)
        band = np.floor(
            np.log(np.maximum((h.max(1) - lo.min(1)) / o[:, 0], 1e-24)) / np.log(1.5)
        )
        sign = np.sign(c[:, -1] - o[:, 0])
        choices = defaultdict(list)
        for j in np.flatnonzero(good):
            choices[(int(sign[j]), int(band[j]), int(hi[j] < low[j]))].append(
                int(offsets[j])
            )
        bank.append(dict(choices))
    return bank


def local_panel(bars, rows):
    rng = np.random.default_rng(347622)
    bank = slots(bars, rows)
    blocks = defaultdict(list)
    for i, row in enumerate(rows):
        blocks[row[1]].append(i)
    out = []
    for block, ids in sorted(blocks.items()):
        # References are earlier than BOTH candidate windows, within the same
        # time cluster. They never serve as candidates in the primary panel.
        cut = rows[ids[len(ids) // 3]][3]
        refs = [i for i in ids if rows[i][4] < cut]
        pools = defaultdict(list)
        for i in ids:
            if rows[i][3] >= cut:
                pools[rows[i][0]].append(i)
        pairs = []
        for group in pools.values():
            rng.shuffle(group)
            pairs.extend(zip(group[::2], group[1::2]))
        rng.shuffle(pairs)
        rng.shuffle(refs)
        for a, b in pairs:
            if not refs:
                break
            target = int(rng.integers(2))
            options = [(s, v, t) for s, v, t in bank[a] if (s, v, 1 - t) in bank[b]]
            rng.shuffle(options)
            for s, v, t in options:
                ref = (s, v, t ^ target)
                j = next(
                    (
                        k
                        for k, q in enumerate(refs)
                        if rows[q][0] != rows[a][0] and ref in bank[q]
                    ),
                    None,
                )
                if j is not None:
                    q = refs.pop(j)
                    locs = [
                        rng.choice(bank[i][key])
                        for i, key in zip(
                            (q, a, b), (ref, (s, v, t), (s, v, 1 - t)), strict=True
                        )
                    ]
                    out.append([block, q, a, b, *locs, target])
                    break
    return np.asarray(out, dtype="<i8").reshape(-1, 8)


def longest(bits):
    k = np.arange(1, bits.shape[1] + 1)
    return (k - np.maximum.accumulate(np.where(bits, 0, k), axis=1)).max(1)


def labels(p):
    o, h, lo, c = p.transpose(2, 0, 1)
    r = np.diff(np.log(c), axis=1, prepend=np.log(o[:, :1]))
    # Direction and volatility describe which half has a larger move/dispersion.
    half = r.reshape(len(r), 2, 256)
    direction = half[:, 0].sum(1) - half[:, 1].sum(1)
    vol = half[:, 0].std(1) - half[:, 1].std(1)
    direction = np.where(abs(direction) < 1e-12, 0, direction)
    vol = np.where(abs(vol) < 1e-12, 0, vol)
    order = lo.argmin(1) - h.argmax(1)
    above = c > o[:, :1]
    duration = longest(above) - longest(c < o[:, :1])
    visits = (above[:, 1:] & ~above[:, :-1]).sum(1)
    repetition = np.where(visits >= 4, 1, -1)
    dd = 1 - c / np.maximum.accumulate(c, axis=1)
    drawdown = np.where(dd.max(1) > 0, np.where(dd.argmax(1) < 256, 1, -1), 0)
    level = h[:, :64].max(1)
    crossing = c[:, 64:496] > level[:, None]
    k = 64 + crossing.argmax(1)
    breakout = np.where(
        crossing.any(1), np.where(c[np.arange(len(p)), k + 16] > level, 1, -1), 0
    )
    return np.sign(
        np.stack([direction, vol, order, duration, repetition, drawdown, breakout], 1)
    ).astype(np.int8)


def questions(rows, y, k, rng):
    # For k=0,1 the same query and same two alternatives must have opposite answers.
    by_block = defaultdict(list)
    for i, row in enumerate(rows):
        by_block[row[1]].append(i)
    tests = []
    for block, ids in sorted(by_block.items()):
        rng.shuffle(ids)
        candidates = defaultdict(list)
        for i in ids[len(ids) // 3 :]:
            if y[i, k] and (k > 1 or y[i, 1 - k]):
                candidates[rows[i][0]].append(i)
        qs = ids[: len(ids) // 3]
        for group in candidates.values():
            for a in group:
                if a < 0:
                    continue
                j = next(
                    (
                        j
                        for j, b in enumerate(group)
                        if b >= 0
                        and y[a, k] == -y[b, k]
                        and (k > 1 or y[a, 1 - k] == -y[b, 1 - k])
                    ),
                    None,
                )
                if j is None:
                    continue
                b = group[j]
                r = next(
                    (
                        r
                        for r, q in enumerate(qs)
                        if rows[q][0] != rows[a][0]
                        and y[q, k]
                        and (
                            k > 1
                            or (
                                y[q, 1 - k]
                                and y[q, k] * y[a, k] != y[q, 1 - k] * y[a, 1 - k]
                            )
                        )
                    ),
                    None,
                )
                if r is None:
                    continue
                q = qs.pop(r)
                group[group.index(a)] = -1
                group[j] = -1
                if rng.integers(2):
                    a, b = b, a
                tests.append([block, q, a, b, int(y[q, k] == y[b, k])])
    rng.shuffle(tests)
    return np.asarray(tests, dtype="<i8").reshape(-1, 5)


def language(bars, rows, prefix):
    address = np.array([r[2] + 15 for r in rows], dtype="<i8")
    y = np.concatenate(
        [
            labels(bars["x"][ids[:, None] + np.arange(512), :4])
            for ids in np.array_split(address, max(1, len(address) // 192))
        ]
    )
    rng = np.random.default_rng(61050)
    result = {prefix + "_start": address}
    for k, name in enumerate(TASKS):
        if k == 1:
            t = result[prefix + "_direction"].copy()
            t[:, -1] = 1 - t[:, -1]
        else:
            t = questions(rows, y, k, rng)
        if prefix == "cal":
            t = t[: CFG["support"]]
        q, a, b = t[:, 1:4].T
        if (
            len(t) < CFG["support"]
            or len(np.unique(t[:, 1:4])) != 3 * len(t)
            or not np.all(
                (y[q, k] != 0)
                & (y[a, k] == -y[b, k])
                & (y[q, k] == np.where(t[:, 4], y[b, k], y[a, k]))
            )
        ):
            raise ValueError(f"unsupported task {prefix}/{name} ({len(t)})")
        result[prefix + "_" + name] = t
    return result


def build(runs, bars):
    table = training(runs, bars)
    cal = windows(runs, bars, "calibration")
    dev = windows(runs, bars, "development")
    t = local_panel(bars, dev)
    if len(t) < CFG["min_triples"] or len(np.unique(t[:, 0])) < CFG["min_blocks"]:
        raise ValueError(f"insufficient independent questions {len(t)}")
    if np.unique(t[:, 1:4]).size != len(t) * 3:
        raise ValueError("repeated primary window")
    panels = dict(
        schedule=table,
        order=t,
        **language(bars, cal, "cal"),
        **language(bars, dev, "dev"),
    )
    summary = {
        k: dict(shape=list(a.shape), sha256=digest(a)) for k, a in panels.items()
    }
    counts = np.unique(t[:, 0], return_counts=True)[1]
    summary.update(
        blocks=len(counts),
        block_counts=counts.tolist(),
        distinct_train=int(np.unique(table).size),
        left=int((t[:, -1] == 0).sum()),
    )
    return panels, summary
