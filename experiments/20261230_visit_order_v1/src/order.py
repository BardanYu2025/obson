"""Natural price and transaction activity audit only. No learned model or weight execution."""

import sys
import hashlib
import gzip
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numerics import ROOT, read, ensure, verify, sha, digest, save, norm, quiet, score

BLOCK = 28 * 1440
MARKET = Path("/Users/bardan/private/tqdata_2015")
FIELDS = ("open", "high", "low", "close", "volume", "open_oi", "close_oi")


def load(records):
    buffers = []
    for rec in records:
        path = MARKET / rec["path"]
        ensure(sha(path) == rec["sha256"], str(path))
        q = pq.read_table(path, columns=["datetime_nano", *FIELDS], use_threads=False)
        ns = q["datetime_nano"].to_numpy()
        ensure(
            len(ns) == rec["rows"] and not np.any(ns % 60_000_000_000),
            "invalid source time",
        )
        buffers.append(
            np.column_stack(
                [ns // 60_000_000_000 + 480, *[q[k].to_numpy() for k in FIELDS]]
            )
        )
    a = np.concatenate(buffers)
    a = a[a[:, 0].argsort(kind="stable")]
    repeat = np.diff(a[:, 0]) == 0
    ensure(
        np.array_equal(a[:-1][repeat], a[1:][repeat], equal_nan=True),
        "conflicting duplicate",
    )
    return a[np.r_[True, ~repeat]]


def align(source, expected):
    i = np.searchsorted(source[:, 0], expected[:, 0])
    ensure(
        (i < len(source)).all() and np.array_equal(source[i, 0], expected[:, 0]),
        "unmatched time",
    )
    bars = source[i, 1:]
    ensure(np.isfinite(bars).all() and (bars[:, 4:] >= 0).all(), "invalid fields")
    ensure(
        np.allclose(bars[:, :4] * 1e4, expected[:, 1:], rtol=0, atol=1e-5),
        "wrong quote",
    )
    ensure(
        not np.any(
            (bars[:, 4] == 0) & (bars[:, 1] == bars[:, 2]) & (bars[:, 5] == bars[:, 6])
        ),
        "filled",
    )
    return bars[:, 4:]


LABELS = (
    "order",
    "first",
    "last",
    "repeat",
    "busy",
    "rotated",
    "wide_first",
    "wide_last",
)
# All of these can be computed without the full correspondence of earlier and later time.
BASE = (
    "raw",
    "coarse",
    "width",
    "count",
    "net",
    "body",
    "trend",
    "means",
    "piece",
    "early",
    "late",
    "slope",
    "jump",
    "occupy",
)
PANELS = ("read", "quiet", "transfer")


def contacts(x, parity):
    # Skip first and last 2 bars of the early half and each late quarter to fix seams.
    refs = x[:, 2 + parity : 254 : 2, 3]
    late = x[:, 256:].reshape(len(x), 4, 64, 4)[:, :, 2 + parity : 62 : 2]
    p = refs[:, None, :, None]
    return (late[:, :, None, :, 2] <= p) & (p <= late[:, :, None, :, 1])


def agreement(m):
    # m[b,k,i,t]. Sum signed order of all hit pairs without forming a quadratic array of pairs.
    # Rows i'<i are inspected up to, but excluding, the current row.
    a = m.astype("i4")
    prev = np.cumsum(a, axis=2, dtype="i4") - a
    less = np.cumsum(prev, axis=3, dtype="i4") - prev
    greater = prev.sum(-1, dtype="i4", keepdims=True) - prev - less
    q = (a * (less - greater)).sum((2, 3), dtype="i8")
    return q / np.maximum(1, a.sum((2, 3)))


def pick(m, kind, volume=None):
    if kind == "first":
        t = m.argmax(-1)
    elif kind == "last":
        t = m.shape[-1] - 1 - m[..., ::-1].argmax(-1)
    elif kind == "busy":
        # For tied peak volume keep the earliest hit.
        t = np.where(m, volume[:, :, None, :], -1.0).argmax(-1)
    else:
        raise ValueError(kind)
    return (np.arange(m.shape[-1]) == t[..., None]) & m


def direction(c):
    # Kendall numerator versus time. Tied prices contribute zero.
    return np.triu(np.sign(c[..., None, :] - c[..., :, None]), k=1).sum((-1, -2))


def clock_covariance(m):
    i = np.linspace(-1.0, 1.0, m.shape[-2])[None, None, :, None]
    t = np.linspace(-1.0, 1.0, m.shape[-1])[None, None, None, :]

    def total(v):
        return np.sum(v, axis=(2, 3))

    cov = total(m * i * t) - total(m * i) * total(m * t) / np.maximum(total(m), 1)
    return norm(cov)


def controls(x, hits):
    q = x.astype("f8")
    c = q[:, :, 3]
    a = c[:, 2:254]
    b = c[:, 256:].reshape(len(q), 4, 64)[:, :, 2:-2]
    avg = c.reshape(len(c), 16, 32).mean(-1)
    span = q[:, :, 1].reshape(len(q), 16, 32).max(-1) - q[:, :, 2].reshape(
        len(q), 16, 32
    ).min(-1)
    edge = b[:, :, -1] - b[:, :, 0]
    velocity = b[:, :, 30:].mean(2) - b[:, :, :30].mean(2)
    early = a[:, 126:].mean(1) - a[:, :126].mean(1)
    trend = direction(b)

    def unit(v):
        return norm(v.reshape(len(q), -1))

    fast = np.diff(b, axis=2)
    largest = np.take_along_axis(fast, abs(fast).argmax(2, keepdims=True), axis=2)[
        ..., 0
    ]
    d0 = c[:, 255] - q[:, 0, 0]
    d1 = c[:, 256:].reshape(len(q), 4, 64)[:, :, -1] - q[:, 256::64, 0]
    # Four early-by-four late densities: preserves temporal quarters and all hit counts.
    marginal = np.stack(
        [h.sum((2, 3)) for h in np.array_split(hits, 4, axis=2)], axis=1
    )
    return dict(
        raw=unit(q - q.mean((1, 2), keepdims=True)),
        coarse=unit(avg - avg.mean(1, keepdims=True)),
        width=unit(span),
        count=unit(hits.sum((2, 3))),
        net=unit(d0[:, None] * d1),
        body=unit((a[:, -1] - a[:, 0])[:, None] * edge),
        trend=unit(direction(a)[:, None] * trend),
        means=unit(early[:, None] * velocity),
        piece=unit(early[:, None] * trend),
        early=unit(a - a.mean(1, keepdims=True)),
        late=unit(b - b.mean(2, keepdims=True)),
        slope=unit(trend),
        jump=unit(early[:, None] * largest),
        occupy=unit(np.sqrt(marginal)),
    )


def audit_flip(q, m, even, other):
    # Reflected observation arrays are algebraic probes, never training examples.
    ensure(np.array_equal(agreement(m[:, :, ::-1, :]), -q), "history reversal")
    ensure(np.array_equal(agreement(m[:, :, :, ::-1]), -q), "recent reversal")
    ensure(np.array_equal(agreement(m[:, :, ::-1, ::-1]), q), "two reversals")
    ensure(
        np.array_equal(agreement(pick(even[..., ::-1], "first")), -other),
        "first vs last",
    )


def observe(x, v):
    a, b = contacts(x, 0), contacts(x, 1)
    vol = v[:, 256:].reshape(len(v), 4, 64)[:, :, 3:62:2]
    q = agreement(a)
    last = agreement(pick(b, "last"))
    audit_flip(q, a, b, last)
    k = agreement(pick(b, "first"))
    y = dict(
        order=norm(q),
        cov=clock_covariance(a),
        repeat=norm(agreement(b)),
        first=norm(k),
        last=norm(last),
        busy=norm(agreement(pick(b, "busy", vol))),
        rotated=norm(agreement(pick(b, "busy", np.roll(vol, 15, axis=-1)))),
    )
    # Combine consecutive late stages before asking first/last, allowing hits across the seam.
    wide = np.concatenate([b[:, ::2], b[:, 1::2]], axis=-1)
    y["wide_first"] = norm(agreement(pick(wide, "first")))
    y["wide_last"] = norm(agreement(pick(wide, "last")))
    y["coalesced"] = norm(q.reshape(len(x), 2, 2).sum(2))
    y.update(controls(x, a))
    return y


def pack(chunks):
    out = defaultdict(list)
    low = []
    for x, v in chunks:
        low.extend(quiet(x))
        for name, val in observe(x, v).items():
            ensure(np.isfinite(val).all(), name)
            out[name].append(val)
    rows = {k: np.concatenate(v) for k, v in out.items()}
    # Classification label under reversal of one entire comparison pair.
    order = rows["order"]
    changed = order.reshape(-1, 3, 2, 4).copy()
    changed[:, 0] *= -1
    signs = {k: score(v) for k, v in rows.items()}
    ensure(
        np.array_equal(
            score(changed.reshape(-1, 4)), signs["order"] * np.array([-1, -1, 1])
        ),
        "pair symmetry",
    )
    null = (np.linalg.norm(order, axis=1) == 0).reshape(-1, 6)
    return signs, null, np.array(low).reshape(-1, 6).sum(1) >= 3, order


def points(u, v):
    return 0.5 + 0.5 * u * v


def judge(all_scores, empty, dates, mask, seed):
    y = {k: v[mask] for k, v in all_scores.items()}
    days, idx, n = np.unique(dates[mask], return_inverse=True, return_counts=True)
    total = int(n.sum())
    weights = np.random.default_rng(seed).multinomial(
        len(days), np.full(len(days), 1 / len(days)), size=40000
    )
    denom = (weights @ n)[:, None]
    effective = total**2 / float(n @ n)
    answer = y["order"]
    negative = int((np.prod(answer, axis=1) < 0).sum())
    tied = float((answer == 0).mean())
    zeros = float(empty[mask].mean())

    def boot(z):
        agg = np.zeros((len(n), z.shape[2]))
        np.add.at(agg, idx, z.mean(1))
        return (weights @ agg) / denom

    result = {}
    select = True
    for target in (
        "order",
        "repeat",
        "first",
        "last",
        "wide_first",
        "wide_last",
        "busy",
        "rotated",
    ):
        actual = y[target]
        ref = "coalesced" if target.startswith("wide_") else "order"
        names = (ref,) + BASE
        p = np.stack([points(y[k], actual) for k in names], axis=2)
        scores = p.mean((0, 1))
        sims = boot(p)
        lo = np.quantile(
            np.column_stack((sims[:, 0] - 0.5, sims[:, 0] - sims[:, 1:].max(1))),
            0.05 / 48,
            axis=0,
        )
        if target in ("first", "last"):
            select &= bool(
                scores[0] >= 0.6
                and scores[0] - scores[1:].max() >= 0.04
                and np.all(lo > 0)
            )
        # Compare the two policies where they give genuinely opposite answers, without selecting a favorable sign.
        disagree = y[ref] * y["trend"] < 0
        result[target] = dict(
            scores=dict(zip(names, scores.tolist())),
            covariance=float(points(y["cov"], actual).mean())
            if not target.startswith("wide")
            else None,
            lower=lo.tolist(),
            ties=float((actual == 0).mean()),
            decisive_vs_trend=int(disagree.sum()),
            on_disagreement=float(p[:, :, 0][disagree].mean())
            if disagree.any()
            else None,
            all_three=float((p[:, :, 0] == 1).all(1).mean()),
        )
    wide = all(
        result[t]["scores"]["coalesced"] >= 0.55 and result[t]["lower"][0] > 0
        for t in ("wide_first", "wide_last")
    )
    supported = bool(
        effective >= 12 and zeros <= 0.25 and tied <= 0.1 and negative >= 0.1 * total
    )
    stable = bool(result["repeat"]["scores"]["order"] >= 0.7)
    diff = points(answer, y["busy"]) - points(answer, y["rotated"])
    vol_low = float(np.quantile(boot(diff[:, :, None])[:, 0], 0.05 / 48))
    return dict(
        groups=total,
        blocks=len(n),
        effective=effective,
        zero=zeros,
        ties=tied,
        negative=negative,
        scores=result,
        support=supported,
        stable=stable,
        transfer=bool(select),
        coarse=wide,
        volume_gain=float(diff.mean()),
        volume_low=vol_low,
        clock=bool(diff.mean() >= 0.02 and vol_low > 0),
    )


def aligned(tape, rows):
    files = defaultdict(list)
    for source in json.loads(
        gzip.decompress((ROOT / "configs/sources.json.gz").read_bytes())
    )["files"]:
        files[source["product"], source["contract"]].append(source)
    jobs = defaultdict(list)
    for i, (p, c, j, start, end) in enumerate(rows):
        ensure(int(tape[j, 0]) == start and int(tape[j + 511, 0]) == end, "clock")
        jobs[p, c].append(i)
    volume = np.full((len(rows), 512), np.nan)
    ids = np.array([r[2] for r in rows])
    for k, ii in jobs.items():
        x = tape[ids[ii, None] + np.arange(512)]
        volume[ii] = align(load(files[k]), x.reshape(-1, 5))[:, 0].reshape(-1, 512)
    ensure(np.isfinite(volume).all(), "volume")
    return ids, volume, len(jobs)


def walks():
    rng = np.random.default_rng(20350)
    for _ in range(32):
        d = rng.integers(-3, 4, size=(192, 512))
        c = 20000 + np.cumsum(d, axis=1)
        o = c - d
        yield (
            np.stack(
                (
                    o,
                    np.maximum(c, o) + rng.integers(0, 3, c.shape),
                    np.minimum(c, o) - rng.integers(0, 3, c.shape),
                    c,
                ),
                axis=-1,
            ),
            rng.integers(1, 500, size=c.shape),
        )


def run(market, folder, out):
    release = verify()
    ensure(np.__version__ == "2.3.3" and pa.__version__ == "26.0.1", "dependencies")
    for f, h in read(ROOT / "configs/groups.json")["files"].items():
        ensure(sha(folder / f) == h, f)
    ensure(
        sha(market / "bars.i8")
        == read(ROOT / "configs/tape.json")["files"]["bars.i8"]["sha256"],
        "tape",
    )
    tape = np.memmap(market / "bars.i8", mode="r", dtype="<i8").reshape(-1, 5)
    prior = read(folder / "screen.json")

    def flatten(groups):
        return [r for g in groups for pair in g for r in pair]

    reserved = set(r[2] for r in flatten(read(folder / "review-source.json")))
    panels = {}
    saved = {}
    out.mkdir(exist_ok=False, parents=True)
    for j, key in enumerate(("write", "read", "transfer")):
        groups = read(folder / (key + ".json"))
        ensure(digest(groups) == prior["sources"][key]["groups"], "addresses")
        rows = flatten(groups)
        ids, vol, contracts = aligned(tape, rows)
        ensure(len(set(ids)) == len(ids) and not reserved.intersection(ids), "reuse")
        reserved.update(ids)
        dates = np.array([g[0][0][-1] // BLOCK for g in groups])
        samples = (
            (tape[ids[t : t + 96, None] + np.arange(512), 1:], vol[t : t + 96])
            for t in range(0, len(ids), 96)
        )
        scores, null, stress, z = pack(samples)
        save(
            out / (key + ".json"),
            dict(signs={k: v.tolist() for k, v in scores.items()}, witness=z.tolist()),
        )
        saved[key] = dict(
            sha256=sha(out / (key + ".json")),
            contracts=contracts,
            rows=len(rows),
            volume_sha256=hashlib.sha256(vol.astype("<f8").tobytes()).hexdigest(),
        )
        for panel, mask, number in (
            (key, np.ones(len(groups), bool), j),
            ("quiet", stress, 3),
        ):
            if panel == "quiet" and key != "read":
                continue
            ensure(mask.sum() == prior["panels"][panel]["groups"], "panel identity")
            panels[panel] = judge(scores, null, dates, mask, 20300 + number)
        print(key, len(ids), "windows", contracts, "contracts", flush=True)
    sim, _, _, _ = pack(walks())
    nulls = {
        k: float(
            points(
                sim["coalesced" if k.startswith("wide_") else "order"], sim[k]
            ).mean()
        )
        for k in LABELS
    }
    gates = {
        k: all(panels[panel][k] for panel in PANELS)
        for k in ("support", "stable", "transfer", "coarse", "clock")
    }
    save(
        out / "study.json",
        dict(
            release=release,
            panels=panels,
            sources=saved,
            walk=nulls,
            gates=gates,
            real_network=False,
        ),
    )
    print(gates)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
