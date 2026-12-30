"""Natural history arithmetic only. No network, weights, price decoder or learned probe."""

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BLOCK = 28 * 1440
CUT = int(np.datetime64("2021-01-01", "m").astype(int))
LIMIT = int(np.datetime64("2022-10-01", "m").astype(int))
HELD = {"AP", "IM", "SR", "au", "eg", "jd", "nr", "sc"}
EDGE_LEFT, EDGE_RIGHT = [0, 0, 1], [1, 2, 2]
SIMPLE = (
    "ohlc",
    "close",
    "means",
    "width",
    "square",
    "levels",
    "unsigned",
    "direction",
    "net",
    "outer",
)
METHODS = ("teacher", "rank4", "shift") + SIMPLE
NAMES = ("repeat", "stay", "enter")
TOL = 1e-10


def ensure(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_text())


def save(p, data):
    with p.open("x") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        f.write("\n")


def digest(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def verify():
    r = ROOT / "release.json"
    for k, h in read(r)["files"].items():
        ensure(sha(ROOT / k) == h, k)
    return sha(r)


def load(market, pack):
    ensure(np.__version__ == "2.3.3", "numpy")
    for k, rec in read(ROOT / "configs/tape.json")["files"].items():
        ensure(sha(market / k) == rec["sha256"], k)
    ensure(
        sha(pack / "index.json")
        == read(ROOT / "configs/annotation.json")["files"]["index.json"],
        "old pool",
    )
    past = set(read(pack / "index.json")["pool"])
    tape = np.memmap(market / "bars.i8", mode="r", dtype="<i8").reshape(-1, 5)
    original = defaultdict(list)
    rows = defaultdict(list)
    prior = read(ROOT / "configs/addresses.json")
    for p, c, k, split, j, n in read(market / "runs.json"):
        if k != 1 or split != "train":
            continue
        for a in range(j, j + n - 511, 512):
            t = tape[a : a + 512, 0]
            u, v = int(t[0]), int(t[-1])
            ensure((np.diff(t) > 0).all() and v < LIMIT, "clock")
            phase = "write" if v < CUT else ("read" if u >= CUT else "cross")
            held = p in HELD
            origin = "transfer" if held else phase
            original[origin].append((p, c, a))
            if (
                phase == "cross"
                or (held and phase != "read")
                or digest(["card-197", p, c, 1, a])[:16] in past
            ):
                continue
            rows[origin].append((p, c, a, u, v))
    for k, n in (("write", 23012), ("read", 9901), ("transfer", None)):
        ensure(prior[k] == dict(n=len(original[k]), addresses=digest(original[k])), k)
        ensure(n is None or n == len(rows[k]), "roster")
    offsets = np.sort([a for v in original.values() for p, c, a in v])
    ensure((np.diff(offsets) >= 512).all(), "overlap")
    clocks = defaultdict(list)
    for v in rows.values():
        for p, c, _, u, w in v:
            clocks[p, c].append((u, w))
    for bounds in clocks.values():
        bounds.sort()
        ensure(
            all(i[1] < j[0] for i, j in zip(bounds, bounds[1:])), "overlap in contract"
        )
    return tape, rows


def disjoint(a, b):
    return a[1][4] < b[0][3] or b[1][4] < a[0][3]


def assign(rows, seed):
    # No examination of prices or teacher values.
    jobs = defaultdict(list)
    for r in rows:
        if r[3] // BLOCK == r[4] // BLOCK:
            jobs[r[4] // BLOCK, r[0], r[1]].append(r)
    buckets = defaultdict(list)
    for (block, p, c), members in sorted(jobs.items()):
        ordered = sorted(members, key=lambda x: (x[3], x[4], x[2]))
        for a, b in zip(ordered[::2], ordered[1::2]):
            ensure(a[4] < b[3], "duplicate clock")
            buckets[block].append((a, b))
    rng = np.random.default_rng(seed)
    groups = []
    for block, items in sorted(buckets.items()):
        rng.shuffle(items)
        by = defaultdict(list)
        for pair in items:
            by[pair[0][0]].append(pair)
        while len(by) >= 3:
            p = max(by, key=lambda s: len(by[s]))
            first = by[p].pop()
            if not by[p]:
                del by[p]
            rest = [
                ab
                for m, seq in by.items()
                if m != p
                for ab in seq
                if disjoint(first, ab)
            ]
            rng.shuffle(rest)
            triple = None
            for j, second in enumerate(rest):
                third = next(
                    (
                        q
                        for q in rest[j + 1 :]
                        if q[0][0] != second[0][0] and disjoint(q, second)
                    ),
                    None,
                )
                if third:
                    triple = [first, second, third]
                    break
            if not triple:
                continue
            for pair in triple[1:]:
                m = pair[0][0]
                by[m].remove(pair)
                if not by[m]:
                    del by[m]
            rng.shuffle(triple)
            groups.append(
                [list(ab)[:: (-1 if rng.integers(2) else 1)] for ab in triple]
            )
    return groups


def split(groups):
    # 60 triplets across distinct date blocks when possible.
    rng = np.random.default_rng(20155)
    blocks = defaultdict(list)
    for j, group in enumerate(groups):
        blocks[group[0][0][4] // BLOCK].append(j)
    for seq in blocks.values():
        rng.shuffle(seq)
    ids = []
    while len(ids) < 60:
        live = [k for k in blocks if blocks[k]]
        ensure(live, "not enough groups for annotation")
        rng.shuffle(live)
        for k in live[: 60 - len(ids)]:
            ids.append(blocks[k].pop())
    keep = set(ids)
    return [g for i, g in enumerate(groups) if i not in keep], [groups[i] for i in ids]


def norm(x):
    den = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(den > 1e-12, den, 1.0) * (den > 1e-12)


def centered(x):
    # Integer distances before subtraction, rejection of numerically empty surfaces.
    h = x - x.mean(2, keepdims=True)
    h = h - h.mean(1, keepdims=True)
    return norm(h.reshape(len(x), -1))


def teacher(q):
    # 256 samples. Pairwise sums are exact integers on the input tape.
    a, b = np.split(q.astype("f8"), 2, axis=1)
    distance = -np.abs(a[:, :, None] - b[:, None, :])
    parts = []
    for m in (4, 16):
        surface = distance.reshape(len(q), m, 128 // m, m, 128 // m).mean((2, 4))
        parts.append(centered(surface))
    return np.concatenate(parts, axis=1) / np.sqrt(2)


def shifted(r):
    return np.concatenate(
        [
            np.roll(x.reshape(len(r), m, m), m // 2, axis=1).reshape(len(r), -1)
            for x, m in zip(np.split(r, [16], axis=1), (4, 16))
        ],
        1,
    )


def exam(q):
    # Every test phase uses exactly 16 even-numbered closing quotes.
    early, late = np.split(q.reshape(len(q), 16, 16), 2, axis=1)
    sorted_price = np.sort(early, axis=-1)
    inside = (late[:, None, :, :] >= sorted_price[:, :, None, 4:5]) & (
        late[:, None, :, :] <= sorted_price[:, :, None, 11:12]
    )
    entry = inside[:, :, :, 1:] & ~inside[:, :, :, :-1]
    return centered(inside.sum(-1)), centered(entry.sum(-1))


def observations(x):
    o, high, low, c = x.transpose(2, 0, 1)
    early = high[:, ::2] + low[:, ::2]
    late = c[:, 1::2]
    t = teacher(early)
    same = teacher(late)
    stay, enter = exam(late)
    price = x.astype("f8")
    levels = price - price.mean((1, 2), keepdims=True)
    div = high.max(1) - low.min(1)
    div = np.where(div > 0, div, 1)
    hist = c.reshape(len(c), 16, 32)
    means = hist.mean(2)
    width = high.reshape(len(c), 16, 32).max(2) - low.reshape(len(c), 16, 32).min(2)
    mn = norm(means - means.mean(1, keepdims=True))
    halves = means.reshape(len(c), 2, 8)
    sides = norm(halves - halves.mean(2, keepdims=True))
    outer = (sides[:, 0, :, None] * sides[:, 1, None, :]).reshape(len(c), -1)
    avg = (halves[:, 1].mean(1) - halves[:, 0].mean(1)) / div
    d = np.sign(c[:, 255] - o[:, 0]) * np.sign(c[:, -1] - o[:, 256])
    net = (c[:, -1] - o[:, 0]) / div
    return dict(
        teacher=t,
        repeat=same,
        stay=stay,
        enter=enter,
        ohlc=norm(levels.reshape(len(x), -1)),
        close=(c - c.mean(1, keepdims=True)) / div[:, None],
        means=mn,
        width=norm(width),
        square=(mn[:, :, None] * mn[:, None, :]).reshape(len(x), -1),
        levels=avg[:, None],
        unsigned=np.abs(avg[:, None]),
        direction=d[:, None],
        net=net[:, None],
        outer=outer,
    )


def quiet(x):
    c = x[:, :, 3]
    hi = x[:, :, 1].max(1)
    lo = x[:, :, 2].min(1)
    side = np.sign(2 * c - hi[:, None] - lo[:, None])
    index = np.maximum.accumulate(np.where(side != 0, np.arange(c.shape[1]), 0), axis=1)
    live = np.take_along_axis(side, index, axis=1)
    return (4 * np.abs(c[:, -1] - x[:, 0, 0]) <= hi - lo) & (
        (live[:, 1:] * live[:, :-1] < 0).sum(1) >= 4
    )


def score(x, y=None):
    def dif(a):
        b = a.reshape(-1, 3, 2, a.shape[-1])
        return b[:, :, 0] - b[:, :, 1]

    left = dif(x)
    right = left if y is None else dif(y)
    s = np.sum(left[:, EDGE_LEFT] * right[:, EDGE_RIGHT], axis=2)
    return np.sign(s) * (np.abs(s) > TOL)


def features(tape, groups, basis=None):
    idx = np.array([r[2] for g in groups for pair in g for r in pair])
    ensure(len(set(idx.tolist())) == len(idx) > 0, "address reuse")
    blocks = np.array([g[0][0][4] // BLOCK for g in groups])
    pieces = defaultdict(list)
    active = []
    for start in range(0, len(idx), 192):
        x = tape[idx[start : start + 192, None] + np.arange(512), 1:]
        active.extend(quiet(x))
        for k, u in observations(x).items():
            pieces[k].append(u)
    bank = {k: np.concatenate(v) for k, v in pieces.items()}
    t = bank["teacher"]
    if basis is None:
        a = t - t.mean(0)
        eig, u = np.linalg.eigh(a.T @ a)
        basis = u[:, -4:]
        frac = float(eig[-4:].sum() / eig.sum())
    else:
        frac = None
    signs = {k: score(v) for k, v in bank.items()}
    signs["shift"] = score(t, shifted(t))
    signs["rank4"] = score(t @ basis)
    return basis, frac, blocks, np.array(active).reshape(-1, 6).sum(1) >= 3, signs


def check_panel(groups, blocks, signs, pick, nmin, pmin, seed):
    val = {k: y[pick] for k, y in signs.items()}
    dates, ids, ct = np.unique(blocks[pick], return_inverse=True, return_counts=True)
    count = int(ct.sum())
    prod = len({a[0] for g, b in zip(groups, pick) if b for pair in g for a in pair})
    if not count:
        return dict(groups=0, eligible=False, signal=False, capacity=False)
    neg = np.prod(val["teacher"], axis=1) < 0
    bad = neg.mean()
    eff = count**2 / float(ct @ ct)
    eligible = count >= nmin and prod >= pmin and eff >= 12
    rng = np.random.default_rng(seed)
    weight = rng.multinomial(len(ct), np.full(len(ct), 1.0 / len(ct)), size=40000)
    passed = True
    out = {}
    for target in ("teacher", *NAMES):
        truth = val[target]
        correct = np.stack([0.5 + 0.5 * truth * val[k] for k in METHODS], axis=2)
        ave = correct.mean((0, 1))
        by = np.zeros((len(dates), len(METHODS)))
        np.add.at(by, ids, correct.mean(1))
        boot = (weight @ by) / (weight @ ct)[:, None]
        low = np.quantile(
            np.column_stack(
                (
                    boot[:, 0] - 0.5,
                    boot[:, 0] - boot[:, 2],
                    boot[:, 0] - boot[:, 3:].max(1),
                )
            ),
            0.05 / 60,
            axis=0,
        )
        if target in ("stay", "enter"):
            passed = passed and bool(
                ave[0] >= 0.55
                and ave[0] - ave[2] >= 0.03
                and ave[0] - ave[3:].max() >= 0.02
                and np.all(low > 0)
            )
        scores = dict(zip(METHODS, ave.tolist()))
        hard = {}
        for key in ("outer", "net", "means", "square", "ohlc"):
            # Condition on the teacher disagreeing with a simple price rule, before seeing test truth.
            sel = val["teacher"] * val[key] < 0
            hard[key] = dict(
                n=int(sel.sum()),
                score=float(correct[:, :, 0][sel].mean()) if sel.any() else None,
            )
        out[target] = dict(
            conflicts=hard,
            scores=scores,
            negative_truth=float((np.prod(truth, 1) < 0).mean()),
            truth_ties=float((truth == 0).mean()),
            triple=dict(zip(METHODS, (correct == 1).all(1).mean(0).tolist())),
            lower_vs_random_shift_best=low.tolist(),
        )
    agree = out["repeat"]["scores"]["teacher"]
    cap = (
        out["teacher"]["scores"]["rank4"] >= 0.7
        and np.mean(
            [
                out[name]["scores"]["rank4"] - out[name]["scores"]["shift"]
                for name in ("stay", "enter")
            ]
        )
        >= 0.02
    )
    return dict(
        groups=count,
        products=prod,
        blocks=len(ct),
        effective=eff,
        eligible=bool(eligible),
        signal=bool(passed and eligible and agree >= 0.75 and bad >= 0.1),
        capacity=bool(cap),
        negative=int(neg.sum()),
        results=out,
    )


def null_market():
    rng = np.random.default_rng(20190)
    parts = defaultdict(list)
    for _ in range(32):
        steps = rng.integers(-3, 4, size=(192, 512))
        c = 20000 + np.cumsum(steps, axis=1)
        o = c - steps
        x = np.stack(
            (
                o,
                np.maximum(c, o) + rng.integers(0, 3, c.shape),
                np.minimum(c, o) - rng.integers(0, 3, c.shape),
                c,
            ),
            axis=-1,
        )
        for k, u in observations(x).items():
            parts[k].append(score(u))
    by = {k: np.concatenate(v) for k, v in parts.items()}
    return {
        key: {
            m: float((0.5 + 0.5 * by[key] * by[m]).mean()) for m in ("teacher", *SIMPLE)
        }
        for key in NAMES
    }


def run(market, pack, out):
    release = verify()
    tape, rows = load(market, pack)
    out.mkdir(exist_ok=False, parents=True)
    report = dict(
        release=release,
        panels={},
        sources={},
        real_weights=False,
        annotation_status="unrated",
    )
    basis = None
    for j, phase in enumerate(("write", "read", "transfer")):
        groups = assign(rows[phase], 20121 + j)
        if phase == "write":
            groups, blind = split(groups)
            save(out / "review-source.json", blind)
            report["blind"] = digest(blind)
        save(out / f"{phase}.json", groups)
        basis, frac, blocks, active, signals = features(tape, groups, basis)
        save(out / f"{phase}-sign.json", {k: v.tolist() for k, v in signals.items()})
        report["sources"][phase] = dict(
            windows=len(rows[phase]),
            used=len(groups) * 6,
            groups=digest(groups),
            signs=sha(out / f"{phase}-sign.json"),
        )
        if phase == "write":
            report["top_four_fraction"] = frac
        report["panels"][phase] = check_panel(
            groups,
            blocks,
            signals,
            np.ones(len(blocks), bool),
            [0, 500, 100][j],
            [0, 12, 5][j],
            20100 + j,
        )
        if phase == "read":
            report["panels"]["quiet"] = check_panel(
                groups, blocks, signals, active, 100, 8, 20103
            )
    report["independent_walks"] = null_market()
    test = report["panels"]
    report["signal"] = all(test[k]["signal"] for k in ("read", "transfer", "quiet"))
    report["capacity"] = all(test[k]["capacity"] for k in ("read", "transfer"))
    report["mechanism_trial"] = report["signal"] and report["capacity"]
    save(out / "screen.json", report)
    print({k: (v["groups"], v["signal"], v["capacity"]) for k, v in test.items()})


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
