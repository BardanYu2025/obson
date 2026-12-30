"""Local anonymous readers. Neither answers nor security-sensitive keys are sent anywhere."""

import sys
from itertools import combinations
from pathlib import Path

import numpy as np

from study import (
    BLOCK,
    ROOT,
    SIMPLE,
    digest,
    ensure,
    observations,
    read,
    save,
    score,
    sha,
    verify,
)

PAIRS = list(combinations(range(3), 2))
ROLES = "ABC"


def deck(rows, role):
    rng = np.random.default_rng(20171 + ROLES.index(role))
    tasks = [(g, e) for g in range(60) for e in range(3)]
    rng.shuffle(tasks)
    repeat = set(int(i) for i in rng.choice(144, 18, replace=False))
    public = []
    key = []
    delayed = []
    for i, (g, e) in enumerate(tasks):
        left, r = PAIRS[e]
        a, b = [2 * left, 2 * left + 1], [2 * r, 2 * r + 1]
        if rng.integers(2):
            a, b = b, a
        sign = 1
        for pair in (a, b):
            if rng.integers(2):
                sign *= -1
                pair.reverse()
        key.append([g, e, sign, a + b, False])
        if i in repeat:
            delayed.append([g, e, -sign, a + b[::-1], True])
    # Place retests 36+ items after the original, at unpredictable positions.
    rng.shuffle(delayed)
    for item in delayed:
        j = next(i for i, q in enumerate(key) if q[:2] == item[:2])
        key.insert(int(rng.integers(j + 36, len(key) + 1)), item)
    for g, _, _, slots, _ in key:
        public.append([rows[g][i] for i in slots])
    return public, key


def make(market, pack):
    release = verify()
    screen = read(pack / "screen.json")
    groups = read(pack / "review-source.json")
    ensure(
        screen["release"] == release
        and digest(groups) == screen["blind"]
        and len(groups) == 60,
        "source",
    )
    ensure(
        sha(market / "bars.i8")
        == read(ROOT / "configs/tape.json")["files"]["bars.i8"]["sha256"],
        "market",
    )
    tape = np.memmap(market / "bars.i8", mode="r", dtype="<i8").reshape(-1, 5)
    idx = np.array([a[2] for g in groups for pair in g for a in pair])
    raw = tape[idx[:, None] + np.arange(512), 1:]
    charts = raw - raw.min((1, 2), keepdims=True)
    charts = (
        np.rint(10000.0 * charts / np.maximum(1, charts.max((1, 2), keepdims=True)))
        .astype("i4")
        .reshape(60, 6, 512, 4)
    )
    controls = {}
    for x in np.split(raw, 3):
        for k, v in observations(x).items():
            if k in ("teacher", *SIMPLE):
                controls.setdefault(k, []).extend(score(v).astype(int).tolist())
    template = (ROOT / "src/desk.html").read_text()
    private = dict(
        release=release,
        controls=controls,
        dates=[g[0][0][4] // BLOCK for g in groups],
        keys={},
    )
    import json

    for role in ROLES:
        public, key = deck(charts.tolist(), role)
        payload = dict(role=role, id=digest([role, public]), rows=public)
        fn = pack / f"reader-{role}.html"
        with fn.open("x") as f:
            f.write(
                template.replace("@@DATA@@", json.dumps(payload, separators=(",", ":")))
            )
        private["keys"][role] = dict(items=key, id=payload["id"], html=sha(fn))
    save(pack / "key.json", private)
    print(
        "Created three local blind decks. 180 distinct items and 18 retests per rater."
    )


def decode(record, role, key):
    ensure(record["id"] == key["id"] and record["role"] == role, "wrong form")
    answers = record["answers"]
    ensure(len(answers) == len(key["items"]) == 198, "unfinished")
    y = np.zeros((60, 3), int)
    seen = np.zeros_like(y, bool)
    marks = np.full((60, 3, 6, 2), -1, int)
    reps = []
    for result, (g, e, sign, order, dup) in zip(answers, key["items"]):
        ensure(
            result and result["pick"] in ("direct", "cross", "tie", "skip"),
            "unanswered",
        )
        z = sign * dict(direct=1, cross=-1, tie=0, skip=0)[result["pick"]]
        if z:
            m = np.asarray(result["marks"])
            ensure(
                m.shape == (4, 2)
                and m.dtype.kind in "iu"
                and (
                    (m[:, 0] >= 0)
                    & (m[:, 0] < 256)
                    & (m[:, 1] >= 256)
                    & (m[:, 1] < 512)
                ).all(),
                "missing evidence",
            )
        if dup:
            ensure(seen[g, e], "retest order")
            if z and y[g, e]:
                reps.append(int(z == y[g, e]))
        else:
            ensure(not seen[g, e], "duplicate")
            seen[g, e] = True
            y[g, e] = z
            if z:
                marks[g, e, order] = m
    ensure(seen.all(), "incomplete")
    return (
        y,
        marks,
        dict(
            definite=int((y != 0).sum()),
            retests=len(reps),
            agreement=sum(reps) / max(1, len(reps)),
            ties=sum(a["pick"] == "tie" for a in answers),
            insufficient=sum(a["pick"] == "skip" for a in answers),
        ),
    )


def assess(y, marks, trials, controls, blocks):
    pairs = []
    for i, j in PAIRS:
        both = (y[i] != 0) & (y[j] != 0)
        equal = both & (y[i] == y[j])
        denom = max(1, int(both.sum()))
        rate = float(equal.sum() / denom)
        a = (y[i][both] > 0).sum() / denom
        b = (y[j][both] > 0).sum() / denom
        expected = a * b + (1 - a) * (1 - b)
        diff = np.abs(marks[i] - marks[j])
        supported = (
            (diff <= 24).all(-1)
            & (marks[i, :, :, :, 0] >= 0)
            & (marks[j, :, :, :, 0] >= 0)
        )
        evidence = float(((supported.sum(-1) >= 3) & equal).sum() / max(1, equal.sum()))
        pairs.append(
            dict(
                n=int(both.sum()),
                agreement=rate,
                kappa=float((rate - expected) / max(1e-12, 1 - expected)),
                evidence=evidence,
            )
        )
    consensus = ((y == 1).sum(0) >= 2).astype(int) - ((y == -1).sum(0) >= 2).astype(int)
    tri = int((np.prod(consensus, 1) < 0).sum())
    dates = np.unique(blocks)
    n = int((consensus != 0).sum())

    def counts(v):
        return np.array([np.sum(v[blocks == d]) for d in dates])

    by = counts(consensus != 0)
    rng = np.random.default_rng(20177)
    w = rng.multinomial(len(dates), np.full(len(dates), 1 / len(dates)), size=10000)
    alg = ["teacher", *SIMPLE]
    sums = np.stack(
        [
            counts(0.5 * (np.abs(consensus) + consensus * np.asarray(controls[k])))
            for k in alg
        ],
        1,
    )
    v = (w @ sums) / np.maximum(1, w @ by)[:, None]
    low = float(np.quantile(v[:, 0] - v[:, 1:].max(1), 0.025))
    reliable = all(
        m["definite"] >= 90 and m["retests"] >= 10 and m["agreement"] >= 0.8
        for m in trials
    ) and all(
        m["n"] >= 80
        and m["agreement"] >= 0.7
        and m["kappa"] >= 0.4
        and m["evidence"] >= 0.5
        for m in pairs
    )
    eligible = n >= 100 and int((by > 0).sum()) >= 20 and tri >= 6
    return dict(
        raters=trials,
        pairs=pairs,
        consensus=n,
        negative=tri,
        blocks=int((by > 0).sum()),
        score=dict(zip(alg, (sums.sum(0) / max(1, n)).tolist())),
        lower_vs_best=low,
        repeatable=reliable,
        eligible=eligible,
        teacher_supported=reliable and eligible and low > 0,
    )


def judge(pack, out, files):
    private = read(pack / "key.json")
    ensure(verify() == private["release"] and len(files) == 3, "forms")
    answers = [
        decode(read(f), role, private["keys"][role]) for role, f in zip(ROLES, files)
    ]
    y, m, r = zip(*answers)
    result = assess(
        np.stack(y),
        np.stack(m),
        list(r),
        private["controls"],
        np.array(private["dates"]),
    )
    result["source"] = sha(pack / "key.json")
    result["forms"] = [sha(f) for f in files]
    save(out, result)


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "make":
        make(*map(Path, args))
    elif cmd == "judge":
        judge(Path(args[0]), Path(args[1]), list(map(Path, args[2:])))
    else:
        raise SystemExit("make MARKET PACK | judge PACK RESULT A.json B.json C.json")
