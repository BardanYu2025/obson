"""Anonymous visual inspection packet and sealed response aggregation."""

from collections import Counter
from .identity import CFG, ROOT, read, release as verify, sha
import json
import sys
import numpy as np
from pathlib import Path


def ensure(ok, msg):
    if not ok:
        raise ValueError(msg)


def save(p, data):
    with p.open("x") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False)


def screen(tape, src, query, deck, out):
    def trace(entry):
        start = entry[2]
        close = tape[start : start + 512, 4]
        lo, hi = close.min(), close.max()
        return (
            np.rint((close - lo) * 1000 / (hi - lo)).astype(int).tolist()
            if hi != lo
            else [500] * 512
        )

    sheets = [
        [trace(query[row["q"]]), trace(src[row["l"]]), trace(src[row["r"]])]
        for row in deck
    ]
    tpl = (ROOT / "src/sheets.html").read_text()
    ensure(tpl.count("@@ROWS@@") == 1, "sheet")
    (out / "blind.html").write_text(
        tpl.replace("@@ROWS@@", json.dumps(sheets, separators=(",", ":")))
    )


def seal(folder, response):
    stamp = verify()
    answers = read(response)
    ensure(
        isinstance(answers, list)
        and all(
            isinstance(x, list)
            and len(x) == 3
            and x[0] in ("L", "R", "T", "?")
            and x[1] in ("L", "R", "B", "N", "?")
            and isinstance(x[2], str)
            and len(x[2]) >= 3
            for x in answers
        ),
        "answers",
    )
    key = read(folder / "key.json")
    ensure(
        len(answers) == len(key["deck"])
        and stamp == key["release"]
        and sha(folder / "blind.html") == key["blind"]
        and sha(folder / "ranks.json") == key["ranks"],
        "response identity",
    )
    save(
        folder / "seal.json",
        dict(
            release=stamp,
            answers=sha(response),
            hidden=key["blind"],
            key=sha(folder / "key.json"),
            ranks=sha(folder / "ranks.json"),
        ),
    )


def count(deck, a):
    def oriented(x, swap):
        if x not in ("L", "R"):
            return x
        return "X" if (x == "R") == swap else "Y"

    out = {}
    for task in groups():
        group = [
            i for i, d in enumerate(deck) if d["repeat"] == -1 and d["task"] == task
        ]
        repeat = [
            i for i, d in enumerate(deck) if d["repeat"] >= 0 and d["task"] == task
        ]
        v = [oriented(a[i][0], deck[i]["swap"]) for i in group]
        u = [oriented(a[i][1], deck[i]["swap"]) for i in group]
        out[task] = dict(
            n=len(group),
            choice=dict(Counter(v)),
            use=dict(Counter(u)),
            usable_x=u.count("X") + u.count("B"),
            usable_y=u.count("Y") + u.count("B"),
            same_candidate=sum(deck[i]["l"] == deck[i]["r"] for i in group),
            repeat=len(repeat),
            repeat_order=sum(
                a[i][0] != "?"
                and oriented(a[i][0], deck[i]["swap"])
                == oriented(a[deck[i]["repeat"]][0], deck[deck[i]["repeat"]]["swap"])
                for i in repeat
            ),
            repeat_use=sum(
                a[i][1] != "?"
                and oriented(a[i][1], deck[i]["swap"])
                == oriented(a[deck[i]["repeat"]][1], deck[deck[i]["repeat"]]["swap"])
                for i in repeat
            ),
        )
    return out


def join(folder, response):
    stamp = verify()
    sealinfo = read(folder / "seal.json")
    for k, f in [
        ("key", folder / "key.json"),
        ("ranks", folder / "ranks.json"),
        ("hidden", folder / "blind.html"),
        ("answers", response),
    ]:
        ensure(sha(f) == sealinfo[k], k)
    ensure(stamp == sealinfo["release"], "seal")
    key = read(folder / "key.json")
    a = read(response)
    summary = count(key["deck"], a)
    annotated = [
        dict(
            number=i + 1,
            task=d["task"],
            block=d["block"],
            repeat=d["repeat"] + 1,
            preferred=ans[0],
            usable=ans[1],
            x="R" if d["swap"] else "L",
            note=ans[2],
        )
        for i, (d, ans) in enumerate(zip(key["deck"], a, strict=True))
    ]
    save(
        folder / "judgment.json", dict(release=stamp, counts=summary, article=annotated)
    )


def groups():
    return {
        arm + " vs " + ref: (arm, ref)
        for arm in CFG["arms"]
        for ref in (arm + "-init", "price")
    }


def sample(idx, top, complex_mask, previous):
    # Draw only disagreements. Each contrast alternates complex and general blocks.
    rng = np.random.default_rng(CFG["blind"])
    deck = []
    used = set(previous["prior_q"])
    prior = np.isin(idx.history, previous["prior_l"])
    for j, b in enumerate(np.unique(idx.blocks)):
        for pos, (tag, (name, ref)) in enumerate(groups().items()):
            x, y = top[name], top[ref]
            complex_only = (pos + j // 2) % 2 == 0
            eligible = (idx.blocks == b) & (x != y) & ~prior[x] & ~prior[y]
            if complex_only:
                eligible &= complex_mask
            pool = [int(i) for i in np.flatnonzero(eligible) if i not in used]
            if not pool:
                continue
            q = int(rng.choice(pool))
            used.add(q)
            flip = bool(rng.integers(2))
            deck.append(
                dict(
                    task=tag,
                    block=int(b),
                    complex_only=complex_only,
                    complex=bool(complex_mask[q]),
                    q=q,
                    l=int(y[q] if flip else x[q]),
                    r=int(x[q] if flip else y[q]),
                    swap=flip,
                    repeat=-1,
                )
            )
    rng.shuffle(deck)
    n = len(deck)
    extra = []
    for tag in groups():
        pool = [i for i, a in enumerate(deck[: n // 2]) if a["task"] == tag]
        for i in rng.choice(pool, min(3, len(pool)), replace=False):
            a = deck[i]
            extra.append(dict(a, l=a["r"], r=a["l"], swap=not a["swap"], repeat=int(i)))
    rng.shuffle(extra)
    return deck + extra


def packet(path, tape, idx, ranks, calm, previous):
    deck = sample(idx, {k: v["top"][:, 0] for k, v in ranks.items()}, calm, previous)
    labels = [
        (p, c, int(o))
        for p, c, o in zip(idx.products, idx.contracts, idx.offsets, strict=True)
    ]
    screen(tape, labels[: idx.m], labels[idx.m :], deck, path)
    from .identity import save as write

    write(
        path / "key.json",
        dict(
            release=verify(),
            deck=deck,
            blind=sha(path / "blind.html"),
            ranks=sha(path / "ranks.json"),
        ),
    )
    return len(deck)


if __name__ == "__main__":
    {"seal": seal, "join": join}[sys.argv[1]](*map(Path, sys.argv[2:]))
