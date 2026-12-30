"""Nested, price-only history search next to archived eight-way neural rankings."""

import base64
import gzip
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from archive import C, load, load_scores, index
from base import ROOT, verify, read, sha, save, norm, quiet, digest, ensure

SEEDS = ("873-A", "874-A")
LEVELS = ("price8", "peer", "bank")
WIDTHS = (8, 32, 128)
SERIES = (*SEEDS, *(s + " init" for s in SEEDS), *LEVELS)
GROUPS = ("873-A", "874-A", "breadth", "complex")
N = 512


def raw(tape, starts):
    return tape[starts[:, None] + np.arange(N), 1:]


def describe(x):
    ensure(x.shape[1:] == (512, 4) and np.all(x > 0), "quotes")
    rel = np.log(x / 1e4) * 1e4
    rel -= rel[:, :1, :1].copy()
    width = rel[:, :, 1] - rel[:, :, 2]
    width[:, 1:] += abs(rel[:, 1:, 0] - rel[:, :-1, 3])
    scale = width.mean(1)
    y = (rel / np.where(scale > 0, scale, 1)[:, None, None].astype("f4")).astype("f4")
    y = norm(y.reshape(len(x), -1).astype("f8"))
    parts = []
    for w in WIDTHS:
        d = np.sign(x[:, w - 1 :: w, 3] - x[:, ::w, 0])
        parts.append((d - d.mean(1, keepdims=True)) / np.sqrt(2 * d.shape[1]))
    return y, parts, quiet(x)


def catalog(tape, allrows):
    start = np.array([r[2] for r in allrows])
    v = np.empty((len(start), 2048), dtype="f8")
    s = [np.empty((len(start), 512 // w)) for w in WIDTHS]
    still = np.empty(len(start), bool)
    for sel in np.array_split(np.arange(len(start)), 90):
        a, b, c = describe(raw(tape, start[sel]))
        v[sel] = a
        for dst, z in zip(s, b, strict=True):
            dst[sel] = z
        still[sel] = c
    return v, s, still


def nested(sim, ids, lib, products, allowed):
    col = np.arange(len(sim))
    peer = lib[ids[:, 0]]
    ensure(
        allowed[ids].all()
        and np.all(lib[ids] == peer[:, None])
        and np.all(peer != products),
        "eight-way nesting",
    )
    mask = allowed[None, :] & (lib[None, :] != products[:, None])
    same = mask & (lib[None, :] == peer[:, None])
    top = np.where(mask, sim, -np.inf).argmax(1)
    same_top = np.where(same, sim, -np.inf).argmax(1)
    ensure(mask[col, top].all() and same[col, same_top].all(), "eligible")
    small = sim[col[:, None], ids]
    ties = [
        (abs(sim - sim[col, j, None]) <= 1e-12) & m
        for j, m in [(same_top, same), (top, mask)]
    ]
    return (
        same_top,
        top,
        same.sum(1),
        mask.sum(1),
        small,
        ties[0].sum(1),
        ties[1].sum(1),
    )


def search(v, ids, scores, lib, query, allowed):
    m = len(lib)
    q = np.arange(len(ids)) + m
    winners = {k: ids[np.arange(len(ids)), scores[k].argmax(1)] for k in SERIES[:4]}
    winners["price8"] = ids[np.arange(len(ids)), scores["OHLC"].argmax(1)]
    out = []
    for sel in np.array_split(np.arange(len(ids)), max(1, (len(ids) + 127) // 128)):
        sim = v[q[sel]] @ v[:m].T
        out.append(nested(sim, ids[sel], lib, query[sel], allowed))
    peer, top, pn, tn, small, ntp, ntb = [
        np.concatenate([z[k] for z in out]) for k in range(7)
    ]
    err = abs(scores["OHLC"] - small).max()
    ensure(
        err < 1e-9 and np.array_equal(scores["OHLC"].argmax(1), small.argmax(1)),
        "price recomputation",
    )
    winners.update(peer=peer, bank=top)
    raw_sim = {k: np.einsum("ij,ij->i", v[q], v[j]) for k, j in winners.items()}
    ensure(
        (raw_sim["price8"] <= raw_sim["peer"] + 1e-12).all()
        and (raw_sim["peer"] <= raw_sim["bank"] + 1e-12).all(),
        "monotone",
    )
    return (
        winners,
        raw_sim,
        np.stack([pn, tn], 1),
        float(err),
        [int((x > 1).sum()) for x in [ntp, ntb]],
    )


def metric(s, starts, winners):
    return {
        k: np.stack([np.einsum("ij,ij->i", v[starts], v[j]) for v in s], axis=1)
        for k, j in winners.items()
    }


def summarize(idx, groups, query, contracts, values, winners, sim, counts):
    blocks, g = np.unique(groups[idx], return_inverse=True)
    b = np.bincount(g)
    r = np.random.default_rng(20705).multinomial(
        len(b), np.full(len(b), 1 / len(b)), 12000
    )
    mult = r / (r @ b)[:, None]

    def balanced(z, x):
        rev = np.unique(z[idx], return_inverse=True)[1]
        return float(np.mean(np.bincount(rev, weights=x) / np.bincount(rev)))

    def diff(k, h):
        x = values[k][idx] - values[h][idx]
        y = x.mean(1)
        block = np.bincount(g, weights=y)
        tail = 0.025 / 8
        lwr, upr = np.quantile(mult @ block, [tail, 1 - tail])
        return dict(
            mean=float(y.mean()),
            per_scale=x.mean(0).tolist(),
            interval=[float(lwr), float(upr)],
            omit_min=float(((block.sum() - block) / (len(y) - b)).min()),
            time=float((block / b).mean()),
            product=balanced(query, y),
            contract=balanced(contracts, y),
            switch=int(np.sum(winners[k][idx] != winners[h][idx])),
        )

    return dict(
        n=len(idx),
        products=len(set(query[idx])),
        contracts=len(set(contracts[idx])),
        blocks=len(blocks),
        effective=float(len(idx) ** 2 / (b @ b)),
        counts=np.quantile(counts[idx], [0, 0.5, 1], axis=0).tolist(),
        methods={
            k: dict(
                order=float(values[k][idx].mean()),
                scale=values[k][idx].mean(0).tolist(),
                price=float(sim[k][idx].mean()),
            )
            for k in SERIES
        },
        contrasts={
            k: diff(k, h)
            for k, h in [
                ("peer", "price8"),
                ("bank", "price8"),
                *((a, a + " init") for a in SEEDS),
            ]
        },
    )


def sample(blocks, calm, winners):
    """No winner scores, market observations, IDs or arm names in render payload."""
    rng = np.random.default_rng(20701)
    picked = []
    used = set()
    for g in np.unique(blocks):
        for task in GROUPS:
            if task in SEEDS:
                x, y = winners[task], winners[task + " init"]
                cond = x != y
            else:
                x, y = winners["bank"], winners["price8"]
                cond = calm if task == "complex" else np.ones(len(calm), dtype=bool)
            pool = np.flatnonzero((g == blocks) & cond)
            choices = [i for i in pool if int(i) not in used]
            if not choices:
                continue
            i = int(rng.choice(choices))
            used.add(i)
            swap = bool(rng.integers(2))
            picked.append(
                dict(
                    task=task,
                    block=int(g),
                    q=i,
                    l=int(y[i] if swap else x[i]),
                    r=int(x[i] if swap else y[i]),
                    swap=swap,
                    repeat=-1,
                )
            )
    rng.shuffle(picked)
    base_count = len(picked)
    for task in GROUPS:
        pool = [
            i
            for i, d in enumerate(picked[:base_count])
            if d["task"] == task and i < base_count // 2
        ]
        ensure(len(pool) >= 3, "too few for repeat")
        for i in rng.choice(pool, 3, replace=False):
            a = picked[i]
            picked.append(
                dict(a, l=a["r"], r=a["l"], swap=not a["swap"], repeat=int(i))
            )
    tail = picked[base_count:]
    rng.shuffle(tail)
    picked[base_count:] = tail
    return picked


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


def label(state):
    return str(np.datetime64(int(state), "m")).replace("T", " ")


def chart(tape, row):
    p, c, j = row
    a = tape[j : j + 512]
    anchor = int(a[0, 1])
    numbers = a[:, 1:] - anchor
    dtype = "<i4" if abs(numbers).max() < 2**31 else "<f8"
    z = gzip.compress(numbers.astype(dtype).tobytes(), compresslevel=2, mtime=0)
    return [
        p,
        c,
        label(a[0, 0]),
        label(a[-1, 0]),
        anchor,
        dtype,
        base64.b64encode(z).decode("ascii"),
    ]


def view(tape, rows, query, ix, winners, counts, sim, scores, calm, deck, out):
    used = sorted(set(int(x) for arr in winners.values() for x in arr))
    gallery = [chart(tape, rows[i]) for i in used]
    address = {i: j for j, i in enumerate(used)}
    charts = []
    for j, item in enumerate(query):
        choices = [address[int(winners[k][j])] for k in SERIES]
        charts.append(
            [
                int(ix[j]),
                int(calm[j]),
                counts[j].tolist(),
                choices,
                [round(float(sim[k][j]), 7) for k in SERIES],
                [round(float(scores[k][j].max()), 7) for k in SERIES[:4]],
                chart(tape, item),
            ]
        )
    blind = [
        [
            int(d["q"]),
            SERIES.index(d["task"]) if d["task"] in SEEDS else 6,
            SERIES.index(d["task"]) + 2 if d["task"] in SEEDS else 4,
            int(d["swap"]),
        ]
        for d in deck
    ]
    tpl = (ROOT / "src/view.html").read_text()
    ensure(tpl.count("@@DECK@@") == 1, "viewer")
    (out / "research.html").write_text(
        tpl.replace(
            "@@DECK@@",
            json.dumps(
                [charts, gallery, blind], separators=(",", ":"), ensure_ascii=True
            ),
        )
    )


def make(folder, prior, archive, reserved, out):
    stamp = verify()
    ensure(np.__version__ == "2.3.3", "numpy")
    tape, r = load(folder)
    ids, b, s = load_scores(prior, archive)
    index(r, tape, ids, b)
    ensure(
        sha(reserved) == read(C / "scores.json")["human_reserved_sha"], "reservation"
    )
    omitted = {item[2] for group in read(reserved) for pair in group for item in pair}
    exposed = np.asarray(read(C / "exposed.json"))
    blocked = np.unique(ids[exposed])
    allowed = np.array([row[2] not in omitted for row in r["write"]])
    allowed[blocked] = False
    ok = allowed[ids].all(1)
    ok[exposed] = False
    ensure(len(omitted) == 360 and not np.isin(ids[ok], blocked).any(), "exposed")
    ix = np.flatnonzero(ok)
    ids = ids[ix]
    b = b[ix]
    scores = {k: v[ix] for k, v in s.items()}
    lib = r["write"]
    query = [r["dev"][i] for i in ix]
    product = np.array([x[0] for x in lib])
    qp = np.array([x[0] for x in query])
    qc = np.array([x[1] for x in query])
    ensure(
        max(tape[j + 511, 0] for p, c, j in lib) < min(tape[j, 0] for p, c, j in query),
        "chronology",
    )
    v, order, still = catalog(tape, lib + query)
    print("Verified archived queries, reserved panels and timestamps", flush=True)
    winners, sim, counts, err, ties = search(v, ids, scores, product, qp, allowed)
    starts = np.arange(len(query)) + len(lib)
    calm = still[starts]
    measured = metric(order, starts, winners)
    panels = {
        name: summarize(indices, b, qp, qc, measured, winners, sim, counts)
        for name, indices in [
            ("all", np.arange(len(query))),
            ("complex", np.flatnonzero(calm)),
        ]
    }
    deck = sample(b, calm, winners)
    out.mkdir(parents=True, exist_ok=False)
    screen(tape, lib, query, deck, out)
    key = dict(
        release=stamp,
        deck=deck,
        query_digest=digest(ix.tolist()),
        blind=sha(out / "blind.html"),
    )
    save(out / "key.json", key)
    stats = dict(
        release=stamp,
        query_digest=key["query_digest"],
        gallery=int(allowed.sum()),
        excluded=14110 - len(ix),
        archived_error=err,
        ties=ties,
        panels=panels,
    )
    save(out / "price.json", stats)
    view(tape, lib, query, ix, winners, counts, sim, scores, calm, deck, out)
    print(
        "Packets created. Keep key, price and research page closed until answers sealed.",
        flush=True,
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
        and sha(folder / "blind.html") == key["blind"],
        "response identity",
    )
    save(
        folder / "seal.json",
        dict(
            release=stamp,
            answers=sha(response),
            hidden=key["blind"],
            key=sha(folder / "key.json"),
            price=sha(folder / "price.json"),
        ),
    )


def count(deck, a):
    def oriented(x, swap):
        if x not in ("L", "R"):
            return x
        return "X" if (x == "R") == swap else "Y"

    out = {}
    for task in GROUPS:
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
                oriented(a[i][0], deck[i]["swap"])
                == oriented(a[deck[i]["repeat"]][0], deck[deck[i]["repeat"]]["swap"])
                for i in repeat
            ),
            repeat_use=sum(
                oriented(a[i][1], deck[i]["swap"])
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
        ("price", folder / "price.json"),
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


if __name__ == "__main__":
    {"prepare": make, "lock": seal, "join": join}[sys.argv[1]](*map(Path, sys.argv[2:]))
