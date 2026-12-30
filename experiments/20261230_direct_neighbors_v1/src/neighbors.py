"""Replay sealed rankings only. All new observation diagnostics are training-period price arithmetic."""

import json
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
from base import ROOT, verify, ensure, digest, read, sha, norm, quiet, save

C = ROOT / "configs"
BLOCK = 28 * 1440
WIDTHS = (8, 32, 128)


def minute(s):
    return int(np.datetime64(s, "m").astype(int))


def load(folder):
    for name, stamp in read(C / "tape.json")["files"].items():
        ensure(sha(folder / name) == stamp["sha256"], name)
    t = np.memmap(folder / "bars.i8", mode="r", dtype="<i8").reshape(-1, 5)
    rows = {k: [] for k in ("write", "read", "transfer", "dev")}
    reserved = set(read(C / "protocol.json")["reserved"])
    cut, limit, dev, end = [
        minute(s) for s in ("2021-01-01", "2022-10-01", "2023-01-01", "2025-01-01")
    ]
    for product, contract, period, split, start, n in read(folder / "runs.json"):
        if period != 1 or split == "calibration":
            continue
        for j in range(start, start + n - 511, 512):
            first, last = t[j, 0], t[j + 511, 0]
            if split == "development":
                ensure(dev <= first < last < end, "development")
                name = "dev"
            else:
                ensure(split == "train" and first < last < limit, "market split")
                if product in reserved:
                    name = "transfer"
                elif last < cut:
                    name = "write"
                elif first >= cut:
                    name = "read"
                else:
                    continue
            rows[name].append((product, contract, j))
    spec = read(C / "windows.json")
    for key, v in rows.items():
        ensure(len(v) == spec[key]["n"] and digest(v) == spec[key]["addresses"], key)
    ensure(
        np.diff(sorted(a[2] for v in rows.values() for a in v)).min() >= 512, "overlap"
    )
    return t, rows


def load_scores(path, archive):
    s = read(C / "scores.json")
    ensure(
        sha(archive) == s["archive"]["sha256"]
        and sha(path / "score-seal.json") == s["seal"],
        "archive",
    )

    def read_arrays(f, h, names):
        ensure(sha(f) == h["sha256"], "sealed scores")
        with np.load(f, allow_pickle=False) as z:
            return [z[k] for k in names]

    ids, groups, price, centered, linear = read_arrays(
        path / "controls.npz",
        s["controls"],
        ["ids", "group", "price", "centered", "linear"],
    )
    scores = {}
    for arm, entry in s["scores"].items():
        row, trained, initial = read_arrays(
            path / arm / "all-scores.npz", entry, ["row", "sim_trained", "sim_initial"]
        )
        ensure(np.array_equal(row, np.arange(len(ids))), "query order")
        scores[arm] = trained
        scores[arm + " init"] = initial
    scores.update(OHLC=price, centered=centered, multiscale=linear)
    for x in scores.values():
        ensure(x.shape == ids.shape and np.isfinite(x).all(), "nonfinite")
    return ids, groups, scores


def index(rows, tape, ids, groups):
    lib, query = rows["write"], rows["dev"]
    source = np.array([r[2] for r in lib], dtype="<i8")[ids]
    q = np.asarray([r[2] for r in query], dtype="<i8")
    cat = read(C / "gallery.json")
    import hashlib

    for a, k in ((q, "query_offsets"), (source, "candidate_offsets")):
        ensure(hashlib.sha256(a.tobytes()).hexdigest() == cat[k], k)
    ensure((tape[source + 511, 0] < tape[q, 0][:, None]).all(), "time")
    p = np.array([r[0] for r in lib])[ids]
    ensure(
        (p == p[:, :1]).all() and (p != np.array([r[0] for r in query])[:, None]).all(),
        "products",
    )
    labels = np.unique(tape[q + 511, 0] // BLOCK, return_inverse=True)[1]
    ensure(np.array_equal(labels, groups), "block")
    return q


def winners(s):
    peak = s.max(1)
    second = np.partition(s, -2, axis=1)[:, -2]
    return np.where(peak - second > 1e-12, s.argmax(1), -1)


def old_ranks(scores, g, calm):
    table = {}
    w = {k: winners(v) for k, v in scores.items()}
    for key, mask in [("all", np.ones(len(g), bool)), ("quiet", calm)]:
        out = {}
        for arm in ("873-A", "874-A", "873-B"):
            p = w[arm]
            vs = {}
            for name, z in w.items():
                both = mask & (p >= 0) & (z >= 0)
                eq = (p == z) & both
                blocks = np.bincount(g[both])
                ensure(blocks.sum() > 0, "no comparable ranks")
                fr = (
                    np.bincount(g[eq], minlength=len(blocks))[blocks > 0]
                    / blocks[blocks > 0]
                )
                vs[name] = dict(
                    compared=int(both.sum()),
                    same=int(eq.sum()),
                    fraction=float(eq.sum() / both.sum()),
                    min_block=float(fr.min()),
                    max_block=float(fr.max()),
                )
            out[arm] = dict(comparisons=vs, tied=int(((p < 0) & mask).sum()))
        table[key] = dict(n=int(mask.sum()), arms=out)
    return table


def gallery(rows, tape, q, ids, g, scores, calm, out, masks):
    present = np.array([r[2] not in masks for r in rows["write"]])[ids].all(1)
    rng = np.random.default_rng(20501)
    w = winners(scores["873-A"])
    i = winners(scores["873-A init"])
    deck = []

    def stamp(n):
        return str(np.datetime64(int(n), "m")).replace("T", " ")

    def chart(r):
        _, c, j = r
        a = tape[j : j + 512]
        return [c, stamp(a[0, 0]), stamp(a[-1, 0]), a[:, 1:].tolist()]

    for key, mask in [
        ("all", np.ones(len(q), bool)),
        ("quiet", calm),
        ("changed", (w >= 0) & (i >= 0) & (w != i)),
    ]:
        for block in np.unique(g):
            choices = np.flatnonzero(mask & present & (g == block))
            if not len(choices):
                continue
            n = int(rng.choice(choices))
            charts = [chart(rows["dev"][n])] + [chart(rows["write"][k]) for k in ids[n]]
            deck.append(
                dict(
                    kind=key,
                    ix=n,
                    charts=charts,
                    scores={k: s[n].tolist() for k, s in scores.items()},
                )
            )
    text = (ROOT / "src/browse.html").read_text()
    ensure(text.count("@@DATA@@") == 1, "template")
    (out / "neighbors.html").write_text(
        text.replace(
            "@@DATA@@", json.dumps(deck, separators=(",", ":")).replace("<", "\\u003c")
        )
    )
    return [[r["kind"], r["ix"]] for r in deck]


def center(x):
    return norm(x - x.mean(1, keepdims=True))


def concord(x, y):
    cross = (center(x) * center(y)).sum(1)
    return np.sign(cross) * (abs(cross) > 1e-10)


def views(log, width):
    c = log[:, :, 3].reshape(len(log), -1, width)
    n = width // 4
    # No common price, no common return. Keep a central half-length separation.
    a, b = c[:, :, :n], c[:, :, -n:]
    da, db = a[:, :, -1] - a[:, :, 0], b[:, :, -1] - b[:, :, 0]
    da[abs(da) < 1e-10] = 0
    db[abs(db) < 1e-10] = 0
    return dict(
        level=concord(a.mean(2), b.mean(2)),
        move=concord(da, db),
        signs=concord(np.sign(da), np.sign(db)),
        activity=concord(abs(da), abs(db)),
        shifted=concord(da, np.roll(db, c.shape[1] // 2, axis=1)),
    )


def mirror_null(log, rng):
    # Reflect each entire bar about its previous close. Preserve magnitudes, ranges and gaps.
    before = np.concatenate([log[:, :1, 0], log[:, :-1, 3]], axis=1)
    sign = rng.integers(0, 2, before.shape, dtype=np.int8) * 2 - 1
    delta = (log[:, :, 3] - before) * sign
    base = log[:, :1, 0] + delta.cumsum(1) - delta
    reflected = (log - before[:, :, None]) * sign[:, :, None] + base[:, :, None]
    hi = reflected[:, :, 1].copy()
    lo = reflected[:, :, 2].copy()
    reflected[:, :, 1] = np.maximum(hi, lo)
    reflected[:, :, 2] = np.minimum(hi, lo)
    return reflected


def calm_log(x):
    return quiet(np.exp(x))


def panel(tape, rows, seed):
    rng = np.random.default_rng(seed)
    bag = defaultdict(list)
    offsets = np.array([r[2] for r in rows])
    for pos in range(0, len(rows), 256):
        y = tape[offsets[pos : pos + 256, None] + np.arange(512), 1:]
        x = np.log(y / 1e4)
        noise = mirror_null(x, rng)
        bag["calm"].append(quiet(y))
        bag["null_calm"].append(calm_log(noise))
        for w in WIDTHS:
            for prefix, a in (("", x), ("null_", noise)):
                for k, s in views(a, w).items():
                    bag[prefix + k + str(w)].append(s)
    return {k: np.concatenate(v) for k, v in bag.items()}, tape[
        offsets + 511, 0
    ] // BLOCK


def measure(a, dates, orientation, phase, seed):
    rng = np.random.default_rng(seed)
    days, idx = np.unique(dates, return_inverse=True)
    weights = rng.multinomial(len(days), np.ones(len(days)) / len(days), 20000)
    out = {}
    for quiet_only in (False, True):
        keep = a["calm"] if quiet_only else np.ones(len(idx), bool)
        fake = a["null_calm"] if quiet_only else np.ones(len(idx), bool)
        n, m = [np.bincount(idx, weights=k) for k in (keep, fake)]
        dn, dm = weights @ n, weights @ m
        ensure(dn.min() > 0 and dm.min() > 0, "empty group")
        eff = min(n.sum() ** 2 / (n @ n), m.sum() ** 2 / (m @ m))
        row = dict(
            n=int(n.sum()),
            n_null=int(m.sum()),
            blocks=len(days),
            effective=float(eff),
            scales={},
        )
        for w in WIDTHS:
            stats = {}
            means = {}
            for name in ("move", "signs", "shifted", "activity", "level"):
                for prefix, mask, z in [("", keep, dn), ("null_", fake, dm)]:
                    k = prefix + name
                    val = a[k + str(w)]
                    orient = (
                        orientation[str(w)]
                        if name in ("move", "signs", "shifted")
                        else 1
                    )
                    pts = 0.5 + 0.5 * orient * val
                    stats[k] = float(pts[mask].mean())
                    means[k] = (weights @ np.bincount(idx, weights=pts * mask)) / z
            ref = np.maximum.reduce(
                [means["null_move"], means["shifted"], np.full(len(dn), 0.5)]
            )
            lower = float(np.quantile(means["move"] - ref, 0.05 / 12))
            ok = (
                eff >= 16
                and stats["move"] >= 0.55
                and stats["move"] - max(stats["null_move"], stats["shifted"], 0.5)
                >= 0.03
                and lower > 0
                and stats["signs"] >= 0.52
            )
            row["scales"][w] = dict(
                scores=stats, lower=lower, passed=bool(ok) if phase != "write" else None
            )
        out["quiet" if quiet_only else "all"] = row
    return out


def run(folder, prior, archive, reserved, out):
    release = verify()
    ensure(np.__version__ == "2.3.3", "numpy")
    tape, rows = load(folder)
    ids, g, scores = load_scores(prior, archive)
    q = index(rows, tape, ids, g)
    calm = np.concatenate(
        [quiet(tape[j[:, None] + np.arange(512), 1:]) for j in np.array_split(q, 60)]
    )
    old = old_ranks(scores, g, calm)
    out.mkdir(exist_ok=False, parents=True)
    ensure(sha(reserved) == read(C / "scores.json")["human_reserved_sha"], "human pool")
    masks = {r[2] for group in read(reserved) for pair in group for r in pair}
    ensure(len(masks) == 360, "reserved")
    chosen = gallery(rows, tape, q, ids, g, scores, calm, out, masks)
    save(out / "old.json", dict(release=release, ranks=old, examples=chosen))
    print("Recovered queries", len(q), "gallery rows", len(chosen), flush=True)
    reports = {}
    for j, phase in enumerate(("write", "read", "transfer")):
        v = [
            r
            for r in rows[phase]
            if r[2] not in masks
            and (phase != "transfer" or tape[r[2], 0] >= minute("2021-01-01"))
        ]
        data, dates = panel(tape, v, 20510 + j)
        if phase == "write":
            orientation = {
                str(w): 1 if data["move" + str(w)].sum() >= 0 else -1 for w in WIDTHS
            }
        reports[phase] = measure(data, dates, orientation, phase, 20520 + j)
        print(phase, len(v), flush=True)
    passed = all(
        k["passed"]
        for phase in ("read", "transfer")
        for e in reports[phase].values()
        for k in e["scales"].values()
    )
    save(
        out / "views.json",
        dict(release=release, orientation=orientation, panels=reports, passed=passed),
    )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
