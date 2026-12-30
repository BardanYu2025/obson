"""Training-period arithmetic only. No real model, feature fit or future targets."""

from pathlib import Path
import json
import hashlib
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HELD = {"AP", "IM", "SR", "au", "eg", "jd", "nr", "sc"}
P = np.array([0, 2, 1, 3])
BLOCK = 28 * 24 * 60
COLS = ("orientation_free", "signed", "intensity")
N = 16


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(condition, message="invariant failed"):
    if not condition:
        raise ValueError(message)


def market(folder):
    for k, info in json.loads((ROOT / "configs/tape.json").read_text())[
        "files"
    ].items():
        p = folder / k
        check(p.stat().st_size == info["bytes"] and sha(p) == info["sha256"], k)
    tape = np.memmap(folder / "bars.i8", mode="r", dtype="<i8").reshape(-1, 5)
    breaktime, cutoff = [
        int(np.datetime64(t, "m").astype(int)) for t in ("2021-01-01", "2022-10-01")
    ]
    early, later = [], []
    for prod, contract, period, split, start, count in json.loads(
        (folder / "runs.json").read_text()
    ):
        if split != "train" or period != 1 or prod in HELD:
            continue
        for j in range(start, start + count - 511, 512):
            a, b = tape[j, 0], tape[j + 511, 0]
            check(a < b < cutoff)
            if b < breaktime:
                early.append((prod, contract, j))
            elif a >= breaktime:
                later.append((prod, contract, j))
    manifest = json.loads((ROOT / "configs/windows.json").read_text())
    for key, rows in (("write", early), ("read", later)):
        check(manifest[key] == dict(n=len(rows), addresses=digest(rows)), key)
    check(np.diff(sorted(r[-1] for r in early + later)).min() >= 512)
    return tape, early, later


def schedule(tape, early, later):
    def organize(rows):
        out = {}
        for prod, _, i in rows:
            out.setdefault((int(tape[i + 511, 0] // BLOCK), prod), []).append(i)
        return out

    rng = np.random.default_rng(19301)
    source, query = organize(early), organize(later)
    times = sorted(set(k for k, _ in query))
    pool = {t: [] for t in times}
    for j, b in enumerate(sorted(set(k for k, _ in source))):
        for (block, prod), ix in sorted(source.items()):
            if b == block and len(ix) >= N:
                pool[times[j % len(times)]].append((prod, ix))
    rows, labels, blocks = [], [], []
    for (t, p), ix in sorted(query.items()):
        choices = [(a, arr) for a, arr in pool[t] if a != p]
        for u, v in rng.permutation(ix)[: len(ix) // 2 * 2].reshape(-1, 2):
            prod, bank = choices[rng.integers(len(choices))]
            check(prod != p)
            ids = rng.choice(bank, N, replace=False)
            check(tape[ids + 511, 0].max() < min(tape[u, 0], tape[v, 0]))
            rows.append([u, v, *ids])
            labels.append(p)
            blocks.append(t)
    ix = np.array(rows, dtype="<i8")
    block = np.array(blocks)
    check(len(np.unique(ix[:, :2])) == len(ix) * 2)
    check(
        sum(len(np.unique(ix[block == k, 2:])) for k in times)
        == len(np.unique(ix[:, 2:]))
    )
    return ix, block, np.array(labels)


def layout(span):
    count = 128 // span
    check(count * span == 128)
    step = 512 // count
    left = np.arange(count) * step + (step - span) // 2
    ix = left[:, None] + np.arange(span)
    outer = np.arange(512).reshape(count, step)
    margin = (step - span) // 2
    sides = np.stack((outer[:, :margin], outer[:, -margin:][:, ::-1]), axis=1)
    check(np.array_equal(np.sort(np.r_[ix.ravel(), sides.ravel()]), np.arange(512)))
    return ix, sides


def unit(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(n > 0, n, 1)


def flat(x):
    return x.reshape(len(x), -1)


def masked(log, ix, sides):
    # No hidden quote contributes to the scale or a visible coordinate.
    visible = log[:, sides.ravel()]
    visible = visible[:, np.argsort(sides.ravel())]
    order = np.sort(sides.ravel())
    width = np.sum(visible[..., 1] - visible[..., 2], axis=1)
    jumps = np.abs(visible[:, 1:, 0] - visible[:, :-1, 3]) * (np.diff(order) == 1)
    scale = (width + jumps.sum(1)) / len(order)
    scale = np.where(scale > 0, scale, 1.0)
    left, right = log[:, ix[:, 0] - 1, 3], log[:, ix[:, -1] + 1, 0]
    return scale, left, right


def contexts(log, ix, sides, queries=False):
    s, a, b = masked(log, ix, sides)
    jump = (b - a) / (s[:, None] * np.sqrt(ix.shape[1]))
    # Constant coordinate avoids throwing away displacement magnitude in a single gap.
    edge = unit(flat(np.stack((jump, abs(jump), np.ones_like(jump)), -1)))
    price = log[:, sides] - ((a + b) * 0.5)[:, :, None, None, None]
    near = unit(flat(price[:, :, :, -8:]))
    far = price[:, :, :, :-8]
    check(far.shape[-2] % 4 == 0)
    pieces = far.reshape(*far.shape[:3], 4, -1, 4)
    level = unit(flat(pieces.mean(-2)))
    width = unit(flat((pieces[..., 1] - pieces[..., 2]).mean(-1)))
    distant = unit(np.concatenate((level, width), -1))
    local = unit(np.concatenate((edge, near), -1))
    context = unit(np.concatenate((edge, near, distant), -1))
    f = log - log[:, :1, :1]
    if queries:
        f[:, ix.ravel()] = 0.0
    return dict(
        edge=edge, near=local, far=distant, context=context, global_price=unit(flat(f))
    )


def truth(log, ix, sides):
    s, a, b = masked(log, ix, sides)
    h = ix.shape[1]
    u = (np.arange(h)[:, None] + np.array([0.0, 0.5, 0.5, 1.0])) / h
    line = (1 - u) * a[:, :, None, None] + u * b[:, :, None, None]
    r = log[:, ix] - line
    width = np.sqrt(np.mean(r**2, axis=(-1, -2)))
    path = unit(r.reshape(len(r), len(ix), -1)).reshape(r.shape) / np.sqrt(len(ix))
    size = np.log1p(width / (s[:, None] * np.sqrt(h))) / np.sqrt(len(ix))
    return flat(path), flat(-path[..., P]), size


def kernel(a, b):
    def norm(x):
        return np.sum(x * x, axis=-1)

    d = norm(a)[:, :, None] + norm(b)[:, None] - 2 * (a @ b.transpose(0, 2, 1))
    return np.exp(-0.5 * np.maximum(0, d))


def laws(r, mirror, size):
    plain, opposite = kernel(r, r), kernel(r, mirror)
    return dict(
        orientation_free=(plain + opposite) * 0.5,
        signed=(plain - opposite) * 0.5,
        intensity=kernel(size, size),
    )


def weights(s):
    q = np.exp(4 * (s - s.max(axis=-1, keepdims=True)))
    return q / q.sum(axis=-1, keepdims=True)


def utility(w, gram):
    # Two query rows, K earlier examples. Score improvement relative to uniform.
    k = gram[:, :2, 2:]
    ref = gram[:, 2:, 2:]

    def score(p):
        return (p * (2 * k - p @ ref)).sum(-1)

    u = np.full_like(w, 1.0 / w.shape[-1])
    delta = 0.5 * ((w[:, 0] - w[:, 1]) * (k[:, 0] - k[:, 1])).sum(-1)
    gain = (score(w) - score(u)).mean(-1)
    check(np.allclose(delta, (score(w) - score(w[:, ::-1])).mean(-1) * 0.5, atol=1e-12))
    return np.stack((delta, gain), -1)


def test_batch(log, h):
    ix, sides = layout(h)
    n, m = log.shape[:2]
    q = contexts(log[:, :2].reshape(-1, 512, 4), ix, sides, True)
    g = contexts(log[:, 2:].reshape(-1, 512, 4), ix, sides)
    vote = {
        key: weights(
            q[key].reshape(n, 2, -1) @ g[key].reshape(n, m - 2, -1).transpose(0, 2, 1)
        )
        for key in q
    }
    # Separate extra information from dilution of the near scores. Keep
    # both far norms, substitute a zero cross-dot or exchange the far terms.
    side = q["far"].reshape(n, 2, -1) @ g["far"].reshape(n, m - 2, -1).transpose(
        0, 2, 1
    )
    total = q["context"].reshape(n, 2, -1) @ g["context"].reshape(
        n, m - 2, -1
    ).transpose(0, 2, 1)

    # For perfectly constant adjacent prices the near-part norm is zero.
    def stacked_norm(logs):
        _, a, b = masked(logs, ix, sides)
        nh = logs[:, sides[:, :, -8:]] - ((a + b) * 0.5)[:, :, None, None, None]
        return np.sqrt(1.0 + np.any(flat(nh) != 0, axis=1).astype(float))

    qn = np.sqrt(
        stacked_norm(log[:, :2].reshape(-1, 512, 4)) ** 2 + (q["far"] ** 2).sum(-1)
    )
    gn = np.sqrt(
        stacked_norm(log[:, 2:].reshape(-1, 512, 4)) ** 2 + (g["far"] ** 2).sum(-1)
    )
    denom = qn.reshape(n, 2, 1) * gn.reshape(n, 1, -1)
    damped = total - side / denom
    vote["near_diluted"] = weights(damped)
    vote["far_swapped"] = weights(damped + side[:, ::-1] / denom)
    # Only after the vote are the query holes read for the scores.
    z = truth(log.reshape(-1, 512, 4), ix, sides)
    out = {}
    for col, gram in laws(*(x.reshape(n, m, -1) for x in z)).items():
        for key, w in vote.items():
            out[col, key] = utility(w, gram)
        out[col, "answer_exposed"] = utility(weights(gram[:, :2, 2:]), gram)
        out[col, "vs_diluted"] = out[col, "context"] - out[col, "near_diluted"]
        out[col, "vs_swapped"] = out[col, "context"] - out[col, "far_swapped"]
        out[col, "increment"] = out[col, "context"] - out[col, "near"]
    return out


def report(ix, block, prod, scores):
    codes, inv, cnt = np.unique(block, return_inverse=True, return_counts=True)
    p, g, f = np.unique(prod, return_inverse=True, return_counts=True)
    j = len(cnt)
    eff = float(cnt.sum() ** 2 / (cnt @ cnt))
    draws = np.random.default_rng(19302).multinomial(j, np.ones(j) / j, size=12000)
    w = draws / (draws @ cnt)[:, None]

    def stats(v):
        sums = np.bincount(inv, weights=v)
        bounds = np.quantile(w @ sums, [0.05 / 12, 1 - 0.05 / 12])
        leave = (sums.sum() - sums) / (len(v) - cnt)
        equal = (np.bincount(g, weights=v) / f).mean()
        return dict(
            mean=float(v.mean()),
            low=float(bounds[0]),
            high=float(bounds[1]),
            product_equal=float(equal),
            omit_min=float(leave.min()),
            robust=bool(
                eff >= 16 and len(p) >= 20 and min(equal, bounds[0], leave.min()) > 0
            ),
        )

    rows = {
        str(h): {
            name: {
                key: {
                    k: stats(scores[h, name, key][:, i])
                    for i, k in enumerate(("alignment", "skill"))
                }
                for key in (
                    "edge",
                    "near",
                    "far",
                    "context",
                    "global_price",
                    "increment",
                    "answer_exposed",
                    "near_diluted",
                    "far_swapped",
                    "vs_diluted",
                    "vs_swapped",
                )
            }
            for name in COLS
        }
        for h in (8, 32, 128)
    }
    passes = {}
    for name in COLS[:2]:
        good = []
        for h in ("8", "32", "128"):
            r = rows[h][name]
            if r["context"]["skill"]["robust"] and r["increment"]["skill"]["robust"]:
                good.append(h)
        passes[name] = dict(scales=good, candidate=len(good) >= 2 and "128" in good)
    return dict(
        n_pairs=len(ix),
        schedule=hashlib.sha256(ix.tobytes()).hexdigest(),
        blocks=codes.tolist(),
        counts=cnt.tolist(),
        effective=eff,
        products=p.tolist(),
        by_hole_size=rows,
        decision=passes,
    )


def run(folder):
    meta = json.loads((ROOT / "release.json").read_text())
    for k, v in meta["files"].items():
        check(sha(ROOT / k) == v, k)
    tape, early, late = market(folder)
    ix, blocks, products = schedule(tape, early, late)
    scores = {}
    for h in (8, 32, 128):
        for a in range(0, len(ix), 48):
            batch = ix[a : a + 48]
            raw = tape[batch[:, :, None] + np.arange(512), 1:]
            check(np.all(raw > 0))
            for k, v in test_batch(np.log(raw.astype(float)) * 10000, h).items():
                scores.setdefault((h, *k), []).append(v)
    result = report(
        ix, blocks, products, {k: np.concatenate(v) for k, v in scores.items()}
    )
    result.update(
        release=sha(ROOT / "release.json"),
        early=len(early),
        late=len(late),
        ignored=len(late) - 2 * len(ix),
        local_neural_execution=False,
    )
    return result


if __name__ == "__main__":
    with Path(sys.argv[2]).open("x") as out:
        json.dump(run(Path(sys.argv[1])), out, indent=2, allow_nan=False)
        out.write("\n")
