"""Train-only paired observation reproducibility in prior, unrelated windows."""

from collections import defaultdict
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from .relative import relative

ROOT = Path(__file__).resolve().parents[1]
P = dict(days=28)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def timeline(runs, bars, part):
    if part not in ("train", "development"):
        raise ValueError(part)
    lookup = defaultdict(list)
    for pr, code, p, split, offset, n in runs:
        if split != part or p != 1 or n < 512:
            continue
        if pr in ("lh", "IF", "sn", "OI", "SA"):
            raise ValueError("held product")
        lookup[pr].append(
            (
                int(bars["time"][offset]),
                int(bars["time"][offset + n - 1]),
                code,
                offset,
                n,
            )
        )
    out = []
    for pr in sorted(lookup):
        choices = []
        entries = sorted(lookup[pr])
        for i, (start, end, ca, ia, na) in enumerate(entries):
            for begin, finish, cb, ib, nb in entries[i + 1 :]:
                if begin > end:
                    break
                if ca == cb:
                    continue
                a = bars["time"][ia : ia + na]
                b = bars["time"][ib : ib + nb]
                # A run is continuous in BOTH local clocks, and inside the same 28-day block.
                t, x, y = np.intersect1d(a, b, assume_unique=True, return_indices=True)
                if len(t) < 512:
                    continue
                block = t // (P["days"] * 1440)
                cuts = (
                    np.flatnonzero(
                        (np.diff(x) != 1) | (np.diff(y) != 1) | (np.diff(block) != 0)
                    )
                    + 1
                )
                for u, v in zip(np.r_[0, cuts], np.r_[cuts, len(t)], strict=True):
                    for k in range(u, v - 511, 512):
                        choices.append(
                            (
                                int(t[k + 511]),
                                int(t[k]),
                                ca,
                                cb,
                                int(ia + x[k]),
                                int(ib + y[k]),
                                int(block[k]),
                            )
                        )
        last = -1
        for end, start, ca, cb, ia, ib, block in sorted(choices):
            if start <= last:
                continue
            if not np.array_equal(
                bars["time"][ia : ia + 512], bars["time"][ib : ib + 512]
            ):
                raise ValueError("clock")
            out.append((pr, ca, cb, ia, ib, start, end, block))
            last = end
    return out


def load(path):
    f = ROOT / "release.json"
    for name, h in json.loads(f.read_text())["files"].items():
        if sha(ROOT / name) != h:
            raise ValueError(name)
    s = json.loads((ROOT / "configs/input.json").read_text())
    for name, h in s["cache"].items():
        if sha(path / name) != h:
            raise ValueError(name)
    c = json.loads((path / "catalog.json").read_text())
    if c["inputs"] != s["inputs_hash"] or c["design"] != s["design_hash"]:
        raise ValueError("ids")
    bars = np.memmap(
        path / "bars.bin", mode="r", dtype=[("time", "<i4"), ("quote", "<f8", 7)]
    )
    rows = timeline(c["runs"], bars, "train")
    pair = np.array([r[3:5] for r in rows])
    x = relative(bars["quote"][pair.reshape(-1, 1) + np.arange(512), :4]).reshape(
        len(rows), 2, 512, 4
    )
    return rows, x


def questions(rows):
    rng = np.random.default_rng(781718)
    groups = defaultdict(list)
    out = []
    for j, row in enumerate(rows):
        pr, ca, cb, _, _, a, b, t = row
        assert ca != cb
        if groups[pr]:
            assert rows[groups[pr][-1]][6] < a
        # Candidate days more than 28 days earlier, and each from a distinct 28-day block.
        past = [i for i in groups[pr] if a - rows[i][6] > 28 * 1440]
        groups[pr].append(j)
        seen = set()
        ids = []
        for i in rng.permutation(past):
            if rows[i][-1] in seen:
                continue
            seen.add(rows[i][-1])
            ids.append(i)
            if len(ids) == 6:
                break
        if len(ids) == 6:
            out.append([j, *ids])
    return np.asarray(out, dtype=int)


def basis(k):
    return 2.0**0.5 * np.cos(
        np.pi * (np.arange(512) + 0.5)[:, None] * np.arange(1, k + 1) / 512
    )


def gram(v):
    x = v.reshape(len(v), 2, -1)
    return x / np.maximum(1e-12, np.linalg.norm(x, axis=-1, keepdims=True))


def project(x):
    a = np.arcsinh(x)
    ret = x[..., :2].sum(-1)
    return dict(
        signed=gram(ret @ basis(16)),
        amplitude=gram(a[..., 2:].sum(-1) @ basis(16)),
        pool=gram(basis(16).T @ np.concatenate([a, abs(a), a * a, np.tanh(a)], -1)),
        unordered=gram(np.sort(a, axis=-2)[:, :, ::8, :]),
    )


def scores(v, ids):
    # A and B each rank their own historical observations. Never compare a price across contracts.
    s = (v[ids[:, 0], None] * v[ids[:, 1:]]).sum(-1)
    return s.transpose(0, 2, 1)


def agreement(s):
    i, j = np.triu_indices(6, k=1)
    d = np.sign(s[:, :, i] - s[:, :, j])
    win = s == s.max(-1, keepdims=True)
    top = np.prod(win / win.sum(-1, keepdims=True), axis=1).sum(-1)
    return np.stack([(0.5 + 0.5 * d[:, 0] * d[:, 1]).mean(-1), top], 1)


def main(path):
    rows, x = load(path)
    ids = questions(rows)
    names = np.array([r[0] for r in rows])
    t = np.array([r[-1] for r in rows])
    rng = np.random.default_rng(734883)
    wrong = np.arange(len(x))
    for pr in np.unique(names):
        pos = np.flatnonzero(names == pr)
        wrong[pos] = np.roll(pos, len(pos) // 2)
    jitter = x.copy()
    # Rotate the second view of each day independently by whole time positions.
    for a in jitter:
        a[1] = np.roll(a[1], int(rng.integers(32, 481)), 0)
    shift = project(jitter)
    arrays = dict(ids=ids, blocks=t, product=names, other=wrong)
    out = dict(
        release=sha(ROOT / "release.json"),
        episodes=len(x),
        questions=len(ids),
        products=len(np.unique(names[ids[:, 0]])),
        blocks=len(np.unique(t[ids[:, 0]])),
        history=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
        scores={},
    )
    for mode, y in project(x).items():
        z = y.copy()
        z[:, 1] = y[wrong, 1]
        res = {}
        for label, g in [("paired", y), ("clockshift", shift[mode]), ("wrongday", z)]:
            s = scores(g, ids)
            a = agreement(s)
            arrays[mode + "_" + label] = a
            arr = np.stack(
                [a[names[ids[:, 0]] == k].mean(0) for k in np.unique(names[ids[:, 0]])]
            )
            res[label] = dict(
                window=a.mean(0).tolist(),
                product=arr.mean(0).tolist(),
                above=int((arr[:, 0] > 0.5).sum()),
            )
        out["scores"][mode] = res
        print(mode, {k: np.round(v["product"], 4).tolist() for k, v in res.items()})
    d = ROOT / "runs/market"
    d.mkdir(exist_ok=False, parents=True)
    np.savez_compressed(d / "questions.npz", **arrays)
    out["sha256"] = sha(d / "questions.npz")
    (d / "results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out["questions"], out["products"], out["blocks"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
