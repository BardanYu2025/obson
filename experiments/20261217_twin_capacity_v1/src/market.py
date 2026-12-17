"""513 bars: arithmetic on train; addresses only on development."""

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
        if split != part or p != 1 or n < 513:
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
                if len(t) < 513:
                    continue
                block = t // (P["days"] * 1440)
                cuts = (
                    np.flatnonzero(
                        (np.diff(x) != 1) | (np.diff(y) != 1) | (np.diff(block) != 0)
                    )
                    + 1
                )
                for u, v in zip(np.r_[0, cuts], np.r_[cuts, len(t)], strict=True):
                    for k in range(u, v - 512, 513):
                        choices.append(
                            (
                                int(t[k + 512]),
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
                bars["time"][ia : ia + 513], bars["time"][ib : ib + 513]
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
    return bars, c["runs"]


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


def information(bars, rows):
    idx = np.array([row[3:5] for row in rows])
    q = bars["quote"][idx[..., None] + np.arange(1, 513), :4]
    data = relative(q.reshape(-1, 512, 4))
    coef = (data[..., :2].sum(-1) @ basis(16) / np.sqrt(512)).reshape(len(rows), 2, 16)
    direct = 10000 * np.log(
        q[..., 3] / np.concatenate((q[:, :, :1, 0], q[:, :, :-1, 3]), axis=2)
    )
    assert np.max(np.abs(coef - direct @ basis(16) / np.sqrt(512))) < 1.0e-8
    pr = np.array([r[0] for r in rows])
    blocks = np.array([r[7] for r in rows])
    prod = {}
    for name in np.unique(pr):
        x = coef[pr == name]
        a, b = x[:, 0], x[:, 1]
        denom = np.mean((x**2).sum(-1))

        def error(c):
            return float(np.mean(((a - c) ** 2).sum(-1)) / denom)

        prod[name] = dict(
            pairs=len(x),
            blocks=len(np.unique(blocks[pr == name])),
            identity_relative_error=error(b),
            wrong_day_relative_error=error(np.roll(b, max(1, len(b) // 2), axis=0)),
            mean_signed_offset=float(np.linalg.norm((a - b).mean(0)) / np.sqrt(denom)),
        )
    eligible = [v for v in prod.values() if v["blocks"] >= 8]

    def agg(k):
        return float(np.mean([v[k] for v in eligible]))

    return dict(
        eligible_products=len(eligible),
        eligible_pairs=sum(v["pairs"] for v in eligible),
        error=agg("identity_relative_error"),
        wrong=agg("wrong_day_relative_error"),
        offset=agg("mean_signed_offset"),
        products=prod,
    )


def main(path):
    bars, runs = load(path)
    out = dict(release=sha(ROOT / "release.json"))
    arr = {}
    for mode in ("train", "development"):
        rows = timeline(runs, bars, mode)
        ids = questions(rows)
        array = np.array(
            [[a, b, s, e, g] for _, _, _, a, b, s, e, g in rows], dtype=np.int64
        )
        products = np.array([r[0] for r in rows])
        assert (array[ids[:, 1:], 3] + 28 * 1440 < array[ids[:, :1], 2]).all()
        assert (products[ids[:, 1:]] == products[ids[:, :1]]).all()
        assert all(len(set(q)) == 6 for q in array[ids[:, 1:], 4])
        arr[mode + "_addresses"] = array
        arr[mode + "_questions"] = ids
        arr[mode + "_products"] = products
        summary = dict(
            pairs=len(rows),
            questions=len(ids),
            products=len(set(products[ids[:, 0]])),
            blocks=len(set(array[ids[:, 0], 4])),
            fingerprint=hashlib.sha256(
                json.dumps(rows, sort_keys=True).encode()
            ).hexdigest(),
        )
        out[mode] = summary
        print(mode, summary)
        if mode == "train":
            a = information(bars, rows)
            out["training_signal"] = a
            print({k: v for k, v in a.items() if k != "products"})
    d = ROOT / "runs/market"
    d.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(d / "addresses.npz", **arr)
    out["sha256"] = sha(d / "addresses.npz")
    (d / "results.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
