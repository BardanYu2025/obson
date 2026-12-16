import hashlib
import json
import subprocess
import numpy as np
from .candles import C, ROOT
from .facts import revision
from .pool import addresses


def sha(f):
    with f.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def version():
    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args])

    commit = git("log", "-1", "--format=%H", "--", "release.json").decode().strip()
    git("merge-base", "--is-ancestor", commit, "refs/remotes/origin/codex/babel-next")
    seal = ROOT / "release.json"
    if seal.read_bytes() != git("show", commit + ":./release.json"):
        raise ValueError("release")
    for key, value in json.loads(seal.read_text())["files"].items():
        if sha(ROOT / key) != value:
            raise ValueError(key)
    return dict(commit=commit, sha256=sha(seal))


def save(f, x):
    with f.open("x") as stream:
        json.dump(x, stream, allow_nan=False, indent=2, sort_keys=True)


def pair_summary(y):
    return dict(
        up=int((y > 0).sum()), down=int((y < 0).sum()), same=int((y == 0).sum())
    )


def balanced(y, score):
    s = np.sign(score)
    return float(0.5 + 0.25 * (s[y > 0].mean() - s[y < 0].mean()))


def simple_controls(a, b):
    def fold(x):
        # 256 adjacent two-bar averages, relative to terminal close. 512 bytes.
        return (
            np.arcsinh((x - x[:, -1:]).reshape(len(x), 256, 2).mean(2))
            .astype(np.float16)
            .astype(float)
        )

    with np.errstate(over="raise"):
        z = fold(b) - fold(a)
        if not np.isfinite(z).all():
            raise ValueError("price")
    ns = np.stack([revision(a, b, k) for k in C["scales"]], axis=1)
    return dict(ratio=z, exact_known=ns, step=(b[:, -1:] - a[:, -1:]))


def market(folder):
    # Only data arithmetic. No call to a neural network or neural checkpoint.
    manifest = json.loads((ROOT / "configs/inputs.json").read_text())
    for key, value in manifest["cache"].items():
        if sha(folder / key) != value:
            raise ValueError("cache")
    bars = np.memmap(
        folder / "bars.bin", mode="r", dtype=[("m", "<i4"), ("x", "<f8", 7)]
    )
    book = json.loads((folder / "catalog.json").read_text())["runs"]
    result = {"version": version(), "periods": {}}
    for period in [1, 5, 15]:
        out = {}
        for part in ["train", "development"]:
            seq = addresses(book, bars, period, part)
            if not seq:
                out[part] = dict(total=0)
                continue
            prod, block, ix, _, _ = zip(*seq)
            offsets = np.array(ix)
            c = np.array(bars["x"][offsets[:, None] + np.arange(513), 3])
            if not np.isfinite(c).all() or c.min() <= 0:
                raise ValueError("price")
            a, b = c[:, :-1], c[:, 1:]
            y = revision(a, b, C["unseen"])
            use = y != 0
            blocks = np.array(block)
            label = np.sign(y)
            tag = hashlib.sha256(
                np.stack([offsets, blocks, label.astype(int)], 1)
                .astype("<i8")
                .tobytes()
            ).hexdigest()
            proxy = (
                {str(n): balanced(y, revision(a, b, n)) for n in C["scales"]}
                if min((y < 0).sum(), (y > 0).sum())
                else {}
            )
            out[part] = dict(
                total=len(y),
                **pair_summary(y),
                blocks=len(set(blocks[use])),
                products=len(set(np.array(prod)[use])),
                active_blocks=sum(
                    bool((y[blocks == k] > 0).any() and (y[blocks == k] < 0).any())
                    for k in set(block)
                ),
                price_direction=balanced(y, b[:, -1] - a[:, -1]) if proxy else None,
                related=proxy,
                addresses_sha256=tag,
            )
        result["periods"][str(period)] = out
    save(ROOT / "runs" / "market.json", result)
    print(result["periods"], flush=True)


if __name__ == "__main__":
    from pathlib import Path
    import sys

    market(Path(sys.argv[1]))
