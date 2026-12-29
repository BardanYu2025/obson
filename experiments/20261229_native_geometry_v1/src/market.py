"""Address counts and arithmetic only. Does not load weights or call a model."""

import json, sys
from pathlib import Path
import numpy as np
from checks import ROOT, ensure, seal, sha


def sign(x, n):
    h = x[:, -n:].reshape(len(x), 2, n // 2, 4)
    d = 2 * h.mean((2, 3)) - h[:, :, 0, 0] - h[:, :, -1, 3]
    return np.sign(np.where(abs(d) > 1e-10, d, 0)).prod(1)


def main(path):
    release = seal()
    for f, info in json.loads((ROOT / "configs/tape.json").read_text())[
        "files"
    ].items():
        ensure(sha(path / f) == info["sha256"], "market source")
    tape = np.memmap(path / "bars.i8", mode="r", dtype="<i8").reshape(-1, 5)
    rows = json.loads((path / "runs.json").read_text())
    cut = np.datetime64("2021-01-01", "m").astype(int)
    hold = {"AP", "IM", "SR", "au", "eg", "jd", "nr", "sc"}
    out = {"release": release}
    for width in [512, 1024]:
        ids = [
            (p, j)
            for p, c, k, stage, i, n in rows
            if k == 1 and stage == "train" and p not in hold
            for j in range(i, i + n - width + 1, width)
            if tape[j + width - 1, 0] < cut
        ]
        idx = np.array([i for p, i in ids])
        ensure((np.diff(idx) >= width).all(), "overlap")
        if width == 512:
            ensure(len(ids) == 24012, "coverage")
        scores = {n: [] for n in [64, 128, 512]}
        for j in range(0, len(idx), 128):
            a = idx[j : j + 128, None] + np.arange(width)
            q = tape[a, 1:]
            ensure((q > 0).all(), "quotes")
            x = 1e4 * np.log(q / q[:, :1, :1])
            for n in scores:
                if width == 1024:
                    m = sign(x[:, ::2], n) * sign(x[:, 1::2], n)
                else:
                    m = sign(x, n)
                scores[n].extend(m.tolist())
        group = {"n": len(idx), "products": len(set(p for p, i in ids))}
        for n, m in scores.items():
            group[n] = [m.count(i) for i in (-1, 0, 1)]
        out[width] = group
    folder = ROOT / "runs"
    folder.mkdir(exist_ok=True)
    with open(folder / "market.json", "x") as fp:
        json.dump(out, fp, indent=2)
    print(out)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
